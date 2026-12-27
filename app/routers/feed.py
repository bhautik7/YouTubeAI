"""Public JSON API routes for feed items, ranked feed, daily brief, summaries, and Ask the Feed."""

from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import func, or_
from sqlalchemy.orm import Session, defer, joinedload

from app.config import get_settings
from app.database import get_db
from app.models import FeedItem, Source
from app.routers.deps import (
    cluster_size_map,
    compute_stats,
    parse_ids_param,
    query_ranked_items,
    serialize_item,
    verify_admin_access,
)
from app.schemas import (
    AskRequest,
    AskResponse,
    DailyBriefResponse,
    DashboardStats,
    FeedItemOut,
    ItemStateUpdate,
    RankedFeedItemOut,
    SummaryResponse,
)
from app.services.brief import get_stored_daily_brief
from app.services.model_catalog import MODEL_CATALOG
from app.services.ranking import deduplicate_feed_items
from app.services.rag import answer_feed_question
from app.services.rate_limit import check_and_increment_rate_limit, extract_client_ip
from app.services.summarizer import summarize_text

router = APIRouter()


@router.get("/health")
def health_check():
    return {"status": "ok", "service": "youtubeai"}


@router.get("/api/models")
def list_models():
    """Return curated AI model comparison catalog."""
    return MODEL_CATALOG


@router.get("/api/stats", response_model=DashboardStats)
def get_stats(db: Session = Depends(get_db)):
    return compute_stats(db)


@router.get("/api/updates/check")
def check_new_updates(
    since: datetime = Query(..., description="ISO timestamp of when the page was loaded"),
    db: Session = Depends(get_db),
):
    since_utc = since if since.tzinfo else since.replace(tzinfo=timezone.utc)
    new_count = (
        db.query(func.count(FeedItem.id))
        .join(Source)
        .filter(
            Source.is_active.is_(True),
            FeedItem.fetched_at > since_utc,
        )
        .scalar()
        or 0
    )
    latest_fetched = db.query(func.max(FeedItem.fetched_at)).scalar()
    return {
        "new_count": new_count,
        "latest_fetched_at": latest_fetched.isoformat() if latest_fetched else None,
    }


@router.get("/api/items", response_model=list[FeedItemOut])
def list_items(
    ids: str | None = Query(default=None),
    item_type: str | None = Query(default=None, pattern="^(video|blog)$"),
    source_kind: str | None = Query(default=None),
    breaking_only: bool = Query(default=False),
    days: int = Query(default=7, ge=1, le=90),
    source_id: int | None = Query(default=None),
    tag: str | None = Query(default=None),
    q: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    parsed_ids = parse_ids_param(ids)
    query = (
        db.query(FeedItem)
        .options(
            joinedload(FeedItem.source),
            defer(FeedItem.embedding),
            defer(FeedItem.search_tsv),
        )
        .join(Source)
    )

    if parsed_ids:
        query = query.filter(FeedItem.id.in_(parsed_ids))
    else:
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        query = query.filter(FeedItem.published_at >= cutoff, Source.is_active.is_(True))

    if item_type:
        query = query.filter(FeedItem.item_type == item_type)
    if source_kind:
        query = query.filter(Source.source_kind == source_kind)
    if source_id:
        query = query.filter(FeedItem.source_id == source_id)
    if tag:
        query = query.filter(FeedItem.tags.ilike(f"%{tag}%"))
    if q and q.strip():
        pattern = f"%{q.strip()}%"
        query = query.filter(
            or_(
                FeedItem.title.ilike(pattern),
                FeedItem.short_summary.ilike(pattern),
                FeedItem.description.ilike(pattern),
                Source.name.ilike(pattern),
            )
        )

    rows = query.order_by(FeedItem.published_at.desc()).limit(min(limit * 2, 400)).all()
    rows = deduplicate_feed_items(rows)
    cluster_sizes = cluster_size_map(db, [r.id for r in rows])
    serialized = [
        serialize_item(r, cluster_size=cluster_sizes.get(r.id, 1))
        for r in rows
    ]
    if breaking_only:
        serialized = [it for it in serialized if it.dev_brief and it.dev_brief.is_breaking]
    return serialized[:limit]


# Internal scoring / sync fields the feed UI never reads; dropping them keeps the home page payload small.
_RANKED_FEED_EXCLUDE = {
    "__all__": {
        "score_components": True,
        "external_id": True,
        "source_id": True,
        "author": True,
        "fetched_at": True,
        "has_pubdate": True,
        "dev_brief": {"what_changed", "how_to_use"},
    }
}
_RANKED_DESCRIPTION_CHARS = 300


@router.get(
    "/api/feed/ranked",
    response_model=list[RankedFeedItemOut],
    response_model_exclude=_RANKED_FEED_EXCLUDE,
)
def list_ranked_feed(
    ids: str | None = Query(default=None),
    item_type: str | None = Query(default=None, pattern="^(video|blog)$"),
    days: int | None = Query(default=None, ge=1, le=90),
    tag: str | None = Query(default=None),
    q: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=300),
    db: Session = Depends(get_db),
):
    parsed_ids = parse_ids_param(ids)
    items = query_ranked_items(
        db,
        ids=parsed_ids or None,
        item_type=item_type,
        days=days,
        tag=tag,
        q=q,
        limit=limit,
    )
    for item in items:
        if item.description:
            item.description = item.description[:_RANKED_DESCRIPTION_CHARS]
    return items


@router.post("/api/items/{item_id}/summarize", response_model=SummaryResponse)
async def summarize_item(
    request: Request,
    item_id: int,
    force: bool = Query(default=False),
    db: Session = Depends(get_db),
):
    item = (
        db.query(FeedItem)
        .options(joinedload(FeedItem.source))
        .filter(FeedItem.id == item_id)
        .first()
    )
    if not item:
        raise HTTPException(status_code=404, detail="Feed item not found")

    if item.ai_summary and not force:
        return SummaryResponse(
            item_id=item.id,
            ai_summary=item.ai_summary,
            provider="cached",
            cached=True,
        )

    settings = get_settings()
    client_ip = extract_client_ip(request)
    limit = settings.summarize_rate_limit_per_hour
    allowed, _count, retry_after = check_and_increment_rate_limit(
        db,
        ip_address=client_ip,
        endpoint="summarize",
        limit=limit,
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({limit} summaries per hour). Try again later.",
            headers={"Retry-After": str(retry_after)},
        )

    video_id = (
        item.external_id[3:]
        if item.item_type == "video" and item.external_id.startswith("yt:")
        else None
    )
    summary, provider = await summarize_text(
        title=item.title,
        description=item.description or "",
        source_name=item.source.name if item.source else (item.author or "AI Source"),
        item_type=item.item_type,
        video_id=video_id,
    )
    item.ai_summary = summary
    db.commit()

    return SummaryResponse(
        item_id=item.id,
        ai_summary=summary,
        provider=provider,
        cached=False,
    )


@router.patch("/api/items/{item_id}/state", response_model=FeedItemOut)
def update_item_state(
    request: Request,
    item_id: int,
    payload: ItemStateUpdate,
    db: Session = Depends(get_db),
):
    verify_admin_access(request)
    item = (
        db.query(FeedItem)
        .options(joinedload(FeedItem.source))
        .filter(FeedItem.id == item_id)
        .first()
    )
    if not item:
        raise HTTPException(status_code=404, detail="Feed item not found")

    if payload.is_bookmarked is not None:
        item.is_bookmarked = payload.is_bookmarked
    if payload.is_seen is not None:
        item.is_seen = payload.is_seen

    db.commit()
    db.refresh(item)
    cluster_sizes = cluster_size_map(db, [item.id])
    return serialize_item(item, cluster_size=cluster_sizes.get(item.id, 1))


@router.get("/api/brief", response_model=DailyBriefResponse)
def get_daily_brief(db: Session = Depends(get_db)):
    """Serve the stored Daily Brief without calling the LLM."""
    return get_stored_daily_brief(db)


@router.post("/api/brief", response_model=DailyBriefResponse)
def generate_daily_brief(db: Session = Depends(get_db)):
    """Serve the stored Daily Brief without calling the LLM."""
    return get_stored_daily_brief(db)


@router.post("/api/ask", response_model=AskResponse)
async def ask_feed(
    request: Request,
    payload: AskRequest,
    db: Session = Depends(get_db),
):
    """Answer a developer question grounded in hybrid-retrieved feed items with per-IP rate limiting."""
    settings = get_settings()
    client_ip = extract_client_ip(request)
    limit = settings.ask_rate_limit_per_hour
    allowed, current_count, retry_after = check_and_increment_rate_limit(
        db,
        ip_address=client_ip,
        endpoint="ask",
        limit=limit,
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({limit} questions per hour). Try again later.",
            headers={"Retry-After": str(retry_after)},
        )

    remaining_quota = max(0, limit - current_count)
    return await answer_feed_question(
        db,
        payload.question,
        remaining_quota=remaining_quota,
    )
