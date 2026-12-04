import asyncio
import hmac
import ipaddress
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, or_
from sqlalchemy.orm import Session, joinedload

from app.config import get_settings
from app.database import SessionLocal, get_db, init_db
from app.models import DailyBrief, FeedItem, RankedFeedCache, Source
from app.schemas import (
    AskRequest,
    AskResponse,
    DailyBriefResponse,
    DashboardStats,
    EmailSendResult,
    FeedItemOut,
    ItemStateUpdate,
    RankedFeedItemOut,
    ScoreBreakdown,
    SourceCreate,
    SourceOut,
    SourceUpdate,
    SummaryResponse,
    SyncResult,
)
from app.seed import (
    YOUTUBE_CHANNEL_TEMPLATE,
    YOUTUBE_RSS_TEMPLATE,
    infer_source_kind,
    seed_default_sources,
)
from app.services.brief import get_stored_daily_brief
from app.services.email import send_daily_brief_email
from app.services.fetcher import (
    INTEREST_TOPICS,
    detect_trending_sources,
    is_ai_relevant,
    is_youtube_short,
    topic_relevance_score,
)
from app.services.pipeline import run_full_sync
from app.services.rag import answer_feed_question
from app.services.ranking import cluster_items_by_similarity, compute_item_score
from app.services.rate_limit import check_and_increment_rate_limit, extract_client_ip
from app.services.rss import render_rss_feed
from app.services.summarizer import summarize_text

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
scheduler = None


async def _scheduled_sync_job() -> None:
    db = SessionLocal()
    try:
        await run_full_sync(db)
    except Exception:
        logger.exception("Scheduled sync job failed")
    finally:
        db.close()


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    item_count = 0

    # Skip schema DDL and seeding on Vercel cold starts; GitHub Actions sync manages schema.
    if not (settings.is_vercel and settings.skip_startup_ddl_on_vercel):
        init_db()
        db = SessionLocal()
        try:
            seed_default_sources(db)
            item_count = db.query(func.count(FeedItem.id)).scalar() or 0
        finally:
            db.close()

    global scheduler
    if not settings.is_vercel and settings.sync_interval_minutes > 0:
        from apscheduler.schedulers.asyncio import AsyncIOScheduler

        scheduler = AsyncIOScheduler(timezone="UTC")
        scheduler.add_job(
            _scheduled_sync_job,
            "interval",
            minutes=settings.sync_interval_minutes,
            id="rss_sync_job",
            replace_existing=True,
        )
        scheduler.start()

    startup_task = None
    if not settings.is_vercel and settings.auto_sync_on_startup and item_count == 0:
        startup_task = asyncio.create_task(_scheduled_sync_job())

    try:
        yield
    finally:
        if startup_task and not startup_task.done():
            startup_task.cancel()
        if scheduler is not None and scheduler.running:
            scheduler.shutdown(wait=False)


app = FastAPI(
    title="YouTubeAI",
    description="Curated AI YouTube uploads, engineering blogs, research papers, releases & daily brief",
    version="2.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


def _verify_cron_secret(request: Request) -> None:
    settings = get_settings()
    allowed = [
        s
        for s in (
            (settings.sync_secret or "").strip(),
            (settings.cron_secret or "").strip(),
        )
        if s
    ]
    if not allowed:
        raise HTTPException(status_code=401, detail="Unauthorized cron request")

    auth_header = request.headers.get("authorization", "")
    bearer = (
        auth_header[7:].strip()
        if auth_header.lower().startswith("bearer ")
        else ""
    )
    header_secret = request.headers.get("x-sync-secret", "").strip()
    candidates = [c for c in (bearer, header_secret) if c]

    if not any(
        hmac.compare_digest(candidate.encode("utf-8"), secret.encode("utf-8"))
        for candidate in candidates
        for secret in allowed
    ):
        raise HTTPException(status_code=401, detail="Unauthorized cron request")


def _verify_admin_access(request: Request) -> None:
    """Require SYNC_SECRET / CRON_SECRET on mutating endpoints when configured in production."""
    settings = get_settings()
    if (settings.sync_secret or "").strip() or (settings.cron_secret or "").strip():
        _verify_cron_secret(request)


_BLOCKED_HOSTNAMES: set[str] = {
    "localhost",
    "localhost.localdomain",
    "metadata.google.internal",
    "metadata",
    "169.254.169.254",
}


def _validate_public_http_url(url: str, field_name: str = "feed_url") -> str:
    """Reject non-HTTP(S) schemes and private/loopback/metadata hosts to prevent SSRF."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} must be a valid http:// or https:// URL.",
        )

    host = parsed.hostname.lower().rstrip(".")
    if host in _BLOCKED_HOSTNAMES or host.endswith((".local", ".internal", ".localhost")):
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} cannot target local or internal hosts.",
        )

    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return url

    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} cannot target private or loopback IP addresses.",
        )
    return url


def _parse_ids_param(ids: str | None) -> list[int]:
    if not ids or not ids.strip():
        return []
    parsed: list[int] = []
    seen: set[int] = set()
    for part in ids.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            val = int(token)
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail="Invalid ids parameter; expected comma-separated integers.",
            ) from exc
        if val <= 0:
            raise HTTPException(
                status_code=400,
                detail="Invalid ids parameter; item IDs must be positive integers.",
            )
        if val not in seen:
            seen.add(val)
            parsed.append(val)
    return parsed


def _serialize_item(
    item: FeedItem,
    trending_sources: int = 0,
    cluster_size: int = 1,
) -> FeedItemOut:
    tags = [t.strip() for t in (item.tags or "").split(",") if t.strip()]
    source_kind = (
        item.source.source_kind
        if item.source and getattr(item.source, "source_kind", None)
        else ("youtube" if item.item_type == "video" else "blog")
    )
    effective_cluster = max(1, int(cluster_size or 1))
    effective_trending = trending_sources or (effective_cluster if effective_cluster >= 3 else 0)

    return FeedItemOut(
        id=item.id,
        source_id=item.source_id,
        source_name=item.source.name if item.source else (item.author or "Unknown"),
        source_category=item.source.category if item.source else "AI & ML",
        source_kind=source_kind,
        external_id=item.external_id,
        item_type=item.item_type,
        title=item.title,
        url=item.url,
        thumbnail_url=item.thumbnail_url,
        author=item.author,
        description=item.description,
        ai_summary=item.ai_summary,
        short_summary=item.short_summary,
        tags=tags,
        is_bookmarked=bool(item.is_bookmarked),
        is_seen=bool(item.is_seen),
        has_pubdate=bool(getattr(item, "has_pubdate", True)),
        hn_points=getattr(item, "hn_points", None),
        trending_sources=effective_trending,
        cluster_size=effective_cluster,
        published_at=item.published_at,
        fetched_at=item.fetched_at,
    )


def _serialize_ranked_item(
    item: FeedItem,
    rank_position: int,
    breakdown: ScoreBreakdown,
    cluster_id: int,
    cluster_size: int,
    cluster_source_names: list[str],
) -> RankedFeedItemOut:
    base = _serialize_item(
        item,
        trending_sources=cluster_size if cluster_size >= 3 else 0,
        cluster_size=cluster_size,
    )
    return RankedFeedItemOut(
        **base.model_dump(),
        rank_position=rank_position,
        final_score=breakdown.final_score,
        cluster_id=cluster_id,
        cluster_source_names=cluster_source_names,
        score_components=breakdown,
    )


def _cluster_size_map(db: Session, item_ids: list[int]) -> dict[int, int]:
    if not item_ids:
        return {}
    rows = (
        db.query(RankedFeedCache.item_id, RankedFeedCache.cluster_size)
        .filter(RankedFeedCache.item_id.in_(item_ids))
        .all()
    )
    return {item_id: int(cluster_size or 1) for item_id, cluster_size in rows}


def _query_ranked_items(
    db: Session,
    ids: list[int] | None = None,
    item_type: str | None = None,
    days: int | None = None,
    tag: str | None = None,
    q: str | None = None,
    limit: int = 100,
) -> list[RankedFeedItemOut]:
    now = datetime.now(timezone.utc)
    settings = get_settings()
    has_cache = db.query(RankedFeedCache.id).first() is not None

    results: list[RankedFeedItemOut] = []
    found_ids: set[int] = set()

    if has_cache:
        query = (
            db.query(RankedFeedCache)
            .options(joinedload(RankedFeedCache.item).joinedload(FeedItem.source))
            .join(FeedItem, RankedFeedCache.item_id == FeedItem.id)
            .join(Source, FeedItem.source_id == Source.id)
        )
        if ids:
            query = query.filter(FeedItem.id.in_(ids))
        else:
            query = query.filter(Source.is_active.is_(True))
            if days is not None:
                cutoff = now - timedelta(days=days)
                query = query.filter(FeedItem.published_at >= cutoff)

        if item_type:
            query = query.filter(FeedItem.item_type == item_type)
        if tag and tag.strip():
            query = query.filter(FeedItem.tags.ilike(f"%{tag.strip()}%"))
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

        cache_rows = query.order_by(RankedFeedCache.rank_position.asc()).limit(limit).all()
        for row in cache_rows:
            item = row.item
            if item is None:
                continue
            found_ids.add(item.id)
            breakdown = ScoreBreakdown(
                recency_score=row.recency_score,
                source_weight_score=row.source_weight_score,
                trending_score=row.trending_score,
                engagement_score=row.engagement_score,
                clickbait_penalty=row.clickbait_penalty,
                final_score=row.final_score,
            )
            results.append(
                _serialize_ranked_item(
                    item=item,
                    rank_position=row.rank_position,
                    breakdown=breakdown,
                    cluster_id=row.cluster_id,
                    cluster_size=row.cluster_size,
                    cluster_source_names=list(row.cluster_source_names or []),
                )
            )

        if not ids or len(found_ids) == len(ids):
            return results

    # Fallback when cache is empty, or when ?ids= requested items outside the cache
    fallback_query = (
        db.query(FeedItem)
        .options(joinedload(FeedItem.source))
        .join(Source)
    )
    if ids:
        missing_ids = [iid for iid in ids if iid not in found_ids]
        if not missing_ids:
            return results
        fallback_query = fallback_query.filter(FeedItem.id.in_(missing_ids))
    else:
        fallback_query = fallback_query.filter(Source.is_active.is_(True))
        effective_days = days if days is not None else settings.ranking_window_days
        cutoff = now - timedelta(days=effective_days)
        fallback_query = fallback_query.filter(FeedItem.published_at >= cutoff)

    if item_type:
        fallback_query = fallback_query.filter(FeedItem.item_type == item_type)
    if tag and tag.strip():
        fallback_query = fallback_query.filter(FeedItem.tags.ilike(f"%{tag.strip()}%"))
    if q and q.strip():
        pattern = f"%{q.strip()}%"
        fallback_query = fallback_query.filter(
            or_(
                FeedItem.title.ilike(pattern),
                FeedItem.short_summary.ilike(pattern),
                FeedItem.description.ilike(pattern),
                Source.name.ilike(pattern),
            )
        )

    raw_rows = fallback_query.order_by(FeedItem.published_at.desc()).limit(max(limit, 200)).all()
    candidates: list[FeedItem] = []
    for row in raw_rows:
        if not ids:
            src_name = row.source.name if row.source else (row.author or "")
            if row.item_type == "video" and is_youtube_short(row.url, row.title, row.description or ""):
                continue
            if not is_ai_relevant(row.title, row.description or "", src_name):
                continue
        candidates.append(row)

    if not candidates:
        return results

    source_map = {item.source_id: item.source for item in candidates if item.source is not None}
    if ids:
        # Preserve individual requested IDs when ?ids= was explicitly supplied
        scored_singles: list[tuple[FeedItem, ScoreBreakdown]] = []
        for item in candidates:
            bd = compute_item_score(
                item=item,
                source=source_map.get(item.source_id),
                cluster_size=1,
                now=now,
                settings_obj=settings,
            )
            scored_singles.append((item, bd))
        scored_singles.sort(key=lambda pair: (pair[1].final_score, pair[0].id), reverse=True)
        start_pos = len(results) + 1
        for offset, (item, bd) in enumerate(scored_singles):
            src_name = item.source.name if item.source else (item.author or "Unknown")
            results.append(
                _serialize_ranked_item(
                    item=item,
                    rank_position=start_pos + offset,
                    breakdown=bd,
                    cluster_id=item.id,
                    cluster_size=1,
                    cluster_source_names=[src_name] if src_name else [],
                )
            )
        return results[:limit]

    clusters = cluster_items_by_similarity(
        items=candidates,
        source_map=source_map,
        threshold=settings.dedup_similarity_threshold,
        now=now,
        settings=settings,
    )
    scored_clusters = []
    for cluster in clusters:
        src = source_map.get(cluster.canonical.source_id)
        bd = compute_item_score(
            item=cluster.canonical,
            source=src,
            cluster_size=cluster.cluster_size,
            now=now,
            settings_obj=settings,
        )
        scored_clusters.append((cluster, bd))

    scored_clusters.sort(
        key=lambda pair: (pair[1].final_score, pair[0].canonical.published_at, pair[0].canonical.id),
        reverse=True,
    )
    for pos, (cluster, bd) in enumerate(scored_clusters[:limit], start=1):
        results.append(
            _serialize_ranked_item(
                item=cluster.canonical,
                rank_position=pos,
                breakdown=bd,
                cluster_id=cluster.canonical.id,
                cluster_size=cluster.cluster_size,
                cluster_source_names=cluster.cluster_source_names,
            )
        )
    return results


def _compute_stats(db: Session) -> DashboardStats:
    settings = get_settings()
    now = datetime.now(timezone.utc)
    video_cutoff = now - timedelta(days=settings.video_window_days)
    blog_cutoff = now - timedelta(days=settings.blog_window_days)

    active_yt = (
        db.query(func.count(Source.id))
        .filter(Source.source_type == "youtube", Source.is_active.is_(True))
        .scalar()
        or 0
    )
    active_blogs = (
        db.query(func.count(Source.id))
        .filter(Source.source_type == "blog", Source.is_active.is_(True))
        .scalar()
        or 0
    )
    videos_7d = (
        db.query(func.count(FeedItem.id))
        .filter(FeedItem.item_type == "video", FeedItem.published_at >= video_cutoff)
        .scalar()
        or 0
    )
    blogs_recent = (
        db.query(func.count(FeedItem.id))
        .filter(FeedItem.item_type == "blog", FeedItem.published_at >= blog_cutoff)
        .scalar()
        or 0
    )
    summarized_count = (
        db.query(func.count(FeedItem.id))
        .filter(FeedItem.ai_summary.is_not(None))
        .scalar()
        or 0
    )
    last_synced = db.query(func.max(Source.last_synced_at)).scalar()

    return DashboardStats(
        active_youtube_channels=active_yt,
        active_ai_blogs=active_blogs,
        videos_last_7_days=videos_7d,
        blogs_recent=blogs_recent,
        summarized_count=summarized_count,
        last_synced_at=last_synced,
        llm_configured=settings.has_llm_key,
        llm_provider=settings.llm_provider if settings.has_llm_key else "fallback",
    )


# ---------------------------------------------------------------------------
# Web UI & RSS Routes
# ---------------------------------------------------------------------------


@app.get("/", response_class=HTMLResponse)
def dashboard_page(
    request: Request,
    tab: str = Query(default="videos", pattern="^(videos|blogs|saved)$"),
    days: int = Query(default=7, ge=1, le=30),
    q: str = Query(default=""),
    topics: str = Query(default=""),
    hide_seen: bool = Query(default=False),
    tag: str = Query(default=""),
    source_id: int | None = Query(default=None),
    view_mode: str = Query(default="cards", pattern="^(cards|compact)$"),
    db: Session = Depends(get_db),
):
    now = datetime.now(timezone.utc)
    video_cutoff = now - timedelta(days=days)
    blog_cutoff = now - timedelta(days=max(days, 14) if days == 7 else days)
    selected_topics = [
        t.strip() for t in topics.split(",") if t.strip() in INTEREST_TOPICS
    ]

    def _query_items(item_type: str, cutoff: datetime, limit: int, max_per_channel: int | None) -> list[FeedItemOut]:
        query = (
            db.query(FeedItem)
            .options(joinedload(FeedItem.source))
            .join(Source)
            .filter(
                FeedItem.item_type == item_type,
                FeedItem.published_at >= cutoff,
                Source.is_active.is_(True),
            )
        )
        if hide_seen:
            query = query.filter(FeedItem.is_seen.is_(False))
        if source_id:
            query = query.filter(FeedItem.source_id == source_id)
        if tag:
            query = query.filter(FeedItem.tags.ilike(f"%{tag}%"))
        if q.strip():
            pattern = f"%{q.strip()}%"
            query = query.filter(
                or_(
                    FeedItem.title.ilike(pattern),
                    FeedItem.short_summary.ilike(pattern),
                    FeedItem.description.ilike(pattern),
                    Source.name.ilike(pattern),
                )
            )

        rows = query.order_by(FeedItem.published_at.desc()).limit(250).all()

        filtered: list[FeedItem] = []
        for r in rows:
            if item_type == "video" and is_youtube_short(r.url, r.title, r.description or ""):
                continue
            if not is_ai_relevant(r.title, r.description or "", r.source.name if r.source else ""):
                continue
            filtered.append(r)

        if selected_topics:
            scored = []
            for r in filtered:
                score = topic_relevance_score(
                    r.title, r.description or "", r.tags or "", selected_topics
                )
                if score > 0:
                    scored.append((score, r))
            scored.sort(key=lambda pair: (pair[0], pair[1].published_at), reverse=True)
            filtered = [r for _, r in scored]

        if max_per_channel and not q.strip() and not source_id:
            per_source_counts: dict[int, int] = {}
            capped: list[FeedItem] = []
            for r in filtered:
                cnt = per_source_counts.get(r.source_id, 0)
                if cnt >= max_per_channel:
                    continue
                per_source_counts[r.source_id] = cnt + 1
                capped.append(r)
            filtered = capped

        selected = filtered[:limit]
        cluster_sizes = _cluster_size_map(db, [r.id for r in selected])
        return [
            _serialize_item(
                r,
                cluster_size=cluster_sizes.get(r.id, 1),
            )
            for r in selected
        ]

    videos: list[FeedItemOut] = []
    blogs: list[FeedItemOut] = []

    if tab == "saved":
        saved_query = (
            db.query(FeedItem)
            .options(joinedload(FeedItem.source))
            .join(Source)
            .filter(FeedItem.is_bookmarked.is_(True))
        )
        if q.strip():
            pattern = f"%{q.strip()}%"
            saved_query = saved_query.filter(
                or_(
                    FeedItem.title.ilike(pattern),
                    FeedItem.short_summary.ilike(pattern),
                    FeedItem.description.ilike(pattern),
                    Source.name.ilike(pattern),
                )
            )
        saved_rows = saved_query.order_by(FeedItem.published_at.desc()).limit(100).all()
        cluster_sizes = _cluster_size_map(db, [r.id for r in saved_rows])
        videos = [
            _serialize_item(r, cluster_size=cluster_sizes.get(r.id, 1))
            for r in saved_rows
            if r.item_type == "video"
        ]
        blogs = [
            _serialize_item(r, cluster_size=cluster_sizes.get(r.id, 1))
            for r in saved_rows
            if r.item_type == "blog"
        ]
    elif tab == "videos":
        videos = _query_items("video", video_cutoff, 24, max_per_channel=2)
    else:
        blogs = _query_items("blog", blog_cutoff, 30, max_per_channel=3)

    ranked_models = _query_ranked_items(
        db,
        item_type="video" if tab == "videos" else ("blog" if tab == "blogs" else None),
        days=max(days, 14) if days == 7 else days,
        tag=tag or None,
        q=q.strip() or None,
        limit=100,
    )
    ranked_items = [r.model_dump(mode="json") for r in ranked_models]
    brief = get_stored_daily_brief(db)

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "videos": videos,
            "blogs": blogs,
            "ranked_items": ranked_items,
            "brief": brief,
            "view_mode": view_mode,
            "active_tab": tab,
            "days": days,
            "q": q,
            "hide_seen": hide_seen,
            "interest_topics": INTEREST_TOPICS,
            "selected_topics": selected_topics,
            "page_loaded_at": now.isoformat(),
        },
    )


@app.get("/sources", response_class=HTMLResponse)
def sources_page(request: Request, db: Session = Depends(get_db)):
    yt_sources = (
        db.query(Source)
        .filter(Source.source_type == "youtube")
        .order_by(Source.rank.asc(), Source.name.asc())
        .all()
    )
    blog_sources = (
        db.query(Source)
        .filter(Source.source_type == "blog")
        .order_by(Source.rank.asc(), Source.name.asc())
        .all()
    )
    stats = _compute_stats(db)
    return templates.TemplateResponse(
        request=request,
        name="sources.html",
        context={
            "stats": stats,
            "yt_sources": yt_sources,
            "blog_sources": blog_sources,
        },
    )


@app.get("/feed.xml")
def rss_feed(
    request: Request,
    tag: str | None = Query(default=None),
    q: str | None = Query(default=None),
    db: Session = Depends(get_db),
):
    """Serve top 50 ranked active items as an RSS 2.0 XML feed."""
    has_cache = db.query(RankedFeedCache.id).first() is not None
    items: list[FeedItem] = []

    if has_cache:
        cache_query = (
            db.query(RankedFeedCache)
            .options(joinedload(RankedFeedCache.item).joinedload(FeedItem.source))
            .join(FeedItem, RankedFeedCache.item_id == FeedItem.id)
            .join(Source, FeedItem.source_id == Source.id)
            .filter(Source.is_active.is_(True))
        )
        if tag and tag.strip():
            cache_query = cache_query.filter(FeedItem.tags.ilike(f"%{tag.strip()}%"))
        if q and q.strip():
            pattern = f"%{q.strip()}%"
            cache_query = cache_query.filter(
                or_(
                    FeedItem.title.ilike(pattern),
                    FeedItem.short_summary.ilike(pattern),
                    FeedItem.description.ilike(pattern),
                    Source.name.ilike(pattern),
                )
            )
        cache_rows = cache_query.order_by(RankedFeedCache.rank_position.asc()).limit(50).all()
        items = [row.item for row in cache_rows if row.item is not None]
    else:
        item_query = (
            db.query(FeedItem)
            .options(joinedload(FeedItem.source))
            .join(Source)
            .filter(Source.is_active.is_(True))
        )
        if tag and tag.strip():
            item_query = item_query.filter(FeedItem.tags.ilike(f"%{tag.strip()}%"))
        if q and q.strip():
            pattern = f"%{q.strip()}%"
            item_query = item_query.filter(
                or_(
                    FeedItem.title.ilike(pattern),
                    FeedItem.short_summary.ilike(pattern),
                    FeedItem.description.ilike(pattern),
                    Source.name.ilike(pattern),
                )
            )
        items = item_query.order_by(FeedItem.published_at.desc()).limit(50).all()

    base_url = str(request.base_url).rstrip("/")
    xml_body = render_rss_feed(items, base_url)
    return Response(content=xml_body, media_type="application/rss+xml; charset=utf-8")


# ---------------------------------------------------------------------------
# JSON API Routes
# ---------------------------------------------------------------------------


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "youtubeai"}


@app.get("/api/stats", response_model=DashboardStats)
def get_stats(db: Session = Depends(get_db)):
    return _compute_stats(db)


@app.get("/api/updates/check")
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


@app.get("/api/items", response_model=list[FeedItemOut])
def list_items(
    ids: str | None = Query(default=None),
    item_type: str | None = Query(default=None, pattern="^(video|blog)$"),
    days: int = Query(default=7, ge=1, le=90),
    source_id: int | None = Query(default=None),
    tag: str | None = Query(default=None),
    q: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    parsed_ids = _parse_ids_param(ids)
    query = db.query(FeedItem).options(joinedload(FeedItem.source)).join(Source)

    if parsed_ids:
        query = query.filter(FeedItem.id.in_(parsed_ids))
    else:
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        query = query.filter(FeedItem.published_at >= cutoff, Source.is_active.is_(True))

    if item_type:
        query = query.filter(FeedItem.item_type == item_type)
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

    rows = query.order_by(FeedItem.published_at.desc()).limit(limit).all()
    cluster_sizes = _cluster_size_map(db, [r.id for r in rows])
    return [
        _serialize_item(r, cluster_size=cluster_sizes.get(r.id, 1))
        for r in rows
    ]


@app.get("/api/feed/ranked", response_model=list[RankedFeedItemOut])
def list_ranked_feed(
    ids: str | None = Query(default=None),
    item_type: str | None = Query(default=None, pattern="^(video|blog)$"),
    days: int | None = Query(default=None, ge=1, le=90),
    tag: str | None = Query(default=None),
    q: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=300),
    db: Session = Depends(get_db),
):
    parsed_ids = _parse_ids_param(ids)
    return _query_ranked_items(
        db,
        ids=parsed_ids or None,
        item_type=item_type,
        days=days,
        tag=tag,
        q=q,
        limit=limit,
    )


@app.post("/api/sync", response_model=SyncResult)
async def trigger_sync(
    request: Request,
    source_type: str | None = Query(default=None, pattern="^(youtube|blog)$"),
    auto_summarize: bool | None = Query(default=None),
    db: Session = Depends(get_db),
):
    _verify_admin_access(request)
    return await run_full_sync(
        db,
        source_type=source_type,
        auto_summarize=auto_summarize,
    )


@app.api_route("/api/cron/sync", methods=["GET", "POST"], response_model=SyncResult)
async def cron_sync(
    request: Request,
    source_type: str | None = Query(default=None, pattern="^(youtube|blog)$"),
    db: Session = Depends(get_db),
):
    """Protected endpoint for GitHub Actions or Vercel Cron."""
    _verify_cron_secret(request)
    return await run_full_sync(db, source_type=source_type, auto_summarize=False)


@app.post("/api/cron/email", response_model=EmailSendResult)
async def cron_email(
    request: Request,
    db: Session = Depends(get_db),
):
    """Protected endpoint to send the stored Daily Brief email via Resend."""
    _verify_cron_secret(request)
    latest_brief = (
        db.query(DailyBrief)
        .order_by(DailyBrief.brief_date.desc(), DailyBrief.updated_at.desc())
        .first()
    )
    brief_obj = latest_brief if latest_brief is not None else get_stored_daily_brief(db)
    return await send_daily_brief_email(brief_obj)


@app.post("/api/items/{item_id}/summarize", response_model=SummaryResponse)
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


@app.patch("/api/items/{item_id}/state", response_model=FeedItemOut)
def update_item_state(
    request: Request,
    item_id: int,
    payload: ItemStateUpdate,
    db: Session = Depends(get_db),
):
    _verify_admin_access(request)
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
    cluster_sizes = _cluster_size_map(db, [item.id])
    return _serialize_item(item, cluster_size=cluster_sizes.get(item.id, 1))


@app.get("/api/brief", response_model=DailyBriefResponse)
def get_daily_brief(db: Session = Depends(get_db)):
    """Serve the stored Daily Brief without calling the LLM."""
    return get_stored_daily_brief(db)


@app.post("/api/brief", response_model=DailyBriefResponse)
def generate_daily_brief(db: Session = Depends(get_db)):
    """Serve the stored Daily Brief without calling the LLM."""
    return get_stored_daily_brief(db)


@app.post("/api/ask", response_model=AskResponse)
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


@app.get("/api/sources", response_model=list[SourceOut])
def list_sources(
    source_type: str | None = Query(default=None, pattern="^(youtube|blog)$"),
    db: Session = Depends(get_db),
):
    query = db.query(Source)
    if source_type:
        query = query.filter(Source.source_type == source_type)
    return query.order_by(Source.source_type.desc(), Source.rank.asc(), Source.name.asc()).all()


@app.post("/api/sources", response_model=SourceOut, status_code=201)
def create_source(
    request: Request,
    payload: SourceCreate,
    db: Session = Depends(get_db),
):
    _verify_admin_access(request)
    feed_url = (payload.feed_url or "").strip()
    site_url = (payload.site_url or "").strip() or None
    channel_id = (payload.channel_id or "").strip() or None

    if payload.source_type == "youtube":
        if not feed_url:
            if not channel_id:
                raise HTTPException(
                    status_code=400,
                    detail="Provide either channel_id (UC...) or feed_url for a YouTube channel.",
                )
            feed_url = YOUTUBE_RSS_TEMPLATE.format(channel_id=channel_id)
        if not site_url and channel_id:
            site_url = YOUTUBE_CHANNEL_TEMPLATE.format(channel_id=channel_id)
    elif not feed_url:
        raise HTTPException(
            status_code=400,
            detail="feed_url is required for blog sources.",
        )

    feed_url = _validate_public_http_url(feed_url, "feed_url")
    if site_url:
        site_url = _validate_public_http_url(site_url, "site_url")

    existing = db.query(Source).filter(Source.feed_url == feed_url).first()
    if existing:
        raise HTTPException(status_code=409, detail="A source with this feed_url already exists.")

    source_kind = (
        payload.source_kind.strip()
        if payload.source_kind and payload.source_kind.strip()
        else infer_source_kind(feed_url, payload.source_type)
    )

    src = Source(
        name=payload.name.strip(),
        source_type=payload.source_type,
        source_kind=source_kind,
        category=payload.category.strip() or "AI & ML",
        channel_id=channel_id,
        feed_url=feed_url,
        site_url=site_url,
        rank=payload.rank,
        is_active=payload.is_active,
    )
    db.add(src)
    db.commit()
    db.refresh(src)
    return src


@app.patch("/api/sources/{source_id}", response_model=SourceOut)
def update_source(
    request: Request,
    source_id: int,
    payload: SourceUpdate,
    db: Session = Depends(get_db),
):
    _verify_admin_access(request)
    src = db.query(Source).filter(Source.id == source_id).first()
    if not src:
        raise HTTPException(status_code=404, detail="Source not found")

    if payload.name is not None:
        src.name = payload.name.strip()
    if payload.category is not None:
        src.category = payload.category.strip()
    if payload.rank is not None:
        src.rank = payload.rank
    if payload.is_active is not None:
        src.is_active = payload.is_active

    db.commit()
    db.refresh(src)
    return src


@app.delete("/api/sources/{source_id}", status_code=204)
def delete_source(
    request: Request,
    source_id: int,
    db: Session = Depends(get_db),
):
    _verify_admin_access(request)
    src = db.query(Source).filter(Source.id == source_id).first()
    if not src:
        raise HTTPException(status_code=404, detail="Source not found")
    db.delete(src)
    db.commit()
    return None
