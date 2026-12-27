"""HTML dashboard, source manager, and outbound RSS 2.0 feed routes."""

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import or_
from sqlalchemy.orm import Session, joinedload

from app.database import get_db
from app.models import DailyBrief, FeedItem, RankedFeedCache, Source
from app.routers.deps import (
    cluster_size_map,
    compute_stats,
    query_ranked_items,
    serialize_item,
)
from app.schemas import BriefItemOut, DailyBriefResponse, FeedItemOut, TryTodayOut
from app.services.brief import BRIEF_SECTIONS_ORDER, get_stored_daily_brief
from app.services.fetcher import (
    INTEREST_TOPICS,
    TECH_STACK_OPTIONS,
    is_ai_relevant,
    is_company_or_hardware_fluff,
    is_noisy_release,
    is_youtube_short,
    topic_relevance_score,
)
from app.services.model_catalog import MODEL_CATALOG
from app.services.ranking import deduplicate_feed_items, group_repo_releases
from app.services.rss import render_rss_feed

router = APIRouter()
TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


_CODING_TOOL_KEYWORDS: tuple[str, ...] = (
    "cursor", "claude code", "codex", "copilot", "aider", "cline", "windsurf", "gemini cli", "continue.dev", "roo code",
)


def _is_coding_tool_item(item: FeedItemOut) -> bool:
    if (item.source_category or "").lower() == "ai coding tools":
        return True
    hay = f"{item.title} {item.source_name} {item.short_summary or ''}".lower()
    return any(kw in hay for kw in _CODING_TOOL_KEYWORDS)


_IMPACT_PRIORITY: dict[str, int] = {
    "BREAKING": 4,
    "SECURITY": 3,
    "NEW MODEL": 2,
    "PRICE / API": 1,
}


def _curate_today_items(
    items: list[FeedItemOut],
    *,
    max_per_source: int = 2,
    exclude_arxiv: bool = True,
    limit: int = 45,
) -> list[FeedItemOut]:
    """Curate default Today feed: boost high-impact items, hide raw arXiv firehose, cap per source."""
    filtered = [
        it for it in items
        if not (exclude_arxiv and it.source_kind == "arxiv")
    ]
    indexed = list(enumerate(filtered))
    indexed.sort(
        key=lambda pair: (
            _IMPACT_PRIORITY.get(pair[1].dev_brief.impact_label if pair[1].dev_brief else "", 0),
            -pair[0],
        ),
        reverse=True,
    )
    selected: list[FeedItemOut] = []
    source_counts: dict[str, int] = {}
    for _, item in indexed:
        src_key = (item.source_name or "").strip().lower()
        if src_key and source_counts.get(src_key, 0) >= max_per_source:
            continue
        if src_key:
            source_counts[src_key] = source_counts.get(src_key, 0) + 1
        selected.append(item)
        if len(selected) >= limit:
            break
    return selected


def _select_must_know(items: list[FeedItemOut], limit: int = 5) -> list[FeedItemOut]:
    """Select up to 5 developer-actionable items: max 1 per source, no build tags or chip/office fluff."""
    eligible = [
        it for it in items
        if not is_noisy_release(it.title, it.source_kind)
        and not is_company_or_hardware_fluff(it.title, it.description or "")
    ]
    indexed = list(enumerate(eligible))
    indexed.sort(
        key=lambda pair: (
            _IMPACT_PRIORITY.get(pair[1].dev_brief.impact_label if pair[1].dev_brief else "", 0),
            -pair[0],
        ),
        reverse=True,
    )
    selected: list[FeedItemOut] = []
    seen_sources: set[str] = set()
    for _, item in indexed:
        src_key = (item.source_name or "").strip().lower()
        if src_key and src_key in seen_sources:
            continue
        if src_key:
            seen_sources.add(src_key)
        selected.append(item)
        if len(selected) >= limit:
            break
    return selected


@router.get("/", response_class=HTMLResponse)
def dashboard_page(
    request: Request,
    tab: str = Query(default="today", pattern="^(today|coding|repos|breaking|videos|blogs|saved)$"),
    days: int = Query(default=7, ge=1, le=90),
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

    ranked_days = max(days, 30) if tab == "breaking" else (max(days, 14) if days == 7 else days)
    ranked_models = query_ranked_items(
        db,
        item_type="video" if tab == "videos" else ("blog" if tab == "blogs" else None),
        days=ranked_days,
        tag=tag or None,
        q=q.strip() or None,
        limit=100,
    )

    def _query_items(
        item_type: str, cutoff: datetime, limit: int, max_per_channel: int | None
    ) -> list[FeedItemOut]:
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

        filtered = deduplicate_feed_items(filtered)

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
        cluster_sizes = cluster_size_map(db, [r.id for r in selected])
        return [
            serialize_item(r, cluster_size=cluster_sizes.get(r.id, 1))
            for r in selected
        ]

    videos: list[FeedItemOut] = []
    blogs: list[FeedItemOut] = []
    today_items: list[FeedItemOut] = []

    if tab == "today":
        today_cutoff = now - timedelta(days=days)
        in_window = [
            FeedItemOut.model_validate(r.model_dump())
            for r in ranked_models
            if r.published_at >= today_cutoff
        ]
        # Auto-expand window if current window is sparse so homepage is never empty
        if len(in_window) < 6 and len(ranked_models) > len(in_window):
            in_window = [FeedItemOut.model_validate(r.model_dump()) for r in ranked_models]
        deduped = group_repo_releases(deduplicate_feed_items(in_window))
        if q.strip() or tag.strip() or "Research" in selected_topics:
            today_items = deduped[:45]
        else:
            today_items = _curate_today_items(
                deduped,
                max_per_source=2,
                exclude_arxiv=True,
                limit=45,
            )
    elif tab == "coding":
        all_ranked = [FeedItemOut.model_validate(r.model_dump()) for r in ranked_models]
        today_items = group_repo_releases(
            deduplicate_feed_items([it for it in all_ranked if _is_coding_tool_item(it)])
        )[:36]
    elif tab == "repos":
        all_ranked = [FeedItemOut.model_validate(r.model_dump()) for r in ranked_models]
        today_items = group_repo_releases(
            deduplicate_feed_items(
                [it for it in all_ranked if it.source_kind in ("github_trending", "github_release")]
            )
        )[:36]
    elif tab == "breaking":
        all_ranked = [FeedItemOut.model_validate(r.model_dump()) for r in ranked_models]
        today_items = deduplicate_feed_items(
            [
                it for it in all_ranked
                if it.dev_brief and (it.dev_brief.is_breaking or it.dev_brief.impact_label == "SECURITY")
            ]
        )[:36]
    elif tab == "saved":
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
        saved_rows = deduplicate_feed_items(
            saved_query.order_by(FeedItem.published_at.desc()).limit(100).all()
        )
        cluster_sizes = cluster_size_map(db, [r.id for r in saved_rows])
        videos = [
            serialize_item(r, cluster_size=cluster_sizes.get(r.id, 1))
            for r in saved_rows
            if r.item_type == "video"
        ]
        blogs = [
            serialize_item(r, cluster_size=cluster_sizes.get(r.id, 1))
            for r in saved_rows
            if r.item_type == "blog"
        ]
    elif not source_id and not hide_seen and not selected_topics and ranked_models:
        # Fast path: reuse cached ranked feed without scanning feed_items a second time
        if tab == "videos":
            videos = [
                FeedItemOut.model_validate(r.model_dump())
                for r in ranked_models
                if r.item_type == "video" and r.published_at >= video_cutoff
            ][:24]
        else:
            blogs = [
                FeedItemOut.model_validate(r.model_dump())
                for r in ranked_models
                if r.item_type == "blog" and r.published_at >= blog_cutoff
            ][:30]
    elif tab == "videos":
        videos = _query_items("video", video_cutoff, 24, max_per_channel=2)
    else:
        blogs = _query_items("blog", blog_cutoff, 30, max_per_channel=3)

    ranked_items = [r.model_dump(mode="json") for r in ranked_models]
    brief = get_stored_daily_brief(db)

    # Enrich Must Know Today with real LLM-written why_it_matters from the stored Daily Brief
    brief_why_by_id: dict[int, str] = {}
    brief_why_by_url: dict[str, str] = {}
    if brief:
        brief_entries: list[BriefItemOut] = list(brief.trending or [])
        for sec_items in (brief.sections or {}).values():
            brief_entries.extend(sec_items or [])
        for be in brief_entries:
            reason = (be.why_it_matters or "").strip()
            if not reason:
                continue
            if be.item_id is not None:
                brief_why_by_id[be.item_id] = reason
            if be.url:
                brief_why_by_url[be.url.strip()] = reason

    raw_must_know = (
        []
        if q.strip()
        else _select_must_know(
            today_items if today_items else [FeedItemOut.model_validate(r.model_dump()) for r in ranked_models],
            limit=5,
        )
    )
    must_know: list[FeedItemOut] = []
    for mk in raw_must_know:
        brief_reason = brief_why_by_id.get(mk.id) or brief_why_by_url.get((mk.url or "").strip())
        if brief_reason and mk.dev_brief is not None and not mk.dev_brief.why_care:
            mk = mk.model_copy(
                update={"dev_brief": mk.dev_brief.model_copy(update={"why_care": brief_reason})}
            )
        must_know.append(mk)

    # Avoid duplicating Must Know Today items at the top of the Today feed right below it
    if tab == "today" and must_know:
        mk_ids = {mk.id for mk in must_know}
        today_items = [it for it in today_items if it.id not in mk_ids]

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "today_items": today_items,
            "must_know": must_know,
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
            "tech_stack_options": TECH_STACK_OPTIONS,
            "selected_topics": selected_topics,
            "page_loaded_at": now.isoformat(),
        },
    )


def _format_slack_brief(brief: DailyBriefResponse, app_url: str) -> str:
    lines = [f"*Daily AI Developer Brief ({brief.brief_date or 'Today'})*"]
    picked: list[BriefItemOut] = list(brief.trending[:3])
    for sec in BRIEF_SECTIONS_ORDER:
        for entry in brief.sections.get(sec) or []:
            if len(picked) >= 5:
                break
            if all(p.url != entry.url for p in picked):
                picked.append(entry)
    for idx, item in enumerate(picked[:5], start=1):
        lines.append(f"{idx}. *{item.title}* ({item.source_name}) — {item.why_it_matters} {item.url}")
    if brief.try_today:
        cmd_part = f" (`{brief.try_today.command}`)" if brief.try_today.command else ""
        lines.append(f"\n🧪 *Try today:* {brief.try_today.title}{cmd_part} — {brief.try_today.url}")
    if app_url:
        lines.append(f"\nFull brief: {app_url}")
    return "\n".join(lines)


@router.get("/models", response_class=HTMLResponse)
def models_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="models.html",
        context={"models": MODEL_CATALOG},
    )


@router.get("/brief/{brief_date_str}", response_class=HTMLResponse)
def brief_permalink_page(
    request: Request,
    brief_date_str: str,
    db: Session = Depends(get_db),
):
    """Permanent Google-indexable Daily Brief archive page with OpenGraph metadata."""
    recent_rows = (
        db.query(DailyBrief.brief_date)
        .order_by(DailyBrief.brief_date.desc())
        .limit(14)
        .all()
    )
    recent_dates = [r[0] for r in recent_rows]

    if brief_date_str == "latest":
        brief = get_stored_daily_brief(db)
    else:
        try:
            target_date = date.fromisoformat(brief_date_str)
        except ValueError:
            raise HTTPException(status_code=400, detail="brief_date must be YYYY-MM-DD or 'latest'")
        row = db.query(DailyBrief).filter(DailyBrief.brief_date == target_date).first()
        if row is None:
            raise HTTPException(status_code=404, detail="No Daily Brief stored for that date")
        raw_json = row.sections_json or {}
        trending = [BriefItemOut.model_validate(it) for it in (raw_json.get("trending") or [])]
        raw_sections = raw_json.get("sections") or {}
        sections = {
            sec: [BriefItemOut.model_validate(it) for it in (raw_sections.get(sec) or [])]
            for sec in BRIEF_SECTIONS_ORDER
        }
        raw_try = raw_json.get("try_today")
        brief = DailyBriefResponse(
            brief=row.brief_markdown,
            provider=row.provider,
            item_count=row.item_count,
            window_label=row.window_label,
            brief_date=row.brief_date,
            trending=trending,
            sections=sections,
            source_distribution=row.source_distribution or {},
            try_today=TryTodayOut.model_validate(raw_try) if isinstance(raw_try, dict) else None,
            cached=True,
        )

    base_url = str(request.base_url).rstrip("/")
    brief_url = f"{base_url}/brief/{brief.brief_date.isoformat()}" if brief.brief_date else f"{base_url}/brief/latest"
    slack_markdown = _format_slack_brief(brief, brief_url)
    return templates.TemplateResponse(
        request=request,
        name="brief_page.html",
        context={
            "brief": brief,
            "recent_dates": recent_dates,
            "slack_markdown": slack_markdown,
        },
    )


@router.get("/sources", response_class=HTMLResponse)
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
    stats = compute_stats(db)
    return templates.TemplateResponse(
        request=request,
        name="sources.html",
        context={
            "stats": stats,
            "yt_sources": yt_sources,
            "blog_sources": blog_sources,
        },
    )


@router.get("/feed.xml")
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

    items = deduplicate_feed_items(items)[:50]
    base_url = str(request.base_url).rstrip("/")
    xml_body = render_rss_feed(items, base_url)
    return Response(content=xml_body, media_type="application/rss+xml; charset=utf-8")
