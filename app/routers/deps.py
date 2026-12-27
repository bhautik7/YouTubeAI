"""Shared request guards, URL validation, serialization, and ranked feed helpers."""

import hmac
import ipaddress
import re
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

from fastapi import HTTPException, Request
from sqlalchemy import func, or_
from sqlalchemy.orm import Session, defer, joinedload

from app.config import get_settings
from app.models import FeedItem, RankedFeedCache, Source
from app.schemas import DashboardStats, DevBriefOut, FeedItemOut, RankedFeedItemOut, ScoreBreakdown
from app.services.fetcher import (
    extract_hn_comments,
    is_ai_relevant,
    is_company_or_hardware_fluff,
    is_noisy_release,
    is_youtube_short,
    strip_hn_boilerplate,
)
from app.services.ranking import (
    cluster_items_by_similarity,
    compute_item_score,
    deduplicate_feed_items,
    group_repo_releases,
)
from app.services.summarizer import derive_dev_brief

_BLOCKED_HOSTNAMES: set[str] = {
    "localhost",
    "localhost.localdomain",
    "metadata.google.internal",
    "metadata",
    "169.254.169.254",
}


def verify_cron_secret(request: Request) -> None:
    """Require valid Bearer or X-Sync-Secret matching SYNC_SECRET or CRON_SECRET."""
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


def verify_admin_access(request: Request) -> None:
    """Require SYNC_SECRET / CRON_SECRET on mutating endpoints when configured in production."""
    settings = get_settings()
    if (settings.sync_secret or "").strip() or (settings.cron_secret or "").strip():
        verify_cron_secret(request)


def validate_public_http_url(url: str, field_name: str = "feed_url") -> str:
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


def parse_ids_param(ids: str | None) -> list[int]:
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


def _release_title(title: str, source_name: str) -> str:
    """'v0.36.0' from vllm-project/vllm -> 'vllm v0.36.0'."""
    repo = source_name.split("/")[-1]
    if re.search(r"\d+\.\d+", title) and repo.lower() not in title.lower():
        return f"{repo} {title}"
    return title


def serialize_item(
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
    source_name = item.source.name if item.source else (item.author or "Unknown")
    raw_desc = item.description or ""
    hn_comments = extract_hn_comments(raw_desc) if source_kind == "hacker_news" else None
    clean_desc = strip_hn_boilerplate(raw_desc) if source_kind == "hacker_news" else item.description
    clean_short = (
        strip_hn_boilerplate(item.short_summary)
        if (source_kind == "hacker_news" and item.short_summary)
        else item.short_summary
    )
    dev_brief_dict = derive_dev_brief(
        title=item.title,
        description=clean_desc or "",
        short_summary=clean_short,
        source_name=source_name,
        source_kind=source_kind,
        url=item.url,
        stored=getattr(item, "dev_brief", None),
    )
    # Unrated business news is "good to know" at best; set here so the page and app.js agree
    if dev_brief_dict["dev_relevance"] is None and is_company_or_hardware_fluff(item.title, clean_desc or ""):
        dev_brief_dict["dev_relevance"] = 1

    return FeedItemOut(
        id=item.id,
        source_id=item.source_id,
        source_name=source_name,
        source_category=item.source.category if item.source else "AI & ML",
        source_kind=source_kind,
        external_id=item.external_id,
        item_type=item.item_type,
        title=_release_title(item.title, source_name) if source_kind == "github_release" else item.title,
        url=item.url,
        thumbnail_url=item.thumbnail_url,
        author=item.author,
        description=clean_desc or None,
        ai_summary=item.ai_summary,
        short_summary=clean_short or None,
        dev_brief=DevBriefOut.model_validate(dev_brief_dict),
        tags=tags,
        is_bookmarked=bool(item.is_bookmarked),
        is_seen=bool(item.is_seen),
        has_pubdate=bool(getattr(item, "has_pubdate", True)),
        hn_points=getattr(item, "hn_points", None),
        hn_comments=hn_comments,
        trending_sources=effective_trending,
        cluster_size=effective_cluster,
        published_at=item.published_at,
        fetched_at=item.fetched_at,
    )


def serialize_ranked_item(
    item: FeedItem,
    rank_position: int,
    breakdown: ScoreBreakdown,
    cluster_id: int,
    cluster_size: int,
    cluster_source_names: list[str],
) -> RankedFeedItemOut:
    base = serialize_item(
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


def cluster_size_map(db: Session, item_ids: list[int]) -> dict[int, int]:
    if not item_ids:
        return {}
    rows = (
        db.query(RankedFeedCache.item_id, RankedFeedCache.cluster_size)
        .filter(RankedFeedCache.item_id.in_(item_ids))
        .all()
    )
    return {item_id: int(cluster_size or 1) for item_id, cluster_size in rows}


def query_ranked_items(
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
            .options(
                joinedload(RankedFeedCache.item).options(
                    joinedload(FeedItem.source),
                    defer(FeedItem.embedding),
                    defer(FeedItem.search_tsv),
                )
            )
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
                serialize_ranked_item(
                    item=item,
                    rank_position=row.rank_position,
                    breakdown=breakdown,
                    cluster_id=row.cluster_id,
                    cluster_size=row.cluster_size,
                    cluster_source_names=list(row.cluster_source_names or []),
                )
            )

        if not ids or len(found_ids) == len(ids):
            clean = [
                r for r in results
                if not is_noisy_release(r.title, r.source_kind)
            ]
            return group_repo_releases(deduplicate_feed_items(clean))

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

    raw_rows = fallback_query.order_by(FeedItem.published_at.desc()).limit(250).all()
    if ids:
        next_pos = len(results) + 1
        for item in raw_rows:
            bd = compute_item_score(item, item.source, cluster_size=1, now=now, settings_obj=settings)
            results.append(
                serialize_ranked_item(
                    item=item,
                    rank_position=next_pos,
                    breakdown=bd,
                    cluster_id=item.id,
                    cluster_size=1,
                    cluster_source_names=[item.source.name] if item.source else [],
                )
            )
            next_pos += 1
        return deduplicate_feed_items(results)[:limit]

    candidates: list[FeedItem] = []
    source_map: dict[int, Source] = {}
    for row in raw_rows:
        if row.item_type == "video" and is_youtube_short(row.url, row.title, row.description or ""):
            continue
        src_name = row.source.name if row.source else (row.author or "")
        src_kind = row.source.source_kind if row.source else ("youtube" if row.item_type == "video" else "blog")
        if is_noisy_release(row.title, src_kind):
            continue
        if not is_ai_relevant(row.title, row.description or "", src_name):
            continue
        candidates.append(row)
        if row.source is not None:
            source_map[row.source_id] = row.source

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
            serialize_ranked_item(
                item=cluster.canonical,
                rank_position=pos,
                breakdown=bd,
                cluster_id=cluster.canonical.id,
                cluster_size=cluster.cluster_size,
                cluster_source_names=cluster.cluster_source_names,
            )
        )
    return group_repo_releases(deduplicate_feed_items(results))


def compute_stats(db: Session) -> DashboardStats:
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
