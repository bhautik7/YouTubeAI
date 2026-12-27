import logging
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qsl, urlencode, urlparse

from sqlalchemy.orm import Session, joinedload

from app.config import Settings, get_settings
from app.models import FeedItem, RankedFeedCache, Source
from app.schemas import ScoreBreakdown
from app.services.fetcher import (
    classify_impact_label,
    is_ai_relevant,
    is_company_or_hardware_fluff,
    is_noisy_release,
    is_youtube_short,
)

logger = logging.getLogger(__name__)

_CLICKBAIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\byou won'?t believe\b", re.IGNORECASE),
    re.compile(r"\bmind[\s\-]?blown\b", re.IGNORECASE),
    re.compile(r"\b(this )?changes everything\b", re.IGNORECASE),
    re.compile(r"\bis dead\b", re.IGNORECASE),
    re.compile(r"\bshocking\b", re.IGNORECASE),
    re.compile(r"\binsane\b", re.IGNORECASE),
    re.compile(r"\bgame[\s\-]?changer\b", re.IGNORECASE),
    re.compile(r"\bdestroyed\b", re.IGNORECASE),
    re.compile(r"!{2,}"),
    re.compile(r"\?{2,}"),
)

_ENTITY_STOPWORDS: set[str] = {
    "the", "and", "for", "with", "that", "this", "from", "your", "into", "about",
    "what", "when", "how", "why", "will", "just", "new", "more", "best", "using",
    "build", "building", "explained", "guide", "tutorial", "update", "updates",
    "news", "video", "blog", "post", "review", "first", "look", "deep", "dive",
    "models", "model", "system", "systems", "coding", "code", "open", "source",
    "sources", "release", "released", "releases", "announces", "announced",
    "announce", "launch", "launches", "launched", "benchmark", "benchmarks",
    "paper", "papers", "agent", "agents", "ai", "llm", "llms", "ml", "via",
    "with", "over", "under", "after", "before", "here", "today", "now",
    "making", "make", "getting", "how-to", "full", "complete", "part",
}

_GENERIC_ORG_TOKENS: set[str] = {
    "openai", "anthropic", "google", "deepmind", "meta", "nvidia", "microsoft",
    "apple", "amazon", "aws", "github", "arxiv", "huggingface", "hugging",
    "youtube", "python", "hacker", "trending", "mistral", "cohere", "perplexity",
}

_RAW_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-\.]*", re.IGNORECASE)
_VERSION_PREFIX_RE = re.compile(r"^v(\d+(?:\.\d+)+)$", re.IGNORECASE)


@dataclass
class ItemCluster:
    canonical: FeedItem
    items: list[FeedItem]
    cluster_size: int
    cluster_item_ids: list[int]
    cluster_source_names: list[str]


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _has_vector(vec: Sequence[float] | None) -> bool:
    return vec is not None and len(vec) > 0


def cosine_similarity(a: Sequence[float] | None, b: Sequence[float] | None) -> float:
    """Compute cosine similarity between two embedding vectors in [-1.0, 1.0]."""
    if not _has_vector(a) or not _has_vector(b) or len(a) != len(b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        fx = float(x)
        fy = float(y)
        dot += fx * fy
        norm_a += fx * fx
        norm_b += fy * fy
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    sim = dot / (math.sqrt(norm_a) * math.sqrt(norm_b))
    if sim > 1.0:
        return 1.0
    if sim < -1.0:
        return -1.0
    return sim


def _compute_clickbait_penalty(title: str) -> float:
    """Return minimized [0.0, 1.0] clickbait metric (0.0 unless sensational patterns match)."""
    if not title:
        return 0.0
    matches = sum(1 for pat in _CLICKBAIT_PATTERNS if pat.search(title))
    if matches <= 0:
        return 0.0
    return min(1.0, 0.5 * matches)


# Score shift per dev_relevance rating (0 off-topic .. 3 act on it)
_DEV_RELEVANCE_SHIFT = (-0.30, -0.12, 0.08, 0.25)


# Score boost per impact label
_IMPACT_BOOST = {"BREAKING": 0.25, "SECURITY": 0.22, "NEW MODEL": 0.18, "PRICE / API": 0.12}


def impact_boost(item: FeedItem, source_kind: str) -> float:
    label = (getattr(item, "dev_brief", None) or {}).get("impact_label") or classify_impact_label(
        item.title or "", getattr(item, "description", None) or "", source_kind
    )
    return _IMPACT_BOOST.get(label, 0.0)


def developer_relevance_shift(item: FeedItem) -> float:
    """Move developer-relevant items up and off-topic ones down; unrated items stay where they are."""
    rating = (getattr(item, "dev_brief", None) or {}).get("dev_relevance")
    if rating is not None:
        return _DEV_RELEVANCE_SHIFT[rating]
    # Nothing to rate it by (no text), or clearly business news: rank as "good to know" at best
    if not getattr(item, "description", None) or is_company_or_hardware_fluff(item.title or ""):
        return _DEV_RELEVANCE_SHIFT[1]
    return 0.0


def _score_breakdown(
    item: FeedItem,
    source: Source | None,
    cluster_size: int,
    now: datetime,
    settings: Settings,
    emit_log: bool = True,
) -> ScoreBreakdown:
    now_utc = _ensure_utc(now)
    published_at = _ensure_utc(item.published_at)
    age_hours = max(0.0, (now_utc - published_at).total_seconds() / 3600.0)
    if not getattr(item, "has_pubdate", True):
        age_hours = max(age_hours, 36.0)

    recency_score = 0.5 ** (age_hours / 24.0)

    source_rank = getattr(source, "rank", 100) if source is not None else 100
    source_weight_score = max(0.0, min(1.0, 1.0 - (max(1, source_rank) - 1) / 30.0))

    trending_score = min(1.0, max(0, cluster_size - 1) / 4.0)

    hn_points = getattr(item, "hn_points", None)
    source_kind = getattr(source, "source_kind", "blog") if source is not None else "blog"
    if hn_points is not None:
        engagement_score = min(1.0, max(0, int(hn_points)) / 500.0)
    elif source_kind == "github_release":
        engagement_score = 0.15
    else:
        engagement_score = 0.0

    clickbait_penalty = _compute_clickbait_penalty(item.title or "")

    final_score = (
        (settings.rank_weight_recency * recency_score)
        + (settings.rank_weight_source * source_weight_score)
        + (settings.rank_weight_trending * trending_score)
        + (settings.rank_weight_engagement * engagement_score)
        - (settings.rank_clickbait_penalty * clickbait_penalty)
        + developer_relevance_shift(item)
        + impact_boost(item, source_kind)
    )

    if emit_log:
        logger.info(
            "rank_score item_id=%s final=%.4f recency=%.4f source=%.4f trending=%.4f engagement=%.4f clickbait=%.4f",
            getattr(item, "id", None),
            final_score,
            recency_score,
            source_weight_score,
            trending_score,
            engagement_score,
            clickbait_penalty,
        )

    return ScoreBreakdown(
        recency_score=recency_score,
        source_weight_score=source_weight_score,
        trending_score=trending_score,
        engagement_score=engagement_score,
        clickbait_penalty=clickbait_penalty,
        final_score=final_score,
    )


def compute_item_score(
    item: FeedItem,
    source: Source | None,
    cluster_size: int,
    now: datetime,
    settings_obj: Settings | None = None,
) -> ScoreBreakdown:
    """Compute normalized score components and weighted final score with INFO logging."""
    settings = settings_obj or get_settings()
    return _score_breakdown(
        item=item,
        source=source,
        cluster_size=cluster_size,
        now=now,
        settings=settings,
        emit_log=True,
    )


_TRACKING_QUERY_PARAMS: set[str] = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "ref",
    "source",
    "feature",
    "si",
    "pp",
    "t",
    "fbclid",
    "gclid",
}


def _normalize_url(url: str | None) -> str:
    if not url:
        return ""
    parsed = urlparse(url.strip())
    host = (parsed.netloc or "").lower().removeprefix("www.")
    path = (parsed.path or "").rstrip("/")
    if not host and not path:
        return ""

    if host == "youtu.be" and path:
        vid = path.lstrip("/").split("/")[0]
        if vid:
            return f"youtube.com/watch?v={vid}"

    kept_params = sorted(
        (k.lower(), v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_QUERY_PARAMS
    )
    if kept_params:
        return f"{host}{path}?{urlencode(kept_params)}"
    return f"{host}{path}"


def _extract_title_entities(title: str) -> tuple[set[str], set[str]]:
    """Return (meaningful_tokens, specific_versioned_tokens) from an item title."""
    raw_tokens = [t.lower().strip(".-") for t in _RAW_TOKEN_RE.findall(title or "")]
    normalized_seq: list[str] = []
    for tok in raw_tokens:
        if not tok:
            continue
        ver_match = _VERSION_PREFIX_RE.match(tok)
        if ver_match:
            tok = ver_match.group(1)
        normalized_seq.append(tok)

    meaningful: set[str] = set()
    specific: set[str] = set()

    for idx, tok in enumerate(normalized_seq):
        has_digit = any(ch.isdigit() for ch in tok)
        has_alpha = any(ch.isalpha() for ch in tok)
        if tok in _ENTITY_STOPWORDS:
            continue
        if len(tok) >= 3 or (has_digit and len(tok) >= 2) or (idx > 0 and tok.isdigit()):
            if not tok.isdigit():
                meaningful.add(tok)
                if has_digit and has_alpha and tok not in _GENERIC_ORG_TOKENS:
                    specific.add(tok)
        # Couple adjacent word + version/number tokens (e.g. "llama" + "4" -> "llama-4")
        if idx > 0 and (tok.isdigit() or has_digit):
            prev = normalized_seq[idx - 1]
            if prev not in _ENTITY_STOPWORDS and len(prev) >= 2 and not prev.isdigit():
                coupled = f"{prev}-{tok}"
                meaningful.add(coupled)
                if any(ch.isalpha() for ch in coupled):
                    specific.add(coupled)

    return meaningful, specific


_TITLE_PREFIX_RE = re.compile(r"^(?:show\s+hn|ask\s+hn|launch\s+hn|tell\s+hn)\s*:\s*", re.IGNORECASE)
_TITLE_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _normalize_title(title: str | None) -> str:
    if not title:
        return ""
    cleaned = _TITLE_PREFIX_RE.sub("", title.strip()).lower()
    cleaned = _TITLE_NON_ALNUM_RE.sub(" ", cleaned).strip()
    return cleaned


def deduplicate_feed_items(items: list) -> list:
    """Remove duplicate feed items by id, normalized URL, normalized title, and cluster_id."""
    seen_ids: set[int] = set()
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    seen_clusters: set[int] = set()
    unique: list = []

    for item in items:
        item_id = getattr(item, "id", None)
        if item_id is not None and item_id in seen_ids:
            continue

        norm_url = _normalize_url(getattr(item, "url", None))
        if norm_url and norm_url in seen_urls:
            continue

        norm_title = _normalize_title(getattr(item, "title", None))
        if norm_title and len(norm_title) >= 8 and norm_title in seen_titles:
            continue

        cluster_id = getattr(item, "cluster_id", None)
        if cluster_id is not None and cluster_id in seen_clusters:
            continue

        if item_id is not None:
            seen_ids.add(item_id)
        if norm_url:
            seen_urls.add(norm_url)
        if norm_title and len(norm_title) >= 8:
            seen_titles.add(norm_title)
        if cluster_id is not None:
            seen_clusters.add(cluster_id)
        unique.append(item)

    return unique


def _items_belong_to_same_story(
    item_a: FeedItem,
    tokens_a: tuple[set[str], set[str]],
    url_a: str,
    item_b: FeedItem,
    tokens_b: tuple[set[str], set[str]],
    url_b: str,
    threshold: float,
) -> bool:
    if url_a and url_b and url_a == url_b:
        return True

    title_a = _normalize_title(getattr(item_a, "title", None))
    title_b = _normalize_title(getattr(item_b, "title", None))
    if title_a and title_b and len(title_a) >= 8 and title_a == title_b:
        return True

    emb_a = getattr(item_a, "embedding", None)
    emb_b = getattr(item_b, "embedding", None)
    if _has_vector(emb_a) and _has_vector(emb_b):
        return cosine_similarity(emb_a, emb_b) >= threshold

    meaningful_a, specific_a = tokens_a
    meaningful_b, specific_b = tokens_b
    if not meaningful_a or not meaningful_b:
        return False

    specific_overlap = specific_a & specific_b
    if specific_overlap:
        return True

    overlap = meaningful_a & meaningful_b
    if not overlap:
        return False

    min_len = min(len(meaningful_a), len(meaningful_b))
    union_len = len(meaningful_a | meaningful_b)
    jaccard = len(overlap) / union_len if union_len else 0.0
    overlap_ratio = len(overlap) / min_len if min_len else 0.0

    non_generic_overlap = overlap - _GENERIC_ORG_TOKENS
    if len(non_generic_overlap) >= 2 and (jaccard >= 0.30 or overlap_ratio >= 0.50):
        return True

    return False


def cluster_items_by_similarity(
    items: list[FeedItem],
    source_map: dict[int, Source],
    threshold: float | None = None,
    now: datetime | None = None,
    settings: Settings | None = None,
) -> list[ItemCluster]:
    """Group items covering the same story via cosine similarity or title entity fallback."""
    if not items:
        return []

    cfg = settings or get_settings()
    sim_threshold = cfg.dedup_similarity_threshold if threshold is None else float(threshold)
    ref_now = _ensure_utc(now or datetime.now(timezone.utc))

    # Pre-score items without trending boost so strongest/dated items anchor clusters
    pre_scores: dict[int, tuple[bool, float, datetime]] = {}
    for idx, item in enumerate(items):
        key = item.id if item.id is not None else -idx - 1
        src = source_map.get(item.source_id)
        bd = _score_breakdown(item, src, cluster_size=1, now=ref_now, settings=cfg, emit_log=False)
        pre_scores[key] = (
            bool(getattr(item, "has_pubdate", True)),
            bd.final_score,
            _ensure_utc(item.published_at),
        )

    def _item_sort_key(item: FeedItem, fallback_idx: int) -> tuple[bool, float, datetime]:
        key = item.id if item.id is not None else -fallback_idx - 1
        return pre_scores[key]

    ordered = [
        item
        for _, item in sorted(
            enumerate(items),
            key=lambda pair: _item_sort_key(pair[1], pair[0]),
            reverse=True,
        )
    ]

    prepared: list[tuple[FeedItem, tuple[set[str], set[str]], str]] = [
        (it, _extract_title_entities(it.title or ""), _normalize_url(it.url))
        for it in ordered
    ]

    raw_clusters: list[list[tuple[FeedItem, tuple[set[str], set[str]], str]]] = []
    for entry in prepared:
        item, tokens, norm_url = entry
        matched_cluster = None
        for cluster in raw_clusters:
            anchor_item, anchor_tokens, anchor_url = cluster[0]
            if _items_belong_to_same_story(
                anchor_item,
                anchor_tokens,
                anchor_url,
                item,
                tokens,
                norm_url,
                sim_threshold,
            ):
                matched_cluster = cluster
                break
        if matched_cluster is not None:
            matched_cluster.append(entry)
        else:
            raw_clusters.append([entry])

    clusters: list[ItemCluster] = []
    for cluster_entries in raw_clusters:
        cluster_items = [e[0] for e in cluster_entries]
        canonical = cluster_items[0]
        distinct_sources = {
            it.source_id for it in cluster_items if getattr(it, "source_id", None) is not None
        }
        cluster_size = len(distinct_sources) if distinct_sources else 1
        cluster_item_ids = [it.id for it in cluster_items if getattr(it, "id", None) is not None]

        source_names: list[str] = []
        seen_names: set[str] = set()
        for it in cluster_items:
            src = source_map.get(it.source_id)
            name = src.name if src is not None else (it.author or "Unknown")
            if name and name not in seen_names:
                seen_names.add(name)
                source_names.append(name)

        clusters.append(
            ItemCluster(
                canonical=canonical,
                items=cluster_items,
                cluster_size=cluster_size,
                cluster_item_ids=cluster_item_ids,
                cluster_source_names=source_names,
            )
        )

    return clusters


def rebuild_ranked_feed_cache(
    db: Session,
    now: datetime | None = None,
    settings_obj: Settings | None = None,
) -> int:
    """Cluster recent feed items, score canonical representatives, and rebuild ranked_feed_cache."""
    settings = settings_obj or get_settings()
    ref_now = _ensure_utc(now or datetime.now(timezone.utc))
    cutoff = ref_now - timedelta(days=int(settings.ranking_window_days))

    active_sources = db.query(Source).filter(Source.is_active.is_(True)).all()
    source_map = {s.id: s for s in active_sources}

    rows = (
        db.query(FeedItem)
        .options(joinedload(FeedItem.source))
        .join(Source)
        .filter(Source.is_active.is_(True), FeedItem.published_at >= cutoff)
        .order_by(FeedItem.published_at.desc())
        .all()
    )

    candidates: list[FeedItem] = []
    for row in rows:
        src = source_map.get(row.source_id) or row.source
        source_name = src.name if src else (row.author or "")
        source_kind = src.source_kind if src else ("youtube" if row.item_type == "video" else "blog")
        if row.item_type == "video" and is_youtube_short(row.url, row.title, row.description or ""):
            continue
        if is_noisy_release(row.title, source_kind):
            continue
        if not is_ai_relevant(row.title, row.description or "", source_name):
            continue
        candidates.append(row)

    clusters = cluster_items_by_similarity(
        items=candidates,
        source_map=source_map,
        threshold=settings.dedup_similarity_threshold,
        now=ref_now,
        settings=settings,
    )

    scored: list[tuple[ItemCluster, ScoreBreakdown]] = []
    for cluster in clusters:
        src = source_map.get(cluster.canonical.source_id) or cluster.canonical.source
        breakdown = compute_item_score(
            item=cluster.canonical,
            source=src,
            cluster_size=cluster.cluster_size,
            now=ref_now,
            settings_obj=settings,
        )
        scored.append((cluster, breakdown))

    scored.sort(
        key=lambda pair: (
            pair[1].final_score,
            _ensure_utc(pair[0].canonical.published_at),
            pair[0].canonical.id or 0,
        ),
        reverse=True,
    )

    db.query(RankedFeedCache).delete(synchronize_session=False)
    db.flush()

    for pos, (cluster, breakdown) in enumerate(scored, start=1):
        db.add(
            RankedFeedCache(
                item_id=cluster.canonical.id,
                rank_position=pos,
                final_score=breakdown.final_score,
                recency_score=breakdown.recency_score,
                source_weight_score=breakdown.source_weight_score,
                trending_score=breakdown.trending_score,
                engagement_score=breakdown.engagement_score,
                clickbait_penalty=breakdown.clickbait_penalty,
                cluster_id=cluster.canonical.id,
                cluster_size=cluster.cluster_size,
                cluster_item_ids=cluster.cluster_item_ids,
                cluster_source_names=cluster.cluster_source_names,
                computed_at=ref_now,
            )
        )

    db.commit()
    return len(scored)


def group_repo_releases(items: list) -> list:
    """Collapse a repo's releases into one card at its best rank, e.g. 'vllm v0.36.0 (+2 more)'.

    Shows the newest release, or the newest breaking one so an update never hides a breaking change.
    """
    releases: dict[str, list] = {}
    for it in items:
        if getattr(it, "source_kind", "") == "github_release":
            releases.setdefault(getattr(it, "source_name", "") or "", []).append(it)

    grouped: list = []
    for it in items:
        if getattr(it, "source_kind", "") == "github_release":
            group = releases.pop(getattr(it, "source_name", "") or "", None)
            if group is None:
                continue  # this repo already has its card
            if len(group) > 1:
                shown = max(group, key=lambda r: (bool(r.dev_brief and r.dev_brief.is_breaking), r.published_at))
                update = {"title": f"{shown.title} (+{len(group) - 1} more)"}
                if hasattr(shown, "final_score"):  # keep the group's best score: app.js sorts by it
                    update["final_score"] = max(r.final_score for r in group)
                it = shown.model_copy(update=update)
        grouped.append(it)
    return grouped
