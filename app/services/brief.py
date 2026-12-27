import json
import logging
import re
from datetime import datetime, timedelta, timezone

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.orm import Session, joinedload

from app.config import Settings, get_settings
from app.models import DailyBrief, FeedItem, Source
from app.schemas import BriefItemOut, DailyBriefResponse, TryTodayOut
from app.services.fetcher import TOPIC_KEYWORDS, is_ai_relevant, is_noisy_release, is_youtube_short
from app.services.ranking import ItemCluster, cluster_items_by_similarity
from app.services.summarizer import derive_dev_brief
from app.services.llm import (
    run_llm_prompt as _run_llm_prompt,
    strip_markdown_fences as _strip_markdown_fences,
)

logger = logging.getLogger(__name__)

BRIEF_SECTIONS_ORDER: list[str] = [
    "Models",
    "Agents",
    "Engineering",
    "Research",
    "Systems",
]

_WS_RE = re.compile(r"\s+")

_BRIEF_LLM_PROMPT = """Create concise developer brief entries for the AI items below.

Rules:
- Return ONLY a valid JSON array matching:
  [{{"id": <int>, "what_changed": "<1 short line, <= 160 chars>", "why_it_matters": "<1 short line for developers, <= 160 chars>"}}]
- Include every requested integer "id".
- Plain technical English, active voice, no hype, no markdown, no newlines.
- Base "what_changed" strictly on the item's title and summary/description.

Items:
{items_json}
"""


class _BriefItemLlmEntry(BaseModel):
    id: int
    what_changed: str = Field(..., min_length=8, max_length=220)
    why_it_matters: str = Field(..., min_length=8, max_length=220)


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _clean_one_line(text: str | None, max_len: int = 180) -> str:
    clean = _WS_RE.sub(" ", (text or "")).strip()
    if not clean:
        return ""
    if len(clean) <= max_len:
        return clean
    truncated = clean[: max_len - 3].rsplit(" ", 1)[0].rstrip(" ,;:-")
    if len(truncated) < 20:
        truncated = clean[: max_len - 3].rstrip()
    return f"{truncated}..."


def sample_brief_candidates(
    db: Session,
    now: datetime | None = None,
    settings_obj: Settings | None = None,
) -> tuple[list[FeedItem], str, dict[str, int]]:
    """Sample balanced Daily Brief candidates respecting per-kind quotas, per-source cap, and undated cap."""
    settings = settings_obj or get_settings()
    ref_now = _ensure_utc(now or datetime.now(timezone.utc))

    def _fetch_eligible(hours: int) -> list[FeedItem]:
        cutoff = ref_now - timedelta(hours=hours)
        rows = (
            db.query(FeedItem)
            .options(joinedload(FeedItem.source))
            .join(Source)
            .filter(Source.is_active.is_(True), FeedItem.published_at >= cutoff)
            .order_by(FeedItem.published_at.desc(), FeedItem.id.desc())
            .all()
        )
        eligible: list[FeedItem] = []
        for row in rows:
            src_name = row.source.name if row.source else (row.author or "")
            src_kind = row.source.source_kind if row.source else ("youtube" if row.item_type == "video" else "blog")
            if row.item_type == "video" and is_youtube_short(row.url, row.title, row.description or ""):
                continue
            if is_noisy_release(row.title, src_kind):
                continue
            if not is_ai_relevant(row.title, row.description or "", src_name):
                continue
            eligible.append(row)
        return eligible

    window_label = "Last 24 hours"
    eligible = _fetch_eligible(24)
    if len(eligible) < 8:
        window_label = "Last 3 days"
        eligible = _fetch_eligible(72)

    if not eligible:
        return [], window_label, {}

    def _sort_key(item: FeedItem) -> tuple[datetime, int, int]:
        src_rank = item.source.rank if item.source else 100
        return (_ensure_utc(item.published_at), -int(src_rank), item.id or 0)

    dated = sorted(
        [it for it in eligible if getattr(it, "has_pubdate", True)],
        key=_sort_key,
        reverse=True,
    )
    undated = sorted(
        [it for it in eligible if not getattr(it, "has_pubdate", True)],
        key=_sort_key,
        reverse=True,
    )

    def _item_kind(item: FeedItem) -> str:
        if item.source and getattr(item.source, "source_kind", None):
            return item.source.source_kind
        return "youtube" if item.item_type == "video" else "blog"

    dated_by_kind: dict[str, list[FeedItem]] = {}
    for it in dated:
        dated_by_kind.setdefault(_item_kind(it), []).append(it)

    undated_by_kind: dict[str, list[FeedItem]] = {}
    for it in undated:
        undated_by_kind.setdefault(_item_kind(it), []).append(it)

    quotas: dict[str, int] = dict(settings.brief_quotas)
    max_items = max(1, int(settings.brief_max_items))
    max_per_source = max(1, int(settings.brief_max_per_source))
    max_undated = max(0, int(settings.brief_max_undated_items))

    all_kinds: list[str] = list(quotas.keys())
    for k in list(dated_by_kind.keys()) + list(undated_by_kind.keys()):
        if k not in all_kinds:
            all_kinds.append(k)

    selected: list[FeedItem] = []
    selected_ids: set[int] = set()
    source_counts: dict[int, int] = {}
    kind_counts: dict[str, int] = {}
    undated_count = 0

    def _can_add(item: FeedItem) -> bool:
        if item.id in selected_ids:
            return False
        if len(selected) >= max_items:
            return False
        if source_counts.get(item.source_id, 0) >= max_per_source:
            return False
        if not getattr(item, "has_pubdate", True) and undated_count >= max_undated:
            return False
        return True

    def _add(item: FeedItem, kind: str) -> None:
        nonlocal undated_count
        selected.append(item)
        selected_ids.add(item.id)
        source_counts[item.source_id] = source_counts.get(item.source_id, 0) + 1
        kind_counts[kind] = kind_counts.get(kind, 0) + 1
        if not getattr(item, "has_pubdate", True):
            undated_count += 1

    # Pass 1: Round-robin up to per-kind quotas using dated items first
    dated_cursors: dict[str, int] = {k: 0 for k in all_kinds}
    while len(selected) < max_items:
        added_in_round = False
        for kind in all_kinds:
            if len(selected) >= max_items:
                break
            target_quota = quotas.get(kind, 0)
            if target_quota <= 0 or kind_counts.get(kind, 0) >= target_quota:
                continue
            pool = dated_by_kind.get(kind, [])
            idx = dated_cursors[kind]
            while idx < len(pool) and not _can_add(pool[idx]):
                idx += 1
            if idx < len(pool):
                _add(pool[idx], kind)
                idx += 1
                added_in_round = True
            dated_cursors[kind] = idx
        if not added_in_round:
            break

    # Pass 2: Round-robin backfill from remaining dated items across kinds
    while len(selected) < max_items:
        added_in_round = False
        for kind in all_kinds:
            if len(selected) >= max_items:
                break
            pool = dated_by_kind.get(kind, [])
            idx = dated_cursors[kind]
            while idx < len(pool) and not _can_add(pool[idx]):
                idx += 1
            if idx < len(pool):
                _add(pool[idx], kind)
                idx += 1
                added_in_round = True
            dated_cursors[kind] = idx
        if not added_in_round:
            break

    # Pass 3: Undated fallback only if dated items did not fill brief_max_items (strictly capped)
    if len(selected) < max_items and undated_count < max_undated:
        undated_cursors: dict[str, int] = {k: 0 for k in all_kinds}
        while len(selected) < max_items and undated_count < max_undated:
            added_in_round = False
            for kind in all_kinds:
                if len(selected) >= max_items or undated_count >= max_undated:
                    break
                pool = undated_by_kind.get(kind, [])
                idx = undated_cursors[kind]
                while idx < len(pool) and not _can_add(pool[idx]):
                    idx += 1
                if idx < len(pool):
                    _add(pool[idx], kind)
                    idx += 1
                    added_in_round = True
                undated_cursors[kind] = idx
            if not added_in_round:
                break

    return selected, window_label, kind_counts


def _classify_section(item: FeedItem, source_kind: str) -> str:
    raw_tags = [t.strip() for t in (item.tags or "").split(",") if t.strip()]
    for tag in raw_tags:
        for section in BRIEF_SECTIONS_ORDER:
            if tag.lower() == section.lower():
                return section

    haystack = f"{item.title} {item.short_summary or item.description or ''}".lower()
    best_section = "Research" if source_kind == "arxiv" else "Engineering"
    best_hits = 0
    for section in BRIEF_SECTIONS_ORDER:
        keywords = TOPIC_KEYWORDS.get(section, ())
        hits = sum(1 for kw in keywords if kw in haystack)
        if hits > best_hits:
            best_hits = hits
            best_section = section
    return best_section


def _fallback_what_changed(item: FeedItem) -> str:
    body = _clean_one_line(item.short_summary or item.description, max_len=165)
    if body:
        return body
    return _clean_one_line(item.title, max_len=165)


def _fallback_why_it_matters(
    item: FeedItem,
    source_name: str,
    source_kind: str,
    section: str,
    cluster_size: int,
) -> str:
    if cluster_size >= 3:
        return f"Covered by {cluster_size} independent sources, signaling broad developer impact in {section}."
    kind_takeaways = {
        "github_release": f"Release update from {source_name} affecting {section.lower()} dependencies and workflows.",
        "arxiv": f"New {section.lower()} findings developers can evaluate for model design or RAG pipelines.",
        "hacker_news": f"Active developer discussion highlighting practical {section.lower()} trade-offs.",
        "youtube": f"Technical walkthrough from {source_name} demonstrating {section.lower()} patterns.",
        "github_trending": f"Fast-growing repository in {section.lower()} worth watching for developer tooling.",
    }
    return kind_takeaways.get(
        source_kind,
        f"Practical {section.lower()} update from {source_name} for AI engineering teams.",
    )


def _parse_brief_llm_json(raw_text: str, allowed_ids: set[int]) -> dict[int, tuple[str, str]]:
    cleaned = _strip_markdown_fences(raw_text)
    parsed = None
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("[")
        end = cleaned.rfind("]")
        if start != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                parsed = None

    if isinstance(parsed, dict):
        for key in ("items", "entries", "brief", "data"):
            if isinstance(parsed.get(key), list):
                parsed = parsed[key]
                break

    if not isinstance(parsed, list):
        return {}

    valid: dict[int, tuple[str, str]] = {}
    for entry in parsed:
        if not isinstance(entry, dict):
            continue
        candidate = dict(entry)
        for field in ("what_changed", "why_it_matters"):
            if isinstance(candidate.get(field), str):
                candidate[field] = _clean_one_line(candidate[field], max_len=200)
        try:
            validated = _BriefItemLlmEntry.model_validate(candidate)
        except ValidationError:
            continue
        if validated.id in allowed_ids:
            valid[validated.id] = (validated.what_changed, validated.why_it_matters)
    return valid


def _format_brief_markdown(
    window_label: str,
    trending: list[BriefItemOut],
    sections: dict[str, list[BriefItemOut]],
) -> str:
    lines: list[str] = [f"# AI Daily Brief ({window_label})", ""]

    if not trending and not any(sections.values()):
        lines.append("No recent AI items available yet. Run sync to populate the feed.")
        return "\n".join(lines)

    if trending:
        lines.append("## Trending (3+ sources)")
        for item in trending:
            lines.append(
                f"- **{item.title}** ({item.source_name} · {item.source_count} sources)"
            )
            lines.append(f"  - What changed: {item.what_changed}")
            lines.append(f"  - Why it matters: {item.why_it_matters}")
            lines.append(f"  - Source: {item.url}")
        lines.append("")

    for section_name in BRIEF_SECTIONS_ORDER:
        entries = sections.get(section_name, [])
        if not entries:
            continue
        lines.append(f"## {section_name}")
        for item in entries:
            source_label = (
                f"{item.source_name} · {item.source_count} sources"
                if item.source_count > 1
                else item.source_name
            )
            lines.append(f"- **{item.title}** ({source_label})")
            lines.append(f"  - What changed: {item.what_changed}")
            lines.append(f"  - Why it matters: {item.why_it_matters}")
            lines.append(f"  - Source: {item.url}")
        lines.append("")

    return "\n".join(lines).strip()


def _build_clusters_and_skeleton(
    selected_items: list[FeedItem],
    now: datetime,
    settings: Settings,
) -> tuple[list[tuple[ItemCluster, str, str, str, str]], dict[int, Source]]:
    source_map: dict[int, Source] = {}
    for item in selected_items:
        if item.source is not None:
            source_map[item.source_id] = item.source

    clusters = cluster_items_by_similarity(
        items=selected_items,
        source_map=source_map,
        threshold=settings.dedup_similarity_threshold,
        now=now,
        settings=settings,
    )

    prepared: list[tuple[ItemCluster, str, str, str, str]] = []
    for cluster in clusters:
        canon = cluster.canonical
        src = source_map.get(canon.source_id) or canon.source
        src_name = src.name if src else (canon.author or "AI Source")
        src_kind = src.source_kind if src else ("youtube" if canon.item_type == "video" else "blog")
        section = _classify_section(canon, src_kind)
        prepared.append((cluster, src_name, src_kind, section, canon.url))

    return prepared, source_map


def _enforce_max_kind_share(
    prepared: list[tuple[ItemCluster, str, str, str, str]],
    max_share: float = 0.35,
) -> list[tuple[ItemCluster, str, str, str, str]]:
    """Trim lowest-priority non-trending items from any over-represented source_kind."""
    if len(prepared) < 4:
        return prepared

    result = list(prepared)
    while len(result) >= 4:
        kind_counts: dict[str, int] = {}
        for _, _, src_kind, _, _ in result:
            kind_counts[src_kind] = kind_counts.get(src_kind, 0) + 1

        if len(kind_counts) < 3:
            break

        over_kind, over_count = max(kind_counts.items(), key=lambda kv: kv[1])
        if over_count / len(result) <= max_share or over_count <= 1:
            break

        drop_idx: int | None = None
        for idx in range(len(result) - 1, -1, -1):
            cluster, _, src_kind, _, _ = result[idx]
            if src_kind == over_kind and cluster.cluster_size < 3:
                drop_idx = idx
                break

        if drop_idx is None:
            break
        result.pop(drop_idx)

    return result


def _build_try_today(
    trending: list[BriefItemOut],
    sections: dict[str, list[BriefItemOut]],
) -> TryTodayOut | None:
    """Pick one practical AI tool, SDK release, or coding technique for developers to try today."""
    pool: list[BriefItemOut] = []
    for sec in ("Agents", "Engineering", "Systems", "Models", "Research"):
        pool.extend(sections.get(sec) or [])
    pool.extend(trending or [])
    if not pool:
        return None

    # Prefer stable github_release, github_trending, or coding-tool items (never pre-release/rc/alpha)
    stable_pool = [it for it in pool if not is_noisy_release(it.title, "github_release")]
    candidates = stable_pool or pool
    preferred = [
        it
        for it in candidates
        if it.source_kind in ("github_release", "github_trending")
        or any(k in it.title.lower() for k in ("cursor", "claude code", "codex", "copilot", "ollama", "vllm", "mcp", "sdk", "cli"))
    ]
    chosen = preferred[0] if preferred else candidates[0]
    dev = derive_dev_brief(
        title=chosen.title,
        description=chosen.what_changed,
        short_summary=chosen.why_it_matters,
        source_name=chosen.source_name,
        source_kind=chosen.source_kind,
        url=chosen.url,
    )
    return TryTodayOut(
        title=chosen.title,
        why=chosen.why_it_matters or dev["why_care"],
        command=dev.get("install_cmd") or "",
        url=chosen.url,
        source_name=chosen.source_name,
    )


def _assemble_brief_structures(
    prepared: list[tuple[ItemCluster, str, str, str, str]],
    llm_overrides: dict[int, tuple[str, str]] | None = None,
) -> tuple[list[BriefItemOut], dict[str, list[BriefItemOut]]]:
    overrides = llm_overrides or {}
    trending: list[BriefItemOut] = []
    sections: dict[str, list[BriefItemOut]] = {name: [] for name in BRIEF_SECTIONS_ORDER}

    for cluster, src_name, src_kind, section, url in prepared:
        canon = cluster.canonical
        if canon.id in overrides:
            what_changed, why_it_matters = overrides[canon.id]
        else:
            what_changed = _fallback_what_changed(canon)
            why_it_matters = _fallback_why_it_matters(
                canon, src_name, src_kind, section, cluster.cluster_size
            )

        out = BriefItemOut(
            item_id=canon.id,
            title=canon.title,
            what_changed=what_changed,
            why_it_matters=why_it_matters,
            url=url,
            source_name=src_name,
            source_kind=src_kind,
            source_count=cluster.cluster_size,
            tag=section,
        )
        if cluster.cluster_size >= 3:
            trending.append(out)
        else:
            sections[section].append(out)

    return trending, sections


async def generate_and_store_daily_brief(
    db: Session,
    now: datetime | None = None,
    settings_obj: Settings | None = None,
) -> DailyBrief:
    """Sample balanced candidates, cluster trending stories, format brief, and upsert daily_briefs."""
    settings = settings_obj or get_settings()
    ref_now = _ensure_utc(now or datetime.now(timezone.utc))
    brief_date = ref_now.date()

    selected_items, window_label, source_distribution = sample_brief_candidates(
        db, now=ref_now, settings_obj=settings
    )
    prepared, _ = _build_clusters_and_skeleton(selected_items, ref_now, settings)
    prepared = _enforce_max_kind_share(prepared, max_share=0.35)
    if prepared:
        rebalanced_dist: dict[str, int] = {}
        for _, _, src_kind, _, _ in prepared:
            rebalanced_dist[src_kind] = rebalanced_dist.get(src_kind, 0) + 1
        source_distribution = rebalanced_dist

    llm_overrides: dict[int, tuple[str, str]] = {}
    provider = "fallback"

    if prepared and settings.has_llm_key:
        llm_input = [
            {
                "id": cluster.canonical.id,
                "title": cluster.canonical.title,
                "source": src_name,
                "section": section,
                "sources_count": cluster.cluster_size,
                "summary": _clean_one_line(
                    cluster.canonical.short_summary or cluster.canonical.description,
                    max_len=300,
                ),
            }
            for cluster, src_name, _, section, _ in prepared
        ]
        prompt = _BRIEF_LLM_PROMPT.format(
            items_json=json.dumps(llm_input, ensure_ascii=False)
        )
        raw_text, used_provider = await _run_llm_prompt(
            prompt, max_tokens=2200, settings_override=settings
        )
        if raw_text:
            allowed_ids = {cluster.canonical.id for cluster, *_ in prepared}
            llm_overrides = _parse_brief_llm_json(raw_text, allowed_ids)
            if llm_overrides:
                provider = used_provider

    trending, sections = _assemble_brief_structures(prepared, llm_overrides)
    try_today = _build_try_today(trending, sections)
    item_count = len(trending) + sum(len(entries) for entries in sections.values())
    brief_markdown = _format_brief_markdown(window_label, trending, sections)
    sections_json = {
        "trending": [item.model_dump() for item in trending],
        "sections": {
            sec: [item.model_dump() for item in sections[sec]]
            for sec in BRIEF_SECTIONS_ORDER
        },
        "try_today": try_today.model_dump() if try_today else None,
    }

    existing = db.query(DailyBrief).filter(DailyBrief.brief_date == brief_date).first()
    if existing:
        existing.window_label = window_label
        existing.provider = provider
        existing.item_count = item_count
        existing.sections_json = sections_json
        existing.brief_markdown = brief_markdown
        existing.source_distribution = source_distribution
        existing.updated_at = ref_now
        brief_row = existing
    else:
        brief_row = DailyBrief(
            brief_date=brief_date,
            window_label=window_label,
            provider=provider,
            item_count=item_count,
            sections_json=sections_json,
            brief_markdown=brief_markdown,
            source_distribution=source_distribution,
            created_at=ref_now,
            updated_at=ref_now,
        )
        db.add(brief_row)

    db.commit()
    db.refresh(brief_row)
    return brief_row


def get_stored_daily_brief(
    db: Session,
    now: datetime | None = None,
    settings_obj: Settings | None = None,
) -> DailyBriefResponse:
    """Serve the latest stored DailyBrief with 0 LLM calls, or deterministic zero-LLM cold-start fallback."""
    settings = settings_obj or get_settings()
    ref_now = _ensure_utc(now or datetime.now(timezone.utc))

    latest = (
        db.query(DailyBrief)
        .order_by(DailyBrief.brief_date.desc(), DailyBrief.updated_at.desc())
        .first()
    )
    has_newer_items = (
        latest is not None
        and latest.updated_at is not None
        and db.query(FeedItem.id)
        .filter(FeedItem.published_at > _ensure_utc(latest.updated_at))
        .first()
        is not None
    )
    is_stale = (
        latest is not None
        and latest.updated_at is not None
        and (ref_now - _ensure_utc(latest.updated_at)).total_seconds() > 36 * 3600
        and has_newer_items
    )
    if latest is not None and not is_stale:
        raw_json = latest.sections_json or {}
        trending = [
            BriefItemOut.model_validate(item)
            for item in (raw_json.get("trending") or [])
        ]
        raw_sections = raw_json.get("sections") or {}
        sections = {
            sec: [
                BriefItemOut.model_validate(item)
                for item in (raw_sections.get(sec) or [])
            ]
            for sec in BRIEF_SECTIONS_ORDER
        }
        raw_try = raw_json.get("try_today")
        try_today = (
            TryTodayOut.model_validate(raw_try)
            if isinstance(raw_try, dict)
            else _build_try_today(trending, sections)
        )
        return DailyBriefResponse(
            brief=latest.brief_markdown,
            provider=latest.provider,
            item_count=latest.item_count,
            window_label=latest.window_label,
            brief_date=latest.brief_date,
            trending=trending,
            sections=sections,
            source_distribution=latest.source_distribution or {},
            try_today=try_today,
            cached=True,
        )

    # Cold start / empty or stale (>36h) daily_briefs: deterministic zero-LLM construction from current DB items
    selected_items, window_label, source_distribution = sample_brief_candidates(
        db, now=ref_now, settings_obj=settings
    )
    prepared, _ = _build_clusters_and_skeleton(selected_items, ref_now, settings)
    prepared = _enforce_max_kind_share(prepared, max_share=0.35)
    if prepared:
        rebalanced_dist: dict[str, int] = {}
        for _, _, src_kind, _, _ in prepared:
            rebalanced_dist[src_kind] = rebalanced_dist.get(src_kind, 0) + 1
        source_distribution = rebalanced_dist
    trending, sections = _assemble_brief_structures(prepared)
    try_today = _build_try_today(trending, sections)
    item_count = len(trending) + sum(len(entries) for entries in sections.values())
    brief_markdown = _format_brief_markdown(window_label, trending, sections)

    return DailyBriefResponse(
        brief=brief_markdown,
        provider="fallback",
        item_count=item_count,
        window_label=window_label,
        brief_date=ref_now.date(),
        trending=trending,
        sections=sections,
        source_distribution=source_distribution,
        try_today=try_today,
        cached=False,
    )
