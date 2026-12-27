import asyncio
import json
import logging
import re
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qs, urlparse

import httpx
from pydantic import ValidationError
from sqlalchemy import and_, func, or_
from sqlalchemy.orm import Session, joinedload

from app.config import Settings, get_settings
from app.models import FeedItem
from app.schemas import BatchSummaryItem
from app.services.fetcher import (
    classify_impact_label,
    detect_breaking_change,
    extract_stack_tags,
    is_noisy_release,
)
from app.services.llm import (
    call_gemini as _call_gemini,
    call_openai_compatible as _call_openai_compatible,
    provider_chain as _provider_chain,
    run_llm_prompt as _run_llm_prompt,
    strip_markdown_fences as _strip_markdown_fences,
)

logger = logging.getLogger(__name__)

PROMPT_TEMPLATE = """Write a complete summary of this {item_type} in strict ASD-STE100 (Simplified Technical English).

Rules:
- Write exactly 10 complete, simple sentences, numbered 1 to 10 (one sentence per line).
- Keep each sentence short and clear (maximum 20 words per sentence).
- Use active voice and simple verb forms.
- Use plain, direct technical words. Do not use idioms, hype, or filler words.
- Cover the main topic, models or tools, how the system works, key results or examples, and why it matters.
- Do not truncate or end with '...'. Complete every sentence.

Source: {source_name}
Title: {title}
Content:
{content}
"""

DAILY_BRIEF_PROMPT = """Write a 60-second AI Morning Brief from the items below using strict ASD-STE100 (Simplified Technical English).

Rules:
- Write 6 to 8 numbered points (1 to 8), one short clear sentence per point (max 22 words each).
- Group the biggest model releases, agent/engineering tools, and research updates first.
- Mention when multiple sources cover the same release.
- Use active voice and plain technical words. No hype or filler.

Window: {window_label}
Items:
{items_block}
"""

_WS_RE = re.compile(r"\s+")


def _fetch_transcript_sync(video_id: str, max_chars: int = 12000) -> str | None:
    """Fetch English YouTube captions using youtube-transcript-api (supports v0.6.x and v1.x)."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        return None

    try:
        # v1.x API
        if hasattr(YouTubeTranscriptApi, "fetch"):
            api = YouTubeTranscriptApi()
            fetched = api.fetch(video_id, languages=["en", "en-US", "en-GB"])
            parts = [getattr(seg, "text", "") or (seg.get("text", "") if isinstance(seg, dict) else "") for seg in fetched]
        else:
            # v0.6.x API
            fetched = YouTubeTranscriptApi.get_transcript(video_id, languages=["en", "en-US", "en-GB"])
            parts = [seg.get("text", "") for seg in fetched if isinstance(seg, dict)]
        text = _WS_RE.sub(" ", " ".join(parts)).strip()
        if not text:
            return None
        return text[:max_chars]
    except Exception as exc:
        logger.debug("Transcript unavailable for %s: %s", video_id, exc)
        return None


async def fetch_youtube_transcript(video_id: str | None) -> str | None:
    if not video_id:
        return None
    return await asyncio.to_thread(_fetch_transcript_sync, video_id)


def _fallback_summary(title: str, description: str, source_name: str) -> str:
    snippet = (description or "").strip()
    if len(snippet) > 280:
        snippet = snippet[:279].rstrip() + "…"
    if snippet:
        return f"• Source: {source_name}\n• Topic: {title}\n• Details: {snippet}"
    return f"• Source: {source_name}\n• Topic: {title}\n• Add GEMINI_API_KEY or GROQ_API_KEY in .env to generate full summaries."


async def summarize_text(
    title: str,
    description: str,
    source_name: str,
    item_type: str,
    video_id: str | None = None,
) -> tuple[str, str]:
    """Generate a 10-sentence summary on demand using YouTube transcript when available."""
    transcript = await fetch_youtube_transcript(video_id) if item_type == "video" else None
    if transcript:
        content = f"Transcript:\n{transcript}"
    else:
        content = description or "(No description provided.)"

    prompt = PROMPT_TEMPLATE.format(
        item_type="YouTube video" if item_type == "video" else "AI blog post",
        source_name=source_name,
        title=title,
        content=content,
    )

    text, provider = await _run_llm_prompt(prompt, max_tokens=1000)
    if text:
        suffix = "+transcript" if transcript else ""
        return text, f"{provider}{suffix}"

    return _fallback_summary(title, description, source_name), "fallback"


async def summarize_daily_brief(
    items: list[dict],
    window_label: str = "Last 24 hours",
) -> tuple[str, str]:
    """Generate a single on-demand 60-second Morning Brief across top recent videos and blogs."""
    if not items:
        return "No recent AI videos or blog posts found yet. Click Sync to fetch the latest updates.", "fallback"

    lines = []
    for idx, it in enumerate(items[:25], start=1):
        kind = "Video" if it.get("item_type") == "video" else "Blog"
        desc = (it.get("description") or "")[:180].replace("\n", " ")
        lines.append(f"{idx}. [{kind} | {it.get('source_name')}] {it.get('title')} — {desc}")

    prompt = DAILY_BRIEF_PROMPT.format(
        window_label=window_label,
        items_block="\n".join(lines),
    )

    text, provider = await _run_llm_prompt(prompt, max_tokens=900)
    if text:
        return text, provider

    fallback_lines = [
        f"{idx}. [{it.get('source_name')}] {it.get('title')}"
        for idx, it in enumerate(items[:8], start=1)
    ]
    return "\n".join(fallback_lines), "fallback"


# Existing items this recent are rated once after an upgrade; older ones age out of the feed
_RERATE_WINDOW_DAYS = 7

SHORT_SUMMARY_BATCH_PROMPT = """Summarize each AI item below for software developers.

Strict rules:
- Summarize ONLY from the provided "content" (transcript or description). NEVER summarize from title alone.
- Return ONLY a valid JSON array matching:
  [{{"id": <int>, "short_summary": "<1-line factual summary, 10-180 chars>", "why_care": "<1 line: why a software developer should care, <=180 chars>", "what_changed": "<1 line: concrete change or release, <=160 chars>", "how_to_use": "<optional short practical tip or command, <=140 chars>", "is_breaking": <true|false>, "dev_relevance": <0|1|2|3>}}]
- Include every requested "id" as an integer.
- "dev_relevance" rates usefulness to a working software developer:
  3 = act on it soon: new model or API, breaking change, security issue, major release of a developer tool
  2 = useful: technique, tutorial, tool, benchmark, or routine release
  1 = AI industry news that is good to know but changes nothing in daily work
  0 = entertainment, holiday content, marketing or customer story, finance, politics, or off-topic
- Leave "why_care" empty when there is no concrete reason for a developer. Never write a generic one.
- Plain technical English, active voice, no hype, no markdown, no newlines inside values.

Items:
{items_json}
"""

_INSTALL_CMD_RE = re.compile(
    r"((?:pip|pip3|uv\s+add|uv\s+tool\s+install|npm\s+i(?:nstall)?|npx|pnpm\s+add|brew\s+install|cargo\s+install|ollama\s+(?:run|pull)|docker\s+(?:run|pull))\s+[A-Za-z0-9@._/:=-]+(?:\s+[A-Za-z0-9@._/:=-]+)?)",
    re.IGNORECASE,
)


_PRERELEASE_RE = re.compile(r"(?:rc\d*|alpha|beta|pre\d*)\b", re.IGNORECASE)
_COMMIT_TAG_RE = re.compile(r"(?:trunk/|viable/|^[0-9a-f]{7,40}$|^b\d{3,}$)", re.IGNORECASE)


def derive_dev_brief(
    title: str,
    description: str = "",
    short_summary: str | None = None,
    source_name: str = "",
    source_kind: str = "blog",
    url: str = "",
    stored: dict | None = None,
) -> dict:
    """Return a structured developer brief dict. Never fabricates generic template why_care text."""
    base = dict(stored) if isinstance(stored, dict) else {}
    combined = f"{title} {short_summary or ''} {description or ''}"
    stack_tags = list(base.get("stack_tags") or extract_stack_tags(title, description, source_name))
    is_breaking = bool(base.get("is_breaking")) or detect_breaking_change(title, description, source_kind)
    impact_label = str(base.get("impact_label") or "").strip() or classify_impact_label(
        title, description, source_kind, is_breaking=is_breaking
    )

    is_pre = bool(_PRERELEASE_RE.search(title or ""))
    is_commit_tag = bool(_COMMIT_TAG_RE.search((title or "").strip()))

    install_cmd = str(base.get("install_cmd") or "").strip()
    if not install_cmd and not is_commit_tag:
        cmd_match = _INSTALL_CMD_RE.search(combined)
        if cmd_match:
            install_cmd = _WS_RE.sub(" ", cmd_match.group(1)).strip()[:120]
        elif "github.com/" in (url or "").lower():
            parsed = urlparse(url)
            parts = [p for p in parsed.path.strip("/").split("/") if p]
            if len(parts) >= 2:
                repo = f"{parts[0]}/{parts[1]}".lower()
                pip_flag = "--pre -U" if is_pre else "-U"
                if "ollama/ollama" in repo:
                    install_cmd = "brew upgrade ollama" if not is_pre else ""
                elif "claude-code" in repo:
                    install_cmd = "npm install -g @anthropic-ai/claude-code"
                elif "openai/codex" in repo:
                    install_cmd = "npm install -g @openai/codex"
                elif "vllm-project/vllm" in repo:
                    install_cmd = f"pip install {pip_flag} vllm"
                elif "openai/openai-python" in repo:
                    install_cmd = f"pip install {pip_flag} openai"
                elif "anthropics/anthropic-sdk-python" in repo:
                    install_cmd = f"pip install {pip_flag} anthropic"
                elif "googleapis/python-genai" in repo:
                    install_cmd = f"pip install {pip_flag} google-genai"
                elif "huggingface/transformers" in repo:
                    install_cmd = f"pip install {pip_flag} transformers"
                elif "langchain-ai/langgraph" in repo:
                    install_cmd = f"pip install {pip_flag} langgraph"
                elif "ggml-org/llama.cpp" in repo:
                    install_cmd = "brew upgrade llama.cpp" if not is_pre else ""
                elif "aider-ai/aider" in repo:
                    install_cmd = "python -m pip install -U aider-install && aider-install"
                elif "cline/cline" in repo:
                    install_cmd = "code --install-extension saoudrizwan.claude-dev"
                elif "google-gemini/gemini-cli" in repo:
                    install_cmd = "npm install -g @google/gemini-cli"
                elif source_kind == "github_trending" and "pytorch/pytorch" not in repo:
                    install_cmd = f"git clone https://github.com/{parts[0]}/{parts[1]}.git"

    what_changed = str(base.get("what_changed") or "").strip()
    if not what_changed:
        what_changed = _fallback_short_summary(short_summary or description or "")

    # Only keep genuine item-specific why_care (never generic source-type boilerplate)
    why_care = str(base.get("why_care") or "").strip()

    how_to_use = str(base.get("how_to_use") or "").strip()
    if not how_to_use and install_cmd:
        how_to_use = f"Run `{install_cmd}`"

    return {
        "why_care": why_care[:220],
        "what_changed": what_changed[:220],
        "how_to_use": how_to_use[:200],
        "is_breaking": is_breaking,
        "impact_label": impact_label,
        "install_cmd": install_cmd,
        "stack_tags": stack_tags,
        "dev_relevance": base.get("dev_relevance"),
    }

def _extract_video_id(item: dict) -> str | None:
    vid = item.get("video_id")
    if vid:
        return str(vid).strip() or None
    ext_id = str(item.get("external_id") or "")
    if ext_id.startswith("yt:") and len(ext_id) > 3:
        return ext_id[3:].strip()
    url = str(item.get("url") or "").strip()
    if url:
        parsed = urlparse(url)
        qs = parse_qs(parsed.query)
        if qs.get("v"):
            return qs["v"][0]
        if parsed.netloc.endswith("youtu.be") and parsed.path.strip("/"):
            return parsed.path.strip("/").split("/")[0]
    return None


def _fallback_short_summary(content: str) -> str:
    """Produce a deterministic 1-line summary (10..200 chars) from description or transcript."""
    clean = _WS_RE.sub(" ", (content or "")).strip()
    if not clean:
        return ""

    # Try taking a clean first sentence if it fits nicely in 10..200 chars
    sentence_match = re.match(r"^(.{10,200}?[.!?])(?:\s|$)", clean)
    if sentence_match:
        candidate = sentence_match.group(1).strip()
        if 10 <= len(candidate) <= 200:
            return candidate

    if len(clean) <= 200:
        if len(clean) >= 10:
            return clean
        prefixed = f"Update details: {clean}"
        return prefixed[:200]

    # Truncate cleanly at word boundary within 200 chars
    truncated = clean[:197].rsplit(" ", 1)[0].rstrip(" ,;:-")
    if len(truncated) < 10:
        truncated = clean[:197].rstrip()
    return f"{truncated}..."


def _parse_batch_summary_entries(raw_text: str, allowed_ids: set[int]) -> dict[int, BatchSummaryItem]:
    """Strip markdown fences, parse JSON, and validate each item preserving all dev_brief fields."""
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
        for key in ("items", "summaries", "results", "data"):
            if isinstance(parsed.get(key), list):
                parsed = parsed[key]
                break

    if not isinstance(parsed, list):
        return {}

    valid: dict[int, BatchSummaryItem] = {}
    for entry in parsed:
        if not isinstance(entry, dict):
            continue
        candidate = dict(entry)
        for field in ("short_summary", "why_care", "what_changed", "how_to_use"):
            if isinstance(candidate.get(field), str):
                candidate[field] = _WS_RE.sub(" ", candidate[field]).strip()[:240]
        if candidate.get("dev_relevance") not in (0, 1, 2, 3):
            candidate["dev_relevance"] = 1  # rated by the LLM, but unusable: treat as neutral
        candidate["is_breaking"] = candidate.get("is_breaking") is True
        try:
            validated = BatchSummaryItem.model_validate(candidate)
        except ValidationError:
            continue
        if validated.id in allowed_ids:
            valid[validated.id] = validated
    return valid


async def _request_batch_summaries(
    batch: list[dict],
    settings: Settings,
) -> dict[int, BatchSummaryItem] | None:
    """Return parsed entries by id, or None when no provider answered."""
    payload_items = [
        {
            "id": it["id"],
            "title": it["title"],
            "source": it["source_name"],
            "type": it["item_type"],
            "content": it["content"][:1200],
        }
        for it in batch
    ]
    prompt = SHORT_SUMMARY_BATCH_PROMPT.format(
        items_json=json.dumps(payload_items, ensure_ascii=False)
    )
    max_tokens = min(6000, max(500, 260 * len(batch)))
    raw_text, _ = await _run_llm_prompt(prompt, max_tokens=max_tokens, settings_override=settings)
    if not raw_text:
        return None
    allowed_ids = {it["id"] for it in batch}
    return _parse_batch_summary_entries(raw_text, allowed_ids)


async def summarize_short_batch(
    items: list[dict],
    settings_override: Settings | None = None,
) -> dict[int, BatchSummaryItem]:
    """Summarize and rate items in batches from transcript or description (never title alone)."""
    if not items:
        return {}

    settings = settings_override or get_settings()
    eligible: list[dict] = []

    for raw_item in items:
        if "id" not in raw_item or raw_item["id"] is None:
            continue
        item_id = int(raw_item["id"])
        title = _WS_RE.sub(" ", str(raw_item.get("title") or "")).strip()
        source_name = _WS_RE.sub(" ", str(raw_item.get("source_name") or "")).strip()
        item_type = str(raw_item.get("item_type") or "blog").strip()
        description = _WS_RE.sub(" ", str(raw_item.get("description") or "")).strip()
        transcript = _WS_RE.sub(" ", str(raw_item.get("transcript") or "")).strip()

        if item_type == "video" and not transcript and len(description) < 80:
            video_id = _extract_video_id(raw_item)
            if video_id:
                fetched_transcript = await fetch_youtube_transcript(video_id)
                if fetched_transcript:
                    transcript = _WS_RE.sub(" ", fetched_transcript).strip()

        body = transcript or description
        # Empty-content guard: never summarize from title alone
        if not body:
            continue

        eligible.append(
            {
                "id": item_id,
                "title": title,
                "source_name": source_name,
                "item_type": item_type,
                "content": body,
            }
        )

    if not eligible:
        return {}

    if not settings.has_llm_key:
        results: dict[int, BatchSummaryItem] = {}
        for it in eligible:
            fb = _fallback_short_summary(it["content"])
            if fb:
                results[it["id"]] = BatchSummaryItem(id=it["id"], short_summary=fb)
        return results

    results: dict[int, BatchSummaryItem] = {}
    batch_size = max(1, int(settings.summary_batch_size))
    max_retries = max(0, int(settings.max_summary_retries))
    provider_down = False  # stop calling for this run; unrated items get another chance next sync

    for start in range(0, len(eligible), batch_size):
        batch = eligible[start : start + batch_size]
        batch_by_id = {it["id"]: it for it in batch}

        partial = None if provider_down else await _request_batch_summaries(batch, settings)
        provider_down = partial is None
        results.update(partial or {})

        missing_ids = [it["id"] for it in batch if it["id"] not in results]
        for attempt in range(max_retries):
            if not missing_ids or provider_down:
                break
            missing_items = [batch_by_id[mid] for mid in missing_ids]
            # Retry missing items together first; final retry runs per-item so one malformed record never blocks others
            sub_size = 1 if attempt == max_retries - 1 else len(missing_items)
            for sub_start in range(0, len(missing_items), sub_size):
                sub_batch = missing_items[sub_start : sub_start + sub_size]
                retry_partial = await _request_batch_summaries(sub_batch, settings)
                if retry_partial is None:
                    provider_down = True
                    break
                results.update(retry_partial)
            missing_ids = [mid for mid in missing_ids if mid not in results]

        for mid in missing_ids:
            fb = _fallback_short_summary(batch_by_id[mid]["content"])
            if fb:
                # The LLM answered but could not handle this item: rate it neutral so it is not retried forever
                rating = None if provider_down else 1
                results[mid] = BatchSummaryItem(id=mid, short_summary=fb, dev_relevance=rating)

    return results


async def backfill_missing_short_summaries(
    db: Session,
    limit: int,
    item_ids: list[int] | None = None,
    settings_override: Settings | None = None,
) -> int:
    """Summarize and rate items missing a summary (or, with an LLM, a recent item's rating)."""
    if limit <= 0:
        return 0

    settings = settings_override or get_settings()
    needs_work = FeedItem.short_summary.is_(None)
    if settings.has_llm_key:
        rerate_cutoff = datetime.now(timezone.utc) - timedelta(days=_RERATE_WINDOW_DAYS)
        needs_work = or_(
            needs_work,
            and_(
                FeedItem.published_at >= rerate_cutoff,
                FeedItem.dev_brief["dev_relevance"].astext.is_(None),
            ),
        )
    # Posts without body text can't be summarized; skip them so they don't eat the limit every sync
    has_content = or_(FeedItem.item_type == "video", func.length(func.coalesce(FeedItem.description, "")) > 0)

    selected_rows: list[FeedItem] = []
    seen_ids: set[int] = set()

    if item_ids:
        prioritized = (
            db.query(FeedItem)
            .options(joinedload(FeedItem.source))
            .filter(FeedItem.id.in_(item_ids), needs_work, has_content)
            .order_by(FeedItem.published_at.desc())
            .limit(limit)
            .all()
        )
        for row in prioritized:
            selected_rows.append(row)
            seen_ids.add(row.id)

    remaining = limit - len(selected_rows)
    if remaining > 0:
        extra_query = (
            db.query(FeedItem)
            .options(joinedload(FeedItem.source))
            .filter(needs_work, has_content, FeedItem.source.has(is_active=True))
        )
        if seen_ids:
            extra_query = extra_query.filter(FeedItem.id.notin_(seen_ids))
        # Nightly/CI builds never reach the feed, so don't spend LLM quota on them
        extra_rows = extra_query.order_by(FeedItem.published_at.desc()).limit(remaining * 10).all()
        useful = [
            row for row in extra_rows
            if not is_noisy_release(row.title, row.source.source_kind if row.source else "")
        ]
        selected_rows.extend(useful[:remaining])

    if not selected_rows:
        return 0

    payload = [
        {
            "id": row.id,
            "title": row.title,
            "source_name": row.source.name if row.source else (row.author or ""),
            "item_type": row.item_type,
            "description": row.description or "",
            "external_id": row.external_id,
            "url": row.url,
        }
        for row in selected_rows
    ]

    summaries = await summarize_short_batch(payload, settings_override=settings_override)
    if not summaries:
        return 0

    updated = 0
    row_by_id = {row.id: row for row in selected_rows}
    for item_id, entry in summaries.items():
        row = row_by_id.get(item_id)
        if row is not None:
            rated = entry.dev_relevance is not None
            if rated or not row.short_summary:
                row.short_summary = entry.short_summary
            if rated or row.dev_brief is None:
                row.dev_brief = derive_dev_brief(
                    title=row.title,
                    description=row.description or "",
                    short_summary=row.short_summary,
                    # The LLM over-reports "is_breaking"; trust it only on important releases
                    stored={
                        **entry.model_dump(exclude={"id", "short_summary", "is_breaking"}),
                        "is_breaking": (
                            entry.is_breaking
                            and entry.dev_relevance == 3
                            and row.source is not None
                            and row.source.source_kind == "github_release"
                        ),
                    },
                    source_name=row.source.name if row.source else (row.author or ""),
                    source_kind=row.source.source_kind if row.source else ("youtube" if row.item_type == "video" else "blog"),
                    url=row.url,
                )
            updated += 1

    if updated > 0:
        db.commit()

    return updated
