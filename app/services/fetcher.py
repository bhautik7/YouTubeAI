import asyncio
import calendar
import html
import json
import re
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import parse_qs, urlparse

import feedparser
import httpx
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import FeedItem, RateLimit, Source, SyncRun
from app.schemas import SyncFetchStats, SyncResult

USER_AGENT = "YouTubeAI-Aggregator/1.0 (+https://github.com/youtubeai)"

TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Models": (
        "gpt", "o1", "o3", "o4", "claude", "sonnet", "opus", "haiku",
        "gemini", "gemma", "llama", "deepseek", "qwen", "mistral", "grok",
        "model release", "new model", "open weights", "weights", "multimodal",
        "sora", "veo", "context window", "benchmark",
    ),
    "Agents": (
        "agent", "agentic", "mcp", "tool use", "workflow", "autonomous", "claude code",
        "codex", "cursor", "copilot", "computer use", "browser use", "crew", "langgraph",
    ),
    "Engineering": (
        "rag", "retrieval", "vector", "embedding", "fine-tun", "lora", "eval", "prompt",
        "python", "fastapi", "sdk", "api", "production", "build", "tutorial", "coding", "code",
    ),
    "Research": (
        "paper", "arxiv", "benchmark", "transformer", "architecture", "attention",
        "reasoning", "reinforcement learning", "rlhf", "grpo", "scaling", "alignment",
        "agi", "research",
    ),
    "Systems": (
        "cuda", "gpu", "inference", "vllm", "tensorrt", "quantization", "kernel",
        "distributed", "serving", "cluster", "tpu", "nvidia", "pytorch", "triton",
        "memory", "latency", "open source", "open-source", "ollama", "gguf",
    ),
}

INTEREST_TOPICS: tuple[str, ...] = ("Models", "Agents", "Engineering", "Research", "Systems")

_STACK_REGEXES: dict[str, re.Pattern[str]] = {
    "Python": re.compile(r"\b(python|pip|pytest|pydantic|pytorch|fastapi|langchain|langgraph|litellm|openai-python|anthropic-sdk|python-genai|ruff|mypy|uv)\b", re.IGNORECASE),
    "TypeScript": re.compile(r"\b(typescript|javascript|node\.?js|npm|pnpm|vercel\s+ai|ai\s+sdk|next\.?js|react|deno|bun)\b", re.IGNORECASE),
    "Coding Tools": re.compile(r"\b(cursor|claude\s+code|codex|copilot|windsurf|aider|cline|roo\s+code|continue\.dev|gemini\s+cli)\b", re.IGNORECASE),
    "Agents & MCP": re.compile(r"\b(agent|agentic|mcp|model\s+context\s+protocol|tool\s+use|langgraph|crewai|computer\s+use)\b", re.IGNORECASE),
    "Local LLMs": re.compile(r"\b(ollama|llama\.cpp|vllm|gguf|mlx|quantiz\w*|local\s+llm|open\s+weights|deepseek|qwen|llama\s+\d)\b", re.IGNORECASE),
    "RAG & Data": re.compile(r"\b(rag|pgvector|vector\s+db|embedding|retrieval|qdrant|pinecone|rerank\w*|chunking)\b", re.IGNORECASE),
    "Infra & GPU": re.compile(r"\b(cuda|gpu|triton|tensorrt|kubernetes|docker|serving|throughput|nvidia|inference\s+engine)\b", re.IGNORECASE),
}

TECH_STACK_OPTIONS: tuple[str, ...] = tuple(_STACK_REGEXES.keys())

_BREAKING_RE = re.compile(
    r"\b(breaking\s+change|breaking:|deprecated|deprecation|removed\s+support|migration\s+guide|end[\s-]of[\s-]life|sunset|incompatible|dropped\s+support)\b",
    re.IGNORECASE,
)
_SECURITY_RE = re.compile(
    r"\b(cve-\d{4}-\d+|ghsa-[a-z0-9-]+|security\s+(?:fix|patch|advisory)|vulnerability\s+(?:fix|patch|disclosure)|zero[\s-]day|remote\s+code\s+execution|\brce\b|\bxss\b|\bcsrf\b)\b",
    re.IGNORECASE,
)
_NEW_MODEL_RE = re.compile(
    r"\b(?:introducing|announcing|releasing|launches?|released|new\s+model|open\s+weights)\b.*\b(?:gpt[-\u2011\s]?\d|claude\s+(?:\d|opus|sonnet|haiku)|opus\s+\d|sonnet\s+\d|gemini\s+\d|llama\s+\d|deepseek[-\s]?[rv]\d|qwen\s*\d|mistral\s+\w+|grok\s+\d|o3|o4|gemma\s+\d)\b",
    re.IGNORECASE,
)
_NON_MODEL_LAUNCH_RE = re.compile(
    r"\b(for\s+financial\s+services|for\s+enterprise|for\s+government|framework|library|sdk|trainer|training\s+framework|agent-lightning|office|plugin|extension|partnership|deal|pricing\s+plan)\b",
    re.IGNORECASE,
)
_PRICE_API_RE = re.compile(
    r"\b(pricing|price\s+cut|cheaper|per\s+million\s+tokens|api\s+update|rate\s+limit|batch\s+api|context\s+caching)\b",
    re.IGNORECASE,
)
_NOISY_RELEASE_RE = re.compile(
    r"(?:^|\b)(?:trunk/|viable/|nightly|canary|snapshot|dev\d+|(?:[-._]|^)(?:alpha|beta|rc\d*|pre)\b|v?\d+\.\d+\.\d+(?:[-.]?(?:rc|alpha|beta|dev)\d*))|(?:^|\s)b\d{4,}\b",
    re.IGNORECASE,
)
_MAJOR_SEMVER_RE = re.compile(r"\bv?([1-9]\d*)\.0\.0\b")
_COMPANY_NEWS_RE = re.compile(
    r"\b(office|headquarters|hiring|campus|lawsuit|funding|valuation|acquisition|board\s+of\s+directors|policy\s+paper|government\s+contract|chip\s+capacity|supply\s+chain|data\s+center\s+capacity|earnings|stock\s+price|tariff)\b",
    re.IGNORECASE,
)
_HN_COMMENTS_RE = re.compile(r"#?\s*Comments:\s*(\d+)", re.IGNORECASE)
_HN_BOILERPLATE_RE = re.compile(
    r"(?:Article\s+URL:\s*\S+|Comments\s+URL:\s*\S+|Points:\s*\d+|#?\s*Comments:\s*\d+)",
    re.IGNORECASE,
)


def strip_hn_boilerplate(text: str | None) -> str:
    """Strip hnrss metadata ('Article URL: ... Comments URL: ... Points: 126 # Comments: 84') from text."""
    if not text:
        return ""
    cleaned = _HN_BOILERPLATE_RE.sub("", text)
    return _WS_RE.sub(" ", cleaned).strip()


def extract_hn_comments(*texts: str | None) -> int | None:
    """Extract Hacker News comment count ('# Comments: 84') from description text."""
    for raw in texts:
        if not raw:
            continue
        match = _HN_COMMENTS_RE.search(raw)
        if match:
            try:
                return int(match.group(1))
            except ValueError:
                continue
    return None


def is_company_or_hardware_fluff(title: str, description: str = "") -> bool:
    """Return True for business/office/chip-capacity/investment stories not actionable for most developers."""
    t = title or ""
    if _COMPANY_NEWS_RE.search(t):
        return True
    combined = f"{t} {description}"
    if re.search(
        r"\b(chip\s+capacity|wafer|fab\s+capacity|supply\s+chain|quarterly\s+earnings|export\s+controls?|billion\s+deal|data\s+center\s+(?:buildout|power|capacity)|foundry|tsmc\s+capacity)\b",
        combined,
        re.IGNORECASE,
    ):
        return True
    if re.search(r"\bnvidia\b", t, re.IGNORECASE) and re.search(
        r"\b(capacity|supply|chips?|orders?|demand|stock|shares|revenue|billion|tsmc|foundry|export|china)\b",
        combined,
        re.IGNORECASE,
    ):
        return True
    return False


def is_noisy_release(title: str, source_kind: str = "") -> bool:
    """Return True for CI/nightly/pre-release/build-hash release tags (trunk/*, viable/*, alpha, rc, b13733)."""
    t = (title or "").strip()
    if not t:
        return False
    if source_kind and source_kind != "github_release":
        return False
    return bool(_NOISY_RELEASE_RE.search(t))


def extract_stack_tags(title: str, description: str = "", source_name: str = "", tags: str = "") -> list[str]:
    """Match tech stack strictly against title, tags, and source/repo name (never full body prose)."""
    haystack = f"{title} {tags} {source_name}"
    matched: list[str] = []
    for stack, pattern in _STACK_REGEXES.items():
        if pattern.search(haystack):
            matched.append(stack)
    return matched[:4]


def detect_breaking_change(title: str, description: str = "", source_kind: str = "") -> bool:
    combined = f"{title} {description}"
    if _BREAKING_RE.search(combined):
        return True
    if source_kind == "github_release" and _MAJOR_SEMVER_RE.search(title or ""):
        return True
    return False


def classify_impact_label(
    title: str,
    description: str = "",
    source_kind: str = "",
    is_breaking: bool = False,
) -> str:
    """Classify an item into a single crisp impact badge: BREAKING, SECURITY, NEW MODEL, PRICE / API, or ''."""
    t = title or ""
    body_for_checks = description if source_kind == "github_release" else ""
    combined = f"{t} {body_for_checks}".strip()
    if is_breaking or detect_breaking_change(t, body_for_checks, source_kind):
        return "BREAKING"
    is_model_launch = (
        bool(_NEW_MODEL_RE.search(t))
        and not bool(_COMPANY_NEWS_RE.search(t))
        and not bool(_NON_MODEL_LAUNCH_RE.search(t))
    )
    if _SECURITY_RE.search(combined) and not is_model_launch:
        return "SECURITY"
    if is_model_launch:
        return "NEW MODEL"
    if _PRICE_API_RE.search(t):
        return "PRICE / API"
    return ""

# Channels that cover broader tech/gaming/interviews and require an AI keyword match
MIXED_TOPIC_SOURCES: set[str] = {
    "fireship",
    "nvidia",
    "computerphile",
    "lex fridman",
    "3blue1brown",
    "sentdex",
    "statquest with josh starmer",
    "github trending (ai)",
    "hacker news (ai)",
}

AI_RELEVANCE_KEYWORDS: tuple[str, ...] = (
    "ai", "llm", "gpt", "claude", "gemini", "deepseek", "llama", "qwen", "mistral", "grok",
    "openai", "anthropic", "deepmind", "hugging face", "pytorch", "agent", "agentic", "mcp",
    "model", "neural", "transformer", "machine learning", "deep learning", "reinforcement learning",
    "reasoning", "rag", "embedding", "vector", "fine-tun", "lora", "quantiz", "inference",
    "vllm", "cuda", "gpu", "tpu", "tensor", "diffusion", "multimodal", "vision", "speech",
    "whisper", "robotics", "agi", "benchmark", "arxiv", "token", "context window", "copilot",
    "codex", "cursor", "ollama", "gguf", "prompt", "chatbot", "synthetic data", "weights",
    "alignment", "training", "distillation", "moe", "mixture of experts", "nemotron", "gemma",
)

_AI_WORD_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in AI_RELEVANCE_KEYWORDS) + r")",
    re.IGNORECASE,
)

_HN_POINTS_RE = re.compile(r"Points:\s*(\d+)", re.IGNORECASE)


def is_youtube_short(url: str, title: str, description: str) -> bool:
    u = (url or "").lower()
    if "/shorts/" in u:
        return True
    combined = f"{title} {description}".lower()
    return "#shorts" in combined or "#short" in combined


def is_ai_relevant(title: str, description: str, source_name: str) -> bool:
    if (source_name or "").strip().lower() not in MIXED_TOPIC_SOURCES:
        return True
    haystack = f"{title} {description}"
    return bool(_AI_WORD_RE.search(haystack))


def topic_relevance_score(title: str, description: str, tags: str, selected_topics: list[str]) -> int:
    if not selected_topics:
        return 0
    haystack = f"{title} {description} {tags}".lower()
    score = 0
    for topic in selected_topics:
        keywords = TOPIC_KEYWORDS.get(topic, ())
        if topic.lower() in (tags or "").lower():
            score += 3
        for kw in keywords:
            if kw in haystack:
                score += 1
    return score


_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_WP_FOOTER_RE = re.compile(r"\s*The post\s+.*?\s+appeared first on\s+.*$", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


def clean_html_text(raw: str | None, max_len: int = 800) -> str:
    if not raw:
        return ""
    text = _TAG_STRIP_RE.sub(" ", raw)
    text = html.unescape(text)
    text = _WP_FOOTER_RE.sub("", text)
    text = _WS_RE.sub(" ", text).strip()
    if len(text) > max_len:
        return text[: max_len - 1].rstrip() + "…"
    return text


def detect_tags(title: str, description: str, category: str) -> str:
    content_haystack = f"{title} {description}".lower()
    is_company_news = bool(_COMPANY_NEWS_RE.search(title or ""))
    matched: list[str] = []
    for tag, keywords in TOPIC_KEYWORDS.items():
        if tag == "Models" and is_company_news and not _NEW_MODEL_RE.search(title or ""):
            continue
        if any(kw in content_haystack for kw in keywords):
            matched.append(tag)
        if len(matched) >= 4:
            break
    if not matched:
        if is_company_news:
            matched.append("Company")
        elif category:
            matched.append(category)
    return ",".join(matched)


def extract_youtube_video_id(entry: dict) -> str | None:
    vid = entry.get("yt_videoid")
    if vid:
        return str(vid)
    link = entry.get("link", "")
    if link:
        parsed = urlparse(link)
        qs = parse_qs(parsed.query)
        if "v" in qs and qs["v"]:
            return qs["v"][0]
        if parsed.netloc.endswith("youtu.be") and parsed.path.strip("/"):
            return parsed.path.strip("/").split("/")[0]
    return None


def extract_thumbnail(entry: dict, source_type: str, video_id: str | None) -> str | None:
    thumbs = entry.get("media_thumbnail")
    if isinstance(thumbs, list) and thumbs:
        url = thumbs[0].get("url")
        if url:
            return str(url)
    media_content = entry.get("media_content")
    if isinstance(media_content, list):
        for item in media_content:
            if item.get("url") and str(item.get("medium", "")).startswith("image"):
                return str(item["url"])
    if source_type == "youtube" and video_id:
        return f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg"
    return None


def extract_hn_points(*texts: str | None) -> int | None:
    """Extract Hacker News points count ('Points: 142') from description/comments text."""
    for raw in texts:
        if not raw:
            continue
        match = _HN_POINTS_RE.search(raw)
        if match:
            try:
                return int(match.group(1))
            except ValueError:
                continue
    return None


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_date_string(raw_val: str) -> datetime | None:
    s = raw_val.strip()
    if not s:
        return None
    iso_candidate = f"{s[:-1]}+00:00" if s.endswith(("Z", "z")) else s
    try:
        return _ensure_utc(datetime.fromisoformat(iso_candidate))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(s)
        if dt is not None:
            return _ensure_utc(dt)
    except (TypeError, ValueError, IndexError):
        pass
    return None


def parse_published_datetime(
    entry: dict,
    now: datetime | None = None,
) -> tuple[datetime, bool]:
    """Parse entry publication timestamp. Returns (dt_utc, has_pubdate).

    Checks published_parsed, updated_parsed, and string fields published, updated,
    dc:date (and feedparser-normalized dc_date). When all date fields are missing or
    unparseable, returns (now - 36 hours, False) so undated items never look brand new.
    """
    for key in ("published_parsed", "updated_parsed"):
        parsed = entry.get(key)
        if parsed:
            try:
                ts = calendar.timegm(parsed)
                return datetime.fromtimestamp(ts, tz=timezone.utc), True
            except (TypeError, ValueError, OverflowError):
                pass

    for key in ("published", "updated", "dc:date", "dc_date"):
        raw_val = entry.get(key)
        if isinstance(raw_val, str) and raw_val.strip():
            dt = _parse_date_string(raw_val)
            if dt is not None:
                return dt, True

    ref_now = _ensure_utc(now) if now is not None else datetime.now(timezone.utc)
    return ref_now - timedelta(hours=36), False


def parse_feed_xml(
    xml_text: str,
    source: Source,
    now: datetime | None = None,
) -> list[dict]:
    parsed = feedparser.parse(xml_text)
    items: list[dict] = []
    item_type = "video" if source.source_type == "youtube" else "blog"

    for entry in parsed.entries[:25]:
        title = clean_html_text(entry.get("title"), max_len=480)
        url = str(entry.get("link") or "").strip()
        if not title or not url:
            continue

        video_id = extract_youtube_video_id(entry) if source.source_type == "youtube" else None
        external_id = (
            f"yt:{video_id}"
            if video_id
            else f"blog:{entry.get('id') or url}"
        )[:300]

        raw_desc = (
            entry.get("summary")
            or entry.get("description")
            or (entry.get("content")[0].get("value") if entry.get("content") else "")
        )
        cleaned_full = clean_html_text(raw_desc, max_len=3000)
        hn_points = extract_hn_points(raw_desc, cleaned_full, str(entry.get("comments") or ""))
        description = clean_html_text(raw_desc, max_len=1000)

        # Skip YouTube Shorts and off-topic non-AI items from mixed-topic channels/feeds
        if source.source_type == "youtube" and is_youtube_short(url, title, description):
            continue
        if not is_ai_relevant(title, description, source.name):
            continue

        thumbnail = extract_thumbnail(entry, source.source_type, video_id)
        author = clean_html_text(entry.get("author") or source.name, max_len=190)
        published_at, has_pubdate = parse_published_datetime(entry, now=now)
        tags = detect_tags(title, description, source.category)

        items.append(
            {
                "external_id": external_id,
                "item_type": item_type,
                "title": title,
                "url": url,
                "thumbnail_url": thumbnail,
                "author": author,
                "description": description,
                "tags": tags,
                "published_at": published_at,
                "has_pubdate": has_pubdate,
                "hn_points": hn_points,
            }
        )

    return items


def parse_hn_api(json_text: str, source: Source) -> list[dict]:
    """Parse a Hacker News search API response (hn.algolia.com) into the same shape as parse_feed_xml."""
    items: list[dict] = []
    for hit in json.loads(json_text)["hits"]:
        title = clean_html_text(hit.get("title"), max_len=480)
        if not title:
            continue
        # Same link, ID and text layout as the hnrss.org feed, so stories stored earlier are updated, not duplicated
        comments_url = f"https://news.ycombinator.com/item?id={hit['objectID']}"
        url = hit.get("url") or comments_url  # Ask HN posts have no external link
        points, comments = hit.get("points") or 0, hit.get("num_comments") or 0
        story_text = clean_html_text(hit.get("story_text"), max_len=700)
        description = (
            f"{story_text} Article URL: {url} Comments URL: {comments_url} Points: {points} # Comments: {comments}"
        ).strip()
        items.append(
            {
                "external_id": f"blog:{comments_url}",
                "item_type": "blog",
                "title": title,
                "url": url,
                "thumbnail_url": None,
                "author": clean_html_text(hit.get("author") or source.name, max_len=190),
                "description": description,
                "tags": detect_tags(title, story_text, source.category),
                "published_at": datetime.fromtimestamp(hit["created_at_i"], timezone.utc),
                "has_pubdate": True,
                "hn_points": points,
            }
        )
    return items


async def _fetch_single_source(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    source: Source,
) -> tuple[Source, list[dict] | None, str | None]:
    async with semaphore:
        try:
            resp = await client.get(source.feed_url, follow_redirects=True)
            resp.raise_for_status()
            parse = parse_hn_api if "hn.algolia.com/api/" in source.feed_url else parse_feed_xml
            parsed_items = parse(resp.text, source)
            return source, parsed_items, None
        except Exception as exc:
            return source, None, f"{source.name}: {str(exc) or type(exc).__name__}"


async def sync_feed_items(
    db: Session,
    source_type: str | None = None,
) -> SyncFetchStats:
    """Fetch latest RSS/Atom feeds for active sources and upsert items into Postgres."""
    settings = get_settings()
    query = db.query(Source).filter(Source.is_active.is_(True))
    if source_type in ("youtube", "blog"):
        query = query.filter(Source.source_type == source_type)
    sources = query.order_by(Source.rank.asc(), Source.id.asc()).all()

    if not sources:
        return SyncFetchStats(
            sources_checked=0,
            sources_succeeded=0,
            sources_failed=0,
            new_items=0,
            updated_items=0,
            pruned_items=0,
            errors=[],
            new_item_ids=[],
        )

    concurrency = 12 if settings.is_vercel else 8
    timeout_sec = 8.0 if settings.is_vercel else 15.0
    semaphore = asyncio.Semaphore(concurrency)
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/atom+xml,application/rss+xml,application/xml,text/xml",
    }
    async with httpx.AsyncClient(timeout=timeout_sec, headers=headers) as client:
        tasks = [_fetch_single_source(client, semaphore, src) for src in sources]
        results = await asyncio.gather(*tasks)

    now = datetime.now(timezone.utc)
    retention_cutoff = now - timedelta(days=settings.prune_retention_days)

    succeeded = 0
    failed = 0
    new_items = 0
    updated_items = 0
    errors: list[str] = []
    newly_created_items: list[FeedItem] = []
    pending_by_ext_id: dict[str, FeedItem] = {}

    for src, parsed_items, err in results:
        if err or parsed_items is None:
            failed += 1
            if err:
                errors.append(err)
            continue

        succeeded += 1
        src.last_synced_at = now

        for data in parsed_items:
            # Enforce HN points >= 100
            hn_points = data.get("hn_points")
            if src.source_kind == "hacker_news" and hn_points is not None and hn_points < 100:
                continue

            if data["published_at"] < retention_cutoff:
                continue

            ext_id = data["external_id"]
            existing = pending_by_ext_id.get(ext_id)
            if existing is None:
                existing = (
                    db.query(FeedItem)
                    .filter(FeedItem.external_id == ext_id)
                    .first()
                )

            if existing is not None:
                existing.title = data["title"]
                existing.description = data["description"] or existing.description
                existing.thumbnail_url = data["thumbnail_url"] or existing.thumbnail_url
                existing.tags = data["tags"] or existing.tags
                if hn_points is not None:
                    existing.hn_points = hn_points
                # Never overwrite published_at when entry lacks a pubDate
                if data["has_pubdate"]:
                    existing.published_at = data["published_at"]
                    existing.has_pubdate = True
                existing.fetched_at = now
                updated_items += 1
            else:
                item = FeedItem(
                    source_id=src.id,
                    external_id=ext_id,
                    item_type=data["item_type"],
                    title=data["title"],
                    url=data["url"],
                    thumbnail_url=data["thumbnail_url"],
                    author=data["author"],
                    description=data["description"],
                    tags=data["tags"],
                    has_pubdate=data["has_pubdate"],
                    hn_points=hn_points,
                    published_at=data["published_at"],
                    fetched_at=now,
                )
                db.add(item)
                pending_by_ext_id[ext_id] = item
                newly_created_items.append(item)
                new_items += 1

    db.commit()
    new_item_ids = [item.id for item in newly_created_items if item.id is not None]

    return SyncFetchStats(
        sources_checked=len(sources),
        sources_succeeded=succeeded,
        sources_failed=failed,
        new_items=new_items,
        updated_items=updated_items,
        pruned_items=0,
        errors=errors,
        new_item_ids=new_item_ids,
    )


def prune_old_items(
    db: Session,
    days: int = 90,
    keep_bookmarked: bool = True,
) -> int:
    """Prune feed_items and sync_runs older than `days`, plus rate_limits older than 24h."""
    now = datetime.now(timezone.utc)
    item_cutoff = now - timedelta(days=days)
    rate_limit_cutoff = now - timedelta(hours=24)
    sync_run_cutoff = now - timedelta(days=days)

    item_query = db.query(FeedItem).filter(FeedItem.published_at < item_cutoff)
    if keep_bookmarked:
        item_query = item_query.filter(FeedItem.is_bookmarked.is_(False))
    deleted_items = item_query.delete(synchronize_session=False)

    db.query(RateLimit).filter(RateLimit.window_start < rate_limit_cutoff).delete(
        synchronize_session=False
    )
    db.query(SyncRun).filter(SyncRun.started_at < sync_run_cutoff).delete(
        synchronize_session=False
    )
    db.commit()
    return int(deleted_items or 0)


async def sync_all_sources(
    db: Session,
    source_type: str | None = None,
    auto_summarize: bool | None = None,
) -> SyncResult:
    """Fetch latest RSS feeds, optionally summarize new items, and prune >90d rows."""
    settings = get_settings()
    fetch_stats = await sync_feed_items(db, source_type=source_type)

    should_summarize = (
        settings.auto_summarize_on_sync if auto_summarize is None else auto_summarize
    )
    summarized_count = 0
    if should_summarize and settings.has_llm_key and fetch_stats.new_item_ids:
        from app.services.summarizer import summarize_text

        target_ids = fetch_stats.new_item_ids[: settings.max_auto_summaries_per_sync]
        new_rows = db.query(FeedItem).filter(FeedItem.id.in_(target_ids)).all()
        for item in new_rows:
            summary, _ = await summarize_text(
                title=item.title,
                description=item.description or "",
                source_name=item.author or "",
                item_type=item.item_type,
            )
            if summary:
                item.ai_summary = summary
                summarized_count += 1
        if summarized_count:
            db.commit()

    pruned_count = prune_old_items(
        db,
        days=settings.prune_retention_days,
        keep_bookmarked=settings.prune_keep_bookmarked,
    )

    return SyncResult(
        sources_checked=fetch_stats.sources_checked,
        sources_succeeded=fetch_stats.sources_succeeded,
        sources_failed=fetch_stats.sources_failed,
        new_items=fetch_stats.new_items,
        updated_items=fetch_stats.updated_items,
        summarized_items=summarized_count,
        pruned_items=pruned_count,
        errors=fetch_stats.errors,
    )
