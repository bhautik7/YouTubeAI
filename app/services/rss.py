import re
from datetime import datetime, timezone
from email.utils import format_datetime
from xml.sax.saxutils import escape

from app.models import FeedItem

_INVALID_XML_CTRL_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff\ufffe\uffff]"
)


def _clean_xml_text(value: str | None) -> str:
    if not value:
        return ""
    return _INVALID_XML_CTRL_RE.sub("", value)


def _escape_text(value: str | None) -> str:
    return escape(_clean_xml_text(value))


def _escape_attr(value: str | None) -> str:
    return escape(_clean_xml_text(value), {'"': "&quot;", "'": "&apos;"})


def _ensure_utc(dt: datetime | None) -> datetime:
    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def render_rss_feed(items: list[FeedItem], base_url: str) -> str:
    """Render FeedItem rows as a valid RSS 2.0 XML document."""
    clean_base = (base_url or "http://localhost:8000").strip().rstrip("/") or "http://localhost:8000"
    self_url = f"{clean_base}/feed.xml"

    if items:
        last_build_dt = max(_ensure_utc(item.published_at) for item in items)
    else:
        last_build_dt = datetime.now(timezone.utc)

    lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">',
        "  <channel>",
        "    <title>YouTubeAI — Curated AI Feed</title>",
        f"    <link>{_escape_text(clean_base)}</link>",
        "    <description>Curated AI videos, engineering blogs, research papers, GitHub releases, and Hacker News discussions.</description>",
        "    <language>en-us</language>",
        f'    <atom:link href="{_escape_attr(self_url)}" rel="self" type="application/rss+xml"/>',
        f"    <lastBuildDate>{format_datetime(last_build_dt)}</lastBuildDate>",
    ]

    for item in items:
        title = (item.title or "").strip() or "Untitled"
        link = (item.url or "").strip() or clean_base
        guid_value = (item.external_id or item.url or str(item.id)).strip()
        pub_dt = _ensure_utc(item.published_at)
        description = (item.short_summary or item.description or title).strip()

        raw_tags = [t.strip() for t in (item.tags or "").split(",") if t.strip()]
        if not raw_tags and getattr(item, "source", None) is not None:
            src_cat = (getattr(item.source, "category", None) or "").strip()
            if src_cat:
                raw_tags = [src_cat]

        lines.extend(
            [
                "    <item>",
                f"      <title>{_escape_text(title)}</title>",
                f"      <link>{_escape_text(link)}</link>",
                f'      <guid isPermaLink="false">{_escape_text(guid_value)}</guid>',
                f"      <pubDate>{format_datetime(pub_dt)}</pubDate>",
                f"      <description>{_escape_text(description)}</description>",
            ]
        )
        for tag in raw_tags:
            lines.append(f"      <category>{_escape_text(tag)}</category>")
        lines.append("    </item>")

    lines.extend(
        [
            "  </channel>",
            "</rss>",
        ]
    )
    return "\n".join(lines) + "\n"
