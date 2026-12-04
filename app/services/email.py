from datetime import datetime, timezone
import html
import logging
from typing import Any

import httpx

from app.config import get_settings
from app.models import DailyBrief
from app.schemas import DailyBriefResponse, EmailSendResult

logger = logging.getLogger(__name__)

BRIEF_SECTION_ORDER = ("Models", "Agents", "Engineering", "Research", "Systems")


def _safe_url(url: str | None) -> str:
    candidate = (url or "").strip()
    if candidate.startswith(("http://", "https://")):
        return candidate
    return "#"


def _extract_brief_payload(brief: DailyBrief | DailyBriefResponse) -> dict[str, Any]:
    if isinstance(brief, DailyBriefResponse):
        brief_date = brief.brief_date
        window_label = brief.window_label
        item_count = brief.item_count
        trending = [item.model_dump() for item in brief.trending]
        sections = {k: [item.model_dump() for item in v] for k, v in brief.sections.items()}
    else:
        brief_date = getattr(brief, "brief_date", None)
        window_label = getattr(brief, "window_label", "Last 24 hours")
        item_count = getattr(brief, "item_count", 0)
        sec_json = getattr(brief, "sections_json", None) or {}
        trending = list(sec_json.get("trending") or [])
        sections = dict(sec_json.get("sections") or {})

    date_str = brief_date.isoformat() if brief_date else datetime.now(timezone.utc).date().isoformat()
    return {
        "date_str": date_str,
        "window_label": window_label or "Last 24 hours",
        "item_count": item_count or 0,
        "trending": trending,
        "sections": sections,
    }


def _ordered_section_pairs(
    trending: list[dict[str, Any]],
    sections: dict[str, list[dict[str, Any]]],
) -> list[tuple[str, list[dict[str, Any]]]]:
    ordered: list[tuple[str, list[dict[str, Any]]]] = []
    if trending:
        ordered.append(("Trending (3+ sources)", trending))

    seen_keys: set[str] = set()
    for name in BRIEF_SECTION_ORDER:
        items = sections.get(name) or []
        if items:
            ordered.append((name, items))
        seen_keys.add(name)

    for name, items in sections.items():
        if name not in seen_keys and items:
            ordered.append((name, items))

    return ordered


def render_brief_email(
    brief: DailyBrief | DailyBriefResponse,
    app_url: str | None = None,
) -> tuple[str, str, str]:
    """Render (subject, html_body, text_body) for a stored or structured Daily Brief."""
    payload = _extract_brief_payload(brief)
    date_str = payload["date_str"]
    window_label = payload["window_label"]
    item_count = payload["item_count"]
    trending = payload["trending"]
    sections = payload["sections"]

    subject = f"YouTubeAI Daily Brief — {date_str} ({window_label})"
    ordered_sections = _ordered_section_pairs(trending, sections)

    base_url = _safe_url(app_url or get_settings().public_app_url)
    esc = html.escape

    html_sections: list[str] = []
    text_lines: list[str] = [
        f"YouTubeAI Daily Brief — {date_str}",
        f"Window: {window_label} | Items: {item_count}",
        "",
    ]

    if not ordered_sections:
        html_sections.append(
            "<p style='color:#64748b;font-size:14px;'>No matching AI updates found for this brief window.</p>"
        )
        text_lines.append("No matching AI updates found for this brief window.")
    else:
        for section_name, items in ordered_sections:
            text_lines.append(f"## {section_name}")
            item_cards: list[str] = []
            for item in items:
                title = str(item.get("title") or "Untitled")
                source_name = str(item.get("source_name") or "Source")
                what_changed = str(item.get("what_changed") or "").strip()
                why_it_matters = str(item.get("why_it_matters") or "").strip()
                raw_url = str(item.get("url") or "").strip()
                safe_href = _safe_url(raw_url)
                source_count = int(item.get("source_count") or 1)
                tag = str(item.get("tag") or "").strip()

                badge_parts = [esc(source_name)]
                if source_count >= 2:
                    badge_parts.append(f"{source_count} sources")
                if tag:
                    badge_parts.append(esc(tag))
                meta_text = " &middot; ".join(badge_parts)

                card_html = (
                    "<div style='margin:0 0 14px 0;padding:12px 14px;border:1px solid #e2e8f0;"
                    "border-radius:8px;background:#ffffff;'>"
                    f"<div style='font-size:15px;font-weight:600;margin-bottom:4px;'>"
                    f"<a href='{esc(safe_href, quote=True)}' style='color:#0f172a;text-decoration:none;'>"
                    f"{esc(title)}</a></div>"
                    f"<div style='font-size:12px;color:#475569;margin-bottom:6px;'>{meta_text}</div>"
                )
                if what_changed:
                    card_html += (
                        f"<div style='font-size:13px;color:#1e293b;margin-bottom:4px;'>"
                        f"<strong>What changed:</strong> {esc(what_changed)}</div>"
                    )
                if why_it_matters:
                    card_html += (
                        f"<div style='font-size:13px;color:#334155;margin-bottom:6px;'>"
                        f"<strong>Why it matters:</strong> {esc(why_it_matters)}</div>"
                    )
                card_html += (
                    f"<div style='font-size:12px;'>"
                    f"<a href='{esc(safe_href, quote=True)}' style='color:#2563eb;'>Source link</a></div>"
                    "</div>"
                )
                item_cards.append(card_html)

                text_meta = f"{source_name}" + (f" ({source_count} sources)" if source_count >= 2 else "")
                text_lines.append(f"- {title} [{text_meta}]")
                if what_changed:
                    text_lines.append(f"  What changed: {what_changed}")
                if why_it_matters:
                    text_lines.append(f"  Why it matters: {why_it_matters}")
                text_lines.append(f"  Source: {raw_url or safe_href}")
            text_lines.append("")

            html_sections.append(
                "<div style='margin-bottom:22px;'>"
                f"<h2 style='font-size:16px;font-weight:700;color:#0f172a;margin:0 0 10px 0;"
                f"border-bottom:1px solid #e2e8f0;padding-bottom:6px;'>{esc(section_name)}</h2>"
                + "".join(item_cards)
                + "</div>"
            )

    footer_html = ""
    if base_url != "#":
        footer_html = (
            f"<p style='margin-top:24px;font-size:12px;color:#64748b;'>"
            f"Open full feed: <a href='{esc(base_url, quote=True)}' style='color:#2563eb;'>{esc(base_url)}</a></p>"
        )
        text_lines.append(f"Open full feed: {base_url}")

    html_body = (
        "<!DOCTYPE html>"
        "<html lang='en'>"
        "<body style='margin:0;padding:24px;background:#f8fafc;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;color:#0f172a;'>"
        "<div style='max-width:680px;margin:0 auto;background:#ffffff;padding:24px;border-radius:10px;border:1px solid #e2e8f0;'>"
        f"<h1 style='font-size:20px;margin:0 0 6px 0;color:#0f172a;'>YouTubeAI Daily Brief &mdash; {esc(date_str)}</h1>"
        f"<p style='font-size:13px;color:#475569;margin:0 0 20px 0;'>"
        f"Window: {esc(window_label)} &middot; Items: {item_count}</p>"
        + "".join(html_sections)
        + footer_html
        + "</div></body></html>"
    )
    text_body = "\n".join(text_lines).strip()
    return subject, html_body, text_body


async def send_daily_brief_email(
    brief: DailyBrief | DailyBriefResponse,
    settings_obj=None,
) -> EmailSendResult:
    """Send the Daily Brief email via Resend REST API without raising on missing config or failure."""
    cfg = settings_obj or get_settings()
    recipients = [addr.strip() for addr in (cfg.email_to or "").split(",") if addr.strip()]
    api_key = (cfg.resend_api_key or "").strip()
    email_from = (cfg.email_from or "").strip()

    if not api_key or not email_from or not recipients:
        return EmailSendResult(
            sent=False,
            provider="resend",
            recipients=recipients,
            detail="Resend email not configured; skipped",
        )

    subject, html_body, text_body = render_brief_email(
        brief, app_url=getattr(cfg, "public_app_url", None)
    )

    payload = {
        "from": email_from,
        "to": recipients,
        "subject": subject,
        "html": html_body,
        "text": text_body,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                "https://api.resend.com/emails",
                headers=headers,
                json=payload,
            )
        if 200 <= resp.status_code < 300:
            message_id: str | None = None
            try:
                body = resp.json()
                if isinstance(body, dict) and body.get("id"):
                    message_id = str(body["id"])
            except Exception:
                pass
            return EmailSendResult(
                sent=True,
                provider="resend",
                recipients=recipients,
                message_id=message_id,
                detail="Sent",
            )

        error_detail = f"Resend API returned HTTP {resp.status_code}: {resp.text[:300]}"
        logger.warning(error_detail)
        return EmailSendResult(
            sent=False,
            provider="resend",
            recipients=recipients,
            detail=error_detail,
        )
    except Exception as exc:
        logger.warning("Resend email delivery failed: %s", exc)
        return EmailSendResult(
            sent=False,
            provider="resend",
            recipients=recipients,
            detail=f"Resend request failed: {exc}",
        )
