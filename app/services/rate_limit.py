from datetime import datetime, timedelta, timezone

from fastapi import Request
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import RateLimit


def extract_client_ip(request: Request) -> str:
    """Extract client IP, preferring trusted edge headers over spoofable X-Forwarded-For."""
    # Vercel's edge sets x-vercel-forwarded-for and x-real-ip and strips client-supplied copies.
    vercel_ip = request.headers.get("x-vercel-forwarded-for", "")
    if vercel_ip:
        for part in vercel_ip.split(","):
            candidate = part.strip()
            if candidate:
                return candidate[:64]

    real_ip = request.headers.get("x-real-ip", "").strip()
    if real_ip:
        return real_ip[:64]

    forwarded_for = request.headers.get("x-forwarded-for", "")
    if forwarded_for:
        for part in forwarded_for.split(","):
            candidate = part.strip()
            if candidate:
                return candidate[:64]

    if request.client and request.client.host:
        host = request.client.host.strip()
        if host:
            return host[:64]

    return "unknown"


def check_and_increment_rate_limit(
    db: Session,
    ip_address: str,
    endpoint: str = "ask",
    limit: int | None = None,
    now: datetime | None = None,
) -> tuple[bool, int, int]:
    """Atomically increment per-IP hourly counter in Postgres and return (allowed, count, retry_after)."""
    settings = get_settings()
    effective_limit = limit if limit is not None else settings.ask_rate_limit_per_hour

    current_time = now if now is not None else datetime.now(timezone.utc)
    if current_time.tzinfo is None:
        now_utc = current_time.replace(tzinfo=timezone.utc)
    else:
        now_utc = current_time.astimezone(timezone.utc)

    window_start = now_utc.replace(minute=0, second=0, microsecond=0)
    next_hour = window_start + timedelta(hours=1)

    normalized_ip = (ip_address or "unknown").strip()[:64] or "unknown"
    normalized_endpoint = (endpoint or "ask").strip()[:100] or "ask"

    stmt = (
        pg_insert(RateLimit)
        .values(
            ip_address=normalized_ip,
            endpoint=normalized_endpoint,
            window_start=window_start,
            request_count=1,
        )
        .on_conflict_do_update(
            index_elements=["ip_address", "endpoint", "window_start"],
            set_={"request_count": RateLimit.request_count + 1},
        )
        .returning(RateLimit.request_count)
    )

    current_count = int(db.execute(stmt).scalar_one())
    db.commit()

    allowed = current_count <= effective_limit
    retry_after_seconds = max(1, int((next_hour - now_utc).total_seconds()))
    return allowed, current_count, retry_after_seconds
