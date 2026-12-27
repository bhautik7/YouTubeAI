"""FastAPI application factory, lifecycle management, and router registration."""

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func

from app.config import get_settings
from app.database import SessionLocal, init_db
from app.models import FeedItem, SyncRun
from app.routers import admin, feed, pages
from app.routers.deps import verify_cron_secret as _verify_cron_secret  # noqa: F401
from app.seed import seed_default_sources
from app.services.email import send_daily_brief_email  # noqa: F401
from app.services.pipeline import run_full_sync

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
scheduler = None


async def _scheduled_sync_job() -> None:
    db = SessionLocal()
    try:
        await run_full_sync(db)
    except Exception:
        logger.exception("Scheduled sync job failed")
    finally:
        db.close()


def _next_sync_at(last_sync: datetime | None, now: datetime, interval: timedelta) -> datetime:
    """Count from the last sync, not from this start, so restarts can't leave the feed stale."""
    return max(now, last_sync + interval) if last_sync else now + interval


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    item_count = 0
    last_sync = None

    # Skip schema DDL and seeding on Vercel cold starts; GitHub Actions sync manages schema.
    if not (settings.is_vercel and settings.skip_startup_ddl_on_vercel):
        init_db()
        db = SessionLocal()
        try:
            seed_default_sources(db)
            item_count = db.query(func.count(FeedItem.id)).scalar() or 0
            last_sync = db.query(func.max(SyncRun.finished_at)).scalar()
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
            next_run_time=_next_sync_at(
                last_sync if settings.auto_sync_on_startup and item_count else None,
                datetime.now(timezone.utc),
                timedelta(minutes=settings.sync_interval_minutes),
            ),
            misfire_grace_time=None,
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

app.add_middleware(GZipMiddleware, minimum_size=1000)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
app.include_router(pages.router)
app.include_router(feed.router)
app.include_router(admin.router)
