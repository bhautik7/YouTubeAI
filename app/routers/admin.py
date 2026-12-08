"""Admin, cron sync/email, and source management routes."""

import os

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import DailyBrief, Source
from app.routers.deps import (
    validate_public_http_url,
    verify_admin_access,
    verify_cron_secret,
)
from app.schemas import (
    EmailSendResult,
    SourceCreate,
    SourceOut,
    SourceUpdate,
    SyncResult,
)
from app.seed import (
    YOUTUBE_CHANNEL_TEMPLATE,
    YOUTUBE_RSS_TEMPLATE,
    infer_source_kind,
)
from app.services.brief import get_stored_daily_brief

router = APIRouter()


@router.post("/api/sync", response_model=SyncResult)
async def trigger_sync(
    request: Request,
    source_type: str | None = Query(default=None, pattern="^(youtube|blog)$"),
    auto_summarize: bool | None = Query(default=None),
    quick: bool | None = Query(default=None),
    db: Session = Depends(get_db),
):
    import app.main as main_mod

    verify_admin_access(request)
    use_quick = (os.getenv("VERCEL") == "1") if quick is None else quick
    if use_quick:
        return await main_mod.run_full_sync(
            db,
            source_type=source_type,
            auto_summarize=False,
            max_short_summaries=0,
            max_embeddings=0,
            generate_brief=False,
        )
    return await main_mod.run_full_sync(
        db,
        source_type=source_type,
        auto_summarize=auto_summarize,
    )


@router.api_route("/api/cron/sync", methods=["GET", "POST"], response_model=SyncResult)
async def cron_sync(
    request: Request,
    source_type: str | None = Query(default=None, pattern="^(youtube|blog)$"),
    db: Session = Depends(get_db),
):
    """Protected endpoint for GitHub Actions or Vercel Cron."""
    import app.main as main_mod

    verify_cron_secret(request)
    return await main_mod.run_full_sync(db, source_type=source_type, auto_summarize=False)


@router.post("/api/cron/email", response_model=EmailSendResult)
async def cron_email(
    request: Request,
    db: Session = Depends(get_db),
):
    """Protected endpoint to send the stored Daily Brief email via Resend."""
    import app.main as main_mod

    verify_cron_secret(request)
    latest_brief = (
        db.query(DailyBrief)
        .order_by(DailyBrief.brief_date.desc(), DailyBrief.updated_at.desc())
        .first()
    )
    brief_obj = latest_brief if latest_brief is not None else get_stored_daily_brief(db)
    return await main_mod.send_daily_brief_email(brief_obj)


@router.get("/api/sources", response_model=list[SourceOut])
def list_sources(
    source_type: str | None = Query(default=None, pattern="^(youtube|blog)$"),
    db: Session = Depends(get_db),
):
    query = db.query(Source)
    if source_type:
        query = query.filter(Source.source_type == source_type)
    return query.order_by(Source.source_type.desc(), Source.rank.asc(), Source.name.asc()).all()


@router.post("/api/sources", response_model=SourceOut, status_code=201)
def create_source(
    request: Request,
    payload: SourceCreate,
    db: Session = Depends(get_db),
):
    verify_admin_access(request)
    feed_url = (payload.feed_url or "").strip()
    site_url = (payload.site_url or "").strip() or None
    channel_id = (payload.channel_id or "").strip() or None

    if payload.source_type == "youtube":
        if not feed_url:
            if not channel_id:
                raise HTTPException(
                    status_code=400,
                    detail="Provide either channel_id (UC...) or feed_url for a YouTube channel.",
                )
            feed_url = YOUTUBE_RSS_TEMPLATE.format(channel_id=channel_id)
        if not site_url and channel_id:
            site_url = YOUTUBE_CHANNEL_TEMPLATE.format(channel_id=channel_id)
    elif not feed_url:
        raise HTTPException(
            status_code=400,
            detail="feed_url is required for blog sources.",
        )

    feed_url = validate_public_http_url(feed_url, "feed_url")
    if site_url:
        site_url = validate_public_http_url(site_url, "site_url")

    existing = db.query(Source).filter(Source.feed_url == feed_url).first()
    if existing:
        raise HTTPException(status_code=409, detail="A source with this feed_url already exists.")

    source_kind = (
        payload.source_kind.strip()
        if payload.source_kind and payload.source_kind.strip()
        else infer_source_kind(feed_url, payload.source_type)
    )

    src = Source(
        name=payload.name.strip(),
        source_type=payload.source_type,
        source_kind=source_kind,
        category=payload.category.strip() or "AI & ML",
        channel_id=channel_id,
        feed_url=feed_url,
        site_url=site_url,
        rank=payload.rank,
        is_active=payload.is_active,
    )
    db.add(src)
    db.commit()
    db.refresh(src)
    return src


@router.patch("/api/sources/{source_id}", response_model=SourceOut)
def update_source(
    request: Request,
    source_id: int,
    payload: SourceUpdate,
    db: Session = Depends(get_db),
):
    verify_admin_access(request)
    src = db.query(Source).filter(Source.id == source_id).first()
    if not src:
        raise HTTPException(status_code=404, detail="Source not found")

    if payload.name is not None:
        src.name = payload.name.strip()
    if payload.category is not None:
        src.category = payload.category.strip()
    if payload.rank is not None:
        src.rank = payload.rank
    if payload.is_active is not None:
        src.is_active = payload.is_active

    db.commit()
    db.refresh(src)
    return src


@router.delete("/api/sources/{source_id}", status_code=204)
def delete_source(
    request: Request,
    source_id: int,
    db: Session = Depends(get_db),
):
    verify_admin_access(request)
    src = db.query(Source).filter(Source.id == source_id).first()
    if not src:
        raise HTTPException(status_code=404, detail="Source not found")
    db.delete(src)
    db.commit()
    return None
