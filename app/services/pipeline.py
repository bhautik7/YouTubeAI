import logging
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import FeedItem, SyncRun
from app.schemas import SyncResult
from app.services.brief import generate_and_store_daily_brief
from app.services.embeddings import backfill_missing_embeddings
from app.services.fetcher import prune_old_items, sync_feed_items
from app.services.ranking import rebuild_ranked_feed_cache
from app.services.summarizer import backfill_missing_short_summaries, summarize_text

logger = logging.getLogger(__name__)


async def run_full_sync(
    db: Session,
    source_type: str | None = None,
    auto_summarize: bool | None = None,
    max_short_summaries: int | None = None,
    max_embeddings: int | None = None,
    generate_brief: bool = True,
) -> SyncResult:
    """Orchestrate full feed sync: fetch, prune, short summaries, embeddings, ranking cache, and Daily Brief."""
    settings = get_settings()
    started_at = datetime.now(timezone.utc)

    sync_run = SyncRun(
        started_at=started_at,
        status="running",
        sources_checked=0,
        new_items=0,
        pruned_items=0,
        errors=[],
    )
    db.add(sync_run)
    db.commit()
    db.refresh(sync_run)

    errors: list[str] = []
    sources_checked = 0
    sources_succeeded = 0
    sources_failed = 0
    new_items = 0
    updated_items = 0
    pruned_items = 0
    summarized_items = 0
    short_summarized_items = 0
    embedded_items = 0
    ranked_items = 0
    brief_generated = False

    try:
        fetch_stats = await sync_feed_items(db, source_type=source_type)
        sources_checked = fetch_stats.sources_checked
        sources_succeeded = fetch_stats.sources_succeeded
        sources_failed = fetch_stats.sources_failed
        new_items = fetch_stats.new_items
        updated_items = fetch_stats.updated_items
        errors.extend(fetch_stats.errors)

        pruned_items = prune_old_items(
            db,
            days=settings.prune_retention_days,
            keep_bookmarked=settings.prune_keep_bookmarked,
        )

        # Optional legacy 10-sentence ai_summary backfill when explicitly enabled
        should_legacy_summarize = (
            settings.auto_summarize_on_sync if auto_summarize is None else auto_summarize
        )
        if should_legacy_summarize and settings.has_llm_key and fetch_stats.new_item_ids:
            try:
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
                        summarized_items += 1
                if summarized_items:
                    db.commit()
            except Exception as exc:
                db.rollback()
                logger.warning("Legacy ai_summary backfill failed: %s", exc)
                errors.append(f"legacy_summarize: {exc}")

        short_limit = (
            settings.max_auto_short_summaries_per_sync
            if max_short_summaries is None
            else max_short_summaries
        )
        if short_limit > 0:
            try:
                short_summarized_items = await backfill_missing_short_summaries(
                    db,
                    limit=short_limit,
                )
            except Exception as exc:
                db.rollback()
                logger.warning("Short summary backfill failed: %s", exc)
                errors.append(f"short_summary: {exc}")

        embed_limit = (
            settings.max_embeddings_per_sync
            if max_embeddings is None
            else max_embeddings
        )
        if embed_limit > 0:
            try:
                embedded_items = await backfill_missing_embeddings(db, limit=embed_limit)
            except Exception as exc:
                db.rollback()
                logger.warning("Embedding backfill failed: %s", exc)
                errors.append(f"embeddings: {exc}")

        try:
            ranked_items = rebuild_ranked_feed_cache(db)
        except Exception as exc:
            db.rollback()
            logger.warning("Ranked feed cache rebuild failed: %s", exc)
            errors.append(f"ranking: {exc}")

        if generate_brief:
            try:
                await generate_and_store_daily_brief(db)
                brief_generated = True
            except Exception as exc:
                db.rollback()
                logger.warning("Daily brief generation failed: %s", exc)
                errors.append(f"daily_brief: {exc}")

        sync_run_row = db.query(SyncRun).filter(SyncRun.id == sync_run.id).first()
        if sync_run_row is not None:
            sync_run_row.finished_at = datetime.now(timezone.utc)
            sync_run_row.status = "partial_error" if errors else "success"
            sync_run_row.sources_checked = sources_checked
            sync_run_row.new_items = new_items
            sync_run_row.pruned_items = pruned_items
            sync_run_row.errors = errors
            db.commit()

        return SyncResult(
            sources_checked=sources_checked,
            sources_succeeded=sources_succeeded,
            sources_failed=sources_failed,
            new_items=new_items,
            updated_items=updated_items,
            summarized_items=summarized_items,
            errors=errors,
            short_summarized_items=short_summarized_items,
            embedded_items=embedded_items,
            pruned_items=pruned_items,
            ranked_items=ranked_items,
            brief_generated=brief_generated,
        )
    except Exception as exc:
        db.rollback()
        errors.append(f"fatal: {exc}")
        try:
            sync_run_row = db.query(SyncRun).filter(SyncRun.id == sync_run.id).first()
            if sync_run_row is not None:
                sync_run_row.finished_at = datetime.now(timezone.utc)
                sync_run_row.status = "failed"
                sync_run_row.sources_checked = sources_checked
                sync_run_row.new_items = new_items
                sync_run_row.pruned_items = pruned_items
                sync_run_row.errors = errors
                db.commit()
        except Exception:
            db.rollback()
        raise
