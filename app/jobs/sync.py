import argparse
import asyncio
import json
import logging
import sys
from typing import Any

from app.config import get_settings
from app.database import SessionLocal, init_db
from app.models import DailyBrief
from app.seed import seed_default_sources
from app.services.brief import get_stored_daily_brief
from app.services.email import send_daily_brief_email
from app.services.pipeline import run_full_sync

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.jobs.sync",
        description="Run the full YouTubeAI feed sync pipeline and optional Daily Brief email.",
    )
    parser.add_argument(
        "--send-email",
        action="store_true",
        help="Send the Daily Brief email via Resend after syncing.",
    )
    parser.add_argument(
        "--source-type",
        choices=["youtube", "blog"],
        default=None,
        help="Optionally restrict sync to a single source_type (youtube or blog).",
    )
    return parser


async def execute_sync_job(
    send_email: bool = False,
    source_type: str | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    init_db()

    db = SessionLocal()
    try:
        seeded_count = seed_default_sources(db)
        sync_result = await run_full_sync(
            db,
            source_type=source_type,
            max_short_summaries=settings.cli_max_short_summaries_per_sync,
            max_embeddings=settings.cli_max_embeddings_per_sync,
        )

        payload: dict[str, Any] = {
            "seeded_sources": seeded_count,
            "sync": sync_result.model_dump(mode="json"),
        }

        if send_email:
            latest_brief = (
                db.query(DailyBrief)
                .order_by(DailyBrief.brief_date.desc(), DailyBrief.updated_at.desc())
                .first()
            )
            brief_obj = (
                latest_brief
                if latest_brief is not None
                else get_stored_daily_brief(db)
            )
            email_result = await send_daily_brief_email(brief_obj, settings_obj=settings)
            payload["email"] = email_result.model_dump(mode="json")

        return payload
    finally:
        db.close()


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        result = asyncio.run(
            execute_sync_job(
                send_email=bool(args.send_email),
                source_type=args.source_type,
            )
        )
        print(json.dumps(result, indent=2))
        return 0
    except Exception as exc:
        logger.exception("Sync job failed")
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
