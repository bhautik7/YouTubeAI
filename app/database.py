from collections.abc import Generator
from sqlalchemy import Connection, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import NullPool

from app.config import get_settings


class Base(DeclarativeBase):
    pass


def _build_engine(database_url: str, is_vercel: bool = False):
    if is_vercel:
        return create_engine(database_url, poolclass=NullPool)
    return create_engine(
        database_url,
        pool_pre_ping=True,
        pool_recycle=300,
    )


settings = get_settings()
engine = _build_engine(settings.normalized_database_url, is_vercel=settings.is_vercel)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db() -> None:
    from app import models  # noqa: F401

    with engine.begin() as conn:
        # Give up instead of queueing behind a long transaction, which would block every reader too.
        conn.execute(text("SET LOCAL lock_timeout = '30s'"))
        conn.execute(text("SELECT pg_advisory_xact_lock(78421001)"))
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        Base.metadata.create_all(bind=conn)
        _ensure_pg_schema(conn)


def _ensure_pg_schema(conn: Connection) -> None:
    """Idempotently add Postgres + pgvector columns, generated tsvector, and indexes."""
    statements = [
        "ALTER TABLE sources ADD COLUMN IF NOT EXISTS source_kind VARCHAR(30) NOT NULL DEFAULT 'blog'",
        "ALTER TABLE feed_items ADD COLUMN IF NOT EXISTS short_summary TEXT",
        "ALTER TABLE feed_items ADD COLUMN IF NOT EXISTS dev_brief JSONB",
        "ALTER TABLE feed_items ADD COLUMN IF NOT EXISTS has_pubdate BOOLEAN NOT NULL DEFAULT TRUE",
        "ALTER TABLE feed_items ADD COLUMN IF NOT EXISTS hn_points INTEGER",
        "ALTER TABLE feed_items ADD COLUMN IF NOT EXISTS embedding vector(768)",
    ]
    for stmt in statements:
        conn.execute(text(stmt))

    has_search_tsv = conn.execute(
        text(
            """
            SELECT 1
            FROM information_schema.columns
            WHERE table_schema = current_schema()
              AND table_name = 'feed_items'
              AND column_name = 'search_tsv'
            """
        )
    ).scalar()

    if not has_search_tsv:
        conn.execute(
            text(
                """
                ALTER TABLE feed_items
                ADD COLUMN search_tsv tsvector GENERATED ALWAYS AS (
                  setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
                  setweight(to_tsvector('english', coalesce(short_summary, '')), 'B') ||
                  setweight(to_tsvector('english', coalesce(description, '')), 'C') ||
                  setweight(to_tsvector('english', coalesce(tags, '')), 'D')
                ) STORED
                """
            )
        )

    index_statements = [
        "CREATE INDEX IF NOT EXISTS ix_feed_items_embedding_hnsw ON feed_items USING hnsw (embedding vector_cosine_ops)",
        "CREATE INDEX IF NOT EXISTS ix_feed_items_search_tsv_gin ON feed_items USING gin (search_tsv)",
        "CREATE INDEX IF NOT EXISTS ix_feed_items_source_published ON feed_items (source_id, published_at DESC)",
        "CREATE INDEX IF NOT EXISTS ix_sources_source_kind ON sources (source_kind)",
        "CREATE INDEX IF NOT EXISTS ix_rate_limits_window_start ON rate_limits (window_start)",
    ]
    for stmt in index_statements:
        conn.execute(text(stmt))


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
