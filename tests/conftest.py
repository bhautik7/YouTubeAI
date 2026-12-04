import os
import sys
import types
from urllib.parse import urlparse, urlunparse

import pytest
from sqlalchemy import text
from sqlalchemy.types import UserDefinedType

DEFAULT_TEST_DATABASE_URL = "postgresql://postgres:postgres@localhost:5433/youtubeai_test"

# Configure dedicated test database BEFORE importing app.config / app.database / app.main
_test_db_url = (os.environ.get("TEST_DATABASE_URL") or DEFAULT_TEST_DATABASE_URL).strip()
os.environ["TEST_DATABASE_URL"] = _test_db_url
os.environ["DATABASE_URL"] = _test_db_url
os.environ["AUTO_SYNC_ON_STARTUP"] = "false"
os.environ["SYNC_INTERVAL_MINUTES"] = "0"
os.environ["LLM_PROVIDER"] = "none"
os.environ["GEMINI_API_KEY"] = ""
os.environ["OPENAI_API_KEY"] = ""
os.environ["GROQ_API_KEY"] = ""
os.environ["RESEND_API_KEY"] = ""
os.environ["SYNC_SECRET"] = ""
os.environ["CRON_SECRET"] = ""
os.environ["ASK_RATE_LIMIT_PER_HOUR"] = "10"

# Install a minimal Vector stub ONLY if pgvector is not installed in the current venv,
# so pure-Python unit tests can run while Postgres integration tests still check real pgvector and skip.
try:
    import pgvector  # noqa: F401
    from pgvector.sqlalchemy import Vector  # noqa: F401

    HAS_REAL_PGVECTOR = True
except ImportError:
    HAS_REAL_PGVECTOR = False

    class _VectorComparator(UserDefinedType.Comparator):
        def cosine_distance(self, other):
            return self.op("<=>")(other)

    class _StubVector(UserDefinedType):
        cache_ok = True
        comparator_factory = _VectorComparator

        def __init__(self, dim: int | None = None):
            self.dim = dim

        def get_col_spec(self, **kw) -> str:
            return f"vector({self.dim})" if self.dim else "vector"

    _pgv_mod = types.ModuleType("pgvector")
    _pgv_sa_mod = types.ModuleType("pgvector.sqlalchemy")
    _pgv_sa_mod.Vector = _StubVector
    _pgv_mod.sqlalchemy = _pgv_sa_mod
    sys.modules["pgvector"] = _pgv_mod
    sys.modules["pgvector.sqlalchemy"] = _pgv_sa_mod

from app.config import get_settings  # noqa: E402

get_settings.cache_clear()

from app.database import SessionLocal, get_db, init_db  # noqa: E402
from app.main import app  # noqa: E402
from app.seed import seed_default_sources  # noqa: E402

_PG_CHECK_CACHE: tuple[bool, str] | None = None

_TRUNCATE_SQL = text(
    "TRUNCATE TABLE ranked_feed_cache, daily_briefs, rate_limits, sync_runs, feed_items, sources "
    "RESTART IDENTITY CASCADE"
)


def _to_psycopg_dsn(url: str) -> str:
    if url.startswith("postgresql+psycopg://"):
        return "postgresql://" + url[len("postgresql+psycopg://") :]
    if url.startswith("postgres://"):
        return "postgresql://" + url[len("postgres://") :]
    return url


def _ensure_postgres_test_db() -> tuple[bool, str]:
    """Ensure pgvector package + live Postgres + youtubeai_test DB + schema are ready."""
    global _PG_CHECK_CACHE
    if _PG_CHECK_CACHE is not None:
        return _PG_CHECK_CACHE

    if not HAS_REAL_PGVECTOR:
        _PG_CHECK_CACHE = (
            False,
            "pgvector Python package is not installed; skipping Postgres integration test.",
        )
        return _PG_CHECK_CACHE

    try:
        import psycopg
        from psycopg import sql
    except ImportError as exc:
        _PG_CHECK_CACHE = (False, f"psycopg unavailable: {exc}")
        return _PG_CHECK_CACHE

    dsn = _to_psycopg_dsn(_test_db_url)
    parsed = urlparse(dsn)
    db_name = (parsed.path or "").lstrip("/") or "youtubeai_test"
    if db_name == "youtubeai":
        _PG_CHECK_CACHE = (
            False,
            "Refusing to run tests against development database 'youtubeai'; use 'youtubeai_test'.",
        )
        return _PG_CHECK_CACHE

    try:
        try:
            with psycopg.connect(dsn, connect_timeout=3) as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
        except (psycopg.errors.InvalidCatalogName, psycopg.OperationalError) as exc:
            if isinstance(exc, psycopg.OperationalError) and "does not exist" not in str(exc):
                raise
            maint_dsn = urlunparse(parsed._replace(path="/postgres"))
            with psycopg.connect(maint_dsn, autocommit=True, connect_timeout=3) as admin_conn:
                with admin_conn.cursor() as cur:
                    cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (db_name,))
                    if cur.fetchone() is None:
                        cur.execute(
                            sql.SQL("CREATE DATABASE {}").format(sql.Identifier(db_name))
                        )

        init_db()
        _PG_CHECK_CACHE = (True, "")
        return _PG_CHECK_CACHE
    except Exception as exc:
        _PG_CHECK_CACHE = (
            False,
            f"PostgreSQL + pgvector test database unavailable ({dsn}): {exc}",
        )
        return _PG_CHECK_CACHE


@pytest.fixture()
def pg_session():
    """Provide an isolated Postgres session on youtubeai_test, skipping honestly if unreachable."""
    available, reason = _ensure_postgres_test_db()
    if not available:
        pytest.skip(reason)

    db = SessionLocal()
    try:
        db.execute(_TRUNCATE_SQL)
        db.commit()
        yield db
    finally:
        db.rollback()
        try:
            db.execute(_TRUNCATE_SQL)
            db.commit()
        except Exception:
            db.rollback()
        finally:
            db.close()


@pytest.fixture()
def seeded_pg_session(pg_session):
    """Postgres session pre-seeded with default AI sources."""
    seed_default_sources(pg_session)
    return pg_session


@pytest.fixture()
def client(seeded_pg_session):
    """FastAPI TestClient backed by the isolated youtubeai_test Postgres session."""
    from fastapi.testclient import TestClient

    def _override_get_db():
        try:
            yield seeded_pg_session
        finally:
            pass

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
