import pytest
from sqlalchemy import text

from app.database import engine
from app.jobs import migrate


def test_missing_columns_reports_a_model_column_the_database_lacks(pg_session):
    with engine.connect() as conn:
        assert migrate.missing_columns(conn) == []
        conn.execute(text("ALTER TABLE feed_items DROP COLUMN dev_brief"))
        assert migrate.missing_columns(conn) == ["feed_items.dev_brief"]
        conn.rollback()


@pytest.mark.parametrize("vercel_env, updates", [("preview", False), ("production", True)])
def test_only_production_builds_update_the_database(monkeypatch, pg_session, vercel_env, updates):
    calls = []
    monkeypatch.setattr("app.database.init_db", lambda: calls.append(1))
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setenv("VERCEL_ENV", vercel_env)
    migrate.main()
    assert bool(calls) is updates


def test_build_fails_when_a_column_is_missing(monkeypatch, pg_session):
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.setattr(migrate, "missing_columns", lambda conn: ["feed_items.new_thing"])
    with pytest.raises(SystemExit, match="feed_items.new_thing"):
        migrate.main()
