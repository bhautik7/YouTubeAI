"""Update the production database schema before a Vercel deployment goes live.

Vercel runs this as the build command (see vercel.json). A non-zero exit fails the build, so the
previous version keeps serving instead of new code running against an old database.
"""
import os

from sqlalchemy import Connection, inspect


def missing_columns(conn: Connection) -> list[str]:
    """Columns the models use that the database lacks (create_all never alters existing tables)."""
    from app.database import Base

    inspector = inspect(conn)
    missing = []
    for table in Base.metadata.sorted_tables:
        existing = {c["name"] for c in inspector.get_columns(table.name)}
        missing += [f"{table.name}.{c.name}" for c in table.columns if c.name not in existing]
    return missing


def main() -> None:
    # Preview builds must never change the live database.
    if os.getenv("VERCEL") and os.getenv("VERCEL_ENV") != "production":
        print("Not a production build: skipping the database update.")
        return
    from app import database  # imported here because it needs a database URL, which previews may not have

    database.init_db()
    with database.engine.connect() as conn:
        missing = missing_columns(conn)
    if missing:
        raise SystemExit(
            f"Missing database columns: {', '.join(missing)}. "
            "Add an ALTER TABLE statement to _ensure_pg_schema in app/database.py."
        )
    print("Database schema is up to date.")


if __name__ == "__main__":
    main()
