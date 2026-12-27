from datetime import date, datetime, timezone
from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    Computed,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Source(Base):
    """Represents a tracked YouTube AI channel or AI blog/research/release feed."""

    __tablename__ = "sources"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    source_type: Mapped[str] = mapped_column(
        String(20), nullable=False, index=True
    )  # "youtube" | "blog"
    source_kind: Mapped[str] = mapped_column(
        String(30), nullable=False, default="blog", index=True
    )  # "youtube" | "blog" | "github_release" | "hacker_news" | "arxiv" | "github_trending"
    category: Mapped[str] = mapped_column(String(100), nullable=False, default="AI & ML")
    channel_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    feed_url: Mapped[str] = mapped_column(String(500), nullable=False, unique=True)
    site_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    rank: Mapped[int] = mapped_column(Integer, nullable=False, default=100)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    last_synced_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    items: Mapped[list["FeedItem"]] = relationship(
        "FeedItem",
        back_populates="source",
        cascade="all, delete-orphan",
    )


class FeedItem(Base):
    """Represents a YouTube video upload or an AI blog / release / paper post."""

    __tablename__ = "feed_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    source_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("sources.id", ondelete="CASCADE"), nullable=False, index=True
    )
    external_id: Mapped[str] = mapped_column(String(300), nullable=False, unique=True)
    item_type: Mapped[str] = mapped_column(
        String(20), nullable=False, index=True
    )  # "video" | "blog"
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    url: Mapped[str] = mapped_column(String(1000), nullable=False)
    thumbnail_url: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    author: Mapped[str | None] = mapped_column(String(200), nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    ai_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    short_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    dev_brief: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    tags: Mapped[str | None] = mapped_column(String(300), nullable=True)
    is_bookmarked: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    is_seen: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    has_pubdate: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    hn_points: Mapped[int | None] = mapped_column(Integer, nullable=True)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(768), nullable=True)
    search_tsv: Mapped[str | None] = mapped_column(
        TSVECTOR,
        Computed(
            "setweight(to_tsvector('english', coalesce(title, '')), 'A') || "
            "setweight(to_tsvector('english', coalesce(short_summary, '')), 'B') || "
            "setweight(to_tsvector('english', coalesce(description, '')), 'C') || "
            "setweight(to_tsvector('english', coalesce(tags, '')), 'D')",
            persisted=True,
        ),
        nullable=True,
    )
    published_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    fetched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    source: Mapped[Source] = relationship("Source", back_populates="items")


class DailyBrief(Base):
    """Stores the generated structured Daily Brief per UTC date."""

    __tablename__ = "daily_briefs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    brief_date: Mapped[date] = mapped_column(Date, nullable=False, unique=True)
    window_label: Mapped[str] = mapped_column(String(50), nullable=False)
    provider: Mapped[str] = mapped_column(String(100), nullable=False)
    item_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    sections_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    brief_markdown: Mapped[str] = mapped_column(Text, nullable=False)
    source_distribution: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )


class RankedFeedCache(Base):
    """Cached ranked and deduplicated feed computed after each sync."""

    __tablename__ = "ranked_feed_cache"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    item_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("feed_items.id", ondelete="CASCADE"), nullable=False, unique=True
    )
    rank_position: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    final_score: Mapped[float] = mapped_column(Float, nullable=False, index=True)
    recency_score: Mapped[float] = mapped_column(Float, nullable=False)
    source_weight_score: Mapped[float] = mapped_column(Float, nullable=False)
    trending_score: Mapped[float] = mapped_column(Float, nullable=False)
    engagement_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    clickbait_penalty: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    cluster_id: Mapped[int] = mapped_column(Integer, nullable=False)
    cluster_size: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    cluster_item_ids: Mapped[list[int]] = mapped_column(JSONB, nullable=False, default=list)
    cluster_source_names: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    computed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    item: Mapped[FeedItem] = relationship("FeedItem")


class RateLimit(Base):
    """Per-IP hourly rate limit counters stored in Postgres."""

    __tablename__ = "rate_limits"
    __table_args__ = (
        UniqueConstraint("ip_address", "endpoint", "window_start", name="uq_rate_limits_ip_ep_win"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    ip_address: Mapped[str] = mapped_column(String(64), nullable=False)
    endpoint: Mapped[str] = mapped_column(String(100), nullable=False, default="ask")
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    request_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)


class SyncRun(Base):
    """Audit log of feed sync executions."""

    __tablename__ = "sync_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(String(30), nullable=False)
    sources_checked: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    new_items: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    pruned_items: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    errors: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
