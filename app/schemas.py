from datetime import date, datetime
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class SourceBase(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    source_type: Literal["youtube", "blog"]
    category: str = Field(default="AI & ML", max_length=100)
    channel_id: str | None = Field(default=None, max_length=100)
    feed_url: str | None = Field(default=None, max_length=500)
    site_url: str | None = Field(default=None, max_length=500)
    rank: int = Field(default=21, ge=1, le=999)
    is_active: bool = True


class SourceCreate(SourceBase):
    source_kind: str | None = Field(default=None, max_length=30)


class SourceUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    category: str | None = Field(default=None, max_length=100)
    rank: int | None = Field(default=None, ge=1, le=999)
    is_active: bool | None = None


class SourceOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    source_type: str
    source_kind: str = "blog"
    category: str
    channel_id: str | None
    feed_url: str
    site_url: str | None
    rank: int
    is_active: bool
    last_synced_at: datetime | None
    created_at: datetime


class DevBriefOut(BaseModel):
    why_care: str = ""
    what_changed: str = ""
    how_to_use: str = ""
    is_breaking: bool = False
    impact_label: str = ""
    install_cmd: str = ""
    stack_tags: list[str] = Field(default_factory=list)
    dev_relevance: int | None = None  # 0 off-topic .. 3 act on it; None = not rated yet


class FeedItemOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    source_id: int
    source_name: str
    source_category: str
    source_kind: str = "blog"
    external_id: str
    item_type: str
    title: str
    url: str
    thumbnail_url: str | None
    author: str | None
    description: str | None
    ai_summary: str | None
    short_summary: str | None = None
    dev_brief: DevBriefOut | None = None
    tags: list[str]
    is_bookmarked: bool = False
    is_seen: bool = False
    has_pubdate: bool = True
    hn_points: int | None = None
    hn_comments: int | None = None
    trending_sources: int = 0
    cluster_size: int = 1
    published_at: datetime
    fetched_at: datetime


class ScoreBreakdown(BaseModel):
    recency_score: float
    source_weight_score: float
    trending_score: float
    engagement_score: float
    clickbait_penalty: float
    final_score: float


class RankedFeedItemOut(FeedItemOut):
    rank_position: int
    final_score: float
    cluster_id: int
    cluster_size: int = 1
    cluster_source_names: list[str] = Field(default_factory=list)
    score_components: ScoreBreakdown


class BriefItemOut(BaseModel):
    item_id: int | None = None
    title: str
    what_changed: str
    why_it_matters: str
    url: str
    source_name: str
    source_kind: str
    source_count: int = 1
    tag: str


class TryTodayOut(BaseModel):
    title: str
    why: str
    command: str = ""
    url: str = ""
    source_name: str = ""


class DailyBriefResponse(BaseModel):
    brief: str
    provider: str
    item_count: int
    window_label: str
    brief_date: date | None = None
    trending: list[BriefItemOut] = Field(default_factory=list)
    sections: dict[str, list[BriefItemOut]] = Field(default_factory=dict)
    source_distribution: dict[str, int] = Field(default_factory=dict)
    try_today: TryTodayOut | None = None
    cached: bool = True


class BatchSummaryItem(BaseModel):
    id: int
    short_summary: str = Field(..., min_length=10, max_length=240)
    why_care: str | None = Field(default=None, max_length=240)
    what_changed: str | None = Field(default=None, max_length=240)
    how_to_use: str | None = Field(default=None, max_length=240)
    is_breaking: bool = False
    dev_relevance: int | None = Field(default=None, ge=0, le=3)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)


class CitationOut(BaseModel):
    id: int
    title: str
    url: str
    source_name: str
    published_at: datetime


class AskResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    retrieved_count: int
    remaining_quota: int


class SyncFetchStats(BaseModel):
    sources_checked: int
    sources_succeeded: int
    sources_failed: int
    new_items: int
    updated_items: int
    pruned_items: int = 0
    errors: list[str] = Field(default_factory=list)
    new_item_ids: list[int] = Field(default_factory=list)


class SyncResult(BaseModel):
    sources_checked: int
    sources_succeeded: int
    sources_failed: int
    new_items: int
    updated_items: int
    summarized_items: int
    errors: list[str]
    short_summarized_items: int = 0
    embedded_items: int = 0
    pruned_items: int = 0
    ranked_items: int = 0
    brief_generated: bool = False


class EmailSendResult(BaseModel):
    sent: bool
    provider: str
    recipients: list[str]
    message_id: str | None = None
    detail: str = ""


class ItemStateUpdate(BaseModel):
    is_bookmarked: bool | None = None
    is_seen: bool | None = None


class SummaryResponse(BaseModel):
    item_id: int
    ai_summary: str
    provider: str
    cached: bool


class DashboardStats(BaseModel):
    active_youtube_channels: int
    active_ai_blogs: int
    videos_last_7_days: int
    blogs_recent: int
    summarized_count: int
    last_synced_at: datetime | None
    llm_configured: bool
    llm_provider: str
