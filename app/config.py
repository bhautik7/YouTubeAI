import os
from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "YouTubeAI"
    database_url: str = ""
    postgres_url: str = ""  # Auto-injected by Vercel Neon integration

    # LLM & embedding settings
    llm_provider: str = "gemini"  # gemini | openai | groq | none
    gemini_api_key: str = ""
    openai_api_key: str = ""
    groq_api_key: str = ""
    llm_model: str = ""
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768
    summary_batch_size: int = 10
    max_summary_retries: int = 2
    max_auto_short_summaries_per_sync: int = 40
    max_embeddings_per_sync: int = 60
    cli_max_short_summaries_per_sync: int = 100
    cli_max_embeddings_per_sync: int = 200

    # Sync & filtering windows
    video_window_days: int = 7
    blog_window_days: int = 14
    sync_interval_minutes: int = 60
    auto_sync_on_startup: bool = True
    auto_summarize_on_sync: bool = False
    max_auto_summaries_per_sync: int = 10

    # Retention & pruning
    prune_retention_days: int = 90
    prune_keep_bookmarked: bool = True

    # Ranking weights & thresholds
    rank_weight_recency: float = 0.45
    rank_weight_source: float = 0.25
    rank_weight_trending: float = 0.20
    rank_weight_engagement: float = 0.10
    rank_clickbait_penalty: float = 0.05
    dedup_similarity_threshold: float = 0.86
    ranking_window_days: int = 14

    # Brief quotas
    brief_max_items: int = 25
    brief_max_per_source: int = 2
    brief_max_undated_items: int = 2
    brief_quotas: dict[str, int] = Field(
        default_factory=lambda: {
            "youtube": 6,
            "blog": 6,
            "github_release": 5,
            "hacker_news": 5,
            "arxiv": 4,
            "github_trending": 3,
        }
    )

    # Cron & rate limiting
    sync_secret: str = ""
    cron_secret: str = ""  # Auto-supported by Vercel Cron
    ask_rate_limit_per_hour: int = 10
    summarize_rate_limit_per_hour: int = 20
    skip_startup_ddl_on_vercel: bool = True
    ask_rrf_k: int = 60
    ask_top_k: int = 8

    # Email (Resend)
    resend_api_key: str = ""
    email_from: str = ""
    email_to: str = ""
    public_app_url: str = "http://localhost:8000"

    @property
    def is_vercel(self) -> bool:
        return bool(os.environ.get("VERCEL"))

    @property
    def normalized_database_url(self) -> str:
        url = self.database_url.strip() or self.postgres_url.strip()
        if not url or url.lower().startswith("sqlite"):
            raise ValueError(
                "DATABASE_URL or POSTGRES_URL must be a PostgreSQL connection string; SQLite is not supported."
            )
        if url.startswith("postgres://"):
            return "postgresql+psycopg://" + url[len("postgres://") :]
        if url.startswith("postgresql://") and "+psycopg" not in url:
            return "postgresql+psycopg://" + url[len("postgresql://") :]
        return url

    @property
    def has_llm_key(self) -> bool:
        provider = self.llm_provider.lower().strip()
        if provider == "none":
            return False
        return bool(self.gemini_api_key or self.groq_api_key or self.openai_api_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
