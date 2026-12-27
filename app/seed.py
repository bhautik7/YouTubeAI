from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.models import Source

YOUTUBE_RSS_TEMPLATE = "https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
YOUTUBE_CHANNEL_TEMPLATE = "https://www.youtube.com/channel/{channel_id}"

# Earlier hnrss.org feeds. That third-party service often returned 502, so HN now uses the official API.
LEGACY_HN_FEED_URLS = (
    "https://hnrss.org/newest?q=AI+OR+LLM+OR+OpenAI+OR+Claude+OR+Gemini+OR+DeepSeek+OR+Anthropic+OR+Agent&points=100",
    "https://hnrss.org/newest?q=AI+OR+LLM+OR+OpenAI+OR+Claude+OR+Gemini+OR+DeepSeek&points=50",
)
# "optionalWords" makes the search match any of the words; without it a story needs all of them.
_HN_WORDS = "AI+LLM+OpenAI+Claude+Gemini+DeepSeek+Anthropic+Agent"
HN_FEED_URL = (
    "https://hn.algolia.com/api/v1/search_by_date?tags=story&numericFilters=points%3E%3D100&hitsPerPage=30"
    f"&restrictSearchableAttributes=title&typoTolerance=false&query={_HN_WORDS}&optionalWords={_HN_WORDS}"
)


def infer_source_kind(feed_url: str, source_type: str = "blog") -> str:
    """Infer source_kind from source_type and feed_url for POST /api/sources and seeding."""
    if (source_type or "").strip().lower() == "youtube":
        return "youtube"
    url = (feed_url or "").strip().lower()
    if "releases.atom" in url:
        return "github_release"
    if "arxiv.org" in url:
        return "arxiv"
    if "hnrss.org" in url or "hn.algolia.com" in url:
        return "hacker_news"
    return "blog"


# The default sources, best first ("rank" feeds the ranking score). Add more on the Sources page.
AI_YOUTUBE_CHANNELS: list[dict] = [
    {"rank": 7, "name": "Fireship", "channel_id": "UCsBjURrPoezykLs9EqgamOA", "category": "AI Engineering"},
    {"rank": 8, "name": "Sam Witteveen", "channel_id": "UC55ODQSvARtgSyc8ThfiepQ", "category": "LLM Agents"},
    {"rank": 20, "name": "OpenAI", "channel_id": "UCXZCJLdBC09xxGZ6gcdrc6A", "category": "Model Releases"},
    {"rank": 21, "name": "Anthropic", "channel_id": "UCrDwWp7EBBv4NwvScIpBDOA", "category": "Model Releases"},
    {"rank": 22, "name": "Google DeepMind", "channel_id": "UCP7jMXSY2xbc3KCAE0MHQ-A", "category": "Model Releases"},
    {"rank": 23, "name": "DeepLearningAI", "channel_id": "UCcIXc5mJsHVYTZR1maL5l9w", "category": "AI Engineering"},
    {"rank": 24, "name": "Hugging Face", "channel_id": "UCHlNU7kIZhRgSbhHvFoy72w", "category": "Open Source AI"},
    {"rank": 25, "name": "AI Explained", "channel_id": "UCNJ1Ymd5yFuUPtn21xtRbbw", "category": "Model Analysis"},
    {"rank": 26, "name": "Matt Wolfe", "channel_id": "UChpleBmo18P08aKCIgti38g", "category": "AI News & Tools"},
    {"rank": 27, "name": "Sentdex", "channel_id": "UCfzlCWGWYyIQ0aLC5w48gBQ", "category": "AI Engineering"},
]

AI_BLOG_FEEDS: list[dict] = [
    {
        "rank": 1,
        "name": "OpenAI News",
        "source_kind": "blog",
        "feed_url": "https://openai.com/news/rss.xml",
        "site_url": "https://openai.com/news/",
        "category": "Model Releases",
    },
    {
        "rank": 2,
        "name": "Anthropic News",
        "source_kind": "blog",
        "feed_url": "https://raw.githubusercontent.com/Olshansk/rss-feeds/main/feeds/feed_anthropic_news.xml",
        "site_url": "https://www.anthropic.com/news",
        "category": "Model Releases",
    },
    {
        "rank": 3,
        "name": "Simon Willison's Weblog",
        "source_kind": "blog",
        "feed_url": "https://simonwillison.net/atom/everything/",
        "site_url": "https://simonwillison.net/",
        "category": "AI Engineering",
    },
    {
        "rank": 4,
        "name": "GitHub Copilot Changelog",
        "source_kind": "blog",
        "feed_url": "https://github.blog/changelog/label/copilot/feed/",
        "site_url": "https://github.blog/changelog/label/copilot/",
        "category": "AI Coding Tools",
    },
    {
        "rank": 5,
        "name": "Google DeepMind Blog",
        "source_kind": "blog",
        "feed_url": "https://deepmind.google/blog/rss.xml",
        "site_url": "https://deepmind.google/discover/blog/",
        "category": "Model Releases",
    },
    {
        "rank": 6,
        "name": "anthropics/claude-code",
        "source_kind": "github_release",
        "feed_url": "https://github.com/anthropics/claude-code/releases.atom",
        "site_url": "https://github.com/anthropics/claude-code/releases",
        "category": "AI Coding Tools",
    },
    {
        "rank": 9,
        "name": "Hacker News (AI)",
        "source_kind": "hacker_news",
        "feed_url": HN_FEED_URL,
        "site_url": "https://news.ycombinator.com/",
        "category": "AI Engineering",
    },
    {
        "rank": 10,
        "name": "GitHub Trending (AI)",
        "source_kind": "github_trending",
        "feed_url": "https://mshibanami.github.io/GitHubTrendingRSS/daily/python.xml",
        "site_url": "https://github.com/trending/python",
        "category": "Open Source AI",
    },
    {
        "rank": 11,
        "name": "openai/openai-python",
        "source_kind": "github_release",
        "feed_url": "https://github.com/openai/openai-python/releases.atom",
        "site_url": "https://github.com/openai/openai-python/releases",
        "category": "AI Engineering",
    },
    {
        "rank": 12,
        "name": "anthropics/anthropic-sdk-python",
        "source_kind": "github_release",
        "feed_url": "https://github.com/anthropics/anthropic-sdk-python/releases.atom",
        "site_url": "https://github.com/anthropics/anthropic-sdk-python/releases",
        "category": "AI Engineering",
    },
    {
        "rank": 13,
        "name": "openai/openai-node",
        "source_kind": "github_release",
        "feed_url": "https://github.com/openai/openai-node/releases.atom",
        "site_url": "https://github.com/openai/openai-node/releases",
        "category": "AI Engineering",
    },
    {
        "rank": 14,
        "name": "anthropics/anthropic-sdk-typescript",
        "source_kind": "github_release",
        "feed_url": "https://github.com/anthropics/anthropic-sdk-typescript/releases.atom",
        "site_url": "https://github.com/anthropics/anthropic-sdk-typescript/releases",
        "category": "AI Engineering",
    },
    {
        "rank": 15,
        "name": "Latent Space",
        "source_kind": "blog",
        "feed_url": "https://www.latent.space/feed",
        "site_url": "https://www.latent.space",
        "category": "AI Engineering",
    },
    {
        "rank": 16,
        "name": "Cursor Changelog",
        "source_kind": "blog",
        "feed_url": "https://cursor.com/changelog/rss.xml",
        "site_url": "https://cursor.com/changelog",
        "category": "AI Coding Tools",
    },
    {
        "rank": 17,
        "name": "Hugging Face Blog",
        "source_kind": "blog",
        "feed_url": "https://huggingface.co/blog/feed.xml",
        "site_url": "https://huggingface.co/blog",
        "category": "Open Source AI",
    },
    {
        "rank": 18,
        "name": "AWS Machine Learning Blog",
        "source_kind": "blog",
        "feed_url": "https://aws.amazon.com/blogs/machine-learning/feed/",
        "site_url": "https://aws.amazon.com/blogs/machine-learning/",
        "category": "Systems & Infra",
    },
    {
        "rank": 19,
        "name": "Ahead of AI (Sebastian Raschka)",
        "source_kind": "blog",
        "feed_url": "https://magazine.sebastianraschka.com/feed",
        "site_url": "https://magazine.sebastianraschka.com/",
        "category": "AI Research",
    },
]

# Sources created before this date were the old 50+ defaults. They are paused once (not deleted, which
# would drop their articles); rank 100, the default for added sources, marks them as handled so that
# re-activating one on the Sources page sticks.
_CURATED_ON = datetime(2026, 12, 28, tzinfo=timezone.utc)
_RETIRED_RANK = 100


def seed_default_sources(db: Session) -> int:
    """Seed the default sources idempotently and pause the old defaults once."""
    existing_by_url: dict[str, Source] = {
        src.feed_url: src for src in db.query(Source).all()
    }
    added = 0
    updated = 0

    # Move an older Hacker News source to the current URL in place, so it keeps its stories
    for legacy_url in LEGACY_HN_FEED_URLS:
        if legacy_url in existing_by_url and HN_FEED_URL not in existing_by_url:
            legacy_hn = existing_by_url.pop(legacy_url)
            legacy_hn.feed_url = HN_FEED_URL
            legacy_hn.source_kind = "hacker_news"
            existing_by_url[HN_FEED_URL] = legacy_hn
            updated += 1

    curated_rank = {YOUTUBE_RSS_TEMPLATE.format(channel_id=ch["channel_id"]): ch["rank"] for ch in AI_YOUTUBE_CHANNELS}
    curated_rank.update({blog["feed_url"]: blog["rank"] for blog in AI_BLOG_FEEDS})
    for url, src in existing_by_url.items():
        if url in curated_rank:
            if src.rank != curated_rank[url]:
                if src.rank == _RETIRED_RANK:  # paused by us earlier, now a default again
                    src.is_active = True
                src.rank = curated_rank[url]
                updated += 1
        elif src.created_at < _CURATED_ON and src.rank < _RETIRED_RANK:
            src.is_active = False
            src.rank = _RETIRED_RANK
            updated += 1

    for ch in AI_YOUTUBE_CHANNELS:
        feed_url = YOUTUBE_RSS_TEMPLATE.format(channel_id=ch["channel_id"])
        existing = existing_by_url.get(feed_url)
        if existing is not None:
            if existing.source_kind != "youtube":
                existing.source_kind = "youtube"
                updated += 1
            continue
        src = Source(
            name=ch["name"],
            source_type="youtube",
            source_kind="youtube",
            category=ch["category"],
            channel_id=ch["channel_id"],
            feed_url=feed_url,
            site_url=YOUTUBE_CHANNEL_TEMPLATE.format(channel_id=ch["channel_id"]),
            rank=ch["rank"],
            is_active=True,
        )
        db.add(src)
        existing_by_url[feed_url] = src
        added += 1

    for blog in AI_BLOG_FEEDS:
        expected_kind = blog.get("source_kind") or infer_source_kind(blog["feed_url"], "blog")
        existing = existing_by_url.get(blog["feed_url"])
        if existing is not None:
            if existing.source_kind != expected_kind:
                existing.source_kind = expected_kind
                updated += 1
            continue
        src = Source(
            name=blog["name"],
            source_type="blog",
            source_kind=expected_kind,
            category=blog["category"],
            channel_id=None,
            feed_url=blog["feed_url"],
            site_url=blog["site_url"],
            rank=blog["rank"],
            is_active=True,
        )
        db.add(src)
        existing_by_url[blog["feed_url"]] = src
        added += 1

    if added > 0 or updated > 0:
        db.commit()
    return added
