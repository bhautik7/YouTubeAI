from sqlalchemy.orm import Session

from app.models import Source

YOUTUBE_RSS_TEMPLATE = "https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
YOUTUBE_CHANNEL_TEMPLATE = "https://www.youtube.com/channel/{channel_id}"

LEGACY_HN_FEED_URL = (
    "https://hnrss.org/newest?q=AI+OR+LLM+OR+OpenAI+OR+Claude+OR+Gemini+OR+DeepSeek&points=50"
)
NEW_HN_FEED_URL = (
    "https://hnrss.org/newest?q=AI+OR+LLM+OR+OpenAI+OR+Claude+OR+Gemini+OR+DeepSeek+OR+Anthropic+OR+Agent&points=100"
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
    if "hnrss.org" in url:
        return "hacker_news"
    return "blog"


TOP_20_AI_YOUTUBE_CHANNELS: list[dict] = [
    {"rank": 1, "name": "Two Minute Papers", "channel_id": "UCbfYPyITQ-7l4upoX8nvctg", "category": "AI Research"},
    {"rank": 2, "name": "Andrej Karpathy", "channel_id": "UCXUPKJO5MZQN11PqgIvyuvQ", "category": "Deep Learning"},
    {"rank": 3, "name": "AI Explained", "channel_id": "UCNJ1Ymd5yFuUPtn21xtRbbw", "category": "Model Analysis"},
    {"rank": 4, "name": "Yannic Kilcher", "channel_id": "UCZHmQk67mSJgfCCTn7xBfew", "category": "AI Research"},
    {"rank": 5, "name": "3Blue1Brown", "channel_id": "UCYO_jab_esuFRV4b17AJtAw", "category": "ML Foundations"},
    {"rank": 6, "name": "Matthew Berman", "channel_id": "UCawZsQWqfGSbCI5yjkdVkTA", "category": "AI News & Models"},
    {"rank": 7, "name": "Matt Wolfe", "channel_id": "UChpleBmo18P08aKCIgti38g", "category": "AI News & Tools"},
    {"rank": 8, "name": "Fireship", "channel_id": "UCsBjURrPoezykLs9EqgamOA", "category": "AI Engineering"},
    {"rank": 9, "name": "OpenAI", "channel_id": "UCXZCJLdBC09xxGZ6gcdrc6A", "category": "Model Releases"},
    {"rank": 10, "name": "Google DeepMind", "channel_id": "UCP7jMXSY2xbc3KCAE0MHQ-A", "category": "Model Releases"},
    {"rank": 11, "name": "Anthropic", "channel_id": "UCrDwWp7EBBv4NwvScIpBDOA", "category": "Model Releases"},
    {"rank": 12, "name": "DeepLearningAI", "channel_id": "UCcIXc5mJsHVYTZR1maL5l9w", "category": "AI Engineering"},
    {"rank": 13, "name": "Sam Witteveen", "channel_id": "UC55ODQSvARtgSyc8ThfiepQ", "category": "LLM Agents"},
    {"rank": 14, "name": "Wes Roth", "channel_id": "UCqcbQf6yw5KzRoDDcZ_wBSw", "category": "AI News & Models"},
    {"rank": 15, "name": "Sentdex", "channel_id": "UCfzlCWGWYyIQ0aLC5w48gBQ", "category": "AI Engineering"},
    {"rank": 16, "name": "StatQuest with Josh Starmer", "channel_id": "UCtYLUTtgS3k1Fg4y5tAhLbw", "category": "ML Foundations"},
    {"rank": 17, "name": "Lex Fridman", "channel_id": "UCSHZKyawb77ixDdsGog4iWA", "category": "AI Interviews"},
    {"rank": 18, "name": "NVIDIA", "channel_id": "UCHuiy8bXnmK5nisYHUd1J5g", "category": "Systems & Infra"},
    {"rank": 19, "name": "Hugging Face", "channel_id": "UCHlNU7kIZhRgSbhHvFoy72w", "category": "Open Source AI"},
    {"rank": 20, "name": "Computerphile", "channel_id": "UC9-y-6csu5WGm29I7JiwpnA", "category": "Systems & CS"},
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
        "name": "Google DeepMind Blog",
        "source_kind": "blog",
        "feed_url": "https://deepmind.google/blog/rss.xml",
        "site_url": "https://deepmind.google/discover/blog/",
        "category": "Model Releases",
    },
    {
        "rank": 3,
        "name": "Hugging Face Blog",
        "source_kind": "blog",
        "feed_url": "https://huggingface.co/blog/feed.xml",
        "site_url": "https://huggingface.co/blog",
        "category": "Open Source AI",
    },
    {
        "rank": 4,
        "name": "Google AI Blog",
        "source_kind": "blog",
        "feed_url": "https://blog.google/technology/ai/rss/",
        "site_url": "https://blog.google/technology/ai/",
        "category": "Model Releases",
    },
    {
        "rank": 5,
        "name": "Simon Willison's Weblog",
        "source_kind": "blog",
        "feed_url": "https://simonwillison.net/atom/everything/",
        "site_url": "https://simonwillison.net/",
        "category": "AI Engineering",
    },
    {
        "rank": 6,
        "name": "Lil'Log (Lilian Weng)",
        "source_kind": "blog",
        "feed_url": "https://lilianweng.github.io/index.xml",
        "site_url": "https://lilianweng.github.io/",
        "category": "AI Research",
    },
    {
        "rank": 7,
        "name": "Ahead of AI (Sebastian Raschka)",
        "source_kind": "blog",
        "feed_url": "https://magazine.sebastianraschka.com/feed",
        "site_url": "https://magazine.sebastianraschka.com/",
        "category": "AI Research",
    },
    {
        "rank": 8,
        "name": "NVIDIA Technical Blog",
        "source_kind": "blog",
        "feed_url": "https://developer.nvidia.com/blog/feed/",
        "site_url": "https://developer.nvidia.com/blog/",
        "category": "Systems & Infra",
    },
    {
        "rank": 9,
        "name": "AWS Machine Learning Blog",
        "source_kind": "blog",
        "feed_url": "https://aws.amazon.com/blogs/machine-learning/feed/",
        "site_url": "https://aws.amazon.com/blogs/machine-learning/",
        "category": "Systems & Infra",
    },
    {
        "rank": 10,
        "name": "arXiv cs.AI",
        "source_kind": "arxiv",
        "feed_url": "https://rss.arxiv.org/rss/cs.AI",
        "site_url": "https://arxiv.org/list/cs.AI/recent",
        "category": "AI Research",
    },
    {
        "rank": 11,
        "name": "Anthropic News",
        "source_kind": "blog",
        "feed_url": "https://raw.githubusercontent.com/Olshansk/rss-feeds/main/feeds/feed_anthropic_news.xml",
        "site_url": "https://www.anthropic.com/news",
        "category": "Model Releases",
    },
    {
        "rank": 12,
        "name": "Meta AI Blog",
        "source_kind": "blog",
        "feed_url": "https://engineering.fb.com/category/ai-research/feed/",
        "site_url": "https://ai.meta.com/blog/",
        "category": "Model Releases",
    },
    {
        "rank": 13,
        "name": "Mistral AI News",
        "source_kind": "blog",
        "feed_url": "https://raw.githubusercontent.com/Olshansk/rss-feeds/main/feeds/feed_mistral.xml",
        "site_url": "https://mistral.ai/news/",
        "category": "Model Releases",
    },
    {
        "rank": 14,
        "name": "Hacker News (AI)",
        "source_kind": "hacker_news",
        "feed_url": NEW_HN_FEED_URL,
        "site_url": "https://news.ycombinator.com/",
        "category": "AI Engineering",
    },
    {
        "rank": 15,
        "name": "GitHub Trending (AI)",
        "source_kind": "github_trending",
        "feed_url": "https://mshibanami.github.io/GitHubTrendingRSS/daily/python.xml",
        "site_url": "https://github.com/trending/python",
        "category": "Open Source AI",
    },
    {
        "rank": 16,
        "name": "arXiv cs.CL",
        "source_kind": "arxiv",
        "feed_url": "https://rss.arxiv.org/rss/cs.CL",
        "site_url": "https://arxiv.org/list/cs.CL/recent",
        "category": "AI Research",
    },
    {
        "rank": 17,
        "name": "arXiv cs.LG",
        "source_kind": "arxiv",
        "feed_url": "https://rss.arxiv.org/rss/cs.LG",
        "site_url": "https://arxiv.org/list/cs.LG/recent",
        "category": "AI Research",
    },
    {
        "rank": 18,
        "name": "ollama/ollama",
        "source_kind": "github_release",
        "feed_url": "https://github.com/ollama/ollama/releases.atom",
        "site_url": "https://github.com/ollama/ollama/releases",
        "category": "Systems & Infra",
    },
    {
        "rank": 19,
        "name": "vllm-project/vllm",
        "source_kind": "github_release",
        "feed_url": "https://github.com/vllm-project/vllm/releases.atom",
        "site_url": "https://github.com/vllm-project/vllm/releases",
        "category": "Systems & Infra",
    },
    {
        "rank": 20,
        "name": "ggml-org/llama.cpp",
        "source_kind": "github_release",
        "feed_url": "https://github.com/ggml-org/llama.cpp/releases.atom",
        "site_url": "https://github.com/ggml-org/llama.cpp/releases",
        "category": "Systems & Infra",
    },
    {
        "rank": 21,
        "name": "huggingface/transformers",
        "source_kind": "github_release",
        "feed_url": "https://github.com/huggingface/transformers/releases.atom",
        "site_url": "https://github.com/huggingface/transformers/releases",
        "category": "Open Source AI",
    },
    {
        "rank": 22,
        "name": "langchain-ai/langgraph",
        "source_kind": "github_release",
        "feed_url": "https://github.com/langchain-ai/langgraph/releases.atom",
        "site_url": "https://github.com/langchain-ai/langgraph/releases",
        "category": "LLM Agents",
    },
    {
        "rank": 23,
        "name": "anthropics/anthropic-sdk-python",
        "source_kind": "github_release",
        "feed_url": "https://github.com/anthropics/anthropic-sdk-python/releases.atom",
        "site_url": "https://github.com/anthropics/anthropic-sdk-python/releases",
        "category": "AI Engineering",
    },
    {
        "rank": 24,
        "name": "openai/openai-python",
        "source_kind": "github_release",
        "feed_url": "https://github.com/openai/openai-python/releases.atom",
        "site_url": "https://github.com/openai/openai-python/releases",
        "category": "AI Engineering",
    },
    {
        "rank": 25,
        "name": "pytorch/pytorch",
        "source_kind": "github_release",
        "feed_url": "https://github.com/pytorch/pytorch/releases.atom",
        "site_url": "https://github.com/pytorch/pytorch/releases",
        "category": "Systems & Infra",
    },
    {
        "rank": 26,
        "name": "anthropics/claude-code",
        "source_kind": "github_release",
        "feed_url": "https://github.com/anthropics/claude-code/releases.atom",
        "site_url": "https://github.com/anthropics/claude-code/releases",
        "category": "AI Coding Tools",
    },
    {
        "rank": 27,
        "name": "openai/codex",
        "source_kind": "github_release",
        "feed_url": "https://github.com/openai/codex/releases.atom",
        "site_url": "https://github.com/openai/codex/releases",
        "category": "AI Coding Tools",
    },
    {
        "rank": 28,
        "name": "GitHub Copilot Changelog",
        "source_kind": "blog",
        "feed_url": "https://github.blog/changelog/label/copilot/feed/",
        "site_url": "https://github.blog/changelog/label/copilot/",
        "category": "AI Coding Tools",
    },
    {
        "rank": 29,
        "name": "Aider-AI/aider",
        "source_kind": "github_release",
        "feed_url": "https://github.com/Aider-AI/aider/releases.atom",
        "site_url": "https://github.com/Aider-AI/aider/releases",
        "category": "AI Coding Tools",
    },
    {
        "rank": 30,
        "name": "cline/cline",
        "source_kind": "github_release",
        "feed_url": "https://github.com/cline/cline/releases.atom",
        "site_url": "https://github.com/cline/cline/releases",
        "category": "AI Coding Tools",
    },
    {
        "rank": 31,
        "name": "google-gemini/gemini-cli",
        "source_kind": "github_release",
        "feed_url": "https://github.com/google-gemini/gemini-cli/releases.atom",
        "site_url": "https://github.com/google-gemini/gemini-cli/releases",
        "category": "AI Coding Tools",
    },
    {
        "rank": 32,
        "name": "googleapis/python-genai",
        "source_kind": "github_release",
        "feed_url": "https://github.com/googleapis/python-genai/releases.atom",
        "site_url": "https://github.com/googleapis/python-genai/releases",
        "category": "AI Engineering",
    },
]


def seed_default_sources(db: Session) -> int:
    """Seed default AI YouTube channels, blogs, arXiv, HN, and GitHub release feeds idempotently."""
    existing_by_url: dict[str, Source] = {
        src.feed_url: src for src in db.query(Source).all()
    }
    added = 0
    updated = 0

    # Migrate legacy Hacker News (points=50) URL in place to points=100 without duplicating
    if LEGACY_HN_FEED_URL in existing_by_url and NEW_HN_FEED_URL not in existing_by_url:
        legacy_hn = existing_by_url.pop(LEGACY_HN_FEED_URL)
        legacy_hn.feed_url = NEW_HN_FEED_URL
        legacy_hn.source_kind = "hacker_news"
        existing_by_url[NEW_HN_FEED_URL] = legacy_hn
        updated += 1

    # Deactivate legacy 404 PyTorch YouTube channel if present in an older DB
    dead_pytorch_url = YOUTUBE_RSS_TEMPLATE.format(channel_id="UCWXI5cpTREfOGCMqucksknQ")
    if dead_pytorch_url in existing_by_url and existing_by_url[dead_pytorch_url].is_active:
        existing_by_url[dead_pytorch_url].is_active = False
        updated += 1

    for ch in TOP_20_AI_YOUTUBE_CHANNELS:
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
