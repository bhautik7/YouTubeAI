import asyncio
import json
import math
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.models import DailyBrief, FeedItem, RankedFeedCache, Source
from app.main import _next_sync_at
from app.routers.deps import _release_title
from app.routers.pages import _curate_today_items, _select_must_know
from app.schemas import DevBriefOut, FeedItemOut
from app.services.brief import (
    BRIEF_SECTIONS_ORDER,
    _enforce_max_kind_share,
    generate_and_store_daily_brief,
    get_stored_daily_brief,
    sample_brief_candidates,
)
from app.services.embeddings import embed_texts_batch
from app.services.ranking import (
    _normalize_url,
    cluster_items_by_similarity,
    compute_item_score,
    group_repo_releases,
    rebuild_ranked_feed_cache,
)
from app.services.summarizer import backfill_missing_short_summaries, summarize_short_batch


def test_compute_item_score_decay_weights_and_clickbait_clamp():
    now = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
    src = SimpleNamespace(rank=1, source_kind="hacker_news")

    # Verify exact 24h half-life recency decay: 0h -> 1.0, 24h -> 0.5, 48h -> 0.25
    settings_recency_only = Settings(
        _env_file=None,
        database_url="postgresql://postgres:postgres@localhost:5432/youtubeai_test",
        rank_weight_recency=1.0,
        rank_weight_source=0.0,
        rank_weight_trending=0.0,
        rank_weight_engagement=0.0,
        rank_clickbait_penalty=0.0,
    )
    for age_h, expected_recency in [(0, 1.0), (24, 0.5), (48, 0.25)]:
        item = SimpleNamespace(
            id=100 + age_h,
            title="Technical LLM Inference Release",
            description="Release notes.",
            published_at=now - timedelta(hours=age_h),
            has_pubdate=True,
            hn_points=250,
        )
        bd = compute_item_score(item, src, cluster_size=1, now=now, settings_obj=settings_recency_only)
        assert bd.recency_score == pytest.approx(expected_recency, rel=1e-6)
        assert bd.final_score == pytest.approx(expected_recency, rel=1e-6)

    # Verify component values and configurable weights
    custom_settings = Settings(
        _env_file=None,
        database_url="postgresql://postgres:postgres@localhost:5432/youtubeai_test",
        rank_weight_recency=0.40,
        rank_weight_source=0.30,
        rank_weight_trending=0.20,
        rank_weight_engagement=0.10,
        rank_clickbait_penalty=0.05,
    )
    clean_item = SimpleNamespace(
        id=42,
        title="Qwen 3 Technical Report and Benchmarks",
        description="Details.",
        published_at=now - timedelta(hours=6),
        has_pubdate=True,
        hn_points=400,
    )
    bd = compute_item_score(clean_item, src, cluster_size=3, now=now, settings_obj=custom_settings)
    assert bd.source_weight_score == pytest.approx(1.0)
    assert bd.trending_score == pytest.approx(0.5)
    assert bd.engagement_score == pytest.approx(0.8)
    assert bd.clickbait_penalty == 0.0
    expected_final = (
        0.40 * bd.recency_score
        + 0.30 * bd.source_weight_score
        + 0.20 * bd.trending_score
        + 0.10 * bd.engagement_score
    )
    assert bd.final_score == pytest.approx(expected_final, rel=1e-6)

    # Minimized clickbait penalty: max reduction is rank_clickbait_penalty (0.05)
    clickbait_item = SimpleNamespace(
        id=43,
        title="SHOCKING! This changes everything!! You won't believe this AI is dead!!!",
        description="Details.",
        published_at=now - timedelta(hours=6),
        has_pubdate=True,
        hn_points=400,
    )
    bd_cb = compute_item_score(clickbait_item, src, cluster_size=3, now=now, settings_obj=custom_settings)
    assert bd_cb.clickbait_penalty == 1.0
    assert bd.final_score - bd_cb.final_score == pytest.approx(0.05, rel=1e-6)

    # Undated clamp: even if published_at == now, has_pubdate=False clamps age_hours >= 36
    undated_item = SimpleNamespace(
        id=44,
        title="Undated GitHub Repo",
        published_at=now,
        has_pubdate=False,
        hn_points=None,
    )
    bd_undated = compute_item_score(undated_item, src, cluster_size=1, now=now, settings_obj=custom_settings)
    assert bd_undated.recency_score <= (0.5 ** (36.0 / 24.0)) + 1e-9


def test_entity_clustering_collapses_five_sources():
    now = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
    source_map = {
        i: Source(
            id=i,
            name=f"Source {i}",
            source_type="blog",
            source_kind="blog",
            feed_url=f"https://example.com/{i}.xml",
            rank=i,
        )
        for i in range(1, 7)
    }
    # Without embeddings, clustering falls back to title entities
    entity_items = [
        FeedItem(
            id=10 + i,
            source_id=i,
            external_id=f"ent:{i}",
            item_type="blog",
            title=title,
            url=f"https://news{i}.example.com/deepseek-r2",
            published_at=now - timedelta(hours=i),
            has_pubdate=True,
            embedding=None,
        )
        for i, title in enumerate(
            [
                "DeepSeek R2 Open Weights Release Notes",
                "DeepSeek R2 Benchmarks and Architecture Review",
                "Running DeepSeek R2 Locally with Ollama",
                "DeepSeek R2 Inference Costs Compared",
                "Why DeepSeek R2 Matters for Agents",
            ],
            start=1,
        )
    ] + [
        FeedItem(
            id=20,
            source_id=6,
            external_id="ent:6",
            item_type="blog",
            title="CUDA 13 Memory Allocator Improvements",
            url="https://news6.example.com/cuda13",
            published_at=now - timedelta(hours=1),
            has_pubdate=True,
            embedding=None,
        )
    ]

    entity_clusters = cluster_items_by_similarity(entity_items, source_map, threshold=0.86, now=now)
    assert len(entity_clusters) == 2
    assert sorted(c.cluster_size for c in entity_clusters) == [1, 5]
    five_cluster = next(c for c in entity_clusters if c.cluster_size == 5)
    assert sorted(five_cluster.cluster_source_names) == [f"Source {i}" for i in range(1, 6)]


def test_batched_short_summary_empty_guard_and_partial_retry(monkeypatch):
    calls: list[list[int]] = []

    async def _fake_fetch_transcript(video_id):
        return None

    async def _fake_run_llm_prompt(prompt: str, max_tokens: int = 1000, settings_override=None):
        # Extract requested item IDs from the prompt JSON block
        marker = "Items:\n"
        items_block = prompt.split(marker, 1)[1]
        requested = json.loads(items_block)
        req_ids = [it["id"] for it in requested]
        calls.append(req_ids)

        if len(calls) == 1:
            # ID 1 valid then duplicated, ID 2 too short (< 10 chars), ID 3 missing, ID 999 never requested
            return (
                "```json\n"
                + json.dumps(
                    [
                        {"id": 1, "short_summary": "vLLM 0.9 cuts KV cache memory by 35% in serving."},
                        {"id": 1, "short_summary": "Duplicate summary that must not replace the first."},
                        {"id": 2, "short_summary": "Too short"},
                        {"id": 999, "short_summary": "Unknown hallucinated ID summary."},
                    ]
                )
                + "\n```",
                "gemini:test",
            )
        # Retry should receive ONLY [2, 3] (never ID 1, and never empty-content ID 4!)
        return (
            json.dumps(
                [
                    {"id": 2, "short_summary": "LangGraph adds durable checkpointing for multi-agent graphs."},
                    {"id": 3, "short_summary": "Qwen 3 32B ships Apache-2.0 weights with 128k context."},
                ]
            ),
            "gemini:test",
        )

    monkeypatch.setattr("app.services.summarizer.fetch_youtube_transcript", _fake_fetch_transcript)
    monkeypatch.setattr("app.services.summarizer._run_llm_prompt", _fake_run_llm_prompt)

    settings = Settings(
        _env_file=None,
        database_url="postgresql://postgres:postgres@localhost:5432/youtubeai_test",
        llm_provider="gemini",
        gemini_api_key="fake-test-key",
        summary_batch_size=10,
        max_summary_retries=2,
    )

    items = [
        {"id": 1, "title": "vLLM 0.9", "source_name": "vLLM", "item_type": "blog", "description": "Memory optimizations for KV cache."},
        {"id": 2, "title": "LangGraph", "source_name": "LangChain", "item_type": "blog", "description": "Durable agent workflows."},
        {"id": 3, "title": "Qwen 3", "source_name": "Alibaba", "item_type": "blog", "description": "New open-weights release."},
        {"id": 4, "title": "Title Only Item", "source_name": "Blog", "item_type": "blog", "description": "   "},
        {"id": 5, "title": "Title Only Video", "source_name": "YT", "item_type": "video", "description": "", "external_id": "yt:vid5"},
    ]

    result = asyncio.run(summarize_short_batch(items, settings_override=settings))
    # IDs 4 and 5 had empty description + transcript -> skipped (never title-only)
    assert set(result.keys()) == {1, 2, 3}
    assert result[1].dev_relevance == 1  # the LLM left the rating out: neutral, and never asked again
    # Call 1 requested [1, 2, 3]; Retry call 2 requested ONLY failed/missing [2, 3]
    assert calls == [[1, 2, 3], [2, 3]]


def test_embed_texts_batch_sends_768_dim_and_l2_normalizes(monkeypatch):
    captured_payloads: list[dict] = []
    captured_urls: list[str] = []
    captured_headers: list[dict] = []

    class _FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            # Return non-unit 768-dim vectors to verify L2-normalization
            return {
                "embeddings": [
                    {"values": [3.0] + [0.0] * 767},
                    {"values": [1.0, 1.0] + [0.0] * 766},
                ]
            }

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, headers=None, json=None):
            captured_urls.append(url)
            captured_headers.append(headers or {})
            captured_payloads.append(json)
            return _FakeResp()

    monkeypatch.setattr("app.services.embeddings.httpx.AsyncClient", _FakeClient)

    settings = Settings(
        _env_file=None,
        database_url="postgresql://postgres:postgres@localhost:5433/youtubeai_test",
        gemini_api_key="fake-key",
        embedding_dimensions=768,
        embedding_model="gemini-embedding-001",
    )

    vectors = asyncio.run(embed_texts_batch(["first text", "second text"], settings_override=settings))
    assert len(vectors) == 2
    assert len(captured_payloads) == 1
    assert "key=" not in captured_urls[0]
    assert captured_headers[0].get("x-goog-api-key") == "fake-key"
    reqs = captured_payloads[0]["requests"]
    assert len(reqs) == 2
    assert all(r["outputDimensionality"] == 768 for r in reqs)
    assert all(r["model"] == "models/gemini-embedding-001" for r in reqs)

    for vec in vectors:
        assert vec is not None
        assert len(vec) == 768
        assert math.isclose(sum(x * x for x in vec), 1.0, rel_tol=1e-6)


def test_sample_brief_candidates_quotas_undated_cap_and_72h_fallback(pg_session):
    now = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)

    # Create sources across all 6 kinds
    kind_sources: dict[str, Source] = {}
    for idx, kind in enumerate(
        ["youtube", "blog", "github_release", "hacker_news", "arxiv", "github_trending"],
        start=1,
    ):
        src = Source(
            name=f"Source-{kind}" if kind != "github_trending" else "GitHub Trending (AI)",
            source_type="youtube" if kind == "youtube" else "blog",
            source_kind=kind,
            category="AI Engineering",
            feed_url=f"https://example.com/{kind}.xml",
            rank=idx,
            is_active=True,
        )
        pg_session.add(src)
        kind_sources[kind] = src
    pg_session.commit()

    # Add 10 dated items for a single blog source (must be capped at max_per_source <= 2)
    # Plus dated items for other kinds (total dated < 25 so undated pass runs)
    # Plus 24 undated GitHub Trending AI items at now - 36h (must be capped at 2)
    for i in range(10):
        pg_session.add(
            FeedItem(
                source_id=kind_sources["blog"].id,
                external_id=f"blog-flood-{i}",
                item_type="blog",
                title=f"AI Engineering Post {i}",
                url=f"https://example.com/blog/{i}",
                description="Engineering guide for LLM inference.",
                tags="Engineering",
                has_pubdate=True,
                published_at=now - timedelta(hours=30 + i),  # outside 24h -> triggers 72h fallback
            )
        )

    for kind in ("youtube", "github_release", "hacker_news", "arxiv"):
        for i in range(2):
            pg_session.add(
                FeedItem(
                    source_id=kind_sources[kind].id,
                    external_id=f"{kind}-{i}",
                    item_type="video" if kind == "youtube" else "blog",
                    title=f"{kind} AI Update {i}",
                    url=f"https://example.com/{kind}/{i}",
                    description="AI model and agent release details.",
                    tags="Models",
                    has_pubdate=True,
                    published_at=now - timedelta(hours=28 + i),
                )
            )

    for i in range(24):
        pg_session.add(
            FeedItem(
                source_id=kind_sources["github_trending"].id,
                external_id=f"gh-trend-{i}",
                item_type="blog",
                title=f"repo-{i}/ai-agent-tool",
                url=f"https://github.com/repo-{i}/ai-agent-tool",
                description="Autonomous AI coding agent framework.",
                tags="Agents",
                has_pubdate=False,
                published_at=now - timedelta(hours=36),
            )
        )
    pg_session.commit()

    # Because < 8 items exist in 24h, window falls back to 72h ("Last 3 days")
    selected, window_label, dist = sample_brief_candidates(pg_session, now=now)
    assert window_label == "Last 3 days"
    assert len(selected) > 0

    undated_selected = [it for it in selected if not it.has_pubdate]
    assert len(undated_selected) == 2

    per_source_counts: dict[int, int] = {}
    for it in selected:
        per_source_counts[it.source_id] = per_source_counts.get(it.source_id, 0) + 1
    assert max(per_source_counts.values()) <= 2
    assert dist.get("github_trending", 0) <= 2


def test_sample_brief_candidates_balanced_24h_quotas(pg_session):
    now = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
    # Create 3 sources per source_kind so per-source cap of 2 allows filling each kind's quota
    sources_by_kind: dict[str, list[Source]] = {}
    for k_idx, kind in enumerate(
        ["youtube", "blog", "github_release", "hacker_news", "arxiv", "github_trending"],
        start=1,
    ):
        sources_by_kind[kind] = []
        for s_idx in range(3):
            src = Source(
                name=f"{kind}-{s_idx}",
                source_type="youtube" if kind == "youtube" else "blog",
                source_kind=kind,
                category="AI & ML",
                feed_url=f"https://example.com/{kind}-{s_idx}.xml",
                rank=k_idx * 10 + s_idx,
                is_active=True,
            )
            pg_session.add(src)
            sources_by_kind[kind].append(src)
    pg_session.commit()

    for kind, src_list in sources_by_kind.items():
        for idx, src in enumerate(src_list):
            for j in range(3):
                pg_session.add(
                    FeedItem(
                        source_id=src.id,
                        external_id=f"{kind}-{idx}-{j}",
                        item_type="video" if kind == "youtube" else "blog",
                        title=f"{kind} AI release {idx}-{j}",
                        url=f"https://example.com/{kind}/{idx}/{j}",
                        description="LLM benchmark and agent update.",
                        tags="Models",
                        has_pubdate=True,
                        published_at=now - timedelta(hours=1 + idx + j),
                    )
                )
    pg_session.commit()

    selected, window_label, dist = sample_brief_candidates(pg_session, now=now)
    assert window_label == "Last 24 hours"
    assert len(selected) == 25
    assert len(dist) >= 5
    # No single kind dominates (> 35% of 25 = 8.75)
    assert max(dist.values()) / len(selected) <= 0.35


def test_enforce_max_kind_share_drops_lowest_priority_non_trending_items():
    def entry(name, kind, cluster_size=1):
        return (SimpleNamespace(cluster_size=cluster_size), name, kind, "Models", "")

    prepared = [entry(f"blog{i}", "blog") for i in range(5)] + [
        entry("blog-trending", "blog", cluster_size=3),
        entry("yt0", "youtube"),
        entry("yt1", "youtube"),
        entry("arxiv0", "arxiv"),
        entry("arxiv1", "arxiv"),
    ]
    kept = [e[1] for e in _enforce_max_kind_share(prepared, max_share=0.35)]
    assert kept == ["blog0", "blog-trending", "yt0", "yt1", "arxiv0", "arxiv1"]


def test_generate_and_store_daily_brief_sections_and_zero_llm_read(pg_session, monkeypatch):
    now = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)

    # Create 5 sources so a trending story across 4 sources is detected
    sources = []
    for i in range(5):
        s = Source(
            name=f"AI Outlet {i}",
            source_type="blog",
            source_kind="blog" if i < 4 else "arxiv",
            category="AI & ML",
            feed_url=f"https://outlet{i}.example.com/feed.xml",
            rank=i + 1,
            is_active=True,
        )
        pg_session.add(s)
        sources.append(s)
    pg_session.commit()

    # 4 sources cover "DeepSeek R2" -> Trending (3+ sources)
    for i in range(4):
        pg_session.add(
            FeedItem(
                source_id=sources[i].id,
                external_id=f"trend-ds-{i}",
                item_type="blog",
                title=f"DeepSeek R2 Model Launch Coverage {i}",
                url=f"https://outlet{i}.example.com/deepseek-r2",
                short_summary="DeepSeek R2 ships open weights with faster MoE routing.",
                description="Full launch details for DeepSeek R2.",
                tags="Models",
                has_pubdate=True,
                published_at=now - timedelta(hours=1 + i),
            )
        )

    # Distinct items for each of the 5 sections
    section_items = [
        ("Models", "Claude 4 Sonnet Coding Update", sources[0].id),
        ("Agents", "LangGraph Multi-Agent Checkpointing", sources[1].id),
        ("Engineering", "Production RAG Evaluation Harness", sources[2].id),
        ("Research", "Sparse Attention Scaling Laws Paper", sources[4].id),
        ("Systems", "CUDA FP8 Kernel Optimization Guide", sources[3].id),
    ]
    for idx, (tag, title, sid) in enumerate(section_items):
        pg_session.add(
            FeedItem(
                source_id=sid,
                external_id=f"sec-{tag}-{idx}",
                item_type="blog",
                title=title,
                url=f"https://example.com/sec/{tag.lower()}",
                short_summary=f"Concise update about {title}.",
                description=f"Detailed developer notes on {title}.",
                tags=tag,
                has_pubdate=True,
                published_at=now - timedelta(hours=2 + idx),
            )
        )
    pg_session.commit()

    brief_row = asyncio.run(generate_and_store_daily_brief(pg_session, now=now))
    assert isinstance(brief_row, DailyBrief)
    assert brief_row.item_count >= 6

    # Check markdown ordering: Trending (3+ sources) FIRST, then Models, Agents, Engineering, Research, Systems
    md = brief_row.brief_markdown
    expected_headings = [
        "## Trending (3+ sources)",
        "## Models",
        "## Agents",
        "## Engineering",
        "## Research",
        "## Systems",
    ]
    positions = [md.index(h) for h in expected_headings]
    assert positions == sorted(positions)

    # Now forbid any LLM calls and read via get_stored_daily_brief
    def _forbid_llm(*args, **kwargs):
        raise AssertionError("get_stored_daily_brief must make 0 LLM calls")

    monkeypatch.setattr("app.services.summarizer._run_llm_prompt", _forbid_llm)
    monkeypatch.setattr("app.services.brief._run_llm_prompt", _forbid_llm)

    stored = get_stored_daily_brief(pg_session)
    assert stored.cached is True
    assert len(stored.trending) == 1
    assert stored.trending[0].source_count == 4
    assert list(stored.sections.keys()) == BRIEF_SECTIONS_ORDER
    for sec in BRIEF_SECTIONS_ORDER:
        assert len(stored.sections[sec]) >= 1
        assert stored.sections[sec][0].what_changed
        assert stored.sections[sec][0].why_it_matters
        assert stored.sections[sec][0].url

    # Unrelated titles from two sources, joined only by stored embeddings at cosine 0.91
    vec_a = [1.0] + [0.0] * 767
    vec_b = [0.91, math.sqrt(1 - 0.91**2)] + [0.0] * 766
    for idx, (title, vec) in enumerate(
        [("Tokenizer Quirks in Multilingual Corpora", vec_a), ("Postgres Vacuum Tips for Busy Teams", vec_b)]
    ):
        pg_session.add(
            FeedItem(
                source_id=sources[idx].id,
                external_id=f"embedded-{idx}",
                item_type="blog",
                title=title,
                url=f"https://example.com/embedded/{idx}",
                has_pubdate=True,
                embedding=vec,
                published_at=now - timedelta(hours=3),
            )
        )
    pg_session.commit()

    # 11 items -> the 4-source story, 5 section items, and the embedded pair
    assert rebuild_ranked_feed_cache(pg_session, now=now) == 7
    cached_rows = pg_session.query(RankedFeedCache).all()
    assert sorted(r.cluster_size for r in cached_rows) == [1, 1, 1, 1, 1, 2, 4]


def test_normalize_url_preserves_video_and_hn_ids_while_stripping_tracking():
    # Two distinct YouTube videos must NOT normalize to the same string
    yt_a = _normalize_url("https://www.youtube.com/watch?v=aaa111")
    yt_b = _normalize_url("https://www.youtube.com/watch?v=bbb222")
    assert yt_a == "youtube.com/watch?v=aaa111"
    assert yt_b == "youtube.com/watch?v=bbb222"
    assert yt_a != yt_b

    # youtu.be shortlink and youtube.com/watch with tracking params canonicalize identically
    assert _normalize_url("https://youtu.be/aaa111?si=xyz") == yt_a
    assert _normalize_url("https://www.youtube.com/watch?v=aaa111&feature=share") == yt_a

    # Two distinct Hacker News discussions remain distinct
    hn_a = _normalize_url("https://news.ycombinator.com/item?id=1001")
    hn_b = _normalize_url("https://news.ycombinator.com/item?id=2002")
    assert hn_a != hn_b

    # Tracking parameters are stripped from blog URLs
    assert (
        _normalize_url("https://example.com/post/?utm_source=rss&ref=hn")
        == "example.com/post"
    )

    # Unrelated YouTube videos must stay separate clusters
    now = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
    src_a = SimpleNamespace(id=1, name="Channel A", source_kind="youtube", rank=1)
    src_b = SimpleNamespace(id=2, name="Channel B", source_kind="youtube", rank=2)
    vid_a = SimpleNamespace(
        id=101,
        source_id=1,
        item_type="video",
        title="Inside Quantum Error Correction",
        url="https://www.youtube.com/watch?v=aaa111",
        has_pubdate=True,
        published_at=now - timedelta(hours=1),
        embedding=None,
    )
    vid_b = SimpleNamespace(
        id=102,
        source_id=2,
        item_type="video",
        title="Training Small Vision Transformers",
        url="https://www.youtube.com/watch?v=bbb222",
        has_pubdate=True,
        published_at=now - timedelta(hours=2),
        embedding=None,
    )
    clusters = cluster_items_by_similarity(
        items=[vid_a, vid_b],
        source_map={1: src_a, 2: src_b},
        now=now,
    )
    assert len(clusters) == 2


def _feed_item(item_id, source, kind="blog", relevance=None):
    return SimpleNamespace(
        id=item_id,
        title=f"Story {item_id}",
        description="",
        source_name=source,
        source_kind=kind,
        dev_brief=SimpleNamespace(impact_label="", dev_relevance=relevance),
    )


def test_today_curation_and_must_know_selection():
    items = [
        _feed_item(1, "Blog A"),
        _feed_item(2, "arXiv cs.AI", kind="arxiv", relevance=3),
        _feed_item(3, "Blog A"),
        _feed_item(4, "Blog A"),
        _feed_item(5, "Blog B"),
        _feed_item(6, "Blog C", relevance=0),
        _feed_item(7, "Blog C", relevance=1),
        _feed_item(8, "Blog D", relevance=3),
    ]
    # arXiv and off-topic hidden, rank order kept, at most 2 per source
    today = _curate_today_items(items)
    assert [it.id for it in today] == [1, 3, 5, 7, 8]
    # Rated 3 first, one per source, and industry chatter (rated 1) is not "must know"
    assert [it.id for it in _select_must_know(today)] == [8, 1, 5]


def test_developer_relevance_outranks_fresher_off_topic_items():
    now = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)
    cfg = Settings(_env_file=None, database_url="postgresql://u:p@host:5432/db")

    def score(title, age_hours, rank, kind, relevance, impact=""):
        item = SimpleNamespace(
            id=1, title=title, description="", has_pubdate=True, hn_points=None,
            published_at=now - timedelta(hours=age_hours),
            dev_brief={"dev_relevance": relevance, "impact_label": impact},
        )
        return compute_item_score(item, SimpleNamespace(rank=rank, source_kind=kind), 1, now, cfg).final_score

    stream = score("Traditional X-Mas Stream", 1, 4, "youtube", 0)
    release = score("v0.36.0", 48, 21, "github_release", 3)
    assert release > stream
    assert score("SDK 3.0", 48, 21, "github_release", 3, impact="BREAKING") > release


def test_release_titles_carry_the_project_name():
    assert _release_title("v0.36.0", "vllm-project/vllm") == "vllm v0.36.0"
    assert _release_title("langgraph==1.3.6", "langchain-ai/langgraph") == "langgraph==1.3.6"


def test_next_sync_counts_from_last_sync_not_from_restart():
    now, hour = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc), timedelta(hours=1)
    assert _next_sync_at(now - timedelta(minutes=50), now, hour) == now + timedelta(minutes=10)
    assert _next_sync_at(now - timedelta(days=2), now, hour) == now
    assert _next_sync_at(None, now, hour) == now + hour


def test_backfill_rates_recent_items_once_and_skips_nightly_builds(pg_session, monkeypatch):
    now = datetime.now(timezone.utc)
    sources = {
        kind: Source(name=f"src-{kind}", source_type="blog", source_kind=kind, feed_url=f"https://e.com/{kind}")
        for kind in ("blog", "github_release", "paused")
    }
    sources["paused"].is_active = False
    pg_session.add_all(sources.values())
    pg_session.flush()

    def add(title, kind, **extra):
        item = FeedItem(
            source_id=sources[kind].id, external_id=title, item_type="blog", title=title,
            url=f"https://e.com/{title}", description="Some release notes.",
            published_at=extra.pop("published_at", now - timedelta(hours=1)), **extra,
        )
        pg_session.add(item)
        return item

    post = add("Repo post", "blog")
    release = add("v2.0.1", "github_release", short_summary="Old summary.", dev_brief={"stack_tags": []})
    add("b13734", "github_release")
    add("Paused post", "paused")
    add("Old post", "blog", short_summary="Old.", published_at=now - timedelta(days=20))
    pg_session.commit()

    prompts = []

    async def _fake_llm(prompt, max_tokens=1000, settings_override=None):
        requested = json.loads(prompt.split("Items:\n", 1)[1])
        prompts.append({it["title"] for it in requested})
        return json.dumps([
            {"id": it["id"], "short_summary": "A clear new summary.", "why_care": "Saves you time.",
             "is_breaking": True, "dev_relevance": 3}
            for it in requested
        ]), "gemini:test"

    monkeypatch.setattr("app.services.summarizer._run_llm_prompt", _fake_llm)
    cfg = Settings(_env_file=None, llm_provider="gemini", gemini_api_key="fake")

    assert asyncio.run(backfill_missing_short_summaries(pg_session, 10, settings_override=cfg)) == 2
    assert asyncio.run(backfill_missing_short_summaries(pg_session, 10, settings_override=cfg)) == 0
    assert prompts == [{"Repo post", "v2.0.1"}]
    assert release.short_summary == "A clear new summary."
    assert post.dev_brief["why_care"] == "Saves you time."
    # The LLM's "breaking" flag counts for releases only
    assert (release.dev_brief["impact_label"], post.dev_brief["impact_label"]) == ("BREAKING", "")


def test_grouped_releases_show_the_newest_unless_an_older_one_is_breaking():
    def release(day, breaking=False):
        return FeedItemOut(
            id=day, source_id=1, source_name="anthropics/claude-code", source_category="AI Coding Tools",
            source_kind="github_release", external_id=str(day), item_type="blog", title=f"claude-code v2.1.{day}",
            url="https://e.com", thumbnail_url=None, author=None, description=None, ai_summary=None, tags=[],
            published_at=datetime(2026, 12, day, tzinfo=timezone.utc),
            fetched_at=datetime(2026, 12, day, tzinfo=timezone.utc),
            dev_brief=DevBriefOut(is_breaking=breaking),
        )

    # Older release ranks first, but the card must show the newest version
    assert [it.title for it in group_repo_releases([release(5), release(8), release(6)])] == ["claude-code v2.1.8 (+2 more)"]
    assert [it.id for it in group_repo_releases([release(8), release(6, breaking=True)])] == [6]


def test_brief_widens_the_window_when_today_is_only_off_topic(pg_session):
    now = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)
    src = Source(name="S", source_type="blog", source_kind="blog", feed_url="https://e.com/s")
    pg_session.add(src)
    pg_session.flush()
    for n in range(10):
        off_topic = n < 8
        pg_session.add(FeedItem(
            source_id=src.id, external_id=str(n), item_type="blog", title=f"AI story number {n}",
            url=f"https://e.com/{n}", description="Text.",
            published_at=now - timedelta(hours=2 if off_topic else 40),
            dev_brief={"dev_relevance": 0 if off_topic else 3},
        ))
    pg_session.commit()
    items, label, _ = sample_brief_candidates(pg_session, now=now)
    assert label == "Last 3 days"
    assert items and all(it.dev_brief["dev_relevance"] == 3 for it in items)


@pytest.mark.parametrize("provider_down, expected_rating, max_calls", [(False, 1, 12), (True, None, 1)])
def test_unratable_items_do_not_cause_endless_llm_calls(monkeypatch, provider_down, expected_rating, max_calls):
    calls = []

    async def _fake_llm(prompt, max_tokens=1000, settings_override=None):
        calls.append(prompt)
        return (None, "fallback") if provider_down else ("Sorry, I can't help with that.", "gemini:test")

    monkeypatch.setattr("app.services.summarizer._run_llm_prompt", _fake_llm)
    cfg = Settings(_env_file=None, llm_provider="gemini", gemini_api_key="fake", summary_batch_size=10)
    items = [{"id": n, "title": f"T{n}", "item_type": "blog", "description": "Some release text."} for n in range(10)]
    result = asyncio.run(summarize_short_batch(items, settings_override=cfg))
    # Refused items get a neutral rating (never retried); an outage leaves them unrated for the next sync
    assert {entry.dev_relevance for entry in result.values()} == {expected_rating}
    assert len(result) == 10 and len(calls) <= max_calls
