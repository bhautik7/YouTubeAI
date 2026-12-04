import asyncio
import json
import math
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import func, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.config import Settings, get_settings
from app.main import app
from app.models import FeedItem, RateLimit, Source
from app.services import fetcher, summarizer
from app.services.brief import (
    BRIEF_SECTIONS_ORDER,
    _assemble_brief_structures,
    _build_clusters_and_skeleton,
    get_stored_daily_brief,
    sample_brief_candidates,
)
from app.services.rag import _parse_ask_json, validate_and_strip_citations
from app.services.ranking import (
    cluster_items_by_similarity,
    compute_item_score,
    cosine_similarity,
)
from app.services.rate_limit import check_and_increment_rate_limit, extract_client_ip
from app.services.rss import render_rss_feed


# ---------------------------------------------------------------------------
# 1. Config Edge Cases & Whitespace Fallback Bug
# ---------------------------------------------------------------------------


def test_config_database_url_variants_and_weights():
    for bad in ("", "   ", "sqlite://", "SQLITE://", "SqLiTe:///./local.db"):
        with pytest.raises(ValueError, match="PostgreSQL"):
            _ = Settings(_env_file=None, database_url=bad, postgres_url="").normalized_database_url

    assert (
        Settings(
            _env_file=None,
            database_url="postgres://u:p@host:5432/db",
            postgres_url="",
        ).normalized_database_url
        == "postgresql+psycopg://u:p@host:5432/db"
    )
    assert (
        Settings(
            _env_file=None,
            database_url="",
            postgres_url="postgresql://u:p@host:5432/db",
        ).normalized_database_url
        == "postgresql+psycopg://u:p@host:5432/db"
    )
    assert (
        Settings(
            _env_file=None,
            database_url="postgresql+psycopg://u:p@host:5432/db",
            postgres_url="",
        ).normalized_database_url
        == "postgresql+psycopg://u:p@host:5432/db"
    )

    with pytest.raises(Exception):
        _ = Settings(
            _env_file=None,
            database_url="postgresql://u:p@host:5432/db",
            rank_weight_recency="not-a-float",
        )


def test_regression_whitespace_database_url_should_fallback_to_postgres_url():
    """BUG: whitespace-only DATABASE_URL masks POSTGRES_URL instead of falling back."""
    s = Settings(
        _env_file=None,
        database_url="   ",
        postgres_url="postgresql://user:pass@localhost:5432/youtubeai",
    )
    assert s.normalized_database_url == "postgresql+psycopg://user:pass@localhost:5432/youtubeai"


# ---------------------------------------------------------------------------
# 2. Fetcher Edge Cases (Dates, GitHub Releases, arXiv RSS, HN Points)
# ---------------------------------------------------------------------------


def test_fetcher_dates_github_releases_arxiv_and_hn_points(monkeypatch):
    now = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)

    # Malformed & empty dates fall back to now - 36h with has_pubdate=False
    for entry in (
        {},
        {"published": "", "updated": "   "},
        {"published": "not-a-date", "updated": "32 Oct 2026 99:99:99"},
    ):
        dt, has_pub = fetcher.parse_published_datetime(entry, now=now)
        assert has_pub is False
        assert dt == now - timedelta(hours=36)

    # RFC 2822 vs ISO dates normalize to UTC with has_pubdate=True
    dt_rfc, ok_rfc = fetcher.parse_published_datetime(
        {"published": "Thu, 03 Dec 2026 14:30:00 -0500"}, now=now
    )
    dt_iso, ok_iso = fetcher.parse_published_datetime(
        {"published": "2026-12-03T19:30:00Z"}, now=now
    )
    assert ok_rfc is True and ok_iso is True
    assert dt_rfc == dt_iso == datetime(2026, 12, 3, 19, 30, tzinfo=timezone.utc)

    # GitHub Releases Atom <entry>
    gh_atom = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>tag:github.com,2008:Repository/1/v0.9.1</id>
        <updated>2026-12-03T18:00:00Z</updated>
        <link rel="alternate" href="https://github.com/ollama/ollama/releases/tag/v0.9.1"/>
        <title>v0.9.1</title>
        <content type="html">&lt;p&gt;Support Qwen3 MoE and CUDA 12.8.&lt;/p&gt;</content>
        <author><name>jmorganca</name></author>
      </entry>
    </feed>"""
    gh_src = Source(
        id=2,
        name="ollama/ollama",
        source_type="blog",
        source_kind="github_release",
        category="Systems & Infra",
        feed_url="https://github.com/ollama/ollama/releases.atom",
    )
    gh_items = fetcher.parse_feed_xml(gh_atom, gh_src, now=now)
    assert len(gh_items) == 1
    assert gh_items[0]["has_pubdate"] is True
    assert "Qwen3" in gh_items[0]["description"]

    # arXiv RSS 1.0 (RDF + dc:date)
    arxiv_rdf = """<?xml version="1.0" encoding="UTF-8"?>
    <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
             xmlns="http://purl.org/rss/1.0/"
             xmlns:dc="http://purl.org/dc/elements/1.1/">
      <channel rdf:about="http://arxiv.org/"><title>cs.AI</title><link>http://arxiv.org/</link></channel>
      <item rdf:about="https://arxiv.org/abs/2612.00001">
        <title>Reasoning in Sparse Transformers</title>
        <link>https://arxiv.org/abs/2612.00001</link>
        <description>Abstract: We study sparse attention scaling.</description>
        <dc:date>2026-12-03T05:00:00Z</dc:date>
      </item>
    </rdf:RDF>"""
    arxiv_src = Source(
        id=3,
        name="arXiv cs.AI",
        source_type="blog",
        source_kind="arxiv",
        category="AI Research",
        feed_url="https://rss.arxiv.org/rss/cs.AI",
    )
    arxiv_items = fetcher.parse_feed_xml(arxiv_rdf, arxiv_src, now=now)
    assert len(arxiv_items) == 1
    assert arxiv_items[0]["has_pubdate"] is True
    assert arxiv_items[0]["published_at"] == datetime(2026, 12, 3, 5, 0, tzinfo=timezone.utc)

    # HN Points: 99 vs 100 vs missing Points: inside sync_feed_items
    pub_str = (now - timedelta(hours=1)).strftime("%a, %d %b %Y %H:%M:%S +0000")
    hn_rss = f"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Hacker News (AI)</title>
      <item><title>AI Model 99</title><link>https://news.ycombinator.com/item?id=99</link><pubDate>{pub_str}</pubDate><description>Points: 99</description></item>
      <item><title>AI Model 100</title><link>https://news.ycombinator.com/item?id=100</link><pubDate>{pub_str}</pubDate><description>Points: 100</description></item>
      <item><title>AI Model NoPts</title><link>https://news.ycombinator.com/item?id=101</link><pubDate>{pub_str}</pubDate><description>AI architecture notes</description></item>
    </channel></rss>"""
    hn_src = Source(
        id=4,
        name="Hacker News (AI)",
        source_type="blog",
        source_kind="hacker_news",
        category="AI Engineering",
        feed_url="https://hn.ex/rss",
        rank=14,
        is_active=True,
    )

    class _FakeQuery:
        def __init__(self, model):
            self.model = model

        def filter(self, *a):
            return self

        def order_by(self, *a):
            return self

        def all(self):
            return [hn_src] if self.model is Source else []

        def first(self):
            return None

    class _FakeSess:
        def __init__(self):
            self.added = []

        def query(self, model):
            return _FakeQuery(model)

        def add(self, obj):
            self.added.append(obj)

        def commit(self):
            pass

    class _FakeResp:
        def __init__(self, text):
            self.text = text

        def raise_for_status(self):
            pass

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, follow_redirects=True):
            return _FakeResp(hn_rss)

    monkeypatch.setattr(fetcher.httpx, "AsyncClient", _FakeClient)
    sess = _FakeSess()
    stats = asyncio.run(fetcher.sync_feed_items(sess))
    assert stats.new_items == 2
    assert [(it.title, it.hn_points) for it in sess.added] == [
        ("AI Model 100", 100),
        ("AI Model NoPts", None),
    ]


# ---------------------------------------------------------------------------
# 3. Summarizer Edge Cases & Prose-Before-Fenced-JSON Bug
# ---------------------------------------------------------------------------


def test_summarizer_empty_guard_fences_partial_retry_and_dup_unknown_ids(monkeypatch):
    calls: list[list[int]] = []

    async def _fake_tx(vid):
        return None

    async def _fake_llm(prompt: str, max_tokens: int = 1000, settings_override=None):
        req = json.loads(prompt.split("Items:\n", 1)[1])
        req_ids = [it["id"] for it in req]
        calls.append(req_ids)
        if len(calls) == 1:
            return (
                "```json\n"
                + json.dumps(
                    [
                        {"id": 1, "short_summary": "First valid summary for item one."},
                        {"id": 1, "short_summary": "Duplicate valid summary for item one."},
                        {"id": 2, "short_summary": "bad"},
                        {"id": 999, "short_summary": "Unknown hallucinated ID summary."},
                    ]
                )
                + "\n```",
                "gemini:test",
            )
        return (
            json.dumps([{"id": 2, "short_summary": "Recovered valid summary for item two."}]),
            "gemini:test",
        )

    monkeypatch.setattr(summarizer, "fetch_youtube_transcript", _fake_tx)
    monkeypatch.setattr(summarizer, "_run_llm_prompt", _fake_llm)

    settings = Settings(
        _env_file=None,
        database_url="postgresql://u:p@host:5432/db",
        llm_provider="gemini",
        gemini_api_key="fake-key",
        summary_batch_size=10,
        max_summary_retries=2,
    )
    items = [
        {"id": 1, "title": "One", "source_name": "S1", "item_type": "blog", "description": "Valid body 1."},
        {"id": 2, "title": "Two", "source_name": "S2", "item_type": "blog", "description": "Valid body 2."},
        {"id": 3, "title": "Title Only Video", "source_name": "YT", "item_type": "video", "description": "  ", "external_id": "yt:v3"},
    ]
    res = asyncio.run(summarizer.summarize_short_batch(items, settings_override=settings))
    assert set(res.keys()) == {1, 2}
    assert 3 not in res
    assert 999 not in res
    assert calls == [[1, 2], [2]]


def test_regression_summarizer_prose_with_bracket_before_fenced_json():
    """BUG: prose containing '[1]' before a ```json fence breaks array extraction."""
    raw = (
        "Here is the summary for [1]:\n"
        "```json\n"
        '[{"id": 1, "short_summary": "Valid summary inside fenced JSON block."}]\n'
        "```"
    )
    parsed = summarizer._parse_batch_summary_response(raw, {1})
    assert parsed == {1: "Valid summary inside fenced JSON block."}


# ---------------------------------------------------------------------------
# 4. Ranking & Brief Edge Cases
# ---------------------------------------------------------------------------


def test_ranking_extreme_ages_ranks_and_cosine_clustering():
    now = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
    cfg = Settings(_env_file=None, database_url="postgresql://u:p@host:5432/db")

    # Future published_at clamps age_hours >= 0 -> recency_score == 1.0
    future_it = SimpleNamespace(
        id=1, title="Future AI", published_at=now + timedelta(hours=5), has_pubdate=True, hn_points=None
    )
    bd_future = compute_item_score(future_it, SimpleNamespace(rank=0, source_kind="blog"), 1, now, cfg)
    assert bd_future.recency_score == pytest.approx(1.0)
    assert bd_future.source_weight_score == pytest.approx(1.0)

    # rank=999 clamps source_weight_score == 0.0; age=1000h decays cleanly near 0
    old_it = SimpleNamespace(
        id=2, title="Old AI", published_at=now - timedelta(hours=1000), has_pubdate=True, hn_points=None
    )
    bd_old = compute_item_score(old_it, SimpleNamespace(rank=999, source_kind="blog"), 1, now, cfg)
    assert bd_old.source_weight_score == pytest.approx(0.0)
    assert 0.0 <= bd_old.recency_score < 1e-10

    # Zero vectors must yield 0.0 cosine similarity and never collapse distinct items
    assert cosine_similarity([0.0] * 768, [0.0] * 768) == 0.0

    # 5-source clustering with orthogonal tilt at cos=0.87 (collapses) vs cos=0.85 (splits)
    source_map = {
        i: Source(id=i, name=f"Src{i}", source_type="blog", source_kind="blog", feed_url=f"https://s{i}.ex/rss", rank=i)
        for i in range(1, 6)
    }

    def _tilted(cos_val: float, orth_dim: int) -> list[float]:
        v = [0.0] * 768
        v[0] = cos_val
        v[orth_dim] = math.sqrt(max(0.0, 1.0 - cos_val * cos_val))
        return v

    base = _tilted(1.0, 1)
    for cos_val, expected_clusters in [(0.87, 1), (0.85, 5)]:
        items = [
            FeedItem(
                id=i,
                source_id=i,
                external_id=f"c:{cos_val}:{i}",
                item_type="blog",
                title=f"Distinct Angle {i}",
                url=f"https://s{i}.ex/{i}",
                published_at=now - timedelta(minutes=i),
                has_pubdate=True,
                embedding=base if i == 1 else _tilted(cos_val, i),
            )
            for i in range(1, 6)
        ]
        clusters = cluster_items_by_similarity(items, source_map, threshold=0.86, now=now, settings=cfg)
        assert len(clusters) == expected_clusters


def test_brief_undated_flooding_section_order_and_empty_fallback():
    now = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
    cfg = Settings(_env_file=None, database_url="postgresql://u:p@host:5432/db")

    gh_src = Source(
        id=99,
        name="GitHub Trending (AI)",
        source_type="blog",
        source_kind="github_trending",
        category="Open Source AI",
        feed_url="https://gh.ex/py.xml",
        rank=15,
        is_active=True,
    )
    dated_sources = [
        Source(
            id=i,
            name=f"Src {i}",
            source_type="youtube" if i == 5 else "blog",
            source_kind=["blog", "arxiv", "github_release", "hacker_news", "youtube"][i % 5],
            category="AI",
            feed_url=f"https://b{i}.ex/rss",
            rank=i,
            is_active=True,
        )
        for i in range(1, 6)
    ]
    pool = [
        FeedItem(
            id=100 + i,
            source_id=99,
            source=gh_src,
            external_id=f"gh:{i}",
            item_type="blog",
            title=f"AI Repo {i}",
            url=f"https://github.com/r/{i}",
            description="AI agent repo",
            tags="Agents",
            has_pubdate=False,
            published_at=now - timedelta(hours=36),
        )
        for i in range(30)
    ] + [
        FeedItem(
            id=1 + i,
            source_id=dated_sources[i % 5].id,
            source=dated_sources[i % 5],
            external_id=f"d:{i}",
            item_type="video" if dated_sources[i % 5].source_type == "youtube" else "blog",
            title=f"LLM Update {i}",
            url=f"https://d{i}.ex/{i}",
            description="LLM inference",
            tags=BRIEF_SECTIONS_ORDER[i % 5],
            has_pubdate=True,
            published_at=now - timedelta(hours=1 + i),
        )
        for i in range(10)
    ]

    class _FakeQuery:
        def __init__(self, rows):
            self._rows = rows

        def options(self, *a, **k):
            return self

        def join(self, *a, **k):
            return self

        def filter(self, *a, **k):
            return self

        def order_by(self, *a, **k):
            return self

        def first(self):
            return None

        def all(self):
            return self._rows

    class _FakeSess:
        def __init__(self, rows):
            self._rows = rows

        def query(self, *a, **k):
            return _FakeQuery(self._rows)

    selected, wlabel, _ = sample_brief_candidates(_FakeSess(pool), now=now, settings_obj=cfg)
    assert sum(1 for it in selected if not it.has_pubdate) <= 2
    assert sum(1 for it in selected if it.has_pubdate) == 10

    prep, _ = _build_clusters_and_skeleton(selected, now, cfg)
    _, sections = _assemble_brief_structures(prep)
    assert list(sections.keys()) == BRIEF_SECTIONS_ORDER

    empty_resp = get_stored_daily_brief(_FakeSess([]), now=now, settings_obj=cfg)
    assert empty_resp.item_count == 0
    assert empty_resp.provider == "fallback"
    assert "No recent AI items available yet" in empty_resp.brief


# ---------------------------------------------------------------------------
# 5. RAG, Rate Limit, RSS, Cron Auth & SQL Compilation Edge Cases
# ---------------------------------------------------------------------------


def test_rag_citations_rate_limit_and_postgres_sql_compilation():
    allowed = {1, 2}
    text1, ids1 = validate_and_strip_citations("A [1, 2, 999], B [id:999], C [id: 1, 999].", [999], allowed)
    assert text1 == "A [1, 2], B, C [id: 1]."
    assert ids1 == [1, 2]

    text2, ids2 = validate_and_strip_citations("Dup [id: 1] and [id: 1] and [1, 1, 999].", [1, 1], allowed)
    assert text2 == "Dup [id: 1] and [id: 1] and [1]."
    assert ids2 == [1]

    assert _parse_ask_json('```json\n{"answer": "Hello [id: 1]", "cited_ids": ["1", "x"]}\n```') == (
        "Hello [id: 1]",
        [1],
    )

    assert extract_client_ip(
        SimpleNamespace(headers={"x-forwarded-for": " , , "}, client=SimpleNamespace(host="10.0.0.2"))
    ) == "10.0.0.2"

    # SQL compilation checks against Postgres dialect
    pg_dialect = postgresql.dialect()
    now = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
    rl_stmt = (
        pg_insert(RateLimit)
        .values(ip_address="1.2.3.4", endpoint="ask", window_start=now, request_count=1)
        .on_conflict_do_update(
            index_elements=["ip_address", "endpoint", "window_start"],
            set_={"request_count": RateLimit.request_count + 1},
        )
        .returning(RateLimit.request_count)
    )
    rl_sql = str(rl_stmt.compile(dialect=pg_dialect))
    assert "ON CONFLICT (ip_address, endpoint, window_start) DO UPDATE" in rl_sql
    assert "RETURNING rate_limits.request_count" in rl_sql

    ts_q = func.websearch_to_tsquery("english", "vLLM")
    vec_sql = str(
        select(FeedItem.id)
        .join(FeedItem.source)
        .where(Source.is_active.is_(True), FeedItem.embedding.is_not(None))
        .order_by(FeedItem.embedding.cosine_distance([0.1] * 768).asc())
        .limit(20)
        .compile(dialect=pg_dialect)
    )
    fts_sql = str(
        select(FeedItem.id)
        .join(FeedItem.source)
        .where(Source.is_active.is_(True), FeedItem.search_tsv.op("@@")(ts_q))
        .order_by(func.ts_rank(FeedItem.search_tsv, ts_q).desc())
        .limit(20)
        .compile(dialect=pg_dialect)
    )
    assert "<=>" in vec_sql
    assert "websearch_to_tsquery" in fts_sql and "ts_rank" in fts_sql

    # Non-UTC timezone rounding & limit=0 enforcement
    class _RLSess:
        def __init__(self):
            self.params = None

        def execute(self, stmt):
            self.params = stmt.compile().params
            return SimpleNamespace(scalar_one=lambda: 1)

        def commit(self):
            pass

    rl_sess = _RLSess()
    tz_minus_5 = timezone(timedelta(hours=-5))
    allowed_flag, cnt, retry_after = check_and_increment_rate_limit(
        rl_sess, "1.2.3.4", limit=0, now=datetime(2026, 12, 3, 23, 30, tzinfo=tz_minus_5)
    )
    assert allowed_flag is False and cnt == 1 and retry_after == 1800
    assert rl_sess.params["window_start"] == datetime(2026, 12, 4, 4, 0, tzinfo=timezone.utc)


def test_rss_xml_escapes_special_chars_and_control_chars():
    now = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
    item = SimpleNamespace(
        id=1,
        external_id="x&<1>\"'",
        title="Title & < > ]]> ' \" \x00\x07\x0b\x1f\x7f",
        url="https://example.com/?a=1&b=2",
        short_summary="Desc ]]> & <script> \x01\x08",
        description="",
        tags="Models & Agents",
        published_at=now,
        source=None,
    )
    xml_out = render_rss_feed([item], "https://ex.com/?x=1&y=\"2\"")
    root = ET.fromstring(xml_out)
    assert root.find("./channel/item/title").text == "Title & < > ]]> ' \" "


def test_regression_rss_xml_rejects_xml10_noncharacters_ufffe_uffff():
    """BUG: render_rss_feed leaves U+FFFE / U+FFFF unstripped, producing invalid XML."""
    now = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
    item = SimpleNamespace(
        id=1,
        external_id="bad-unicode",
        title="Bad XML char \ufffe here",
        url="https://example.com/1",
        short_summary="Also \uffff here",
        description="",
        tags="Models",
        published_at=now,
        source=None,
    )
    xml_out = render_rss_feed([item], "https://ex.com")
    root = ET.fromstring(xml_out)
    assert "Bad XML char" in root.find("./channel/item/title").text


def test_regression_verify_cron_secret_non_ascii_header_returns_401_not_500(monkeypatch):
    """BUG: hmac.compare_digest(str, str) raises TypeError (500) on non-ASCII Latin-1 headers."""
    monkeypatch.setenv("SYNC_SECRET", "top-secret-1")
    monkeypatch.setenv("CRON_SECRET", "")
    get_settings.cache_clear()

    async def _call_raw_asgi(header_name: bytes, header_val: bytes) -> int:
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/cron/sync",
            "raw_path": b"/api/cron/sync",
            "query_string": b"",
            "headers": [(header_name, header_val)],
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8000),
        }
        status_codes: list[int] = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg):
            if msg["type"] == "http.response.start":
                status_codes.append(msg["status"])

        await app(scope, receive, send)
        return status_codes[0]

    try:
        status = asyncio.run(_call_raw_asgi(b"x-sync-secret", b"caf\xe9"))
        assert status == 401
    finally:
        monkeypatch.delenv("SYNC_SECRET", raising=False)
        monkeypatch.delenv("CRON_SECRET", raising=False)
        get_settings.cache_clear()
