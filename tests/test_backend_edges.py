import asyncio
import math
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from app.config import Settings, get_settings
from app.main import app
from app.models import FeedItem, Source
from app.services import fetcher, summarizer
from app.services.ranking import (
    cluster_items_by_similarity,
    compute_item_score,
    cosine_similarity,
)
from app.services.rss import render_rss_feed


def test_config_database_url_variants():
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
            database_url="   ",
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


def test_fetcher_dates_github_releases_and_arxiv():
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

    # An RSS item without <pubDate> takes the same fallback
    undated_rss = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>GitHub Trending (AI)</title>
      <item><title>owner/agent-framework</title><link>https://github.com/owner/agent-framework</link><description>Open-source LLM agent runtime in Python.</description></item>
    </channel></rss>"""
    trending_src = Source(
        name="GitHub Trending (AI)",
        source_type="blog",
        source_kind="github_trending",
        category="Open Source AI",
        feed_url="https://gh.ex/python.xml",
    )
    undated = fetcher.parse_feed_xml(undated_rss, trending_src, now=now)
    assert [(it["has_pubdate"], it["published_at"]) for it in undated] == [(False, now - timedelta(hours=36))]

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


def test_summary_parser_handles_bracketed_prose_before_fenced_json():
    raw = (
        "Here is the summary for [1]:\n"
        "```json\n"
        '[{"id": 1, "short_summary": "Valid summary inside fenced JSON block."}]\n'
        "```"
    )
    parsed = summarizer._parse_batch_summary_entries(raw, {1})
    assert parsed[1].short_summary == "Valid summary inside fenced JSON block."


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


def test_rss_xml_escapes_special_chars_and_control_chars():
    now = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
    item = SimpleNamespace(
        id=1,
        external_id="x&<1>\"'",
        title="Title & < > ]]> ' \" \x00\x07\x0b\x1f\x7f\ufffe",
        url="https://example.com/?a=1&b=2",
        short_summary="Desc ]]> & <script> \x01\x08\uffff",
        description="",
        tags="Models & Agents",
        published_at=now,
        source=None,
    )
    xml_out = render_rss_feed([item], "https://ex.com/?x=1&y=\"2\"")
    root = ET.fromstring(xml_out)
    assert root.find("./channel/item/title").text == "Title & < > ]]> ' \" "


def test_cron_secret_non_ascii_header_returns_401_not_500(monkeypatch):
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
