import json
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from app.config import get_settings
from app.models import DailyBrief, FeedItem, RankedFeedCache, Source
from app.seed import HN_FEED_URL, LEGACY_HN_FEED_URLS, seed_default_sources
from app.schemas import EmailSendResult, SyncResult
from app.services.fetcher import (
    classify_impact_label,
    detect_tags,
    extract_hn_comments,
    extract_stack_tags,
    is_ai_relevant,
    is_company_or_hardware_fluff,
    is_noisy_release,
    is_youtube_short,
    parse_feed_xml,
    strip_hn_boilerplate,
)
from app.services.rss import render_rss_feed
from app.services.summarizer import derive_dev_brief


async def _no_transcript(video_id):
    return None


def test_health_and_default_seeding(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    yt_resp = client.get("/api/sources?source_type=youtube")
    assert yt_resp.status_code == 200
    assert {src["source_kind"] for src in yt_resp.json()} == {"youtube"}

    blog_resp = client.get("/api/sources?source_type=blog")
    assert blog_resp.status_code == 200
    kinds = {src["source_kind"] for src in blog_resp.json()}
    assert kinds == {"blog", "github_release", "hacker_news", "github_trending"}
    assert len(yt_resp.json()) + len(blog_resp.json()) == 27


def test_seeding_pauses_old_defaults_once_and_keeps_later_choices(client, seeded_pg_session):
    db, before = seeded_pg_session, datetime(2026, 12, 4, tzinfo=timezone.utc)

    def add(name, rank, created):
        src = Source(name=name, source_type="blog", source_kind="blog", rank=rank,
                     feed_url=f"https://e.com/{name}", created_at=created)
        db.add(src)
        return src

    old = add("old-default", 9, before)
    mine = add("added-by-user", 100, before)
    later = add("added-later", 5, datetime(2027, 1, 5, tzinfo=timezone.utc))
    db.commit()

    seed_default_sources(db)
    assert (old.is_active, mine.is_active, later.is_active) == (False, True, True)
    page = client.get("/sources").text
    assert page.index("Paused sources (1)") < page.index("old-default")

    old.is_active = True  # turned back on from the Sources page
    db.commit()
    seed_default_sources(db)
    assert old.is_active is True


def test_seeding_resumes_sources_that_become_defaults_but_keeps_user_pauses(seeded_pg_session):
    db = seeded_pg_session
    retired, paused = db.query(Source).filter(Source.name.in_(["Latent Space", "Fireship"])).order_by(Source.name.desc()).all()
    retired.is_active, retired.rank = False, 100  # paused by the earlier trim
    paused.is_active = False  # paused by the user
    db.commit()

    seed_default_sources(db)
    assert (retired.is_active, paused.is_active) == (True, False)


def test_seeding_moves_the_old_hacker_news_source_to_the_api_in_place(seeded_pg_session):
    db = seeded_pg_session
    hn = db.query(Source).filter(Source.source_kind == "hacker_news").one()
    hn_id, hn.feed_url = hn.id, LEGACY_HN_FEED_URLS[0]
    db.commit()

    seed_default_sources(db)
    hn = db.query(Source).filter(Source.source_kind == "hacker_news").one()
    assert (hn.id, hn.feed_url, hn.is_active) == (hn_id, HN_FEED_URL, True)


def test_parse_youtube_atom_feed():
    sample_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns:yt="http://www.youtube.com/xml/schemas/2015"
          xmlns:media="http://search.yahoo.com/mrss/"
          xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>yt:video:abc123XYZ</id>
        <yt:videoId>abc123XYZ</yt:videoId>
        <title>Building Agentic RAG with Gemini and Claude</title>
        <link rel="alternate" href="https://www.youtube.com/watch?v=abc123XYZ"/>
        <author><name>AI Explained</name></author>
        <published>2026-12-01T12:00:00+00:00</published>
        <media:group>
          <media:thumbnail url="https://i.ytimg.com/vi/abc123XYZ/hqdefault.jpg"/>
          <media:description>Deep dive into LLM agents and reasoning systems.</media:description>
        </media:group>
      </entry>
    </feed>
    """
    src = Source(
        name="AI Explained",
        source_type="youtube",
        source_kind="youtube",
        category="Model Analysis",
        channel_id="UCNJ1Ymd5yFuUPtn21xtRbbw",
        feed_url="https://www.youtube.com/feeds/videos.xml?channel_id=UCNJ1Ymd5yFuUPtn21xtRbbw",
    )
    items = parse_feed_xml(sample_xml, src)
    assert len(items) == 1
    assert items[0]["external_id"] == "yt:abc123XYZ"
    assert items[0]["item_type"] == "video"
    assert items[0]["has_pubdate"] is True
    assert items[0]["thumbnail_url"] == "https://i.ytimg.com/vi/abc123XYZ/hqdefault.jpg"
    assert "Models" in items[0]["tags"]
    assert "Agents" in items[0]["tags"]


def test_shorts_and_offtopic_filtering():
    assert is_youtube_short("https://www.youtube.com/shorts/xyz123", "Quick clip", "") is True
    assert is_youtube_short("https://www.youtube.com/watch?v=abc", "AI News #shorts", "") is True
    assert is_youtube_short("https://www.youtube.com/watch?v=abc", "Full AI Video", "") is False

    # Mixed-topic channel requires AI keyword
    assert is_ai_relevant("GeForce RTX Gaming Trailer", "Play the latest game", "NVIDIA") is False
    assert is_ai_relevant("Nemotron 3.5 Speech Model on CUDA", "Open weights LLM", "NVIDIA") is True
    # Pure AI channel passes directly
    assert is_ai_relevant("Weekly Update", "New release", "OpenAI") is True


def test_render_rss_feed_xml_valid():
    now = datetime(2026, 12, 3, 13, 0, tzinfo=timezone.utc)
    items = [
        SimpleNamespace(
            id=1,
            external_id="blog:item-1",
            title="Ollama & vLLM <v1.0> Release",
            url="https://github.com/ollama/ollama/releases/tag/v1.0",
            short_summary="Faster KV cache & quantized kernels.",
            description="Ignored when short_summary exists",
            tags="Systems,Models",
            published_at=now,
            source=SimpleNamespace(category="Systems & Infra"),
        ),
        SimpleNamespace(
            id=2,
            external_id="yt:vid-2",
            title="Agentic Workflows Deep Dive",
            url="https://www.youtube.com/watch?v=vid-2",
            short_summary=None,
            description="Tool-calling patterns for production.",
            tags="",
            published_at=now - timedelta(hours=2),
            source=SimpleNamespace(category="AI Engineering"),
        ),
    ]
    xml_text = render_rss_feed(items, "https://youtubeai.example.com/")
    root = ET.fromstring(xml_text)
    assert root.tag == "rss"
    assert root.attrib["version"] == "2.0"

    channel = root.find("channel")
    assert channel is not None
    rss_items = channel.findall("item")
    assert len(rss_items) == 2
    assert rss_items[0].findtext("title") == "Ollama & vLLM <v1.0> Release"
    assert rss_items[0].findtext("description") == "Faster KV cache & quantized kernels."
    assert rss_items[0].find("guid").attrib["isPermaLink"] == "false"
    assert [c.text for c in rss_items[0].findall("category")] == ["Systems", "Models"]
    assert rss_items[1].findtext("description") == "Tool-calling patterns for production."
    assert [c.text for c in rss_items[1].findall("category")] == ["AI Engineering"]


def test_last_7_days_filtering_ids_and_summarize(client, seeded_pg_session, monkeypatch):
    monkeypatch.setattr("app.services.summarizer.fetch_youtube_transcript", _no_transcript)
    yt_source = seeded_pg_session.query(Source).filter(Source.source_type == "youtube").first()
    now = datetime.now(timezone.utc)

    recent_video = FeedItem(
        source_id=yt_source.id,
        external_id="yt:recent1",
        item_type="video",
        title="New OpenAI Reasoning Model Breakdown",
        url="https://www.youtube.com/watch?v=recent1",
        description="Benchmark analysis and architecture overview.",
        tags="OpenAI,Reasoning",
        published_at=now - timedelta(days=2),
    )
    old_video = FeedItem(
        source_id=yt_source.id,
        external_id="yt:old1",
        item_type="video",
        title="Old Video From Two Weeks Ago",
        url="https://www.youtube.com/watch?v=old1",
        description="Should be excluded from 7-day window.",
        tags="Research",
        published_at=now - timedelta(days=12),
    )
    seeded_pg_session.add_all([recent_video, old_video])
    seeded_pg_session.commit()
    seeded_pg_session.refresh(recent_video)
    seeded_pg_session.refresh(old_video)

    resp = client.get("/api/items?item_type=video&days=7")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 1
    assert data[0]["external_id"] == "yt:recent1"

    # ?ids= fetches arbitrary items regardless of age window
    ids_resp = client.get(f"/api/items?ids={old_video.id},{recent_video.id}")
    assert ids_resp.status_code == 200
    assert {item["id"] for item in ids_resp.json()} == {old_video.id, recent_video.id}

    bad_ids_resp = client.get("/api/items?ids=abc")
    assert bad_ids_resp.status_code == 400

    # The page polls this to show the "new items" banner
    for since, expected in ((now - timedelta(minutes=5), 2), (now + timedelta(minutes=5), 0)):
        check = client.get("/api/updates/check", params={"since": since.isoformat()})
        assert check.status_code == 200
        assert check.json()["new_count"] == expected

    # Test on-demand summary endpoint (uses fallback when no API key is configured)
    sum_resp = client.post(f"/api/items/{recent_video.id}/summarize")
    assert sum_resp.status_code == 200
    assert sum_resp.json()["ai_summary"]
    assert sum_resp.json()["cached"] is False

    # Second call returns cached summary
    sum_resp2 = client.post(f"/api/items/{recent_video.id}/summarize")
    assert sum_resp2.status_code == 200
    assert sum_resp2.json()["cached"] is True


def test_source_crud_and_kind_inference(client):
    create_resp = client.post(
        "/api/sources",
        json={
            "name": "Custom AI Channel",
            "source_type": "youtube",
            "category": "AI Agents",
            "channel_id": "UC1234567890custom",
        },
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    assert "channel_id=UC1234567890custom" in created["feed_url"]
    assert created["source_kind"] == "youtube"

    # Auto-inferred source_kind for releases.atom, arxiv.org, hnrss.org, and regular blog
    inferred_cases = [
        ("Custom Release Repo", "https://github.com/org/repo/releases.atom", "github_release"),
        ("Custom arXiv Feed", "https://rss.arxiv.org/rss/cs.CV", "arxiv"),
        ("Custom HN Query", "https://hnrss.org/newest?q=Agent&points=100", "hacker_news"),
        ("Custom Engineering Blog", "https://example.com/ai-blog/feed.xml", "blog"),
    ]
    created_ids = [created["id"]]
    for name, feed_url, expected_kind in inferred_cases:
        resp = client.post(
            "/api/sources",
            json={
                "name": name,
                "source_type": "blog",
                "category": "AI Engineering",
                "feed_url": feed_url,
            },
        )
        assert resp.status_code == 201
        body = resp.json()
        assert body["source_kind"] == expected_kind
        created_ids.append(body["id"])

    patch_resp = client.patch(f"/api/sources/{created['id']}", json={"is_active": False})
    assert patch_resp.status_code == 200
    assert patch_resp.json()["is_active"] is False

    for sid in created_ids:
        del_resp = client.delete(f"/api/sources/{sid}")
        assert del_resp.status_code == 204


def test_item_state_and_zero_llm_daily_brief(client, seeded_pg_session, monkeypatch):
    def _forbid_llm(*args, **kwargs):
        raise AssertionError("LLM must never be called by /api/brief")

    monkeypatch.setattr("app.services.summarizer._run_llm_prompt", _forbid_llm)
    monkeypatch.setattr("app.services.brief._run_llm_prompt", _forbid_llm)

    sources = seeded_pg_session.query(Source).filter(Source.source_kind.in_(["youtube", "blog"])).limit(3).all()
    now = datetime.now(timezone.utc)
    items = []
    for idx, src in enumerate(sources):
        it = FeedItem(
            source_id=src.id,
            external_id=f"yt:trend{idx}",
            item_type="video",
            title=f"DeepSeek R2 Architecture Review Part {idx}",
            url=f"https://www.youtube.com/watch?v=trend{idx}",
            description="Open weights reasoning model benchmarks.",
            short_summary="DeepSeek R2 introduces sparse attention improvements.",
            tags="Models,Research",
            published_at=now - timedelta(hours=2),
        )
        seeded_pg_session.add(it)
        items.append(it)
    seeded_pg_session.commit()
    for it in items:
        seeded_pg_session.refresh(it)

    # Toggle bookmark & seen
    state_resp = client.patch(
        f"/api/items/{items[0].id}/state",
        json={"is_bookmarked": True, "is_seen": True},
    )
    assert state_resp.status_code == 200
    assert state_resp.json()["is_bookmarked"] is True
    assert state_resp.json()["is_seen"] is True

    # Even with an empty daily_briefs table, POST /api/brief and GET /api/brief make 0 LLM calls
    assert seeded_pg_session.query(DailyBrief).count() == 0
    brief_resp = client.post("/api/brief")
    assert brief_resp.status_code == 200
    brief_json = brief_resp.json()
    assert brief_json["item_count"] >= 1
    assert brief_json["brief"]
    assert brief_json["cached"] is False
    assert brief_json["trending"]

    get_brief_resp = client.get("/api/brief")
    assert get_brief_resp.status_code == 200
    assert get_brief_resp.json()["brief"] == brief_json["brief"]


def test_sync_endpoint_with_mocked_http(client, seeded_pg_session, monkeypatch):
    # Keep only 3 active sources so sync test is fast and deterministic
    all_sources = seeded_pg_session.query(Source).all()
    blog_src = next(s for s in all_sources if s.source_kind == "blog")
    gh_src = next(s for s in all_sources if s.source_kind == "github_release")
    hn_src = next(s for s in all_sources if s.source_kind == "hacker_news")
    for s in all_sources:
        s.is_active = s.id in {blog_src.id, gh_src.id, hn_src.id}
    seeded_pg_session.commit()

    pub_str = (datetime.now(timezone.utc) - timedelta(hours=1)).strftime("%a, %d %b %Y %H:%M:%S +0000")
    iso_str = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()

    blog_rss = f"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title>{blog_src.name}</title>
        <item>
          <guid>mock-blog-1</guid>
          <title>vLLM 0.9 Distributed Inference Guide</title>
          <link>https://example.com/vllm-09-guide</link>
          <pubDate>{pub_str}</pubDate>
          <description>Detailed walkthrough of paged attention and tensor parallelism for serving LLMs.</description>
        </item>
      </channel>
    </rss>"""

    gh_atom = f"""<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <title>{gh_src.name}</title>
      <entry>
        <id>tag:github.com,2008:Repository/1234/v0.9.0</id>
        <title>v0.9.0 Release</title>
        <link rel="alternate" href="https://github.com/vllm-project/vllm/releases/tag/v0.9.0"/>
        <updated>{iso_str}</updated>
        <content type="html">Adds FP8 quantization kernels and faster speculative decoding.</content>
      </entry>
    </feed>"""
    # Below 100 points is dropped; Ask HN posts link to the discussion
    def hit(story_id, points, **extra):
        return {"objectID": str(story_id), "title": f"AI Model {story_id}", "points": points, "num_comments": 7,
                "created_at_i": int(datetime.now(timezone.utc).timestamp()) - 3600, "author": "pg", **extra}

    hn_json = json.dumps({"hits": [
        hit(99, 99, url="https://e.com/99"),
        hit(100, 100, url="https://e.com/100"),
        hit(101, 250, url=None, story_text="<p>How do you test agents?</p>"),
    ]})

    class _FakeResponse:
        def __init__(self, text: str):
            self.text = text

        def raise_for_status(self):
            return None

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, follow_redirects=True):
            return _FakeResponse({gh_src.feed_url: gh_atom, hn_src.feed_url: hn_json}.get(url, blog_rss))

    monkeypatch.setattr("app.services.fetcher.httpx.AsyncClient", _FakeAsyncClient)

    resp = client.post("/api/sync")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["sources_checked"] == 3
    assert payload["sources_succeeded"] == 3
    assert payload["sources_failed"] == 0
    assert payload["new_items"] == 4
    assert payload["ranked_items"] >= 2
    assert payload["brief_generated"] is True

    hn_rows = seeded_pg_session.query(FeedItem).filter(FeedItem.source_id == hn_src.id).all()
    ask_url = "https://news.ycombinator.com/item?id=101"
    assert {(it.external_id, it.url, it.hn_points) for it in hn_rows} == {
        ("blog:https://news.ycombinator.com/item?id=100", "https://e.com/100", 100),
        (f"blog:{ask_url}", ask_url, 250),
    }
    ask = next(it for it in hn_rows if it.url == ask_url)
    assert strip_hn_boilerplate(ask.description) == "How do you test agents?"
    assert extract_hn_comments(ask.description) == 7
    assert seeded_pg_session.query(RankedFeedCache).count() >= 2
    assert seeded_pg_session.query(DailyBrief).count() == 1


def test_cron_sync_and_email_secret_protection(client, monkeypatch):
    async def _fake_run_full_sync(db, **kwargs):
        return SyncResult(
            sources_checked=0,
            sources_succeeded=0,
            sources_failed=0,
            new_items=0,
            updated_items=0,
            summarized_items=0,
            errors=[],
            short_summarized_items=0,
            embedded_items=0,
            pruned_items=0,
            ranked_items=0,
            brief_generated=True,
        )

    async def _fake_send_email(brief_obj, **kwargs):
        return EmailSendResult(
            sent=True,
            provider="resend",
            recipients=["dev@example.com"],
            message_id="msg_123",
            detail="Sent",
        )

    monkeypatch.setattr("app.main.run_full_sync", _fake_run_full_sync)
    monkeypatch.setattr("app.main.send_daily_brief_email", _fake_send_email)

    # 1. Both SYNC_SECRET and CRON_SECRET unset -> reject all cron endpoints
    monkeypatch.setenv("SYNC_SECRET", "")
    monkeypatch.setenv("CRON_SECRET", "")
    get_settings.cache_clear()
    try:
        assert client.post("/api/cron/sync").status_code == 401
        assert client.get("/api/cron/sync").status_code == 401
        assert client.post("/api/cron/email").status_code == 401
        assert (
            client.post("/api/cron/sync", headers={"X-Sync-Secret": "anything"}).status_code
            == 401
        )
        assert (
            client.post(
                "/api/cron/email", headers={"Authorization": "Bearer anything"}
            ).status_code
            == 401
        )

        # 2. Configure SYNC_SECRET & CRON_SECRET -> wrong rejected, valid accepted
        monkeypatch.setenv("SYNC_SECRET", "sync-secret-123")
        monkeypatch.setenv("CRON_SECRET", "cron-secret-456")
        get_settings.cache_clear()

        assert client.post("/api/cron/sync").status_code == 401
        assert client.post("/api/cron/email").status_code == 401
        assert (
            client.post("/api/cron/sync", headers={"X-Sync-Secret": "wrong"}).status_code
            == 401
        )
        assert (
            client.post(
                "/api/cron/email", headers={"Authorization": "Bearer wrong"}
            ).status_code
            == 401
        )

        ok_sync_hdr = client.post(
            "/api/cron/sync", headers={"X-Sync-Secret": "sync-secret-123"}
        )
        assert ok_sync_hdr.status_code == 200
        assert ok_sync_hdr.json()["brief_generated"] is True

        ok_sync_bearer = client.get(
            "/api/cron/sync", headers={"Authorization": "Bearer cron-secret-456"}
        )
        assert ok_sync_bearer.status_code == 200

        ok_email_hdr = client.post(
            "/api/cron/email", headers={"X-Sync-Secret": "sync-secret-123"}
        )
        assert ok_email_hdr.status_code == 200
        assert ok_email_hdr.json()["sent"] is True

        ok_email_bearer = client.post(
            "/api/cron/email", headers={"Authorization": "Bearer cron-secret-456"}
        )
        assert ok_email_bearer.status_code == 200
        assert ok_email_bearer.json()["message_id"] == "msg_123"
    finally:
        monkeypatch.delenv("SYNC_SECRET", raising=False)
        monkeypatch.delenv("CRON_SECRET", raising=False)
        get_settings.cache_clear()


def test_feed_xml_endpoint(client, seeded_pg_session):
    src = seeded_pg_session.query(Source).filter(Source.source_kind == "blog").first()
    now = datetime.now(timezone.utc)
    item1 = FeedItem(
        source_id=src.id,
        external_id="blog:rss1",
        item_type="blog",
        title="Reasoning Agents with Tool Use",
        url="https://example.com/reasoning-agents",
        short_summary="Concise 1-line summary for RSS readers.",
        description="Full description",
        tags="Agents,Models",
        published_at=now - timedelta(hours=1),
    )
    item2 = FeedItem(
        source_id=src.id,
        external_id="blog:rss2",
        item_type="blog",
        title="CUDA Kernel Tuning Notes",
        url="https://example.com/cuda-tuning",
        short_summary="Optimizing FP8 matrix multiplies.",
        description="Full CUDA description",
        tags="Systems",
        published_at=now - timedelta(hours=2),
    )
    seeded_pg_session.add_all([item1, item2])
    seeded_pg_session.commit()

    resp = client.get("/feed.xml")
    assert resp.status_code == 200
    assert "application/rss+xml" in resp.headers["content-type"]

    root = ET.fromstring(resp.text)
    assert root.tag == "rss"
    titles = [el.findtext("title") for el in root.findall("./channel/item")]
    assert "Reasoning Agents with Tool Use" in titles
    assert "CUDA Kernel Tuning Notes" in titles

    filtered = client.get("/feed.xml?tag=Systems")
    assert filtered.status_code == 200
    filtered_root = ET.fromstring(filtered.text)
    filtered_titles = [el.findtext("title") for el in filtered_root.findall("./channel/item")]
    assert filtered_titles == ["CUDA Kernel Tuning Notes"]


def test_source_ssrf_protection(client):
    blocked_urls = [
        "http://169.254.169.254/latest/meta-data/",
        "http://127.0.0.1:8000/health",
        "http://localhost:5433/",
        "http://10.0.0.5/internal.xml",
        "file:///etc/passwd",
        "javascript:alert(1)",
    ]
    for bad_url in blocked_urls:
        resp = client.post(
            "/api/sources",
            json={
                "name": "Bad SSRF Source",
                "source_type": "blog",
                "category": "AI & ML",
                "feed_url": bad_url,
            },
        )
        assert resp.status_code == 400, f"Expected 400 for {bad_url}, got {resp.status_code}"


def test_admin_endpoints_protected_when_sync_secret_set(client, seeded_pg_session, monkeypatch):
    src = seeded_pg_session.query(Source).first()
    monkeypatch.setenv("SYNC_SECRET", "prod-admin-secret")
    get_settings.cache_clear()
    try:
        assert client.post("/api/sync").status_code == 401
        assert (
            client.post(
                "/api/sources",
                json={
                    "name": "Unauthorized Source",
                    "source_type": "blog",
                    "feed_url": "https://example.com/rss.xml",
                },
            ).status_code
            == 401
        )
        assert client.delete(f"/api/sources/{src.id}").status_code == 401
        assert client.patch(f"/api/sources/{src.id}", json={"is_active": False}).status_code == 401
        assert client.patch("/api/items/1/state", json={"is_seen": True}).status_code == 401

        # With valid X-Sync-Secret header, create + delete succeeds
        created = client.post(
            "/api/sources",
            headers={"X-Sync-Secret": "prod-admin-secret"},
            json={
                "name": "Authorized Source",
                "source_type": "blog",
                "feed_url": "https://authorized.example.com/rss.xml",
            },
        )
        assert created.status_code == 201
        del_resp = client.delete(
            f"/api/sources/{created.json()['id']}",
            headers={"X-Sync-Secret": "prod-admin-secret"},
        )
        assert del_resp.status_code == 204
    finally:
        monkeypatch.delenv("SYNC_SECRET", raising=False)
        get_settings.cache_clear()


def test_summarize_endpoint_rate_limited(client, seeded_pg_session, monkeypatch):
    monkeypatch.setattr("app.services.summarizer.fetch_youtube_transcript", _no_transcript)
    src = seeded_pg_session.query(Source).filter(Source.source_type == "youtube").first()
    item = FeedItem(
        source_id=src.id,
        external_id="yt:ratelimit1",
        item_type="video",
        title="Rate Limit Test Video",
        url="https://www.youtube.com/watch?v=ratelimit1",
        description="Testing rate limit on summarize endpoint.",
        tags="Models",
        published_at=datetime.now(timezone.utc) - timedelta(hours=1),
    )
    seeded_pg_session.add(item)
    seeded_pg_session.commit()
    seeded_pg_session.refresh(item)

    monkeypatch.setenv("SUMMARIZE_RATE_LIMIT_PER_HOUR", "2")
    get_settings.cache_clear()
    try:
        hdrs = {"X-Vercel-Forwarded-For": "203.0.113.77"}
        assert client.post(f"/api/items/{item.id}/summarize?force=true", headers=hdrs).status_code == 200
        assert client.post(f"/api/items/{item.id}/summarize?force=true", headers=hdrs).status_code == 200
        blocked = client.post(f"/api/items/{item.id}/summarize?force=true", headers=hdrs)
        assert blocked.status_code == 429
        assert "retry-after" in {k.lower() for k in blocked.headers}

        # Cached read (force=false) still succeeds without burning quota
        cached = client.post(f"/api/items/{item.id}/summarize?force=false", headers=hdrs)
        assert cached.status_code == 200
        assert cached.json()["cached"] is True
    finally:
        monkeypatch.delenv("SUMMARIZE_RATE_LIMIT_PER_HOUR", raising=False)
        get_settings.cache_clear()


def test_manual_sync_uses_quick_mode_on_vercel(client, monkeypatch):
    captured: list[dict] = []

    async def _fake_run_full_sync(db, **kwargs):
        captured.append(kwargs)
        return SyncResult(
            sources_checked=1,
            sources_succeeded=1,
            sources_failed=0,
            new_items=0,
            updated_items=0,
            summarized_items=0,
            errors=[],
            short_summarized_items=0,
            embedded_items=0,
            pruned_items=0,
            ranked_items=0,
            brief_generated=False,
        )

    monkeypatch.setattr("app.main.run_full_sync", _fake_run_full_sync)
    monkeypatch.setenv("VERCEL", "1")
    resp = client.post("/api/sync")
    assert resp.status_code == 200
    assert captured[-1]["max_short_summaries"] == 0
    assert captured[-1]["max_embeddings"] == 0
    assert captured[-1]["generate_brief"] is False

    # Explicit quick=false overrides Vercel quick default
    resp_full = client.post("/api/sync?quick=false")
    assert resp_full.status_code == 200
    assert "generate_brief" not in captured[-1]


def test_window_deduplication_removes_duplicate_urls_and_titles(client, seeded_pg_session):
    blog_sources = (
        seeded_pg_session.query(Source).filter(Source.source_type == "blog").limit(2).all()
    )
    assert len(blog_sources) == 2
    now = datetime.now(timezone.utc)

    items = [
        FeedItem(
            source_id=blog_sources[0].id,
            external_id="dedup-url-1",
            item_type="blog",
            title="Show HN: Quantum LLM Inference Engine",
            url="https://example.com/quantum-llm?utm_source=hn",
            description="Fast inference engine for open LLM weights.",
            tags="Models",
            published_at=now - timedelta(hours=2),
        ),
        FeedItem(
            source_id=blog_sources[1].id,
            external_id="dedup-url-2",
            item_type="blog",
            title="Quantum LLM Inference Engine",
            url="https://example.com/quantum-llm?ref=blog",
            description="Same article syndicated from another feed.",
            tags="Models",
            published_at=now - timedelta(hours=3),
        ),
        FeedItem(
            source_id=blog_sources[1].id,
            external_id="dedup-title-3",
            item_type="blog",
            title="Quantum LLM Inference Engine!",
            url="https://mirror.example.org/quantum-llm-mirror",
            description="Mirror post with identical normalized title.",
            tags="Models",
            published_at=now - timedelta(hours=4),
        ),
    ]
    seeded_pg_session.add_all(items)
    seeded_pg_session.commit()

    for path in ("/api/items", "/api/feed/ranked"):
        resp = client.get(f"{path}?item_type=blog&days=7")
        assert resp.status_code == 200
        matching = [
            it for it in resp.json() if "quantum llm inference engine" in it["title"].lower()
        ]
        assert len(matching) == 1, f"{path} returned {len(matching)} copies"


def test_dev_brief_fields_and_breaking_only_filter(client, seeded_pg_session):
    blog_src = seeded_pg_session.query(Source).filter(Source.source_type == "blog").first()
    now = datetime.now(timezone.utc)
    seeded_pg_session.add_all(
        [
            FeedItem(
                source_id=blog_src.id,
                external_id="tool-release",
                item_type="blog",
                title="Claude Code v2.1 ships MCP tool hooks",
                url="https://github.com/anthropics/claude-code/releases/tag/v2.1.0",
                description="Adds pre/post tool hooks and improved TypeScript refactoring.",
                tags="Agents,Engineering",
                published_at=now - timedelta(hours=1),
            ),
            FeedItem(
                source_id=blog_src.id,
                external_id="sdk-breaking",
                item_type="blog",
                title="openai-python v2.0.0: BREAKING CHANGE deprecates legacy completions",
                url="https://github.com/openai/openai-python/releases/tag/v2.0.0",
                description="Migration guide for deprecated completions API; breaking change in client init.",
                tags="Engineering",
                published_at=now - timedelta(hours=2),
            ),
        ]
    )
    seeded_pg_session.commit()

    items = {it["external_id"]: it for it in client.get("/api/items?item_type=blog&days=7").json()}
    assert set(items) == {"tool-release", "sdk-breaking"}
    # why_care stays empty until a real LLM brief exists
    assert items["tool-release"]["dev_brief"]["why_care"] == ""
    assert "claude-code" in items["tool-release"]["dev_brief"]["install_cmd"]

    breaking = client.get("/api/items?breaking_only=true&days=7")
    assert breaking.status_code == 200
    assert [it["external_id"] for it in breaking.json()] == ["sdk-breaking"]

    assert client.get("/api/brief").json()["try_today"] is not None


def test_pages_render(client, seeded_pg_session):
    empty_brief = client.get("/api/brief").json()
    assert empty_brief["item_count"] == 0
    assert "No recent AI items available yet" in empty_brief["brief"]

    now = datetime.now(timezone.utc)
    for source_type, item_type in (("youtube", "video"), ("blog", "blog")):
        src = seeded_pg_session.query(Source).filter(Source.source_type == source_type).first()
        seeded_pg_session.add(
            FeedItem(
                source_id=src.id,
                external_id=f"smoke-{item_type}",
                item_type=item_type,
                title=f"Claude Code BREAKING CHANGE {item_type}",
                url=f"https://example.com/{item_type}",
                description="LLM agent release notes.",
                tags="Agents",
                is_bookmarked=True,
                published_at=now - timedelta(hours=1),
            )
        )
    seeded_pg_session.commit()

    tabs = ("today", "coding", "repos", "breaking", "videos", "blogs", "saved")
    paths = ["/", *(f"/?tab={t}" for t in tabs), "/sources", "/models", "/api/models", "/brief/latest"]
    assert {p: client.get(p).status_code for p in paths} == dict.fromkeys(paths, 200)
    assert client.get("/brief/not-a-date").status_code == 400


def test_release_noise_tags_install_cmds_and_impact_labels():
    # Release noise filter drops CI/pre-release/build tags but keeps stable releases
    assert is_noisy_release("trunk/a1b2c3d", "github_release") is True
    assert is_noisy_release("viable/strict", "github_release") is True
    assert is_noisy_release("b13733", "github_release") is True
    assert is_noisy_release("v0.35.0rc1", "github_release") is True
    assert is_noisy_release("v0.12.0-alpha.2", "github_release") is True
    assert is_noisy_release("v0.36.0", "github_release") is False

    # Company office news is NOT tagged as Models
    tags = detect_tags("OpenAI opens new Toronto office", "Expanding engineering campus in Canada.", "Model Releases")
    assert "Models" not in tags.split(",")

    # Accurate CLI commands: no git clone for pytorch, --pre for RC releases
    pt_brief = derive_dev_brief(
        title="trunk/deadbeef",
        source_name="pytorch/pytorch",
        source_kind="github_release",
        url="https://github.com/pytorch/pytorch/releases/tag/trunk/deadbeef",
    )
    assert pt_brief["install_cmd"] == ""
    assert pt_brief["why_care"] == ""

    rc_brief = derive_dev_brief(
        title="v0.35.0rc1",
        source_name="vllm-project/vllm",
        source_kind="github_release",
        url="https://github.com/vllm-project/vllm/releases/tag/v0.35.0rc1",
    )
    assert rc_brief["install_cmd"] == "pip install --pre -U vllm"

    # SECURITY label only fires on real vulnerabilities/fixes, not product launches
    assert classify_impact_label("Introducing GPT-6.2 Cyber", "New model for cyber defense") == "NEW MODEL"
    assert classify_impact_label("vLLM security fix for CVE-2026-1234", "Patches RCE vulnerability") == "SECURITY"

    # HN boilerplate stripped and comments extracted
    raw_hn = "Article URL: https://example.com/a Comments URL: https://news.ycombinator.com/item?id=1 Points: 126 # Comments: 84"
    assert strip_hn_boilerplate(raw_hn) == ""
    assert extract_hn_comments(raw_hn) == 84

    # Strict My Stack matching & hardware fluff filtering
    assert "Python" not in extract_stack_tags("Nvidia expands chip capacity for 2027", "TSMC wafer supply")
    assert "Python" not in extract_stack_tags("Endings and Beginnings", "I once wrote a Python script years ago", "Personal Blog")
    assert is_company_or_hardware_fluff("Nvidia expands chip capacity for 2027") is True

    # NEW MODEL does not fire on training frameworks or vertical product launches
    assert classify_impact_label("microsoft/agent-lightning: RL training framework", "Supports GPT-5") != "NEW MODEL"
    assert classify_impact_label("ChatGPT for Financial Services", "Enterprise workflow product") != "NEW MODEL"
