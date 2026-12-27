import asyncio
import json
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

from app.config import Settings, get_settings
from app.jobs import sync as sync_job
from app.models import FeedItem, RateLimit, Source, SyncRun
from app.schemas import BriefItemOut, DailyBriefResponse, EmailSendResult, SyncResult
from app.services.email import render_brief_email, send_daily_brief_email
from app.services.fetcher import prune_old_items
from app.services.rag import (
    _parse_ask_json,
    answer_feed_question,
    hybrid_retrieve,
    validate_and_strip_citations,
)
from app.services.rate_limit import check_and_increment_rate_limit, extract_client_ip


def test_validate_and_strip_citations():
    allowed = {12, 42, 123}

    # Single valid [123]
    text1, ids1 = validate_and_strip_citations("Supported by benchmarks [123].", [123], allowed)
    assert text1 == "Supported by benchmarks [123]."
    assert ids1 == [123]

    # Prefixed valid [id: 123] and invalid [id: 999]
    text2, ids2 = validate_and_strip_citations(
        "Claim A [id: 123]. Hallucinated claim [id: 999].",
        [123, 999],
        allowed,
    )
    assert "[id: 123]" in text2
    assert "999" not in text2
    assert "Hallucinated claim." in text2
    assert ids2 == [123]

    # Multi-ID bracket [12, 999] -> [12]
    text3, ids3 = validate_and_strip_citations(
        "Multiple sources [12, 999] confirm this.",
        [999, 12],
        allowed,
    )
    assert text3 == "Multiple sources [12] confirm this."
    assert ids3 == [12]

    # Prefixed multi-ID bracket [id: 42, 999] -> [id: 42]
    text4, ids4 = validate_and_strip_citations(
        "Details in [id: 42, 999] and [888].",
        [888],
        allowed,
    )
    assert text4 == "Details in [id: 42] and."
    assert ids4 == [42]

    # Reconciles surviving inline citations even when cited_ids was empty or stale
    text5, ids5 = validate_and_strip_citations(
        "First [42] then [123] and invalid [777].",
        [777, 12],
        allowed,
    )
    assert text5 == "First [42] then [123] and invalid."
    assert ids5 == [42, 123, 12]
    # Repeated IDs collapse to one
    text6, ids6 = validate_and_strip_citations("Dup [id: 12] and [12, 12, 999].", [12, 12], allowed)
    assert text6 == "Dup [id: 12] and [12]."
    assert ids6 == [12]

    # Fenced JSON with string and junk cited_ids
    assert _parse_ask_json('```json\n{"answer": "Hello [id: 1]", "cited_ids": ["1", "x"]}\n```') == (
        "Hello [id: 1]",
        [1],
    )


def test_hybrid_retrieve_rrf_math_unit(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    get_settings.cache_clear()

    async def _fake_embed_query(q: str):
        return [1.0] + [0.0] * 767

    monkeypatch.setattr("app.services.embeddings.embed_query", _fake_embed_query)

    now = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
    fake_items = {
        1: FeedItem(id=1, source_id=1, external_id="1", item_type="blog", title="Item 1", url="https://e.com/1", published_at=now),
        2: FeedItem(id=2, source_id=1, external_id="2", item_type="blog", title="Item 2", url="https://e.com/2", published_at=now),
        3: FeedItem(id=3, source_id=1, external_id="3", item_type="blog", title="Item 3", url="https://e.com/3", published_at=now),
    }

    # Vector ranks: [1, 2] -> item 1 score=1/61, item 2 score=1/62
    # FTS ranks:    [2, 3] -> item 2 score+=1/61, item 3 score=1/62
    # Combined RRF: item 2 (1/61 + 1/62) > item 1 (1/61) > item 3 (1/62)
    query_results = [
        [(1,), (2,)],
        [(2,), (3,)],
        [fake_items[1], fake_items[2], fake_items[3]],
    ]

    class _FakeQuery:
        def __init__(self, rows):
            self._rows = rows

        def options(self, *args, **kwargs):
            return self

        def join(self, *args, **kwargs):
            return self

        def filter(self, *args, **kwargs):
            return self

        def order_by(self, *args, **kwargs):
            return self

        def limit(self, *args, **kwargs):
            return self

        def all(self):
            return self._rows

    class _FakeSession:
        def __init__(self):
            self._idx = 0

        def query(self, *args, **kwargs):
            rows = query_results[self._idx]
            self._idx += 1
            return _FakeQuery(rows)

    try:
        results = asyncio.run(hybrid_retrieve(_FakeSession(), "paged attention", top_k=3, rrf_k=60))
        assert [it.id for it in results] == [2, 1, 3]
    finally:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        get_settings.cache_clear()


def test_hybrid_retrieve_postgres_pgvector_and_tsvector(pg_session, monkeypatch):
    src = Source(
        name="Systems Blog",
        source_type="blog",
        source_kind="blog",
        category="Systems & Infra",
        feed_url="https://systems.example.com/feed.xml",
        rank=1,
        is_active=True,
    )
    pg_session.add(src)
    pg_session.commit()

    now = datetime.now(timezone.utc)
    vec_match = [1.0] + [0.0] * 767
    vec_other = [0.0, 1.0] + [0.0] * 766
    vec_audio = [0.0, 0.0, 1.0] + [0.0] * 765

    item_both = FeedItem(
        source_id=src.id,
        external_id="rag:both",
        item_type="blog",
        title="PagedAttention KV Cache Optimization in vLLM",
        url="https://systems.example.com/paged-attention",
        short_summary="PagedAttention cuts KV cache fragmentation during LLM serving.",
        description="Deep dive into vLLM paged attention memory allocator.",
        tags="Systems",
        embedding=vec_match,
        published_at=now - timedelta(hours=1),
    )
    item_fts_only = FeedItem(
        source_id=src.id,
        external_id="rag:fts",
        item_type="blog",
        title="Benchmarking PagedAttention Throughput",
        url="https://systems.example.com/bench",
        short_summary="Throughput comparison for paged attention kernels.",
        description="Latency and throughput numbers.",
        tags="Systems",
        embedding=vec_other,
        published_at=now - timedelta(hours=2),
    )
    item_unrelated = FeedItem(
        source_id=src.id,
        external_id="rag:other",
        item_type="blog",
        title="Audio Synthesis Diffusion Models",
        url="https://systems.example.com/audio",
        short_summary="Speech generation waveforms.",
        description="Waveform modeling.",
        tags="Models",
        embedding=vec_audio,
        published_at=now - timedelta(hours=3),
    )
    pg_session.add_all([item_both, item_fts_only, item_unrelated])
    pg_session.commit()

    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    get_settings.cache_clear()

    query_vectors = {"PagedAttention KV cache": vec_match, "xyzzy": vec_audio}

    async def _fake_embed_query(q: str):
        return query_vectors.get(q)

    async def _fake_run_llm(prompt: str, max_tokens: int = 900):
        return (
            json.dumps(
                {
                    "answer": (
                        f"PagedAttention reduces KV cache fragmentation [id: {item_both.id}] "
                        f"and improves throughput [id: {item_fts_only.id}, 99999]."
                    ),
                    "cited_ids": [item_both.id, 99999],
                }
            ),
            "gemini:test",
        )

    monkeypatch.setattr("app.services.embeddings.embed_query", _fake_embed_query)
    monkeypatch.setattr("app.services.rag._run_llm_prompt", _fake_run_llm)

    try:
        retrieved = asyncio.run(hybrid_retrieve(pg_session, "PagedAttention KV cache", top_k=5))
        assert retrieved
        # Item matching BOTH pgvector cosine distance and Postgres tsvector FTS ranks #1
        assert retrieved[0].id == item_both.id
        # No query embedding: only full-text matches come back
        fts_only = asyncio.run(hybrid_retrieve(pg_session, "throughput", top_k=5))
        assert [it.id for it in fts_only] == [item_fts_only.id]
        # No full-text match: order comes from vector distance alone
        vector_only = asyncio.run(hybrid_retrieve(pg_session, "xyzzy", top_k=1))
        assert [it.id for it in vector_only] == [item_unrelated.id]

        resp = asyncio.run(answer_feed_question(pg_session, "PagedAttention KV cache", remaining_quota=9))
        assert "99999" not in resp.answer
        assert all(c.id in {item_both.id, item_fts_only.id, item_unrelated.id} for c in resp.citations)
        assert resp.citations[0].id == item_both.id
        assert resp.remaining_quota == 9
    finally:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.setenv("LLM_PROVIDER", "none")
        get_settings.cache_clear()


def test_extract_client_ip():
    def _make_req(headers: dict[str, str], client_host: str | None = "127.0.0.1"):
        return SimpleNamespace(
            headers={k.lower(): v for k, v in headers.items()},
            client=SimpleNamespace(host=client_host) if client_host else None,
        )

    assert extract_client_ip(_make_req({"X-Vercel-Forwarded-For": "198.51.100.99", "X-Forwarded-For": "1.2.3.4"})) == "198.51.100.99"
    assert extract_client_ip(_make_req({"X-Real-IP": "198.51.100.7", "X-Forwarded-For": "1.2.3.4"})) == "198.51.100.7"
    assert extract_client_ip(_make_req({"X-Forwarded-For": "203.0.113.5, 10.0.0.1"})) == "203.0.113.5"
    assert extract_client_ip(_make_req({"X-Real-IP": "198.51.100.7"})) == "198.51.100.7"
    assert extract_client_ip(_make_req({}, "192.0.2.9")) == "192.0.2.9"
    assert extract_client_ip(_make_req({}, None)) == "unknown"
    assert extract_client_ip(_make_req({"X-Forwarded-For": " , , "}, "10.0.0.2")) == "10.0.0.2"


def test_rate_limit_postgres_and_ask_endpoint_429(client, seeded_pg_session, monkeypatch):
    # Ensure hybrid_retrieve returns fast without calling external APIs
    async def _fake_hybrid_retrieve(db, query, **kwargs):
        return []

    monkeypatch.setattr("app.services.rag.hybrid_retrieve", _fake_hybrid_retrieve)

    now = datetime(2026, 12, 3, 14, 15, tzinfo=timezone.utc)
    for expected_count in range(1, 11):
        allowed, cnt, retry_after = check_and_increment_rate_limit(
            seeded_pg_session, ip_address="198.51.100.1", endpoint="ask", limit=10, now=now
        )
        assert allowed is True
        assert cnt == expected_count
        assert retry_after > 0

    allowed_11, cnt_11, retry_after_11 = check_and_increment_rate_limit(
        seeded_pg_session, ip_address="198.51.100.1", endpoint="ask", limit=10, now=now
    )
    assert allowed_11 is False
    assert cnt_11 == 11
    assert retry_after_11 > 0
    # limit=0 blocks the first request, and non-UTC times land in the right UTC hour
    allowed_zero, cnt_zero, retry_zero = check_and_increment_rate_limit(
        seeded_pg_session,
        ip_address="198.51.100.2",
        limit=0,
        now=datetime(2026, 12, 3, 23, 30, tzinfo=timezone(timedelta(hours=-5))),
    )
    assert (allowed_zero, cnt_zero, retry_zero) == (False, 1, 1800)
    row = seeded_pg_session.query(RateLimit).filter(RateLimit.ip_address == "198.51.100.2").one()
    assert row.window_start == datetime(2026, 12, 4, 4, 0, tzinfo=timezone.utc)

    # End-to-end POST /api/ask enforcement for a fresh IP: 10 allowed, 11th -> 429 + Retry-After
    headers_ip_a = {"X-Forwarded-For": "203.0.113.42"}
    for i in range(10):
        resp = client.post("/api/ask", json={"question": "What changed in vLLM?"}, headers=headers_ip_a)
        assert resp.status_code == 200
        assert resp.json()["remaining_quota"] == 9 - i

    blocked = client.post("/api/ask", json={"question": "What changed in vLLM?"}, headers=headers_ip_a)
    assert blocked.status_code == 429
    assert "retry-after" in {k.lower() for k in blocked.headers.keys()}
    assert int(blocked.headers["Retry-After"]) >= 1

    # Different IP is unaffected
    other_ip = client.post(
        "/api/ask",
        json={"question": "What changed in vLLM?"},
        headers={"X-Forwarded-For": "203.0.113.99"},
    )
    assert other_ip.status_code == 200
    assert other_ip.json()["remaining_quota"] == 9


def test_prune_old_items_preserves_bookmarked_and_cleans_stale_rows(pg_session):
    src = Source(
        name="Test Blog",
        source_type="blog",
        source_kind="blog",
        category="AI & ML",
        feed_url="https://example.com/prune.xml",
        rank=1,
        is_active=True,
    )
    pg_session.add(src)
    pg_session.commit()

    now = datetime.now(timezone.utc)
    old_unbookmarked = FeedItem(
        source_id=src.id,
        external_id="prune:old-plain",
        item_type="blog",
        title="Old Unbookmarked Post",
        url="https://example.com/old-plain",
        is_bookmarked=False,
        published_at=now - timedelta(days=95),
    )
    old_bookmarked = FeedItem(
        source_id=src.id,
        external_id="prune:old-saved",
        item_type="blog",
        title="Old Bookmarked Post",
        url="https://example.com/old-saved",
        is_bookmarked=True,
        published_at=now - timedelta(days=120),
    )
    recent_item = FeedItem(
        source_id=src.id,
        external_id="prune:recent",
        item_type="blog",
        title="Recent Post",
        url="https://example.com/recent",
        is_bookmarked=False,
        published_at=now - timedelta(days=10),
    )
    pg_session.add_all([old_unbookmarked, old_bookmarked, recent_item])

    pg_session.add_all(
        [
            RateLimit(ip_address="1.1.1.1", endpoint="ask", window_start=now - timedelta(hours=30), request_count=5),
            RateLimit(ip_address="2.2.2.2", endpoint="ask", window_start=now - timedelta(hours=1), request_count=2),
            SyncRun(started_at=now - timedelta(days=95), status="success", sources_checked=1, new_items=0, pruned_items=0, errors=[]),
            SyncRun(started_at=now - timedelta(days=5), status="success", sources_checked=1, new_items=1, pruned_items=0, errors=[]),
        ]
    )
    pg_session.commit()

    deleted = prune_old_items(pg_session, days=90, keep_bookmarked=True)
    assert deleted == 1

    remaining_ext_ids = {row.external_id for row in pg_session.query(FeedItem).all()}
    assert remaining_ext_ids == {"prune:old-saved", "prune:recent"}
    assert [r.ip_address for r in pg_session.query(RateLimit).all()] == ["2.2.2.2"]
    assert pg_session.query(SyncRun).count() == 1


def test_render_brief_email_and_resend_dry_run_and_mock_send(monkeypatch):
    brief = DailyBriefResponse(
        brief="markdown",
        provider="fallback",
        item_count=2,
        window_label="Last 24 hours",
        brief_date=date(2026, 12, 3),
        trending=[
            BriefItemOut(
                item_id=1,
                title="DeepSeek R2 Release",
                what_changed="Open-weights MoE model released with 128k context.",
                why_it_matters="Lowers inference cost for agentic coding workflows.",
                url="https://example.com/deepseek-r2",
                source_name="OpenAI News",
                source_kind="blog",
                source_count=4,
                tag="Models",
            )
        ],
        sections={
            "Models": [],
            "Agents": [],
            "Engineering": [
                BriefItemOut(
                    item_id=2,
                    title="vLLM 0.9 Guide",
                    what_changed="Adds FP8 KV cache compression.",
                    why_it_matters="Enables higher concurrency per GPU.",
                    url="https://example.com/vllm-09",
                    source_name="vLLM",
                    source_kind="github_release",
                    source_count=1,
                    tag="Engineering",
                )
            ],
            "Research": [],
            "Systems": [],
        },
        source_distribution={"blog": 1, "github_release": 1},
        cached=True,
    )

    subject, html_body, text_body = render_brief_email(brief, app_url="https://youtubeai.dev")
    assert "2026-12-03" in subject
    assert "https://example.com/deepseek-r2" in html_body

    # Missing config -> clean dry-run without raising or calling httpx
    unconfigured = Settings(
        _env_file=None,
        database_url="postgresql://postgres:postgres@localhost:5432/youtubeai_test",
        resend_api_key="",
        email_from="",
        email_to="",
    )
    dry_result = asyncio.run(send_daily_brief_email(brief, settings_obj=unconfigured))
    assert dry_result.sent is False
    assert "not configured" in dry_result.detail.lower()

    # Configured -> mocked Resend API POST
    sent_requests: list[tuple[str, dict, dict]] = []

    class _FakeResp:
        status_code = 200
        text = '{"id": "re_abc123"}'

        def json(self):
            return {"id": "re_abc123"}

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url, headers=None, json=None):
            sent_requests.append((url, headers, json))
            return _FakeResp()

    monkeypatch.setattr("app.services.email.httpx.AsyncClient", _FakeClient)

    configured = Settings(
        _env_file=None,
        database_url="postgresql://postgres:postgres@localhost:5432/youtubeai_test",
        resend_api_key="re_test_key",
        email_from="brief@youtubeai.dev",
        email_to="dev1@example.com, dev2@example.com",
        public_app_url="https://youtubeai.dev",
    )
    ok_result = asyncio.run(send_daily_brief_email(brief, settings_obj=configured))
    assert ok_result.sent is True
    assert ok_result.message_id == "re_abc123"
    assert ok_result.recipients == ["dev1@example.com", "dev2@example.com"]
    assert len(sent_requests) == 1
    assert sent_requests[0][0] == "https://api.resend.com/emails"
    assert sent_requests[0][1]["Authorization"] == "Bearer re_test_key"


def test_sync_cli_job_wiring(monkeypatch):
    captured: dict = {}

    class _FakeDB:
        def query(self, *args, **kwargs):
            return self

        def order_by(self, *args, **kwargs):
            return self

        def first(self):
            return None

        def close(self):
            captured["closed"] = True

    monkeypatch.setattr(sync_job, "init_db", lambda: captured.setdefault("init_db", True))
    monkeypatch.setattr(sync_job, "SessionLocal", lambda: _FakeDB())
    monkeypatch.setattr(sync_job, "seed_default_sources", lambda db: 3)

    async def _fake_run_full_sync(db, source_type=None, max_short_summaries=None, max_embeddings=None):
        captured["source_type"] = source_type
        captured["max_short_summaries"] = max_short_summaries
        captured["max_embeddings"] = max_embeddings
        return SyncResult(
            sources_checked=5,
            sources_succeeded=5,
            sources_failed=0,
            new_items=4,
            updated_items=1,
            summarized_items=0,
            errors=[],
            short_summarized_items=4,
            embedded_items=4,
            pruned_items=2,
            ranked_items=4,
            brief_generated=True,
        )

    monkeypatch.setattr(sync_job, "run_full_sync", _fake_run_full_sync)
    monkeypatch.setattr(
        sync_job,
        "get_stored_daily_brief",
        lambda db: DailyBriefResponse(
            brief="test",
            provider="fallback",
            item_count=1,
            window_label="Last 24 hours",
        ),
    )

    async def _fake_send_email(brief_obj, settings_obj=None):
        captured["email_called"] = True
        return EmailSendResult(sent=True, provider="resend", recipients=["a@b.com"], message_id="msg_1")

    monkeypatch.setattr(sync_job, "send_daily_brief_email", _fake_send_email)

    exit_code = sync_job.main(["--send-email", "--source-type", "blog"])
    assert exit_code == 0
    settings = get_settings()
    assert captured["init_db"] is True
    assert captured["closed"] is True
    assert captured["source_type"] == "blog"
    assert captured["max_short_summaries"] == settings.cli_max_short_summaries_per_sync
    assert captured["max_embeddings"] == settings.cli_max_embeddings_per_sync
    assert captured["email_called"] is True
