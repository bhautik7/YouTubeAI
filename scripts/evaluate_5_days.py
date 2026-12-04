"""5-day offline adversarial evaluation script for Daily Brief balance & deduplication.

Evaluates 5 consecutive daily snapshots against Postgres + pgvector using
`rebuild_ranked_feed_cache` and `generate_and_store_daily_brief` in offline mode
(no live LLM or network API calls) and checks all 6 team-defined pass thresholds
from SPEC Section 4.8.
"""

from __future__ import annotations

import asyncio
import math
import os
import re
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse, urlunparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_EVAL_DATABASE_URL = "postgresql://postgres:postgres@localhost:5433/youtubeai_eval"


def _resolve_eval_database_url() -> str:
    url = (
        os.environ.get("TEST_DATABASE_URL")
        or os.environ.get("DATABASE_URL")
        or DEFAULT_EVAL_DATABASE_URL
    ).strip()
    if url.lower().startswith("sqlite"):
        raise ValueError(
            "TEST_DATABASE_URL / DATABASE_URL must be a PostgreSQL URL; SQLite is not supported."
        )
    return url


def _to_psycopg_url(url: str) -> str:
    if url.startswith("postgresql+psycopg://"):
        return "postgresql://" + url[len("postgresql+psycopg://") :]
    if url.startswith("postgres://"):
        return "postgresql://" + url[len("postgres://") :]
    return url


def _ensure_database_exists(database_url: str) -> None:
    """Connect to Postgres maintenance DB and create the target database if missing."""
    import psycopg
    from psycopg import sql

    pg_url = _to_psycopg_url(database_url)
    parsed = urlparse(pg_url)
    target_db = (parsed.path or "").lstrip("/")
    if not target_db:
        raise ValueError(f"Database name missing from URL: {database_url}")

    maint_url = urlunparse(parsed._replace(path="/postgres"))
    with psycopg.connect(maint_url, autocommit=True, connect_timeout=5) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s", (target_db,))
            exists = cur.fetchone() is not None
            if not exists:
                cur.execute(
                    sql.SQL("CREATE DATABASE {}").format(sql.Identifier(target_db))
                )


# Force offline evaluation DB & deterministic non-LLM env BEFORE importing app modules.
EVAL_DATABASE_URL = _resolve_eval_database_url()
os.environ["DATABASE_URL"] = EVAL_DATABASE_URL
os.environ["POSTGRES_URL"] = ""
os.environ["LLM_PROVIDER"] = "none"
os.environ["GEMINI_API_KEY"] = ""
os.environ["OPENAI_API_KEY"] = ""
os.environ["GROQ_API_KEY"] = ""


def _make_eval_settings():
    from app.config import Settings

    return Settings(
        database_url=EVAL_DATABASE_URL,
        postgres_url="",
        llm_provider="none",
        gemini_api_key="",
        openai_api_key="",
        groq_api_key="",
    )


def _normalize_vec(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0.0:
        return vec
    return [v / norm for v in vec]


def _make_topic_embedding(
    topic_idx: int,
    variant: int = 0,
    near_dup_angle_rad: float = 0.0,
    dims: int = 768,
) -> list[float]:
    """Generate deterministic 768-dim L2-normalized embeddings.

    Distinct `topic_idx` values live in disjoint 4-dimensional subspaces so
    unrelated stories have 0.0 cosine similarity, while items sharing a
    `topic_idx` have cosine similarity >= cos(near_dup_angle_rad).
    """
    base_slot = (topic_idx * 4) % (dims - 4)
    vec = [0.0] * dims
    vec[base_slot] = math.cos(near_dup_angle_rad)
    vec[base_slot + 1 + (variant % 3)] = math.sin(near_dup_angle_rad)
    if near_dup_angle_rad == 0.0 and variant > 0:
        # Very high similarity (~0.985) for multi-source same-story coverage
        vec[base_slot] = 0.99
        vec[base_slot + 1 + (variant % 3)] = 0.14
    return _normalize_vec(vec)


_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _normalized_url_key(url: str) -> str:
    parsed = urlparse((url or "").strip())
    host = (parsed.netloc or "").lower().removeprefix("www.")
    path = (parsed.path or "").rstrip("/")
    query = f"?{parsed.query}" if parsed.query else ""
    return f"{host}{path}{query}"


def _entity_signature(title: str) -> frozenset[str]:
    from app.services.ranking import _extract_title_entities

    meaningful, specific = _extract_title_entities(title or "")
    return frozenset(specific or meaningful)


def _pair_is_semantic_duplicate(item_a, item_b, sim_threshold: float = 0.86) -> bool:
    from app.services.ranking import _items_belong_to_same_story, _extract_title_entities, cosine_similarity

    emb_a = getattr(item_a, "embedding", None)
    emb_b = getattr(item_b, "embedding", None)
    if emb_a is not None and emb_b is not None and len(emb_a) > 0 and len(emb_b) > 0:
        if cosine_similarity(emb_a, emb_b) >= sim_threshold:
            return True

    tokens_a = _extract_title_entities(item_a.title or "")
    tokens_b = _extract_title_entities(item_b.title or "")
    url_a = _normalized_url_key(item_a.url)
    url_b = _normalized_url_key(item_b.url)
    if _items_belong_to_same_story(
        item_a, tokens_a, url_a, item_b, tokens_b, url_b, sim_threshold
    ):
        return True

    sig_a = _entity_signature(item_a.title or "")
    sig_b = _entity_signature(item_b.title or "")
    if sig_a and sig_b and sig_a == sig_b:
        return True
    return False


def _semantic_dup_pair_rate(items: list, sim_threshold: float = 0.86) -> float:
    n = len(items)
    if n < 2:
        return 0.0
    total_pairs = n * (n - 1) // 2
    dup_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            if _pair_is_semantic_duplicate(items[i], items[j], sim_threshold=sim_threshold):
                dup_pairs += 1
    return dup_pairs / total_pairs


def _add_item(
    db,
    *,
    source,
    external_id: str,
    title: str,
    url: str,
    description: str,
    tags: str,
    published_at: datetime,
    has_pubdate: bool = True,
    hn_points: int | None = None,
    embedding: list[float] | None = None,
) -> None:
    from app.models import FeedItem

    item = FeedItem(
        source_id=source.id,
        external_id=external_id,
        item_type="video" if source.source_type == "youtube" else "blog",
        title=title,
        url=url,
        author=source.name,
        description=description,
        short_summary=description[:180],
        tags=tags,
        has_pubdate=has_pubdate,
        hn_points=hn_points,
        embedding=embedding,
        published_at=published_at,
        fetched_at=published_at,
    )
    db.add(item)


def _group_sources_by_kind(db) -> dict[str, list]:
    from app.models import Source

    sources = db.query(Source).filter(Source.is_active.is_(True)).order_by(Source.rank.asc(), Source.id.asc()).all()
    by_kind: dict[str, list] = {}
    for src in sources:
        by_kind.setdefault(src.source_kind, []).append(src)
    return by_kind


_DISTINCT_AI_TOPICS: tuple[str, ...] = (
    "CUDA Kernel Fusion",
    "Speculative Token Decoding",
    "PagedAttention Memory Pooling",
    "Tensor Parallel Sharding",
    "HNSW Vector Indexing",
    "LoRA Adapter Merging",
    "Mixture of Experts Routing",
    "FlashAttention Prefill",
    "GGUF Subbyte Quantization",
    "Agent Sandbox Isolation",
    "Deterministic Eval Harness",
    "Retrieval Reranker Calibration",
    "Distributed Checkpoint Sync",
    "Multimodal Vision Encoder",
    "Tool Schema Validation",
    "Process Reward Modeling",
    "Context Window Compression",
    "Zero-Copy Arrow Buffers",
    "Triton Operator Tuning",
    "Synthetic Corpus Filtering",
    "Compiler Guided RL",
    "Prompt Cache Eviction",
    "Structured JSON Grammar",
    "Cross-Encoder Distillation",
    "Dynamic Batch Scheduling",
    "Sparse Autoencoder Features",
    "Voice Latency Streaming",
    "Graph Workflow Replay",
    "Guardrail Policy Engine",
    "Adaptive Compute Budget",
    "FP8 GEMM Throughput",
    "Embedding Drift Monitor",
    "Semantic Deduplication",
    "Local Model Gateway",
    "CUDA Graph Capture",
    "Reasoning Trace Pruning",
    "Hybrid BM25 Fusion",
    "Prefix Cache Sharing",
    "Async Inference Queue",
    "Token Bucket Throttling",
    "Model Weight Pruning",
    "Neuron Cluster Mesh",
    "RAG Citation Grounding",
    "Vector Quantization IVF",
    "Autoregressive Audio Codec",
    "Agent Memory Compaction",
    "Serverless Cold Boot",
    "ONNX Runtime Execution",
    "Speculative Tree Search",
    "PyTorch Dynamo Export",
    "KV Cache Offloading",
    "RLHF Advantage Shaping",
    "Benchmark Leakage Audit",
    "Zero-Overhead Telemetry",
    "Parallel Draft Sampling",
    "Diffusion Step Distillation",
    "Low-Rank Gradient Sync",
    "Function Calling Router",
    "Long-Context Needle Test",
    "Pipeline Bubble Reduction",
    "Code AST Chunking",
    "Multi-Tenant LoRA Serving",
    "Embedding Matryoshka",
    "Activation Checkpointing",
    "Direct Preference Tuning",
    "Tokenizer Byte Fallback",
    "Ray Actor Placement",
    "TensorRT Engine Build",
    "WebGPU Shader Inference",
    "Ollama Modelfile Hooks",
    "vLLM Prefix Caching",
    "LlamaCpp Metal Kernels",
    "LangGraph State Persister",
    "Anthropic Tool Streaming",
    "OpenAI Batch API",
    "DeepSeek MLA Attention",
    "Qwen Vision Alignment",
    "Gemma Edge Deployment",
    "Mistral Sliding Window",
    "Claude Code MCP Bridge",
    "Postgres pgvector HNSW",
    "TSVector GIN Ranking",
    "Reciprocal Rank Fusion",
    "Resend Digest Formatter",
    "Feedparser Atom Hygiene",
    "Ruff Static Typecheck",
    "Pytest Fixture Isolation",
    "Docker Pgvector pg16",
    "GitHub Actions Cron",
    "Vercel Serverless Pool",
    "Advisory Lock Migration",
    "Cosine Clustering Threshold",
    "Recency Half-Life Decay",
    "Clickbait Filter Rules",
    "Per-IP Rate Limiter",
    "Citation ID Stripper",
    "RSS XML Escaping",
    "Compact Row Rendering",
    "Client LocalStorage Rank",
    "Ninety-Day Item Pruning",
)


def _topic_phrase(idx: int) -> str:
    return _DISTINCT_AI_TOPICS[idx % len(_DISTINCT_AI_TOPICS)]


def _seed_day_items(
    db,
    day_idx: int,
    now: datetime,
    by_kind: dict[str, list],
    topic_counter: list[int],
) -> str:
    """Insert realistic adversarial dataset for Day `day_idx` (0..4)."""

    def next_topic() -> int:
        topic_counter[0] += 1
        return topic_counter[0]

    yt_sources = by_kind["youtube"]
    blog_sources = by_kind["blog"]
    gh_rel_sources = by_kind["github_release"]
    arxiv_sources = by_kind["arxiv"]
    hn_sources = by_kind["hacker_news"]
    gh_trend_sources = by_kind["github_trending"]

    if day_idx == 0:
        # Day 1: 22 undated github_trending entries alongside balanced dated feeds
        for idx in range(22):
            t_id = next_topic()
            phrase = _topic_phrase(t_id)
            _add_item(
                db,
                source=gh_trend_sources[idx % len(gh_trend_sources)],
                external_id=f"d1-ghtrend-{idx}",
                title=f"RepoKit-{t_id}: {phrase} AI Project",
                url=f"https://github.com/example-ai/repokit-{t_id}",
                description=f"Open-source Python AI implementation of {phrase} (repo {t_id}).",
                tags="Agents,Engineering",
                published_at=now - timedelta(hours=36),
                has_pubdate=False,
                embedding=_make_topic_embedding(t_id),
            )

        for idx in range(6):
            t_id = next_topic()
            phrase = _topic_phrase(t_id)
            _add_item(
                db,
                source=yt_sources[idx % len(yt_sources)],
                external_id=f"d1-yt-{idx}",
                title=f"VideoLab-{t_id}: {phrase} Explained",
                url=f"https://youtube.com/watch?v=d1vid{idx:03d}",
                description=f"Engineering walkthrough of {phrase} for AI inference pipelines.",
                tags="Systems,Engineering",
                published_at=now - timedelta(hours=1 + idx),
                embedding=_make_topic_embedding(t_id),
            )

        for idx in range(6):
            t_id = next_topic()
            phrase = _topic_phrase(t_id)
            _add_item(
                db,
                source=blog_sources[idx % len(blog_sources)],
                external_id=f"d1-blog-{idx}",
                title=f"TechNote-{t_id}: {phrase} in Production",
                url=f"https://ai-blog.example.com/d1/post-{idx}",
                description=f"Latency benchmarks and AI production lessons for {phrase}.",
                tags="Engineering,Agents",
                published_at=now - timedelta(hours=2 + idx),
                embedding=_make_topic_embedding(t_id),
            )

        for idx in range(5):
            t_id = next_topic()
            phrase = _topic_phrase(t_id)
            _add_item(
                db,
                source=gh_rel_sources[idx % len(gh_rel_sources)],
                external_id=f"d1-ghrel-{idx}",
                title=f"CorePack-1.{idx}.0: {phrase} Support",
                url=f"https://github.com/ai-infra/corepack/releases/tag/v1.{idx}.0",
                description=f"Adds {phrase} to AI serving runtime release 1.{idx}.0.",
                tags="Systems",
                published_at=now - timedelta(hours=3 + idx),
                embedding=_make_topic_embedding(t_id),
            )

        for idx in range(4):
            t_id = next_topic()
            phrase = _topic_phrase(t_id)
            _add_item(
                db,
                source=arxiv_sources[idx % len(arxiv_sources)],
                external_id=f"d1-arxiv-{idx}",
                title=f"arXiv-{t_id}: {phrase} for LLMs",
                url=f"https://arxiv.org/abs/2612.010{idx}",
                description=f"Evaluates {phrase} across neural reasoning benchmarks.",
                tags="Research",
                published_at=now - timedelta(hours=4 + idx),
                embedding=_make_topic_embedding(t_id),
            )

        for idx in range(2):
            t_id = next_topic()
            phrase = _topic_phrase(t_id)
            _add_item(
                db,
                source=hn_sources[0],
                external_id=f"d1-hn-{idx}",
                title=f"Show HN ({t_id}): {phrase} Benchmark",
                url=f"https://news.ycombinator.com/item?id=490100{idx}",
                description=f"Points: {180 + idx * 45} | AI developer discussion on {phrase}.",
                tags="Engineering,Systems",
                published_at=now - timedelta(hours=2 + idx),
                hn_points=180 + idx * 45,
                embedding=_make_topic_embedding(t_id),
            )
        return "22 undated github_trending + 23 dated across 5 kinds"

    if day_idx == 1:
        # Day 2: Major release story covered across 5 distinct sources (5-source cluster)
        cluster_topic = next_topic()
        five_sources = [
            (blog_sources[0], "d2-cluster-blog", "https://openai.com/news/novamodel-v4-release", None, "Models"),
            (yt_sources[0], "d2-cluster-yt", "https://youtube.com/watch?v=d2novamodel4", None, "Models"),
            (gh_rel_sources[0], "d2-cluster-rel", "https://github.com/ollama/ollama/releases/tag/novamodel-4", None, "Systems"),
            (hn_sources[0], "d2-cluster-hn", "https://news.ycombinator.com/item?id=4902001", 520, "Models"),
            (arxiv_sources[0], "d2-cluster-arxiv", "https://arxiv.org/abs/2612.02001", None, "Research"),
        ]
        for variant_idx, (src, ext_id, url, pts, tag) in enumerate(five_sources):
            _add_item(
                db,
                source=src,
                external_id=ext_id,
                title="NovaModel-4.0 Open Weights Reasoning Release",
                url=url,
                description="NovaModel-4.0 ships open-weight 32B and 70B LLM reasoning checkpoints with 128k context.",
                tags=tag,
                published_at=now - timedelta(minutes=30),
                hn_points=pts,
                embedding=_make_topic_embedding(cluster_topic, variant=variant_idx),
            )

        # Remaining balanced Day 2 items
        for idx in range(5):
            t_id = next_topic()
            phrase = _topic_phrase(t_id)
            _add_item(
                db,
                source=yt_sources[1 + idx],
                external_id=f"d2-yt-{idx}",
                title=f"ChannelCast-{t_id}: {phrase} Walkthrough",
                url=f"https://youtube.com/watch?v=d2vid{idx:03d}",
                description=f"Hands-on AI demonstration of {phrase} in practice.",
                tags="Engineering",
                published_at=now - timedelta(hours=2 + idx),
                embedding=_make_topic_embedding(t_id),
            )
        for idx in range(5):
            t_id = next_topic()
            phrase = _topic_phrase(t_id)
            _add_item(
                db,
                source=blog_sources[1 + idx],
                external_id=f"d2-blog-{idx}",
                title=f"FieldReport-{t_id}: {phrase} Architecture",
                url=f"https://ai-blog.example.com/d2/post-{idx}",
                description=f"Deterministic LLM engineering analysis of {phrase}.",
                tags="Engineering",
                published_at=now - timedelta(hours=3 + idx),
                embedding=_make_topic_embedding(t_id),
            )
        for idx in range(4):
            t_id = next_topic()
            phrase = _topic_phrase(t_id)
            _add_item(
                db,
                source=gh_rel_sources[1 + idx],
                external_id=f"d2-ghrel-{idx}",
                title=f"ReleaseLib-2.{idx}.0: {phrase} Patch",
                url=f"https://github.com/ai-infra/releaselib/releases/tag/v2.{idx}.0",
                description=f"Adds {phrase} validation to AI SDK release 2.{idx}.0.",
                tags="Engineering",
                published_at=now - timedelta(hours=4 + idx),
                embedding=_make_topic_embedding(t_id),
            )
        for idx in range(4):
            t_id = next_topic()
            phrase = _topic_phrase(t_id)
            _add_item(
                db,
                source=arxiv_sources[idx % len(arxiv_sources)],
                external_id=f"d2-arxiv-{idx}",
                title=f"PaperBrief-{t_id}: {phrase} Study",
                url=f"https://arxiv.org/abs/2612.021{idx}",
                description=f"Studies {phrase} on neural code synthesis tasks.",
                tags="Research",
                published_at=now - timedelta(hours=5 + idx),
                embedding=_make_topic_embedding(t_id),
            )
        for idx in range(1):
            t_id = next_topic()
            phrase = _topic_phrase(t_id)
            _add_item(
                db,
                source=hn_sources[0],
                external_id=f"d2-hn-{idx}",
                title=f"HN Thread ({t_id}): {phrase} on Apple Silicon",
                url="https://news.ycombinator.com/item?id=4902099",
                description=f"Points: 240 | Benchmarks comparing {phrase} for local LLM inference.",
                tags="Systems",
                published_at=now - timedelta(hours=4),
                hn_points=240,
                embedding=_make_topic_embedding(t_id),
            )
        return "5-source cluster (NovaModel-4.0) + balanced daily items"

    if day_idx == 2:
        # Day 3: Heavy single-source YouTube burst (10 items from 1 channel) + balanced others
        burst_channel = yt_sources[1]  # Andrej Karpathy
        for idx in range(10):
            t_id = next_topic()
            phrase = _topic_phrase(t_id)
            _add_item(
                db,
                source=burst_channel,
                external_id=f"d3-burst-yt-{idx}",
                title=f"MicrogradEp-{idx + 1}: {phrase} Tutorial",
                url=f"https://youtube.com/watch?v=d3burst{idx:03d}",
                description=f"Episode {idx + 1} covering neural network {phrase} from scratch.",
                tags="Engineering,Systems",
                published_at=now - timedelta(minutes=20 + idx * 15),
                embedding=_make_topic_embedding(t_id),
            )

        for idx in range(4):
            t_id = next_topic()
            phrase = _topic_phrase(t_id)
            _add_item(
                db,
                source=yt_sources[2 + idx],
                external_id=f"d3-yt-{idx}",
                title=f"IndepStream-{t_id}: {phrase} Patterns",
                url=f"https://youtube.com/watch?v=d3yt{idx:03d}",
                description=f"Autonomous AI agent design using {phrase}.",
                tags="Agents",
                published_at=now - timedelta(hours=2 + idx),
                embedding=_make_topic_embedding(t_id),
            )
        for idx in range(6):
            t_id = next_topic()
            phrase = _topic_phrase(t_id)
            _add_item(
                db,
                source=blog_sources[idx % len(blog_sources)],
                external_id=f"d3-blog-{idx}",
                title=f"InfraBlog-{t_id}: {phrase} Tuning",
                url=f"https://ai-blog.example.com/d3/post-{idx}",
                description=f"Production RAG scaling notes on {phrase}.",
                tags="Engineering,Systems",
                published_at=now - timedelta(hours=3 + idx),
                embedding=_make_topic_embedding(t_id),
            )
        for idx in range(5):
            t_id = next_topic()
            phrase = _topic_phrase(t_id)
            _add_item(
                db,
                source=gh_rel_sources[idx % len(gh_rel_sources)],
                external_id=f"d3-ghrel-{idx}",
                title=f"AgentGraph-3.{idx}.0: {phrase}",
                url=f"https://github.com/ai-infra/agentgraph/releases/tag/v3.{idx}.0",
                description=f"Adds deterministic AI agent {phrase} in release 3.{idx}.0.",
                tags="Agents",
                published_at=now - timedelta(hours=4 + idx),
                embedding=_make_topic_embedding(t_id),
            )
        for idx in range(4):
            t_id = next_topic()
            phrase = _topic_phrase(t_id)
            _add_item(
                db,
                source=arxiv_sources[idx % len(arxiv_sources)],
                external_id=f"d3-arxiv-{idx}",
                title=f"ArxivNote-{t_id}: {phrase} Bounds",
                url=f"https://arxiv.org/abs/2612.031{idx}",
                description=f"Derives transformer latency bounds for {phrase}.",
                tags="Research",
                published_at=now - timedelta(hours=5 + idx),
                embedding=_make_topic_embedding(t_id),
            )
        for idx in range(2):
            t_id = next_topic()
            phrase = _topic_phrase(t_id)
            _add_item(
                db,
                source=hn_sources[0],
                external_id=f"d3-hn-{idx}",
                title=f"Ask HN ({t_id}): {phrase} CLI",
                url=f"https://news.ycombinator.com/item?id=490300{idx}",
                description=f"Points: {195 + idx * 30} | Open-source LLM tool for {phrase}.",
                tags="Engineering",
                published_at=now - timedelta(hours=3 + idx),
                hn_points=195 + idx * 30,
                embedding=_make_topic_embedding(t_id),
            )
        return "10-item single-source YouTube burst + balanced feeds"

    if day_idx == 3:
        # Day 4: Sparse 24h window (< 8 items -> 5 items) falling back to 72h window
        sparse_specs = [
            (yt_sources[6], "d4-yt-0", "SparseCast-401: Compact Model Distillation", "https://youtube.com/watch?v=d4yt000", "Models", None),
            (blog_sources[6], "d4-blog-0", "SparsePost-402: Guardrail Schema Validators", "https://ai-blog.example.com/d4/post-0", "Engineering", None),
            (gh_rel_sources[6], "d4-ghrel-0", "TensorServe-4.1.0: Stream Batching", "https://github.com/ai-infra/tensorserve/releases/tag/v4.1.0", "Systems", None),
            (arxiv_sources[1], "d4-arxiv-0", "SparsePaper-404: Dynamic Compute Routing", "https://arxiv.org/abs/2612.04001", "Research", None),
            (hn_sources[0], "d4-hn-0", "SparseHN-405: Memory-Mapped GGUF Serving", "https://news.ycombinator.com/item?id=4904001", "Systems", 310),
        ]
        for idx, (src, ext_id, title, url, tag, pts) in enumerate(sparse_specs):
            t_id = next_topic()
            _add_item(
                db,
                source=src,
                external_id=ext_id,
                title=title,
                url=url,
                description=f"Sparse-day AI technical update on LLM {tag.lower()} optimization.",
                tags=tag,
                published_at=now - timedelta(hours=2 + idx),
                hn_points=pts,
                embedding=_make_topic_embedding(t_id),
            )
        return "Sparse 24h window (5 items < 8 -> 72h fallback)"

    # Day 5: Mixed high-HN-point items, arXiv papers, GitHub releases, and near-duplicate semantic pairs (cos >= 0.86)
    near_dup_topics = [next_topic(), next_topic(), next_topic()]
    pair_specs = [
        (
            near_dup_topics[0],
            blog_sources[0],
            "FlashInfer-9.2 Kernel Cuts Prefill Latency by 40%",
            "https://ai-blog.example.com/d5/flashinfer-latency",
            yt_sources[7],
            "How New Attention Kernels Accelerate Long Prompt Prefill",
            "https://youtube.com/watch?v=d5neardup0",
            "Systems",
        ),
        (
            near_dup_topics[1],
            gh_rel_sources[0],
            "Ollama-0.9.5 Ships Native Multi-Agent Tool Routing",
            "https://github.com/ollama/ollama/releases/tag/v0.9.5",
            blog_sources[2],
            "Local LLM Servers Adopt Standardized Function Dispatching",
            "https://ai-blog.example.com/d5/local-tool-dispatch",
            "Agents",
        ),
        (
            near_dup_topics[2],
            arxiv_sources[0],
            "Empirical Scaling Laws for Synthetic Reasoning Corpora",
            "https://arxiv.org/abs/2612.05001",
            blog_sources[4],
            "Why Curated Synthetic Traces Outperform Web Scrapes",
            "https://ai-blog.example.com/d5/synthetic-traces",
            "Research",
        ),
    ]
    for p_idx, (t_id, src_a, title_a, url_a, src_b, title_b, url_b, tag) in enumerate(pair_specs):
        _add_item(
            db,
            source=src_a,
            external_id=f"d5-neardup-{p_idx}-a",
            title=title_a,
            url=url_a,
            description=f"Primary AI technical report on {title_a}.",
            tags=tag,
            published_at=now - timedelta(hours=1),
            embedding=_make_topic_embedding(t_id, variant=0, near_dup_angle_rad=0.0),
        )
        # cos(0.42 rad) = 0.913 >= 0.86
        _add_item(
            db,
            source=src_b,
            external_id=f"d5-neardup-{p_idx}-b",
            title=title_b,
            url=url_b,
            description=f"Follow-up AI technical coverage of {title_b}.",
            tags=tag,
            published_at=now - timedelta(hours=1, minutes=15),
            embedding=_make_topic_embedding(t_id, variant=1, near_dup_angle_rad=0.42),
        )

    for idx in range(2):
        t_id = next_topic()
        phrase = _topic_phrase(t_id)
        _add_item(
            db,
            source=hn_sources[0],
            external_id=f"d5-hn-{idx}",
            title=f"HN Frontpage ({t_id}): {phrase} Pipeline",
            url=f"https://news.ycombinator.com/item?id=490500{idx}",
            description=f"Points: {620 - idx * 140} | AI systems deep dive on {phrase}.",
            tags="Systems,Engineering",
            published_at=now - timedelta(hours=2 + idx),
            hn_points=620 - idx * 140,
            embedding=_make_topic_embedding(t_id),
        )

    for idx in range(5):
        t_id = next_topic()
        phrase = _topic_phrase(t_id)
        _add_item(
            db,
            source=yt_sources[8 + idx],
            external_id=f"d5-yt-{idx}",
            title=f"VideoGuide-{t_id}: {phrase} Telemetry",
            url=f"https://youtube.com/watch?v=d5yt{idx:03d}",
            description=f"Measuring LLM retrieval quality via {phrase}.",
            tags="Engineering",
            published_at=now - timedelta(hours=3 + idx),
            embedding=_make_topic_embedding(t_id),
        )
    for idx in range(4):
        t_id = next_topic()
        phrase = _topic_phrase(t_id)
        _add_item(
            db,
            source=blog_sources[7 + idx],
            external_id=f"d5-blog-{idx}",
            title=f"ArchBlog-{t_id}: {phrase} Routing",
            url=f"https://ai-blog.example.com/d5/arch-{idx}",
            description=f"Cost-aware AI routing across frontier models using {phrase}.",
            tags="Models,Engineering",
            published_at=now - timedelta(hours=4 + idx),
            embedding=_make_topic_embedding(t_id),
        )
    for idx in range(5):
        t_id = next_topic()
        phrase = _topic_phrase(t_id)
        _add_item(
            db,
            source=gh_rel_sources[2 + idx],
            external_id=f"d5-ghrel-{idx}",
            title=f"EvalCore-5.{idx}.0: {phrase}",
            url=f"https://github.com/ai-infra/evalcore/releases/tag/v5.{idx}.0",
            description=f"Adds deterministic RAG {phrase} in release 5.{idx}.0.",
            tags="Engineering",
            published_at=now - timedelta(hours=5 + idx),
            embedding=_make_topic_embedding(t_id),
        )
    for idx in range(4):
        t_id = next_topic()
        phrase = _topic_phrase(t_id)
        _add_item(
            db,
            source=arxiv_sources[idx % len(arxiv_sources)],
            external_id=f"d5-arxiv-{idx}",
            title=f"Research-{t_id}: {phrase} Compression",
            url=f"https://arxiv.org/abs/2612.052{idx}",
            description=f"Demonstrates neural 3-bit {phrase} retaining 99.1% accuracy.",
            tags="Research,Models",
            published_at=now - timedelta(hours=6 + idx),
            embedding=_make_topic_embedding(t_id),
        )
    return "High-HN items, arXiv, GH releases, and 3 semantic near-dup pairs (cos>=0.86)"


def _evaluate_day_metrics(db, brief_row, settings) -> dict:
    from app.models import FeedItem, RankedFeedCache

    raw_json = brief_row.sections_json or {}
    brief_entries = list(raw_json.get("trending") or [])
    for entries in (raw_json.get("sections") or {}).values():
        brief_entries.extend(entries or [])

    brief_item_ids = [entry["item_id"] for entry in brief_entries if entry.get("item_id") is not None]
    brief_db_items: dict[int, FeedItem] = {}
    if brief_item_ids:
        for row in db.query(FeedItem).filter(FeedItem.id.in_(brief_item_ids)).all():
            brief_db_items[row.id] = row

    total_brief_items = len(brief_entries)
    kind_counts = Counter(entry.get("source_kind", "blog") for entry in brief_entries)
    max_kind_share = (max(kind_counts.values()) / total_brief_items) if total_brief_items > 0 else 1.0
    distinct_kinds = len(kind_counts)

    source_counts = Counter(
        brief_db_items[entry["item_id"]].source_id
        for entry in brief_entries
        if entry.get("item_id") in brief_db_items
    )
    max_per_source = max(source_counts.values(), default=0)

    undated_count = sum(
        1
        for entry in brief_entries
        if entry.get("item_id") in brief_db_items and not brief_db_items[entry["item_id"]].has_pubdate
    )

    # Cached ranked feed (all rows for exact dup check, top-30 for semantic dup check)
    all_ranked_rows = (
        db.query(RankedFeedCache)
        .order_by(RankedFeedCache.rank_position.asc())
        .all()
    )
    all_ranked_ids = [r.item_id for r in all_ranked_rows]
    ranked_db_items_map: dict[int, FeedItem] = {}
    if all_ranked_ids:
        for row in db.query(FeedItem).filter(FeedItem.id.in_(all_ranked_ids)).all():
            ranked_db_items_map[row.id] = row
    all_ranked_items = [ranked_db_items_map[r.item_id] for r in all_ranked_rows if r.item_id in ranked_db_items_map]
    ranked_top30_items = all_ranked_items[:30]

    # Exact duplicate rate across brief and ranked feed (URL and external_id)
    def _count_exact_dups(items: list[FeedItem]) -> int:
        seen_urls: set[str] = set()
        seen_ext: set[str] = set()
        dups = 0
        for it in items:
            norm_u = _normalized_url_key(it.url)
            if norm_u in seen_urls or it.external_id in seen_ext:
                dups += 1
            seen_urls.add(norm_u)
            seen_ext.add(it.external_id)
        return dups

    brief_items_list = [brief_db_items[i] for i in brief_item_ids if i in brief_db_items]
    exact_dups = _count_exact_dups(brief_items_list) + _count_exact_dups(all_ranked_items)
    total_exact_checked = len(brief_items_list) + len(all_ranked_items)
    exact_duplicate_rate = (exact_dups / total_exact_checked) if total_exact_checked > 0 else 1.0

    # Semantic duplicate rate across brief and cached ranked feed top-30
    sem_rate_brief = _semantic_dup_pair_rate(
        brief_items_list, sim_threshold=settings.dedup_similarity_threshold
    )
    sem_rate_ranked = _semantic_dup_pair_rate(
        ranked_top30_items, sim_threshold=settings.dedup_similarity_threshold
    )
    semantic_duplicate_rate = max(sem_rate_brief, sem_rate_ranked)

    max_trending_sources = max(
        (entry.get("source_count", 1) for entry in (raw_json.get("trending") or [])),
        default=1,
    )
    max_ranked_cluster = max((r.cluster_size for r in all_ranked_rows), default=1)

    checks = {
        "max_kind_share": total_brief_items > 0 and max_kind_share <= 0.35,
        "max_per_source": total_brief_items > 0 and max_per_source <= 2,
        "distinct_kinds": distinct_kinds >= 3,
        "undated_count": undated_count <= 2,
        "exact_duplicate_rate": exact_duplicate_rate == 0.0,
        "semantic_duplicate_rate": semantic_duplicate_rate <= 0.05,
    }

    return {
        "brief_items": total_brief_items,
        "window_label": brief_row.window_label,
        "max_kind_share": max_kind_share,
        "max_per_source": max_per_source,
        "distinct_kinds": distinct_kinds,
        "undated_count": undated_count,
        "exact_duplicate_rate": exact_duplicate_rate,
        "semantic_duplicate_rate": semantic_duplicate_rate,
        "max_trending_sources": max_trending_sources,
        "max_ranked_cluster": max_ranked_cluster,
        "checks": checks,
        "passed": all(checks.values()),
    }


async def run_evaluation() -> int:
    try:
        _ensure_database_exists(EVAL_DATABASE_URL)
    except Exception as exc:
        print(f"ERROR: Could not connect to or create Postgres evaluation DB ({EVAL_DATABASE_URL}): {exc}", file=sys.stderr)
        return 1

    try:
        from app.database import SessionLocal, init_db
        from app.models import DailyBrief, FeedItem, RankedFeedCache, SyncRun
        from app.seed import seed_default_sources
        from app.services.brief import generate_and_store_daily_brief
        from app.services.ranking import rebuild_ranked_feed_cache

        init_db()
    except Exception as exc:
        print(f"ERROR: Failed to initialize Postgres schema: {exc}", file=sys.stderr)
        return 1

    eval_settings = _make_eval_settings()
    base_day = datetime(2026, 12, 1, 13, 0, 0, tzinfo=timezone.utc)
    topic_counter = [0]
    results: list[dict] = []

    with SessionLocal() as db:
        # Clean prior evaluation rows for deterministic repeatable runs
        db.query(RankedFeedCache).delete(synchronize_session=False)
        db.query(DailyBrief).delete(synchronize_session=False)
        db.query(FeedItem).delete(synchronize_session=False)
        db.query(SyncRun).delete(synchronize_session=False)
        db.commit()

        seed_default_sources(db)
        by_kind = _group_sources_by_kind(db)
        required_kinds = {"youtube", "blog", "github_release", "hacker_news", "arxiv", "github_trending"}
        missing_kinds = required_kinds - set(by_kind.keys())
        if missing_kinds:
            print(f"ERROR: Missing seeded source kinds: {sorted(missing_kinds)}", file=sys.stderr)
            return 1

        prev_ranked_count = 0
        for day_idx in range(5):
            now = base_day + timedelta(days=day_idx)
            scenario_note = _seed_day_items(db, day_idx, now, by_kind, topic_counter)
            db.commit()

            ranked_count = rebuild_ranked_feed_cache(db, now=now, settings_obj=eval_settings)
            brief_row = await generate_and_store_daily_brief(
                db, now=now, settings_obj=eval_settings
            )
            metrics = _evaluate_day_metrics(db, brief_row, eval_settings)

            # Scenario-specific sanity checks
            scenario_ok = True
            if day_idx == 1 and (metrics["max_trending_sources"] < 5 or metrics["max_ranked_cluster"] < 5):
                scenario_ok = False
                scenario_note += " [ERR: expected 5-source cluster]"
            if day_idx == 3 and metrics["window_label"] != "Last 3 days":
                scenario_ok = False
                scenario_note += f" [ERR: expected 'Last 3 days', got '{metrics['window_label']}']"
            if day_idx == 4:
                day5_item_ids = {
                    row_id
                    for (row_id,) in db.query(FeedItem.id)
                    .filter(FeedItem.external_id.like("d5-%"))
                    .all()
                }
                inserted_count = len(day5_item_ids)
                all_ranked = db.query(RankedFeedCache).all()
                day5_clusters = [
                    r
                    for r in all_ranked
                    if set(r.cluster_item_ids or [r.item_id]) & day5_item_ids
                ]
                clustered_count = len(day5_clusters)
                multi_source_clusters = [r for r in day5_clusters if r.cluster_size >= 2]
                if (
                    inserted_count == 0
                    or not (clustered_count < inserted_count)
                    or not multi_source_clusters
                    or not (ranked_count < prev_ranked_count + inserted_count)
                ):
                    scenario_ok = False
                    scenario_note += (
                        f" [ERR: expected Day 5 cosine collapse "
                        f"(inserted={inserted_count}, clustered={clustered_count}, "
                        f"multi_clusters={len(multi_source_clusters)})]"
                    )
                else:
                    scenario_note += (
                        f" [collapsed {inserted_count}->{clustered_count}, "
                        f"multi_clusters={len(multi_source_clusters)}]"
                    )

            prev_ranked_count = ranked_count
            metrics["day"] = f"Day {day_idx + 1}"
            metrics["date"] = now.date().isoformat()
            metrics["ranked_count"] = ranked_count
            metrics["scenario_note"] = scenario_note
            metrics["passed"] = metrics["passed"] and scenario_ok
            results.append(metrics)

    header = (
        f"{'Day':<6} {'Date':<10} {'Window':<13} {'Brief':>5} "
        f"{'MaxKind<=0.35':>13} {'MaxSrc<=2':>9} {'Kinds>=3':>8} "
        f"{'Undated<=2':>10} {'ExactDup==0':>11} {'SemDup<=0.05':>12} {'Result':>7}"
    )
    print("\n=== YouTubeAI 5-Day Evaluation Summary ===")
    print(header)
    print("-" * len(header))

    all_passed = True
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        if not r["passed"]:
            all_passed = False
        print(
            f"{r['day']:<6} {r['date']:<10} {r['window_label']:<13} {r['brief_items']:>5} "
            f"{r['max_kind_share']:>13.3f} {r['max_per_source']:>9d} {r['distinct_kinds']:>8d} "
            f"{r['undated_count']:>10d} {r['exact_duplicate_rate']:>11.4f} "
            f"{r['semantic_duplicate_rate']:>12.4f} {status:>7}"
        )

    print("\nScenario Verification:")
    for r in results:
        failed_checks = [k for k, ok in r["checks"].items() if not ok]
        suffix = f" (failed: {', '.join(failed_checks)})" if failed_checks else ""
        print(
            f"  - {r['day']}: {r['scenario_note']} "
            f"[ranked={r['ranked_count']}, max_cluster={r['max_ranked_cluster']}]{suffix}"
        )

    print(f"\nOVERALL: {'PASS' if all_passed else 'FAIL'}")
    return 0 if all_passed else 1


def main() -> int:
    return asyncio.run(run_evaluation())


if __name__ == "__main__":
    raise SystemExit(main())
