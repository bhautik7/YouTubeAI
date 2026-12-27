import logging
import math

import httpx
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.models import FeedItem

logger = logging.getLogger(__name__)

_BATCH_CHUNK_SIZE = 50


def _l2_normalize(values: list[float], expected_dim: int) -> list[float] | None:
    if not isinstance(values, list) or len(values) != expected_dim:
        return None
    try:
        floats = [float(v) for v in values]
    except (TypeError, ValueError):
        return None
    norm = math.sqrt(sum(x * x for x in floats))
    if not math.isfinite(norm) or norm <= 0.0:
        return None
    return [x / norm for x in floats]


async def embed_texts_batch(
    texts: list[str],
    settings_override: Settings | None = None,
) -> list[list[float] | None]:
    """Generate L2-normalized 768-dim Gemini embeddings for a batch of texts."""
    if not texts:
        return []

    settings = settings_override or get_settings()
    api_key = (settings.gemini_api_key or "").strip()
    if not api_key:
        return [None] * len(texts)

    expected_dim = int(settings.embedding_dimensions)
    model_name = settings.embedding_model
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:batchEmbedContents"
    )
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }

    results: list[list[float] | None] = [None] * len(texts)
    non_empty = [(idx, txt.strip()) for idx, txt in enumerate(texts) if (txt or "").strip()]
    if not non_empty:
        return results

    async with httpx.AsyncClient(timeout=30.0) as client:
        for start in range(0, len(non_empty), _BATCH_CHUNK_SIZE):
            chunk = non_empty[start : start + _BATCH_CHUNK_SIZE]
            payload = {
                "requests": [
                    {
                        "model": f"models/{model_name}",
                        "content": {"parts": [{"text": txt}]},
                        "outputDimensionality": expected_dim,
                    }
                    for _, txt in chunk
                ]
            }
            try:
                resp = await client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
            except Exception as exc:
                logger.warning("Gemini batchEmbedContents failed for chunk: %s", exc)
                continue

            embeddings = data.get("embeddings") or []
            for (orig_idx, _), emb_obj in zip(chunk, embeddings):
                if not isinstance(emb_obj, dict):
                    continue
                normalized = _l2_normalize(emb_obj.get("values"), expected_dim)
                if normalized is not None:
                    results[orig_idx] = normalized

    return results


async def embed_query(
    text: str,
    settings_override: Settings | None = None,
) -> list[float] | None:
    """Generate an L2-normalized 768-dim Gemini embedding for a single query string."""
    clean = (text or "").strip()
    if not clean:
        return None

    settings = settings_override or get_settings()
    api_key = (settings.gemini_api_key or "").strip()
    if not api_key:
        return None

    expected_dim = int(settings.embedding_dimensions)
    model_name = settings.embedding_model
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:embedContent"
    )
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }
    payload = {
        "model": f"models/{model_name}",
        "content": {"parts": [{"text": clean}]},
        "outputDimensionality": expected_dim,
    }

    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:
        logger.warning("Gemini embedContent failed: %s", exc)
        return None

    emb_obj = data.get("embedding") or {}
    return _l2_normalize(emb_obj.get("values"), expected_dim)


async def backfill_missing_embeddings(
    db: Session,
    limit: int = 60,
    settings_override: Settings | None = None,
) -> int:
    """Backfill 768-dim embeddings for FeedItems where embedding IS NULL."""
    if limit <= 0:
        return 0

    settings = settings_override or get_settings()
    if not (settings.gemini_api_key or "").strip():
        return 0

    rows = (
        db.query(FeedItem)
        .filter(FeedItem.embedding.is_(None), FeedItem.source.has(is_active=True))
        .order_by(FeedItem.published_at.desc())
        .limit(limit)
        .all()
    )
    if not rows:
        return 0

    texts = [
        f"{row.title}\n{row.short_summary or row.description or ''}\n{row.tags or ''}"[:2000]
        for row in rows
    ]
    vectors = await embed_texts_batch(texts, settings_override=settings)

    updated = 0
    for row, vec in zip(rows, vectors):
        if vec is not None:
            row.embedding = vec
            updated += 1

    if updated > 0:
        db.commit()

    return updated
