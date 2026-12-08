import json
import logging
import re

from sqlalchemy import func
from sqlalchemy.orm import Session, joinedload

from app.config import get_settings
from app.models import FeedItem, Source
from app.schemas import AskResponse, CitationOut
from app.services.llm import run_llm_prompt as _run_llm_prompt

logger = logging.getLogger(__name__)

_CITATION_BRACKET_RE = re.compile(
    r"\[(?:\s*(?:id\s*:\s*)?\d+\s*(?:[,;]\s*(?:id\s*:\s*)?\d+\s*)*)\](?!\()",
    re.IGNORECASE,
)
_ID_PREFIX_RE = re.compile(r"^\[\s*id\s*:", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


async def hybrid_retrieve(
    db: Session,
    query: str,
    top_k: int | None = None,
    rrf_k: int | None = None,
) -> list[FeedItem]:
    """Retrieve relevant FeedItems via pgvector cosine similarity + Postgres FTS fused with RRF."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return []

    settings = get_settings()
    effective_top_k = top_k if top_k is not None else settings.ask_top_k
    effective_rrf_k = rrf_k if rrf_k is not None else settings.ask_rrf_k
    if effective_top_k <= 0:
        return []

    vector_ids: list[int] = []
    if settings.gemini_api_key:
        try:
            from app.services.embeddings import embed_query

            query_vec = await embed_query(cleaned_query)
            if query_vec is not None:
                vector_rows = (
                    db.query(FeedItem.id)
                    .join(FeedItem.source)
                    .filter(
                        Source.is_active.is_(True),
                        FeedItem.embedding.is_not(None),
                    )
                    .order_by(FeedItem.embedding.cosine_distance(query_vec).asc())
                    .limit(20)
                    .all()
                )
                vector_ids = [row[0] for row in vector_rows]
        except Exception as exc:
            db.rollback()
            logger.warning("Vector retrieval failed; falling back to full-text search: %s", exc)

    fts_ids: list[int] = []
    try:
        ts_query = func.websearch_to_tsquery("english", cleaned_query)
        fts_rows = (
            db.query(FeedItem.id)
            .join(FeedItem.source)
            .filter(
                Source.is_active.is_(True),
                FeedItem.search_tsv.op("@@")(ts_query),
            )
            .order_by(func.ts_rank(FeedItem.search_tsv, ts_query).desc())
            .limit(20)
            .all()
        )
        fts_ids = [row[0] for row in fts_rows]
    except Exception as exc:
        db.rollback()
        logger.warning("Full-text retrieval failed: %s", exc)

    scores: dict[int, float] = {}
    for rank, item_id in enumerate(vector_ids, start=1):
        scores[item_id] = scores.get(item_id, 0.0) + (1.0 / (effective_rrf_k + rank))
    for rank, item_id in enumerate(fts_ids, start=1):
        scores[item_id] = scores.get(item_id, 0.0) + (1.0 / (effective_rrf_k + rank))

    if not scores:
        return []

    ordered_ids = sorted(scores.keys(), key=lambda iid: (-scores[iid], iid))[:effective_top_k]
    items = (
        db.query(FeedItem)
        .options(joinedload(FeedItem.source))
        .filter(FeedItem.id.in_(ordered_ids))
        .all()
    )
    by_id = {item.id: item for item in items}
    return [by_id[iid] for iid in ordered_ids if iid in by_id]


def validate_and_strip_citations(
    answer: str,
    cited_ids: list[int],
    allowed_ids: set[int],
) -> tuple[str, list[int]]:
    """Strip citations not in allowed_ids and reconcile surviving inline and cited IDs."""
    surviving_inline: list[int] = []

    def _replace_bracket(match: re.Match[str]) -> str:
        token = match.group(0)
        raw_nums = re.findall(r"\d+", token)
        valid_nums: list[int] = []
        seen_local: set[int] = set()
        for num_str in raw_nums:
            num = int(num_str)
            if num in allowed_ids and num not in seen_local:
                seen_local.add(num)
                valid_nums.append(num)
                surviving_inline.append(num)

        if not valid_nums:
            return ""

        joined = ", ".join(str(num) for num in valid_nums)
        if _ID_PREFIX_RE.match(token):
            return f"[id: {joined}]"
        return f"[{joined}]"

    cleaned = _CITATION_BRACKET_RE.sub(_replace_bracket, answer or "")
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"^[ \t]+|[ \t]+$", "", cleaned, flags=re.MULTILINE)
    cleaned = cleaned.strip()

    reconciled: list[int] = []
    seen: set[int] = set()
    for cid in surviving_inline:
        if cid in allowed_ids and cid not in seen:
            seen.add(cid)
            reconciled.append(cid)
    for cid in cited_ids or []:
        try:
            int_id = int(cid)
        except (TypeError, ValueError):
            continue
        if int_id in allowed_ids and int_id not in seen:
            seen.add(int_id)
            reconciled.append(int_id)

    return cleaned, reconciled


def _build_deterministic_answer(items: list[FeedItem]) -> tuple[str, list[int]]:
    top = items[:4]
    lines = ["Based on the retrieved items in your feed:"]
    cited: list[int] = []
    for item in top:
        source_name = item.source.name if item.source else "Unknown"
        snippet = (item.short_summary or item.description or "").strip().replace("\n", " ")
        if len(snippet) > 180:
            snippet = snippet[:177].rstrip() + "..."
        detail = f" — {snippet}" if snippet else ""
        lines.append(f"- {item.title} ({source_name}){detail} [id: {item.id}]")
        cited.append(item.id)
    return "\n".join(lines), cited


def _parse_ask_json(raw_text: str) -> tuple[str | None, list[int]]:
    stripped = _CODE_FENCE_RE.sub("", (raw_text or "").strip()).strip()
    try:
        parsed = json.loads(stripped)
    except Exception:
        match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
        if not match:
            return None, []
        try:
            parsed = json.loads(match.group(0))
        except Exception:
            return None, []

    if not isinstance(parsed, dict):
        return None, []

    answer = parsed.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return None, []

    raw_cited = parsed.get("cited_ids")
    cited_ids: list[int] = []
    if isinstance(raw_cited, list):
        for val in raw_cited:
            try:
                cited_ids.append(int(val))
            except (TypeError, ValueError):
                continue
    return answer.strip(), cited_ids


async def answer_feed_question(
    db: Session,
    question: str,
    remaining_quota: int = 0,
) -> AskResponse:
    """Answer a user question grounded strictly in hybrid-retrieved FeedItems."""
    retrieved = await hybrid_retrieve(db, question)
    if not retrieved:
        return AskResponse(
            answer="No matching items found in the feed for that question.",
            citations=[],
            retrieved_count=0,
            remaining_quota=remaining_quota,
        )

    allowed_ids = {item.id for item in retrieved}
    by_id = {item.id: item for item in retrieved}

    context_lines: list[str] = []
    for item in retrieved:
        source_name = item.source.name if item.source else "Unknown"
        body = (item.short_summary or item.description or "").strip().replace("\n", " ")[:500]
        pub = item.published_at.isoformat() if item.published_at else ""
        context_lines.append(
            f"[id: {item.id}] Title: {item.title} | Source: {source_name} | Published: {pub}\n"
            f"Summary: {body or '(No description)'}"
        )

    raw_answer: str | None = None
    raw_cited: list[int] = []

    settings = get_settings()
    if settings.has_llm_key:
        prompt = (
            "Answer the developer's question using ONLY the retrieved feed items below.\n"
            "Rules:\n"
            "- Do NOT invent facts, URLs, or item IDs outside the provided context.\n"
            "- Cite supporting items inline using their exact ID bracket format like [id: 123].\n"
            "- If the context does not fully answer the question, state what is missing honestly.\n"
            "- Return valid JSON ONLY with schema: "
            '{"answer": "<concise grounded answer with [id: X] citations>", "cited_ids": [<int>, ...]}.\n\n'
            f"Question: {question.strip()}\n\n"
            "Retrieved Feed Items:\n"
            + "\n\n".join(context_lines)
        )
        llm_text, _provider = await _run_llm_prompt(prompt, max_tokens=900)
        if llm_text:
            parsed_answer, parsed_cited = _parse_ask_json(llm_text)
            if parsed_answer:
                raw_answer = parsed_answer
                raw_cited = parsed_cited
            else:
                raw_answer = llm_text.strip()
                raw_cited = []

    if not raw_answer:
        raw_answer, raw_cited = _build_deterministic_answer(retrieved)

    clean_answer, valid_ids = validate_and_strip_citations(raw_answer, raw_cited, allowed_ids)
    if not clean_answer:
        fallback_answer, fallback_cited = _build_deterministic_answer(retrieved)
        clean_answer, valid_ids = validate_and_strip_citations(
            fallback_answer, fallback_cited, allowed_ids
        )

    citations = [
        CitationOut(
            id=item.id,
            title=item.title,
            url=item.url,
            source_name=item.source.name if item.source else "Unknown",
            published_at=item.published_at,
        )
        for cid in valid_ids
        if (item := by_id.get(cid)) is not None
    ]

    return AskResponse(
        answer=clean_answer,
        citations=citations,
        retrieved_count=len(retrieved),
        remaining_quota=remaining_quota,
    )
