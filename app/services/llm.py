"""Shared async LLM client with Gemini -> Groq -> OpenAI fallback and response helpers."""

import logging
import re

import httpx

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_CODE_FENCE_SEARCH_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_CODE_FENCE_UNCLOSED_RE = re.compile(r"```(?:json)?\s*([\s\S]*)$", re.IGNORECASE)


def strip_markdown_fences(raw: str) -> str:
    """Extract JSON or plain text payload from markdown code fences if present."""
    text = (raw or "").strip()
    matches = [m.group(1).strip() for m in _CODE_FENCE_SEARCH_RE.finditer(text) if m.group(1).strip()]
    if matches:
        for candidate in matches:
            if candidate.startswith(("[", "{")):
                return candidate
        return matches[0]
    unclosed = _CODE_FENCE_UNCLOSED_RE.search(text)
    if unclosed:
        return unclosed.group(1).strip()
    if text.startswith("```"):
        text = _CODE_FENCE_RE.sub("", text).strip()
    return text


def provider_chain(primary: str) -> list[str]:
    """Order providers: primary first, then Gemini -> Groq -> OpenAI fallbacks."""
    p = (primary or "").lower().strip()
    if p == "none":
        return []
    order = ["gemini", "groq", "openai"]
    if p in order:
        order.remove(p)
        order.insert(0, p)
    return order


async def call_gemini(prompt: str, api_key: str, model: str, max_tokens: int = 1000) -> str:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent"
    )
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": max_tokens},
    }
    async with httpx.AsyncClient(timeout=25.0) as client:
        resp = await client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
    candidates = data.get("candidates") or []
    if not candidates:
        raise ValueError("Gemini returned no candidates")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise ValueError("Gemini returned empty text")
    return text


async def call_openai_compatible(
    prompt: str,
    api_key: str,
    model: str,
    base_url: str,
    max_tokens: int = 1000,
) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You write concise technical summaries in strict ASD-STE100 "
                    "(Simplified Technical English): active voice, short sentences, "
                    "plain technical words, no hype."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": max_tokens,
    }
    async with httpx.AsyncClient(timeout=25.0) as client:
        resp = await client.post(f"{base_url}/chat/completions", headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
    text = data["choices"][0]["message"]["content"].strip()
    if not text:
        raise ValueError("LLM returned empty text")
    return text


async def run_llm_prompt(
    prompt: str,
    max_tokens: int = 1000,
    settings_override: Settings | None = None,
) -> tuple[str | None, str]:
    """Call configured LLM providers in fallback order and return (text, provider_label)."""
    settings = settings_override or get_settings()
    chain = provider_chain(settings.llm_provider)

    if not chain or not settings.has_llm_key:
        return None, "fallback"

    for provider in chain:
        try:
            if provider == "gemini" and settings.gemini_api_key:
                model = (
                    settings.llm_model
                    if settings.llm_model and settings.llm_provider.lower() == "gemini"
                    else "gemini-3.5-flash-lite"
                )
                return (
                    await call_gemini(prompt, settings.gemini_api_key, model, max_tokens),
                    f"gemini:{model}",
                )

            if provider == "groq" and settings.groq_api_key:
                model = (
                    settings.llm_model
                    if settings.llm_model and settings.llm_provider.lower() == "groq"
                    else "openai/gpt-oss-120b"
                )
                return (
                    await call_openai_compatible(
                        prompt,
                        settings.groq_api_key,
                        model,
                        "https://api.groq.com/openai/v1",
                        max_tokens,
                    ),
                    f"groq:{model}",
                )

            if provider == "openai" and settings.openai_api_key:
                model = (
                    settings.llm_model
                    if settings.llm_model and settings.llm_provider.lower() == "openai"
                    else "gpt-4o-mini"
                )
                return (
                    await call_openai_compatible(
                        prompt,
                        settings.openai_api_key,
                        model,
                        "https://api.openai.com/v1",
                        max_tokens,
                    ),
                    f"openai:{model}",
                )
        except Exception as exc:
            logger.warning("LLM provider '%s' failed (%s); trying next fallback.", provider, exc)
            continue

    return None, "fallback"
