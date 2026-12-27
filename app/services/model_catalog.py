"""Curated AI Model Tracker catalog for software developers (pricing, context, strengths, API IDs)."""

from typing import TypedDict


class ModelEntry(TypedDict):
    name: str
    provider: str
    api_id: str
    context_window: str
    input_per_1m: str
    output_per_1m: str
    open_weights: bool
    category: str
    best_for: str
    capabilities: list[str]
    docs_url: str


MODEL_CATALOG: list[ModelEntry] = [
    {
        "name": "Gemini 2.5 Pro",
        "provider": "Google",
        "api_id": "gemini-2.5-pro",
        "context_window": "1M",
        "input_per_1m": "$1.25",
        "output_per_1m": "$10.00",
        "open_weights": False,
        "category": "Frontier",
        "best_for": "Large-repo coding, long-context architecture, multimodal reasoning",
        "capabilities": ["Coding", "Reasoning", "Vision", "Long Context"],
        "docs_url": "https://ai.google.dev/gemini-api/docs/models",
    },
    {
        "name": "Gemini 3.5 Flash-Lite",
        "provider": "Google",
        "api_id": "gemini-3.5-flash-lite",
        "context_window": "1M",
        "input_per_1m": "$0.10",
        "output_per_1m": "$0.40",
        "open_weights": False,
        "category": "Fast & Low Cost",
        "best_for": "High-volume summarization, batch pipelines, fast agent loops",
        "capabilities": ["Low Cost", "Fast", "JSON", "Long Context"],
        "docs_url": "https://ai.google.dev/gemini-api/docs/models",
    },
    {
        "name": "Claude Sonnet 4",
        "provider": "Anthropic",
        "api_id": "claude-sonnet-4-20250514",
        "context_window": "200K",
        "input_per_1m": "$3.00",
        "output_per_1m": "$15.00",
        "open_weights": False,
        "category": "Frontier",
        "best_for": "Agentic coding, multi-file refactoring, Claude Code & MCP workflows",
        "capabilities": ["Coding", "Agents", "Vision", "Tool Use"],
        "docs_url": "https://docs.anthropic.com/en/docs/about-claude/models",
    },
    {
        "name": "Claude Opus 4",
        "provider": "Anthropic",
        "api_id": "claude-opus-4-20250514",
        "context_window": "200K",
        "input_per_1m": "$15.00",
        "output_per_1m": "$75.00",
        "open_weights": False,
        "category": "Frontier",
        "best_for": "Complex system design, hard debugging, autonomous long-horizon tasks",
        "capabilities": ["Coding", "Reasoning", "Agents", "Tool Use"],
        "docs_url": "https://docs.anthropic.com/en/docs/about-claude/models",
    },
    {
        "name": "OpenAI o4-mini",
        "provider": "OpenAI",
        "api_id": "o4-mini",
        "context_window": "200K",
        "input_per_1m": "$1.10",
        "output_per_1m": "$4.40",
        "open_weights": False,
        "category": "Fast & Low Cost",
        "best_for": "Cost-efficient coding & math reasoning, CI/test triage",
        "capabilities": ["Coding", "Reasoning", "Low Cost", "Tool Use"],
        "docs_url": "https://platform.openai.com/docs/models",
    },
    {
        "name": "GPT-4.1",
        "provider": "OpenAI",
        "api_id": "gpt-4.1",
        "context_window": "1M",
        "input_per_1m": "$2.00",
        "output_per_1m": "$8.00",
        "open_weights": False,
        "category": "Frontier",
        "best_for": "Instruction following, structured outputs, long-context code review",
        "capabilities": ["Coding", "JSON", "Long Context", "Tool Use"],
        "docs_url": "https://platform.openai.com/docs/models",
    },
    {
        "name": "DeepSeek-R1",
        "provider": "DeepSeek",
        "api_id": "deepseek-reasoner",
        "context_window": "128K",
        "input_per_1m": "$0.55",
        "output_per_1m": "$2.19",
        "open_weights": True,
        "category": "Open Weights",
        "best_for": "Self-hosted reasoning & coding via vLLM / Ollama",
        "capabilities": ["Open Weights", "Reasoning", "Coding", "Low Cost"],
        "docs_url": "https://api-docs.deepseek.com/",
    },
    {
        "name": "Qwen3 Coder",
        "provider": "Alibaba Qwen",
        "api_id": "qwen3-coder",
        "context_window": "256K",
        "input_per_1m": "Self-host / $0.30",
        "output_per_1m": "Self-host / $1.20",
        "open_weights": True,
        "category": "Open Weights",
        "best_for": "Local IDE autocomplete & open-weight agentic coding",
        "capabilities": ["Open Weights", "Coding", "Local LLM", "Low Cost"],
        "docs_url": "https://huggingface.co/Qwen",
    },
    {
        "name": "Llama 4 Scout",
        "provider": "Meta",
        "api_id": "meta-llama/Llama-4-Scout-17B-16E-Instruct",
        "context_window": "10M",
        "input_per_1m": "Self-host / $0.11",
        "output_per_1m": "Self-host / $0.34",
        "open_weights": True,
        "category": "Open Weights",
        "best_for": "Ultra-long context self-hosting and fast MoE inference on Groq/vLLM",
        "capabilities": ["Open Weights", "Long Context", "Fast", "Low Cost"],
        "docs_url": "https://huggingface.co/meta-llama",
    },
    {
        "name": "GPT-OSS 120B (Groq)",
        "provider": "OpenAI / Groq",
        "api_id": "openai/gpt-oss-120b",
        "context_window": "128K",
        "input_per_1m": "$0.15",
        "output_per_1m": "$0.75",
        "open_weights": True,
        "category": "Open Weights",
        "best_for": "Ultra-low-latency open-weight reasoning and JSON extraction on Groq",
        "capabilities": ["Open Weights", "Fast", "Low Cost", "Reasoning"],
        "docs_url": "https://console.groq.com/docs/models",
    },
]
