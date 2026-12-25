"""Token usage and cost: what each model reply cost, per run and per session.

Prices are US dollars per million tokens, copied from the providers' price pages (see
``PRICES_AS_OF``). They change, so treat costs as estimates; correct or add prices with
``"pricing"`` in settings.json. Local models (Ollama, LM Studio, llama.cpp, vLLM, and providers
marked ``"local": true``) cost nothing. Models without a known price still count tokens, and
their cost is shown as unknown rather than guessed.

Each saved reply is stamped with the model that wrote it and its cost (``response_metadata
["pipy"]``), so session totals stay right after a model switch or a restart.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from pipy.core.settings import Settings

PRICES_AS_OF = "December 2026"
LOCAL_PROVIDERS = ("ollama", "lmstudio", "llamacpp", "vllm")


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens. ``cached_input`` defaults to the input price."""

    input: float
    output: float
    cached_input: float | None = None
    # Prompts with more input tokens than this use ``long`` instead (e.g. Claude Haiku 5.5).
    long_above: int | None = None
    long: Price | None = None

    def for_prompt(self, input_tokens: int) -> Price:
        if self.long is not None and self.long_above is not None and input_tokens > self.long_above:
            return self.long
        return self


FREE = Price(0.0, 0.0, 0.0)

# Keyed by "provider/model id". Sources: console.groq.com/docs/models,
# developers.openai.com/api/docs/pricing (Standard tier), platform.claude.com/docs/en/about-claude/pricing,
# cloud.google.com/vertex-ai/generative-ai/pricing.
PRICES: dict[str, Price] = {
    # Groq (its Llama models list no public price)
    "groq/openai/gpt-oss-120b": Price(0.33, 0.71),
    "groq/openai/gpt-oss-20b": Price(0.17, 0.36),
    "groq/openai/gpt-oss-safeguard-20b": Price(0.17, 0.36),
    "groq/qwen/qwen3.8-27b": Price(0.80, 4.00),
    # OpenAI
    "openai/gpt-6.3-astra": Price(8.00, 40.00, 0.40),
    "openai/gpt-6.2-astra": Price(8.00, 40.00, 0.40),
    "openai/gpt-6.2-sol": Price(2.00, 10.00, 0.10),
    "openai/gpt-6.1-sol": Price(2.00, 10.00, 0.10),
    "openai/gpt-6.1-terra": Price(1.00, 5.00, 0.05),
    "openai/gpt-6-astra": Price(10.00, 50.00, 1.00),
    "openai/gpt-6-sol": Price(2.00, 10.00, 0.20),
    "openai/gpt-6-luna": Price(0.10, 0.50, 0.01),
    "openai/gpt-5.6-sol": Price(5.00, 30.00, 0.50),
    "openai/gpt-5.6-terra": Price(2.00, 12.00, 0.20),
    "openai/gpt-5.6-luna": Price(0.20, 1.20, 0.02),
    "openai/gpt-5.5": Price(5.00, 30.00, 0.50, long_above=272_000, long=Price(10.00, 45.00, 1.00)),
    "openai/gpt-5.5-pro": Price(30.00, 180.00),
    "openai/gpt-5.4": Price(2.50, 15.00, 0.25, long_above=272_000, long=Price(5.00, 22.50, 0.50)),
    "openai/gpt-5.4-pro": Price(30.00, 180.00),
    "openai/gpt-5.4-mini": Price(0.75, 4.50, 0.075),
    "openai/gpt-5.4-nano": Price(0.20, 1.25, 0.02),
    "openai/gpt-5.2": Price(1.75, 14.00, 0.175),
    "openai/gpt-5.2-pro": Price(21.00, 168.00),
    "openai/gpt-5.1": Price(1.25, 10.00, 0.125),
    "openai/gpt-4.1": Price(2.00, 8.00, 0.50),
    "openai/gpt-4.1-mini": Price(0.40, 1.60, 0.10),
    "openai/gpt-4o": Price(2.50, 10.00, 1.25),
    "openai/gpt-4o-mini": Price(0.15, 0.60, 0.075),
    # Anthropic (cache writes are counted at the input price)
    "anthropic/claude-fable-5-2": Price(8.00, 40.00, 0.20),
    "anthropic/claude-opus-5-5": Price(4.00, 20.00, 0.20),
    "anthropic/claude-sonnet-5-5": Price(2.00, 10.00, 0.10),
    "anthropic/claude-haiku-5-5": Price(0.10, 0.50, 0.01, long_above=100_000, long=Price(0.50, 2.50, 0.05)),
    "anthropic/claude-opus-4-6": Price(5.00, 25.00, 0.50),
    "anthropic/claude-opus-4-5": Price(5.00, 25.00, 0.50),
    "anthropic/claude-opus-4-1": Price(15.00, 75.00, 1.50),
    "anthropic/claude-sonnet-4-6": Price(3.00, 15.00, 0.30),
    "anthropic/claude-sonnet-4-5": Price(3.00, 15.00, 0.30),
    "anthropic/claude-haiku-4-5": Price(1.00, 5.00, 0.10),
    # Google Vertex AI, global endpoint (cloud.google.com/vertex-ai/generative-ai/pricing)
    "vertex/gemini-3.5-flash": Price(1.50, 9.00, 0.15),
    "vertex/gemini-3.1-pro-preview": Price(2.00, 12.00, 0.20, long_above=200_000, long=Price(4.00, 18.00, 0.40)),
    # Output not in the Standard table; its Priority (1.8x) and Flex (0.5x) rows both give $3.00.
    "vertex/gemini-3-flash-preview": Price(0.50, 3.00, 0.05),
    "vertex/gemini-2.5-flash": Price(0.30, 2.50, 0.03),
}

_SNAPSHOT = re.compile(r"-\d{8}$")  # claude-sonnet-4-5-20250929 -> claude-sonnet-4-5


def _from_settings(value: Any) -> Price | None:
    if not isinstance(value, Mapping):
        return None
    try:
        cached = value.get("cached_input", value.get("cachedInput"))
        return Price(float(value["input"]), float(value["output"]), None if cached is None else float(cached))
    except (KeyError, TypeError, ValueError):
        return None


def is_local(provider: str, settings: Settings | None = None) -> bool:
    if provider in LOCAL_PROVIDERS:
        return True
    custom = (settings.providers.get(provider) if settings else None) or {}
    return bool(custom.get("local"))


def price_for(label: str, settings: Settings | None = None) -> Price | None:
    """The price of ``provider/model``: settings.json first, then the built-in table."""
    provider, _, model = label.partition("/")
    overrides = settings.pricing if settings else {}
    for key in (label, f"{provider}/{_SNAPSHOT.sub('', model)}"):
        custom = _from_settings(overrides.get(key))
        if custom is not None:
            return custom
        if key in PRICES:
            return PRICES[key]
    if is_local(provider, settings):
        return FREE
    return None


@dataclass
class Usage:
    """Tokens and cost of some model calls. ``cost`` covers only the calls with a known price."""

    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0  # part of input_tokens read from the provider's prompt cache
    cost: float = 0.0
    calls: int = 0
    unpriced_calls: int = 0  # calls whose model has no known price
    by_model: dict[str, Usage] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cost_known(self) -> bool:
        return self.unpriced_calls == 0

    def add(self, input_tokens: int, output_tokens: int, cached: int, cost: float | None,
            model: str | None = None) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cached_tokens += cached
        self.calls += 1
        if cost is None:
            self.unpriced_calls += 1
        else:
            self.cost += cost
        if model:
            self.by_model.setdefault(model, Usage()).add(input_tokens, output_tokens, cached, cost)

    def to_dict(self) -> dict[str, Any]:
        return {
            "inputTokens": self.input_tokens,
            "outputTokens": self.output_tokens,
            "cachedTokens": self.cached_tokens,
            "cost": round(self.cost, 6),
            "costKnown": self.cost_known,
            "calls": self.calls,
            "costText": format_cost_of(self),
            "text": format_usage(self),
        }


def token_counts(usage: Mapping[str, Any] | None) -> tuple[int, int, int]:
    """(input, output, cached input) from LangChain's ``usage_metadata``."""
    if not usage:
        return 0, 0, 0
    details = usage.get("input_token_details") or {}
    return (int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0),
            int(details.get("cache_read") or 0))


def cost_of(price: Price | None, input_tokens: int, output_tokens: int, cached: int) -> float | None:
    if price is None:
        return None
    price = price.for_prompt(input_tokens)
    cached = min(cached, input_tokens)
    cached_rate = price.input if price.cached_input is None else price.cached_input
    return ((input_tokens - cached) * price.input + cached * cached_rate + output_tokens * price.output) / 1e6


def stamp(message: Any, label: str, settings: Settings | None = None) -> tuple[int, int, int, float | None]:
    """Record on a model reply which model wrote it and what it cost; returns its counts and cost."""
    counts = token_counts(getattr(message, "usage_metadata", None))
    cost = cost_of(price_for(label, settings), *counts)
    metadata = getattr(message, "response_metadata", None)
    if isinstance(metadata, dict):
        metadata["pipy"] = {"model": label, "cost": cost}
    return (*counts, cost)


def session_usage(entries: Iterable[Mapping[str, Any]], default_model: str,
                  settings: Settings | None = None) -> Usage:
    """Usage of every reply saved in a session file, on every branch (all of it was paid for)."""
    total = Usage()
    model = default_model
    for entry in entries:
        if entry.get("type") == "model_change":
            model = f"{entry.get('provider')}/{entry.get('modelId')}"
            continue
        if entry.get("type") == "compaction" and isinstance(entry.get("usage"), Mapping):
            used = entry["usage"]
            total.add(int(used.get("inputTokens") or 0), int(used.get("outputTokens") or 0),
                      int(used.get("cachedTokens") or 0), used.get("cost"), used.get("model") or model)
            continue
        if entry.get("type") != "message":
            continue
        message = entry.get("message") or {}
        if message.get("type") != "ai":
            continue
        data = message.get("data") or {}
        counts = token_counts(data.get("usage_metadata"))
        if not any(counts):
            continue
        stamp_data = (data.get("response_metadata") or {}).get("pipy") or {}
        label = stamp_data.get("model") or model
        cost = stamp_data["cost"] if "cost" in stamp_data else cost_of(price_for(label, settings), *counts)
        total.add(*counts, cost, label)
    return total


# ----- formatting ------------------------------------------------------------------
def format_tokens(count: int) -> str:
    if count < 1000:
        return str(count)
    if count < 1_000_000:
        return f"{count / 1000:.1f}k".replace(".0k", "k")
    return f"{count / 1_000_000:.2f}M"


def format_cost(cost: float) -> str:
    if cost == 0:
        return "$0"
    if cost < 0.01:
        return f"${cost:.4f}"
    return f"${cost:.2f}"


def format_cost_of(usage: Usage) -> str:
    """``$0.0123``, ``free`` for local models, or why the cost is unknown."""
    if usage.calls and usage.unpriced_calls == usage.calls:
        return "cost unknown"
    if usage.cost == 0 and usage.cost_known:
        return "free" if usage.calls else "$0"
    text = format_cost(usage.cost)
    return text if usage.cost_known else f"{text}+ (some prices unknown)"


def format_usage(usage: Usage) -> str:
    """``3.4k in · 85 out · $0.0012`` (``1.2k cached`` when the prompt cache was used)."""
    parts = [f"{format_tokens(usage.input_tokens)} in"]
    if usage.cached_tokens:
        parts.append(f"{format_tokens(usage.cached_tokens)} cached")
    parts.append(f"{format_tokens(usage.output_tokens)} out")
    parts.append(format_cost_of(usage))
    return " · ".join(parts)
