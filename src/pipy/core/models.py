"""Chat-model factory. Providers are imported lazily so only the one in use must be installed.

Three kinds of provider:

* ``ollama``: local models through Ollama.
* ``anthropic``: Claude models through the Anthropic API.
* OpenAI-compatible: ``openai`` itself plus the presets below (Groq, OpenRouter, ...), and any
  provider defined under ``providers`` in settings.json. Each has its own base URL and API-key
  variable, so local and cloud models can be mixed and switched with ``/model`` freely.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel

from pipy.core.settings import Settings
from pipy.log import get_logger

log = get_logger("models")


@dataclass(frozen=True)
class OpenAICompatible:
    base_url: str
    api_key_env: str | None  # None: no key needed (local servers)
    local: bool = False


# Built-in OpenAI-compatible endpoints. Override or add more with ``providers`` in settings.json.
PRESETS: dict[str, OpenAICompatible] = {
    "groq": OpenAICompatible("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": OpenAICompatible("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "together": OpenAICompatible("https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    "deepseek": OpenAICompatible("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "cerebras": OpenAICompatible("https://api.cerebras.ai/v1", "CEREBRAS_API_KEY"),
    "fireworks": OpenAICompatible("https://api.fireworks.ai/inference/v1", "FIREWORKS_API_KEY"),
    "mistral": OpenAICompatible("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "lmstudio": OpenAICompatible("http://localhost:1234/v1", None, local=True),
    "llamacpp": OpenAICompatible("http://localhost:8080/v1", None, local=True),
    "vllm": OpenAICompatible("http://localhost:8000/v1", None, local=True),
}

BUILTIN_PROVIDERS = ("ollama", "openai", "anthropic", "vertex")
# Cloud providers with their own client library: the API key variable and the default endpoint.
NATIVE_CLOUD: dict[str, tuple[str, str]] = {
    "openai": ("OPENAI_API_KEY", "https://api.openai.com/v1"),
    "anthropic": ("ANTHROPIC_API_KEY", "https://api.anthropic.com"),
    "vertex": ("VERTEX_API_KEY", "https://aiplatform.googleapis.com"),
}
# Vertex AI API keys (express mode) cannot list models, so these are offered, unless settings.json
# has its own list ("models": {"vertex": [...]}). Any other Gemini id works with /model vertex/<id>.
VERTEX_MODELS = ("gemini-3.5-flash", "gemini-3.1-pro-preview", "gemini-3-flash-preview", "gemini-2.5-flash")
PROVIDERS = (*BUILTIN_PROVIDERS, *PRESETS)

# Models that finished pipy's multi-step coding test (read, edit, run tests, write a note), best
# first, with why to pick each. Shown with a star in /model, the launcher and the web picker.
# "recommended" in settings.json replaces this list (see recommended_models).
RECOMMENDED: dict[str, str] = {
    "vertex/gemini-3.5-flash": "best all-round for coding: reliable tool use, fast",
    "vertex/gemini-3.1-pro-preview": "strongest: large or tricky changes (costs more)",
    "vertex/gemini-3-flash-preview": "cheaper Gemini, still reliable",
    "groq/qwen/qwen3.8-27b": "open model on Groq, finished every step",
    "groq/openai/gpt-oss-20b": "fastest and cheapest, good for small tasks",
    "ollama/qwen2.5-coder:7b": "best local model tested: questions and small edits",
}


# Context windows. Ollama uses ``contextWindow`` (default 32k) as num_ctx, which sets how much memory
# the model takes, so it is never raised automatically. Cloud models get their real window, capped
# so a long chat is compacted before each request grows huge and costly (Gemini Pro also charges
# more above 200K tokens). Set ``contextWindow`` in settings.json to override.
DEFAULT_CONTEXT_WINDOW = 32_768
AUTO_CONTEXT_CAP = 200_000
# (provider or "" for any, model id prefix, window), first match wins.
KNOWN_CONTEXT_WINDOWS: tuple[tuple[str, str, int], ...] = (
    ("vertex", "gemini-", 1_048_576),
    ("anthropic", "claude-", 200_000),
    ("openai", "gpt-5", 400_000),
    ("openai", "gpt-4.1", 1_047_576),
    ("openai", "gpt-4o", 128_000),
    ("groq", "qwen/qwen3", 131_072),  # from Groq's model list
    ("", "openai/gpt-oss", 131_072),
    ("", "gpt-oss", 131_072),
)


def context_window_for(settings: Settings) -> int:
    """The context window pipy plans for: ``contextWindow`` if set, else the model's (capped)."""
    if settings.context_window:
        return int(settings.context_window)
    if settings.provider != "ollama":
        for provider, prefix, window in KNOWN_CONTEXT_WINDOWS:
            if provider in ("", settings.provider) and settings.model.startswith(prefix):
                return min(window, AUTO_CONTEXT_CAP)
    return DEFAULT_CONTEXT_WINDOW


YOUR_PICK = "recommended in your settings"


def recommended_models(settings: Settings | None = None) -> dict[str, str]:
    """``{provider/model: why}``, best first: "recommended" from settings.json, else pipy's list."""
    own = settings.recommended if settings is not None else None
    if isinstance(own, list):
        return {str(ref): YOUR_PICK for ref in own}
    if isinstance(own, dict):
        return {str(ref): str(why or YOUR_PICK) for ref, why in own.items()}
    return dict(RECOMMENDED)


def recommendation(provider: str, model: str, settings: Settings | None = None) -> str | None:
    """Why ``provider/model`` is recommended for coding, or None. Ollama's ``:latest`` tag is ignored."""
    chosen = recommended_models(settings)
    ref = f"{provider}/{model}"
    return chosen.get(ref) or chosen.get(ref.removesuffix(":latest"))


class ModelConfigError(RuntimeError):
    pass


def known_providers(settings: Settings | None = None) -> tuple[str, ...]:
    custom = tuple(name for name in (settings.providers if settings else {}) if name not in PROVIDERS)
    return (*PROVIDERS, *custom)


def parse_model_ref(ref: str, default_provider: str, settings: Settings | None = None) -> tuple[str, str]:
    """``"groq/openai/gpt-oss-120b"`` -> ("groq", "openai/gpt-oss-120b"); ``"qwen3:8b"`` -> (default, "qwen3:8b").

    Only the first segment is checked, so model ids that contain slashes keep them.
    """
    head, sep, tail = ref.partition("/")
    if sep and tail and head.lower() in known_providers(settings):
        return head.lower(), tail
    return default_provider, ref


def resolve_openai_compatible(settings: Settings, provider: str) -> OpenAICompatible | None:
    """The endpoint for an OpenAI-compatible provider: preset, then settings.json overrides."""
    preset = PRESETS.get(provider)
    custom = settings.providers.get(provider) or {}
    if preset is None and not custom:
        return None
    base_url = custom.get("base_url") or (preset.base_url if preset else None)
    if not base_url:
        raise ModelConfigError(f"Provider {provider!r} in settings.json needs a baseUrl.")
    default_env = preset.api_key_env if preset else None
    key_env = (custom["api_key_env"] or None) if "api_key_env" in custom else default_env
    local = bool(custom.get("local", preset.local if preset else False))
    return OpenAICompatible(base_url, key_env, local)


def provider_status(settings: Settings) -> list[tuple[str, str, str]]:
    """(name, where it runs, readiness) for every known provider, for ``/providers``."""
    rows: list[tuple[str, str, str]] = [("ollama", "local", "no key needed")]
    for name, (env, _url) in NATIVE_CLOUD.items():
        rows.append((name, "cloud", f"{env} {'set' if os.environ.get(env) else 'not set'}"))
    for name in known_providers(settings):
        if name in BUILTIN_PROVIDERS:
            continue
        try:
            endpoint = resolve_openai_compatible(settings, name)
        except ModelConfigError as error:
            rows.append((name, "?", str(error)))
            continue
        assert endpoint is not None
        where = "local" if endpoint.local else "cloud"
        if endpoint.api_key_env:
            ready = f"{endpoint.api_key_env} {'set' if os.environ.get(endpoint.api_key_env) else 'not set'}"
        else:
            ready = "no key needed"
        rows.append((name, where, f"{ready}  ({endpoint.base_url})"))
    return rows


def ollama_base_url(settings: Settings) -> str:
    own = settings.providers.get("ollama") or {}
    base_url = own.get("base_url") or settings.base_url or os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
    if not base_url.startswith(("http://", "https://")):
        base_url = f"http://{base_url}"
    return str(base_url).rstrip("/")


# Model ids that are not chat models (speech, safety classifiers, embeddings, images).
_NOT_CHAT = re.compile(r"whisper|tts|orpheus|guard|embed|safeguard|moderation|dall-e|image|audio", re.I)


def _get_json(url: str, headers: dict[str, str], timeout: float) -> Any:
    request = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "pipy", **headers})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed provider URLs
        return json.loads(response.read().decode("utf-8"))


def _own_models(settings: Settings, name: str) -> list[str] | None:
    """The model ids settings.json lists for this provider ("models": {...}), if any."""
    own = settings.models.get(name)
    return list(own) if own is not None else None


def _list_one(settings: Settings, name: str, timeout: float) -> dict[str, Any]:
    own = _own_models(settings, name)
    if name == "ollama":
        if own is not None:
            return {"where": "local", "models": own}
        data = _get_json(f"{ollama_base_url(settings)}/api/tags", {}, timeout)
        return {"where": "local", "models": sorted(m["name"] for m in data.get("models", []))}
    endpoint = resolve_openai_compatible(settings, name)
    if endpoint is None:
        return {"where": "cloud", "models": own or []}
    if own is not None:
        return {"where": "local" if endpoint.local else "cloud", "models": own}
    headers = {}
    if endpoint.api_key_env:
        headers["Authorization"] = f"Bearer {os.environ[endpoint.api_key_env]}"
    data = _get_json(f"{endpoint.base_url.rstrip('/')}/models", headers, timeout)
    ids = sorted(m["id"] for m in data.get("data", []) if not _NOT_CHAT.search(m.get("id", "")))
    return {"where": "local" if endpoint.local else "cloud", "models": ids}


def list_provider_models(settings: Settings, name: str, timeout: float = 6.0) -> list[str]:
    """Chat model ids offered by one provider. Raises (ModelConfigError, OSError, ...) when it can't tell."""
    own = settings.providers.get(name) or {}
    if name == "vertex":
        if not os.environ.get("VERTEX_API_KEY"):
            raise ModelConfigError("VERTEX_API_KEY is not set")
        return _own_models(settings, "vertex") or list(VERTEX_MODELS)
    if name in ("openai", "anthropic"):
        env = "OPENAI_API_KEY" if name == "openai" else "ANTHROPIC_API_KEY"
        key = os.environ.get(env)
        if not key:
            raise ModelConfigError(f"{env} is not set")
        if (own_list := _own_models(settings, name)) is not None:
            return own_list
        if name == "anthropic":
            base = own.get("base_url") or "https://api.anthropic.com"
            headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
            data = _get_json(f"{base.rstrip('/')}/v1/models?limit=100", headers, timeout)
        else:
            base = own.get("base_url") or "https://api.openai.com/v1"
            data = _get_json(f"{base.rstrip('/')}/models", {"Authorization": f"Bearer {key}"}, timeout)
        return sorted(m["id"] for m in data.get("data", []) if not _NOT_CHAT.search(m.get("id", "")))
    if name != "ollama":
        endpoint = resolve_openai_compatible(settings, name)
        if endpoint is None:
            raise ModelConfigError(f"Unknown provider {name!r}")
        if endpoint.api_key_env and not os.environ.get(endpoint.api_key_env):
            raise ModelConfigError(f"{endpoint.api_key_env} is not set")
    return list(_list_one(settings, name, timeout)["models"])


def ollama_model_loaded(settings: Settings, model: str, timeout: float = 1.5) -> bool | None:
    """Whether Ollama already has ``model`` in memory (None: could not tell)."""
    try:
        data = _get_json(f"{ollama_base_url(settings)}/api/ps", {}, timeout)
    except (OSError, ValueError, urllib.error.URLError):
        return None
    names = {m.get("name") for m in data.get("models", [])} | {m.get("model") for m in data.get("models", [])}
    return model in names or f"{model}:latest" in names


def list_available_models(settings: Settings, timeout: float = 4.0) -> dict[str, dict[str, Any]]:
    """Ask every usable provider which models it offers.

    Local servers are always tried (they fail fast when not running); cloud providers only when
    their API key is set. Returns ``{provider: {"where", "models", "error"?}}``; unreachable
    providers are left out.
    """
    names = ["ollama"]
    out: dict[str, dict[str, Any]] = {}
    if os.environ.get("VERTEX_API_KEY"):
        out["vertex"] = {"where": "cloud", "models": _own_models(settings, "vertex") or list(VERTEX_MODELS)}
    for name in known_providers(settings):
        if name in BUILTIN_PROVIDERS:
            continue
        try:
            endpoint = resolve_openai_compatible(settings, name)
        except ModelConfigError:
            continue
        if endpoint and (endpoint.local or (endpoint.api_key_env and os.environ.get(endpoint.api_key_env))):
            names.append(name)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {name: pool.submit(_list_one, settings, name, timeout) for name in names}
        for name, future in futures.items():
            try:
                out[name] = future.result()
                log.debug("Listed %d models from %s", len(out[name]["models"]), name)
            except (OSError, ValueError, KeyError, urllib.error.URLError) as error:
                log.debug("No models from %s: %s", name, error)  # not running / no access
    return out


def _chat_openai(kwargs: dict[str, Any]) -> BaseChatModel:
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as error:
        raise ModelConfigError("Install the OpenAI extra: pip install 'pipy-agent[openai]'") from error
    return ChatOpenAI(**kwargs)


def create_chat_model(settings: Settings) -> BaseChatModel:
    model = _create_chat_model(settings)
    endpoint = getattr(model, "openai_api_base", None) or getattr(model, "base_url", None) or "default endpoint"
    log.info("Model ready: %s/%s via %s", settings.provider, settings.model, endpoint)
    return model


def _create_chat_model(settings: Settings) -> BaseChatModel:
    provider = settings.provider.lower()
    kwargs: dict[str, Any] = {"model": settings.model}
    if settings.temperature is not None:
        kwargs["temperature"] = settings.temperature
    # Per-provider overrides from settings.json win over the global baseUrl.
    own = settings.providers.get(provider) or {}

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(base_url=ollama_base_url(settings), num_ctx=context_window_for(settings), **kwargs)

    if provider == "openai":
        base_url = own.get("base_url") or settings.base_url
        if base_url:
            kwargs["base_url"] = base_url
        if not (os.environ.get("OPENAI_API_KEY") or base_url):
            raise ModelConfigError("Set OPENAI_API_KEY to use the openai provider.")
        if not os.environ.get("OPENAI_API_KEY"):
            kwargs["api_key"] = "not-needed"
        return _chat_openai(kwargs)

    if provider == "anthropic":
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as error:
            raise ModelConfigError(
                "Install the Anthropic extra: pip install 'pipy-agent[anthropic]'"
            ) from error
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise ModelConfigError("Set ANTHROPIC_API_KEY to use the anthropic provider.")
        base_url = own.get("base_url") or settings.base_url
        if base_url:
            kwargs["base_url"] = base_url
        kwargs.setdefault("max_tokens", 8192)
        return ChatAnthropic(**kwargs)

    if provider == "vertex":
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as error:
            raise ModelConfigError("Install the Google extra: pip install 'pipy-agent[google]'") from error
        key = os.environ.get("VERTEX_API_KEY")
        if not key:
            raise ModelConfigError("Set VERTEX_API_KEY to use the vertex provider (a Vertex AI API key).")
        # Vertex AI in express mode: an API key and no Google Cloud project setup.
        return ChatGoogleGenerativeAI(google_api_key=key, vertexai=True, **kwargs)

    endpoint = resolve_openai_compatible(settings, provider)
    if endpoint is not None:
        kwargs["base_url"] = endpoint.base_url
        if endpoint.api_key_env:
            key = os.environ.get(endpoint.api_key_env)
            if not key:
                raise ModelConfigError(f"Set {endpoint.api_key_env} to use the {provider} provider.")
            kwargs["api_key"] = key
        else:
            kwargs["api_key"] = "not-needed"  # local servers ignore it, but the client requires one
        return _chat_openai(kwargs)

    raise ModelConfigError(
        f"Unknown provider {settings.provider!r}. Choose one of: {', '.join(known_providers(settings))}, "
        "or define it under \"providers\" in settings.json."
    )
