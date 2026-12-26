"""Layered settings, as in Pi: defaults < global ``settings.json`` < project ``settings.json``
< environment variables < CLI flags.

Global file: ``~/.pipy/agent/settings.json``. Project file: ``<cwd>/.pipy/settings.json``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from pipy.config import ALL_TOOLS, DEFAULT_TOOLS, agent_dir, project_dir


@dataclass
class CompactionSettings:
    enabled: bool = True
    # Compact when context tokens exceed context_window - reserve_tokens.
    reserve_tokens: int = 16_384
    # Recent tokens kept verbatim after a compaction.
    keep_recent_tokens: int = 20_000


@dataclass
class SandboxSettings:
    """Run shell commands in a Docker container (see ``pipy.core.sandbox``)."""

    enabled: bool = False
    image: str = "python:3.12-slim"
    # "none" (no network) or "bridge" (normal network access).
    network: str = "none"
    memory: str = "2g"
    cpus: float = 2.0


@dataclass
class Settings:
    provider: str = "ollama"
    model: str = "mistral:latest"
    base_url: str | None = None
    temperature: float | None = None
    # Tokens the model can take. None: the model's own window (see models.context_window_for).
    context_window: int | None = None
    max_turns: int = 50
    default_tools: list[str] = field(default_factory=lambda: list(DEFAULT_TOOLS))
    restrict_to_workspace: bool = False
    # Ask before bash commands: "risky" (deleting, git push, sudo...), "all", or "off".
    confirm_commands: str = "risky"
    shell_path: str | None = None
    # Seconds before a shell command is stopped, unless the model asks for another limit. 0 = none.
    bash_timeout: float | None = 600
    compaction: CompactionSettings = field(default_factory=CompactionSettings)
    sandbox: SandboxSettings = field(default_factory=SandboxSettings)
    append_system_prompt: str | None = None
    system_prompt: str | None = None
    # Per-provider endpoints: {"groq": {"base_url": ..., "api_key_env": ..., "local": bool}}.
    providers: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Model prices in US dollars per million tokens, over the built-in table:
    # {"groq/llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79, "cachedInput": 0.3}}.
    pricing: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Model ids to offer per provider, instead of asking the provider: {"vertex": ["gemini-3.5-flash"]}.
    # Needed for Vertex, whose API keys cannot list models.
    models: dict[str, list[str]] = field(default_factory=dict)
    # Your own models recommended for coding, replacing pipy's list: ["groq/openai/gpt-oss-20b"],
    # or with reasons: {"groq/openai/gpt-oss-20b": "fast"}. None: pipy's list.
    recommended: dict[str, str] | list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# camelCase keys accepted in settings.json, matching Pi's naming.
_ALIASES = {
    "defaultProvider": "provider",
    "defaultModel": "model",
    "baseUrl": "base_url",
    "contextWindow": "context_window",
    "maxTurns": "max_turns",
    "defaultTools": "default_tools",
    "restrictToWorkspace": "restrict_to_workspace",
    "confirmCommands": "confirm_commands",
    "shellPath": "shell_path",
    "bashTimeout": "bash_timeout",
    "appendSystemPrompt": "append_system_prompt",
    "systemPrompt": "system_prompt",
    "reserveTokens": "reserve_tokens",
    "keepRecentTokens": "keep_recent_tokens",
    "apiKeyEnv": "api_key_env",
}


def apply_tool_selection(current: list[str], spec: Iterable[str]) -> list[str]:
    """Pi's defaultTools semantics: plain names replace; ``+name``/``-name`` modify."""
    spec = [s.strip() for s in spec if s and s.strip()]
    if not spec:
        return []
    plain = [s for s in spec if not s.startswith(("+", "-"))]
    result = list(plain) if plain else list(current)
    for item in spec:
        name = item[1:]
        if item.startswith("+") and name not in result:
            result.append(name)
        elif item.startswith("-") and name in result:
            result.remove(name)
    unknown = [name for name in result if name not in ALL_TOOLS]
    if unknown:
        raise ValueError(f"Unknown tools: {', '.join(unknown)}. Available: {', '.join(ALL_TOOLS)}")
    return result


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid settings file {path}: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"Settings file {path} must contain a JSON object")
    return data


def _normalise(data: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in data.items():
        if key.startswith("$"):
            continue
        key = _ALIASES.get(key, key)
        if isinstance(value, dict):
            value = _normalise(value)
        out[key] = value
    return out


def _merge(settings: Settings, data: dict[str, Any]) -> None:
    valid = {f.name for f in fields(Settings)}
    for key, value in data.items():
        if key not in valid:
            continue
        if key == "compaction" and isinstance(value, dict):
            comp_valid = {f.name for f in fields(CompactionSettings)}
            for ckey, cval in value.items():
                if ckey in comp_valid:
                    setattr(settings.compaction, ckey, cval)
        elif key == "sandbox":
            if isinstance(value, bool):  # "sandbox": true
                settings.sandbox.enabled = value
            elif isinstance(value, dict):
                sandbox_valid = {f.name for f in fields(SandboxSettings)}
                for skey, sval in value.items():
                    if skey in sandbox_valid:
                        setattr(settings.sandbox, skey, sval)
        elif key == "providers" and isinstance(value, dict):
            for name, conf in value.items():
                if isinstance(conf, dict):
                    merged = {**settings.providers.get(name.lower(), {}), **conf}
                    settings.providers = {**settings.providers, name.lower(): merged}
        elif key == "models" and isinstance(value, dict):
            lists = {k.lower(): [str(m) for m in v] for k, v in value.items() if isinstance(v, list)}
            settings.models = {**settings.models, **lists}
        elif key == "recommended" and not isinstance(value, (dict, list)):
            continue  # ignore a malformed value rather than break every model list
        elif key == "pricing" and isinstance(value, dict):
            settings.pricing = {**settings.pricing, **{k: v for k, v in value.items() if isinstance(v, dict)}}
        elif key == "default_tools" and isinstance(value, list):
            settings.default_tools = apply_tool_selection(settings.default_tools, value)
        else:
            setattr(settings, key, value)


def _env_overrides() -> dict[str, Any]:
    env = os.environ
    data: dict[str, Any] = {}
    if env.get("PIPY_PROVIDER"):
        data["provider"] = env["PIPY_PROVIDER"]
    if env.get("PIPY_MODEL"):
        data["model"] = env["PIPY_MODEL"]
    if env.get("PIPY_BASE_URL"):
        data["base_url"] = env["PIPY_BASE_URL"]
    return data


def global_settings_path() -> Path:
    return agent_dir() / "settings.json"


def project_settings_path(cwd: Path) -> Path:
    return project_dir(cwd) / "settings.json"


def load_settings(cwd: Path, *, use_env: bool = True, project: bool = True) -> Settings:
    """Defaults, then ~/.pipy/agent/settings.json, then (if ``project``, i.e. the folder is trusted)
    ./.pipy/settings.json, then PIPY_* environment variables."""
    settings = Settings()
    _merge(settings, _normalise(_read_json(global_settings_path())))
    if project:
        _merge(settings, _normalise(_read_json(project_settings_path(cwd))))
    if use_env:
        _merge(settings, _env_overrides())
    return settings


def save_global_setting(key: str, value: Any) -> None:
    """Persist one top-level key in the global settings file (used by /model)."""
    path = global_settings_path()
    data = _read_json(path)
    data[key] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
