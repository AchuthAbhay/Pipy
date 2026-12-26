from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipy.core.models import ModelConfigError, create_chat_model, parse_model_ref
from pipy.core.settings import Settings, apply_tool_selection, global_settings_path, load_settings


def test_defaults(workspace: Path) -> None:
    settings = load_settings(workspace)
    assert settings.provider == "ollama"
    assert settings.default_tools == ["read", "bash", "edit", "write"]


def test_layering_global_project_env(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    global_path = global_settings_path()
    global_path.parent.mkdir(parents=True)
    global_path.write_text(json.dumps({"defaultModel": "g-model", "contextWindow": 8000, "compaction": {"reserveTokens": 100}}))
    project = workspace / ".pipy" / "settings.json"
    project.parent.mkdir()
    project.write_text(json.dumps({"defaultModel": "p-model", "defaultTools": ["+grep", "-bash"]}))

    settings = load_settings(workspace)
    assert settings.model == "p-model" and settings.context_window == 8000
    assert settings.compaction.reserve_tokens == 100
    assert settings.default_tools == ["read", "edit", "write", "grep"]

    monkeypatch.setenv("PIPY_MODEL", "env-model")
    assert load_settings(workspace).model == "env-model"


def test_invalid_settings_file(workspace: Path) -> None:
    (workspace / ".pipy").mkdir()
    (workspace / ".pipy" / "settings.json").write_text("{not json")
    with pytest.raises(ValueError, match="Invalid settings file"):
        load_settings(workspace)


def test_tool_selection_semantics() -> None:
    base = ["read", "bash", "edit", "write"]
    assert apply_tool_selection(base, ["read", "grep"]) == ["read", "grep"]
    assert apply_tool_selection(base, ["-bash", "+ls"]) == ["read", "edit", "write", "ls"]
    assert apply_tool_selection(base, []) == []
    with pytest.raises(ValueError, match="Unknown tools"):
        apply_tool_selection(base, ["+teleport"])


def test_parse_model_ref() -> None:
    assert parse_model_ref("openai/gpt-4.1", "ollama") == ("openai", "gpt-4.1")
    assert parse_model_ref("qwen3:8b", "ollama") == ("ollama", "qwen3:8b")
    assert parse_model_ref("library/model", "ollama") == ("ollama", "library/model")


def test_model_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    model = create_chat_model(Settings(provider="ollama", model="mistral:latest", base_url="localhost:11434"))
    assert type(model).__name__ == "ChatOllama" and model.base_url == "http://localhost:11434"
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ModelConfigError, match="OPENAI_API_KEY"):
        create_chat_model(Settings(provider="openai", model="gpt"))
    with pytest.raises(ModelConfigError, match="Unknown provider"):
        create_chat_model(Settings(provider="nope", model="x"))


def test_parse_model_ref_presets_and_custom() -> None:
    assert parse_model_ref("groq/llama-3.3-70b-versatile", "ollama") == ("groq", "llama-3.3-70b-versatile")
    # Only the first segment names the provider, so Groq ids with slashes survive.
    assert parse_model_ref("groq/openai/gpt-oss-120b", "ollama") == ("groq", "openai/gpt-oss-120b")
    assert parse_model_ref("qwen/qwen3-32b", "groq") == ("groq", "qwen/qwen3-32b")
    assert parse_model_ref("ollama/qwen3:8b", "groq") == ("ollama", "qwen3:8b")
    custom = Settings(providers={"myhost": {"base_url": "http://box:9000/v1"}})
    assert parse_model_ref("myhost/some-model", "ollama", custom) == ("myhost", "some-model")
    assert parse_model_ref("myhost/some-model", "ollama") == ("ollama", "myhost/some-model")


def test_groq_preset(monkeypatch: pytest.MonkeyPatch) -> None:
    # A global baseUrl meant for Ollama must not leak into a cloud preset.
    settings = Settings(provider="groq", model="llama-3.3-70b-versatile", base_url="http://localhost:11434")
    with pytest.raises(ModelConfigError, match="GROQ_API_KEY"):
        create_chat_model(settings)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    model = create_chat_model(settings)
    assert type(model).__name__ == "ChatOpenAI"
    assert model.openai_api_base == "https://api.groq.com/openai/v1"  # type: ignore[attr-defined]
    assert model.model_name == "llama-3.3-70b-versatile"  # type: ignore[attr-defined]


def test_local_openai_compatible_needs_no_key() -> None:
    model = create_chat_model(Settings(provider="lmstudio", model="qwen2.5-coder"))
    assert model.openai_api_base == "http://localhost:1234/v1"  # type: ignore[attr-defined]


def test_providers_from_settings_files(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    global_path = global_settings_path()
    global_path.parent.mkdir(parents=True)
    global_path.write_text(json.dumps({
        "defaultProvider": "groq",
        "providers": {
            "Groq": {"baseUrl": "https://proxy.example/v1"},
            "ollama": {"baseUrl": "http://gpu-box:11434"},
            "work": {"baseUrl": "https://llm.example/v1", "apiKeyEnv": "WORK_KEY"},
        },
    }))
    project = workspace / ".pipy" / "settings.json"
    project.parent.mkdir()
    project.write_text(json.dumps({"providers": {"groq": {"apiKeyEnv": "MY_GROQ"}}}))

    settings = load_settings(workspace)
    assert settings.providers["groq"] == {"base_url": "https://proxy.example/v1", "api_key_env": "MY_GROQ"}
    monkeypatch.setenv("MY_GROQ", "k")
    groq = create_chat_model(Settings(**{**settings.__dict__, "model": "m"}))
    assert groq.openai_api_base == "https://proxy.example/v1"  # type: ignore[attr-defined]

    settings.provider, settings.model = "ollama", "qwen3:8b"
    assert create_chat_model(settings).base_url == "http://gpu-box:11434"  # type: ignore[attr-defined]

    settings.provider = "work"
    with pytest.raises(ModelConfigError, match="WORK_KEY"):
        create_chat_model(settings)


def test_switch_between_local_and_cloud(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pipy.core.runtime import AgentSession
    from pipy.core.session import SessionManager
    from pipy.modes.commands import run_command

    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    session = AgentSession(workspace, Settings(provider="ollama", model="qwen3:8b"), SessionManager.create(workspace, persist=False))
    session.set_model("groq/openai/gpt-oss-120b")
    assert session.model_label == "groq/openai/gpt-oss-120b" and type(session.model).__name__ == "ChatOpenAI"
    session.set_model("ollama/qwen3:8b")
    assert type(session.model).__name__ == "ChatOllama"

    outcome = run_command(session, "/providers")
    assert outcome is not None and "groq" in outcome.output and "GROQ_API_KEY set" in outcome.output


def test_parse_dotenv() -> None:
    from pipy.core.dotenv import parse_dotenv

    text = """
# comment
GROQ_API_KEY=gsk_abc  # inline comment
export PIPY_MODEL="qwen/qwen3-32b"
SINGLE='keep # this'
ESCAPED="a\\nb"
EMPTY=
not a line
"""
    assert parse_dotenv(text) == {
        "GROQ_API_KEY": "gsk_abc",
        "PIPY_MODEL": "qwen/qwen3-32b",
        "SINGLE": "keep # this",
        "ESCAPED": "a\nb",
        "EMPTY": "",
    }


def test_load_dotenv_priority(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from pipy.core.dotenv import load_dotenv

    for name in ("A_KEY", "B_KEY", "C_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("C_KEY", "shell")
    (workspace / ".env").write_text("A_KEY=project\nC_KEY=project\n")
    global_env = global_settings_path().parent / ".env"
    global_env.parent.mkdir(parents=True)
    global_env.write_text("A_KEY=global\nB_KEY=global\n")

    assert load_dotenv(workspace) == [workspace / ".env", global_env]
    assert (os.environ["A_KEY"], os.environ["B_KEY"], os.environ["C_KEY"]) == ("project", "global", "shell")
    for name in ("A_KEY", "B_KEY"):
        monkeypatch.delenv(name)  # load_dotenv wrote os.environ directly


def test_context_window_follows_the_model() -> None:
    from pipy.core.models import AUTO_CONTEXT_CAP, DEFAULT_CONTEXT_WINDOW, context_window_for

    assert context_window_for(Settings(provider="vertex", model="gemini-3.5-flash")) == AUTO_CONTEXT_CAP
    assert context_window_for(Settings(provider="groq", model="openai/gpt-oss-20b")) == 131_072
    assert context_window_for(Settings(provider="groq", model="qwen/qwen3.8-27b")) == 131_072
    assert context_window_for(Settings(provider="anthropic", model="claude-sonnet-5-5")) == 200_000
    # Unknown models, and Ollama (where the window sets how much memory the model uses), keep 32k.
    assert context_window_for(Settings(provider="groq", model="allam-2-7b")) == DEFAULT_CONTEXT_WINDOW
    assert context_window_for(Settings(provider="ollama", model="gpt-oss:20b")) == DEFAULT_CONTEXT_WINDOW
    # contextWindow in settings.json always wins.
    assert context_window_for(Settings(provider="vertex", model="gemini-3.5-flash", context_window=50_000)) == 50_000


def test_model_lists_and_recommendations_from_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pipy.core import models

    home, project = tmp_path / "home", tmp_path / "project"
    monkeypatch.setattr("pipy.core.settings.agent_dir", lambda: home)
    (project / ".pipy").mkdir(parents=True)
    home.mkdir(exist_ok=True)
    (home / "settings.json").write_text(json.dumps(
        {"models": {"Vertex": ["gemini-9-flash"], "groq": ["a"]}, "recommended": ["vertex/gemini-9-flash"]}))
    (project / ".pipy" / "settings.json").write_text(json.dumps({"models": {"groq": ["b"]}, "recommended": 3}))
    settings = load_settings(project)
    assert settings.models == {"vertex": ["gemini-9-flash"], "groq": ["b"]}  # merged per provider
    assert settings.recommended == ["vertex/gemini-9-flash"]  # the malformed project value is ignored

    monkeypatch.setenv("VERTEX_API_KEY", "x")
    monkeypatch.setenv("GROQ_API_KEY", "x")
    def no_network(url: str, *args: object) -> None:
        if "localhost" in url:
            raise OSError("local server not running")
        pytest.fail(f"asked {url}, but settings.json lists the models")

    monkeypatch.setattr(models, "_get_json", no_network)
    assert models.list_provider_models(settings, "vertex") == ["gemini-9-flash"]
    assert models.list_provider_models(settings, "groq") == ["b"]
    assert models.list_available_models(settings)["vertex"]["models"] == ["gemini-9-flash"]
    assert models.recommendation("vertex", "gemini-9-flash", settings) == models.YOUR_PICK
    assert models.recommendation("vertex", "gemini-3.5-flash", settings) is None
    assert models.recommendation("vertex", "gemini-3.5-flash") is not None  # without settings: pipy's list
