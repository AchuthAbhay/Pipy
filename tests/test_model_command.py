"""/model lists models, picks by number, refuses names that do not exist; Ollama load notice;
recommended coding models."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from pipy.core import models as models_module
from pipy.core import runtime as runtime_module
from pipy.core.events import Notice
from pipy.core.runtime import AgentSession
from pipy.core.session import SessionManager
from pipy.core.settings import Settings
from pipy.modes.commands import run_command
from tests.fakes import ScriptedChatModel

CATALOG = {
    "ollama": ["mistral:latest", "qwen2.5-coder:7b"],
    "groq": ["llama-3.3-70b-versatile", "openai/gpt-oss-120b"],
}


@pytest.fixture
def session(workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AgentSession:
    def available(settings, timeout=4.0):  # type: ignore[no-untyped-def]
        return {name: {"where": "local" if name == "ollama" else "cloud", "models": ids}
                for name, ids in CATALOG.items()}

    def provider_models(settings, name, timeout=6.0):  # type: ignore[no-untyped-def]
        if name not in CATALOG:
            raise models_module.ModelConfigError(f"{name} is not set")
        return CATALOG[name]

    monkeypatch.setattr(models_module, "list_available_models", available)
    monkeypatch.setattr(models_module, "list_provider_models", provider_models)
    monkeypatch.setattr(runtime_module, "ollama_model_loaded", lambda settings, model: True)
    manager = SessionManager.create(workspace, root=tmp_path / "sessions")
    settings = Settings(provider="ollama", model="qwen2.5-coder:7b")
    return AgentSession(workspace, settings, manager,
                        model_factory=lambda _: ScriptedChatModel(responses=[AIMessage(content="hi")]))


def out(session: AgentSession, line: str) -> str:
    outcome = run_command(session, line)
    assert outcome is not None
    return outcome.output


def test_model_lists_numbered_choices(session: AgentSession) -> None:
    text = out(session, "/model")
    assert "Model: ollama/qwen2.5-coder:7b" in text
    assert "ollama (local)" in text and "groq (cloud)" in text
    # Recommended models come first, starred, with the reason.
    assert "1 * qwen2.5-coder:7b  - best local model tested" in text and text.count("<- current") == 1
    assert "2   mistral:latest" in text
    assert "4   openai/gpt-oss-120b" in text
    assert "* recommended for coding" in text
    assert "/model <number>" in text


def test_model_picks_by_number(session: AgentSession) -> None:
    out(session, "/model")
    assert out(session, "/model 4") == "Switched to groq/openai/gpt-oss-120b."
    assert session.model_label == "groq/openai/gpt-oss-120b"
    assert "No model number 9" in out(session, "/model 9")


def test_number_works_without_listing_first(session: AgentSession) -> None:
    assert out(session, "/model 2") == "Switched to ollama/mistral:latest."


def test_unknown_names_are_refused(session: AgentSession) -> None:
    text = out(session, "/model switch model")
    assert "not a model name" in text
    assert session.model_label == "ollama/qwen2.5-coder:7b"
    text = out(session, "/model qwen2.5-coder")
    assert "Did you mean qwen2.5-coder:7b" in text
    assert session.model_label == "ollama/qwen2.5-coder:7b"


def test_known_names_switch(session: AgentSession) -> None:
    assert out(session, "/model mistral") == "Switched to ollama/mistral."  # Ollama's implied :latest
    assert out(session, "/model groq/llama-3.3-70b-versatile") == "Switched to groq/llama-3.3-70b-versatile."


def test_names_pass_when_the_provider_cannot_list(session: AgentSession) -> None:
    # No key for openrouter here, so pipy cannot check the name; the switch itself decides.
    assert out(session, "/model openrouter/some/model") == "Switched to openrouter/some/model."


def test_loading_notice_for_a_cold_ollama_model(session: AgentSession, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime_module, "ollama_model_loaded", lambda settings, model: False)
    events = list(session.prompt("hi"))
    notices = [e.text for e in events if isinstance(e, Notice)]
    assert notices and "Loading qwen2.5-coder:7b" in notices[0]

    monkeypatch.setattr(runtime_module, "ollama_model_loaded", lambda settings, model: True)
    session._agent = None
    session._model = ScriptedChatModel(responses=[AIMessage(content="hi")])
    events = list(session.prompt("hi"))
    assert not [e for e in events if isinstance(e, Notice)]


def test_recommend_checks_each_model_against_the_users_key(
    session: AgentSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "x")
    monkeypatch.setitem(CATALOG, "groq", ["openai/gpt-oss-20b"])  # this key has no qwen3.8-27b
    text = out(session, "/recommend")
    lines = text.splitlines()
    assert lines[2].strip().startswith("vertex/gemini-3.5-flash")  # best first

    def state(ref: str) -> str:
        return lines[lines.index(next(line for line in lines if line.strip().startswith(ref))) + 1].strip()

    assert state("vertex/gemini-3.5-flash") == "[VERTEX_API_KEY not set: add it to ~/.pipy/agent/.env]"
    assert state("groq/openai/gpt-oss-20b") == "[ready]"
    assert state("groq/qwen/qwen3.8-27b") == "[not available to your groq key]"
    assert state("ollama/qwen2.5-coder:7b") == "[current]"
    assert out(session, "/recommended") == text


def test_recommend_explains_missing_ollama_models(session: AgentSession, monkeypatch: pytest.MonkeyPatch) -> None:
    session.settings.recommended = ["ollama/qwen3:8b", "ollama/mistral"]
    text = out(session, "/recommend")
    assert "[not installed: ollama pull qwen3:8b]" in text
    assert "ollama/mistral" in text and "recommended in your settings" in text
    assert text.count("[ready]") == 1  # mistral is installed as mistral:latest


def test_your_own_recommendations_replace_pipys(session: AgentSession) -> None:
    session.settings.recommended = {"groq/llama-3.3-70b-versatile": "my favourite"}
    text = out(session, "/model")
    assert "* llama-3.3-70b-versatile  - my favourite" in text
    assert "best local model tested" not in text  # pipy's own list is replaced
    assert 'from "recommended" in your settings' in text


def test_recommendation_lookup() -> None:
    from pipy.core.models import RECOMMENDED, recommendation

    assert recommendation("vertex", "gemini-3.5-flash") == RECOMMENDED["vertex/gemini-3.5-flash"]
    assert recommendation("groq", "qwen/qwen3.8-27b") is not None
    assert recommendation("ollama", "mistral:latest") is None
