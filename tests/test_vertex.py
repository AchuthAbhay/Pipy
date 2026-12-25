"""The vertex provider: Gemini on Google Vertex AI with an API key (express mode). No network."""

from __future__ import annotations

import pytest

from pipy.core.models import (
    VERTEX_MODELS,
    ModelConfigError,
    create_chat_model,
    list_available_models,
    list_provider_models,
    parse_model_ref,
    provider_status,
)
from pipy.core.pricing import price_for
from pipy.core.settings import Settings
from pipy.modes.launcher import build_rows


def test_vertex_needs_its_key() -> None:
    with pytest.raises(ModelConfigError, match="VERTEX_API_KEY"):
        create_chat_model(Settings(provider="vertex", model="gemini-3.5-flash"))
    with pytest.raises(ModelConfigError, match="VERTEX_API_KEY"):
        list_provider_models(Settings(), "vertex")


def test_vertex_model_uses_vertex_ai_with_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("langchain_google_genai")
    monkeypatch.setenv("VERTEX_API_KEY", "test-key")
    model = create_chat_model(Settings(provider="vertex", model="gemini-3.5-flash", temperature=0.2))
    assert type(model).__name__ == "ChatGoogleGenerativeAI"
    assert model.vertexai is True  # type: ignore[attr-defined]
    assert model.model.endswith("gemini-3.5-flash")  # type: ignore[attr-defined]
    assert model.google_api_key.get_secret_value() == "test-key"  # type: ignore[attr-defined]


def test_vertex_is_listed_everywhere(monkeypatch: pytest.MonkeyPatch) -> None:
    assert parse_model_ref("vertex/gemini-3.5-flash", "groq") == ("vertex", "gemini-3.5-flash")
    status = {name: ready for name, _where, ready in provider_status(Settings())}
    assert status["vertex"] == "VERTEX_API_KEY not set"
    row = next(r for r in build_rows(Settings()) if r.name == "vertex")
    assert row.status == "missing" and "Gemini" in row.description

    monkeypatch.setenv("VERTEX_API_KEY", "test-key")
    assert list_provider_models(Settings(), "vertex") == list(VERTEX_MODELS)
    monkeypatch.setattr("pipy.core.models._list_one", lambda *a: (_ for _ in ()).throw(OSError("offline")))
    assert list_available_models(Settings())["vertex"]["models"] == list(VERTEX_MODELS)
    assert next(r for r in build_rows(Settings()) if r.name == "vertex").status == "ready"


def test_vertex_prices() -> None:
    for model in VERTEX_MODELS:
        assert price_for(f"vertex/{model}") is not None
    pro = price_for("vertex/gemini-3.1-pro-preview")
    assert pro is not None and pro.for_prompt(250_000).input == 4.0


def test_gemini_gets_a_flat_edit_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("langchain_google_genai")
    from pathlib import Path

    from pipy.core.agent import tool_specs
    from pipy.tools import ToolContext, create_tools

    monkeypatch.setenv("VERTEX_API_KEY", "test-key")
    tools = [t.tool for t in create_tools(["read", "edit"], ToolContext(cwd=Path.cwd()))]
    gemini = create_chat_model(Settings(provider="vertex", model="gemini-2.5-flash"))
    read, edit = tool_specs(tools, gemini)
    assert read is tools[0]
    params = edit["function"]["parameters"]
    assert set(params["properties"]) == {"path", "oldText", "newText"} and "edits" not in str(params)
    assert params["required"] == ["path", "oldText", "newText"]
    gemini.bind_tools(tool_specs(tools, gemini))  # accepted by the Gemini client
    # Every other model gets the tools unchanged (the full Pi schema with edits[]).
    from tests.fakes import ScriptedChatModel
    assert tool_specs(tools, ScriptedChatModel()) == tools
