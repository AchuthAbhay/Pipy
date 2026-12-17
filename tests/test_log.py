from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from pipy.core.agent import execute_tool
from pipy.core.models import create_chat_model
from pipy.core.runtime import AgentSession
from pipy.core.session import SessionManager
from pipy.core.settings import Settings
from pipy.log import default_log_file, setup_logging
from tests.fakes import ScriptedChatModel, tool_call


@pytest.fixture
def log_file(tmp_path: Path) -> Iterator[Path]:
    path = tmp_path / "logs" / "pipy.log"
    setup_logging("off", log_file=path)
    yield path
    setup_logging("off", file_logging=False)


def read(path: Path) -> str:
    for handler in logging.getLogger("pipy").handlers:
        handler.flush()
    return path.read_text(encoding="utf-8")


def test_run_turns_and_tools_are_logged(log_file: Path, workspace: Path, settings: Settings) -> None:
    (workspace / "a.txt").write_text("A")
    model = ScriptedChatModel(responses=[tool_call("read", {"path": "a.txt"}), AIMessage(content="It says A.")])
    session = AgentSession(workspace, settings, SessionManager.create(workspace, persist=False), model_factory=lambda _: model)
    list(session.prompt("please read a.txt"))
    text = read(log_file)
    assert "Run started  ollama/test-model  'please read a.txt'" in text
    assert "turn 1: model replied" in text and "1 tool call" in text
    assert "✓ read a.txt" in text
    assert "Run finished  (2 turns, 1 tool calls" in text


def test_tool_failures_and_crashes(log_file: Path) -> None:
    @tool
    def boom(x: int) -> str:
        """Always crashes."""
        raise ZeroDivisionError("division by zero")

    text, is_error = execute_tool(boom, "boom", {"x": 1})
    assert is_error and "ZeroDivisionError" in text
    logged = read(log_file)
    assert "ERROR   pipy.tools: Tool boom crashed" in logged
    assert "Traceback (most recent call last)" in logged  # full traceback kept in the file


def test_provider_error_is_logged(log_file: Path, workspace: Path, settings: Settings) -> None:
    class Down(ScriptedChatModel):
        def _next(self, messages):  # type: ignore[no-untyped-def]
            raise ConnectionError("connection refused")

    session = AgentSession(workspace, settings, SessionManager.create(workspace, persist=False), model_factory=lambda _: Down())
    events = list(session.prompt("hi"))
    assert events[-1].reason == "error"  # type: ignore[union-attr]
    logged = read(log_file)
    assert "✖ Run failed after" in logged and "is Ollama running?" in logged
    assert "Traceback (most recent call last)" in logged


def test_api_keys_are_never_logged(log_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_supersecret123")
    create_chat_model(Settings(provider="groq", model="openai/gpt-oss-120b"))
    logged = read(log_file)
    assert "Model ready: groq/openai/gpt-oss-120b via https://api.groq.com/openai/v1" in logged
    assert "gsk_supersecret123" not in logged


def test_levels_and_defaults(tmp_path: Path) -> None:
    assert default_log_file().parts[-2:] == ("logs", "pipy.log")
    with pytest.raises(ValueError, match="Unknown log level"):
        setup_logging("loud", file_logging=False)
    def ours() -> list[logging.Handler]:  # pytest adds its own capture handlers; ignore those
        return [h for h in logging.getLogger("pipy").handlers if getattr(h, "_pipy_handler", False)]

    setup_logging("info", file_logging=False)
    assert len(ours()) == 1 and ours()[0].level == logging.INFO
    setup_logging("warning", file_logging=False)  # replaces, never stacks
    assert len(ours()) == 1 and ours()[0].level == logging.WARNING
    setup_logging("off", file_logging=False)
    assert ours() == []
