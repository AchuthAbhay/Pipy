from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from pipy import cli
from pipy.core import runtime
from tests.fakes import ScriptedChatModel, tool_call


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch, workspace: Path) -> ScriptedChatModel:
    model = ScriptedChatModel()
    original_init = runtime.AgentSession.__init__

    def init(self, cwd, settings, session, *, model_factory=None, trusted=None):  # type: ignore[no-untyped-def]
        original_init(self, cwd, settings, session, model_factory=lambda _: model, trusted=trusted)

    monkeypatch.setattr(runtime.AgentSession, "__init__", init)
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    monkeypatch.chdir(workspace)
    return model


def test_print_mode(fake_model: ScriptedChatModel, capsys: pytest.CaptureFixture[str], workspace: Path) -> None:
    (workspace / "a.txt").write_text("alpha")
    fake_model.responses += [tool_call("read", {"path": "a.txt"}), AIMessage(content="It says alpha.")]
    code = cli.main(["-p", "--no-session", "What is in a.txt?"])
    assert code == 0
    assert capsys.readouterr().out.strip() == "It says alpha."


def test_json_mode_streams_events(fake_model: ScriptedChatModel, capsys: pytest.CaptureFixture[str]) -> None:
    fake_model.responses += [tool_call("ls", {}), AIMessage(content="done")]
    assert cli.main(["--mode", "json", "--no-session", "list"]) == 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    types = [e["type"] for e in events]
    assert types[0] == "session" and types[-1] == "agent_end"
    assert "tool_start" in types and "tool_end" in types and "text_delta" in types


def test_file_attachments(workspace: Path) -> None:
    (workspace / "spec.md").write_text("SPEC BODY")
    messages = cli.build_initial_messages(["@spec.md", "implement it", "then test"], workspace)
    assert messages[0].startswith('<file name="') and "SPEC BODY" in messages[0]
    assert messages[0].endswith("implement it") and messages[1] == "then test"
    with pytest.raises(FileNotFoundError):
        cli.build_initial_messages(["@nope.md"], workspace)


def test_tools_flag_and_errors(fake_model: ScriptedChatModel, capsys: pytest.CaptureFixture[str]) -> None:
    fake_model.responses.append(AIMessage(content="ok"))
    assert cli.main(["-p", "--no-session", "--tools", "read,grep", "hi"]) == 0
    assert fake_model.bound_tools == ["read", "grep"]
    assert cli.main(["-p", "--no-session", "--tools", "+warp", "hi"]) == 2
    assert "Unknown tools" in capsys.readouterr().err


def test_continue_uses_latest_session(fake_model: ScriptedChatModel, capsys: pytest.CaptureFixture[str]) -> None:
    fake_model.responses += [AIMessage(content="first answer"), AIMessage(content="second answer")]
    cli.main(["-p", "remember 7"])
    cli.main(["-p", "-c", "what number?"])
    last_request = fake_model.requests[-1]
    assert [m.content for m in last_request[1:]] == ["remember 7", "first answer", "what number?"]
