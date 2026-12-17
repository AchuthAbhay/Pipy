from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from pipy.core.runtime import AgentSession
from pipy.core.session import SessionManager
from pipy.core.settings import Settings
from pipy.modes.web import WebApp, make_server
from tests.fakes import ScriptedChatModel, tool_call

TOKEN = "test-token"


@pytest.fixture
def served(workspace: Path, settings: Settings, tmp_path: Path) -> Iterator[tuple[str, WebApp, ScriptedChatModel]]:
    model = ScriptedChatModel()
    manager = SessionManager.create(workspace, root=tmp_path / "sessions")
    session = AgentSession(workspace, settings, manager, model_factory=lambda _: model)
    server, app = make_server(session, 0, TOKEN)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}", app, model
    server.shutdown()
    server.server_close()


def call(base: str, path: str, body: Any = None, token: str | None = TOKEN, host: str | None = None) -> tuple[int, bytes]:
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["X-Pipy-Token"] = token
    if host is not None:
        headers["Host"] = host
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(base + path, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def stream(base: str, text: str) -> list[dict[str, Any]]:
    status, raw = call(base, "/api/prompt", {"text": text})
    assert status == 200, raw
    return [json.loads(line) for line in raw.decode().splitlines() if line.strip()]


def test_page_and_auth(served: tuple[str, WebApp, ScriptedChatModel]) -> None:
    base, _, _ = served
    status, page = call(base, "/", token=None)
    assert status == 200 and b"<title>pipy</title>" in page
    assert call(base, "/api/state", token=None)[0] == 403
    assert call(base, "/api/state", token="wrong")[0] == 403
    assert call(base, "/api/prompt", {"text": "hi"}, token=None)[0] == 403
    # DNS rebinding: a foreign Host header is refused even with the token.
    assert call(base, "/api/state", host="evil.example:80")[0] == 403
    assert call(base, "/", token=None, host="evil.example:80")[0] == 403
    status, raw = call(base, "/api/state")
    state = json.loads(raw)
    assert status == 200 and state["model"] == "ollama/test-model" and "read" in state["tools"]
    assert any(c["name"] == "model" for c in state["commands"])


def test_prompt_streams_events_and_history(served: tuple[str, WebApp, ScriptedChatModel], workspace: Path) -> None:
    base, _, model = served
    (workspace / "a.txt").write_text("alpha")
    model.responses += [tool_call("read", {"path": "a.txt"}), AIMessage(content="It says alpha.")]
    events = stream(base, "read a.txt")
    types = [e["type"] for e in events]
    assert types[0] == "agent_start" and "tool_start" in types and "tool_end" in types
    assert any(e["type"] == "text_delta" for e in events)
    end = next(e for e in events if e["type"] == "agent_end")
    assert end["reason"] == "stop" and events[-1]["type"] == "state"

    history = json.loads(call(base, "/api/history")[1])
    assert [h["role"] for h in history] == ["user", "assistant", "tool", "assistant"]
    assert history[1]["toolCalls"][0]["name"] == "read" and history[2]["result"].strip().endswith("alpha")
    assert history[3]["text"] == "It says alpha."

    sessions = json.loads(call(base, "/api/sessions")[1])
    assert sessions[0]["current"] and sessions[0]["title"] == "read a.txt"


def test_commands_models_and_sessions(served: tuple[str, WebApp, ScriptedChatModel]) -> None:
    base, app, model = served
    events = stream(base, "/session")
    assert events[0]["type"] == "command" and "Model:" in events[0]["output"]

    status, raw = call(base, "/api/model", {"ref": "groq/openai/gpt-oss-120b"})
    assert status == 200 and json.loads(raw)["state"]["model"] == "groq/openai/gpt-oss-120b"

    model.responses.append(AIMessage(content="first"))
    stream(base, "hello")
    first_id = app.session.session.session_id
    assert call(base, "/api/session/new", {})[0] == 200
    assert app.session.session.session_id != first_id
    status, raw = call(base, "/api/session/open", {"id": first_id})
    assert status == 200 and [h["role"] for h in json.loads(raw)["history"]] == ["user", "assistant"]
    assert call(base, "/api/session/open", {"id": "nope"})[0] == 400


def test_abort_stops_the_run(served: tuple[str, WebApp, ScriptedChatModel], workspace: Path) -> None:
    base, app, model = served

    # Set the abort flag as soon as the first tool finishes; the run must stop before turn 2.
    original = app.session.prompt

    def prompt(text: str):  # type: ignore[no-untyped-def]
        for event in original(text):
            yield event
            if event.type == "tool_end":
                app.abort.set()

    app.session.prompt = prompt  # type: ignore[method-assign]
    model.responses += [tool_call("ls", {}), AIMessage(content="never sent")]
    events = stream(base, "list files")
    assert events[-2] == {"type": "agent_end", "reason": "aborted", "error": None}
    assert not any(e.get("text") == "never sent" for e in events)
    assert not app.run_lock.locked()


def test_busy_agent_rejects_second_prompt(served: tuple[str, WebApp, ScriptedChatModel]) -> None:
    base, app, _ = served
    app.run_lock.acquire()
    try:
        assert call(base, "/api/prompt", {"text": "hi"})[0] == 409
        assert call(base, "/api/session/new", {})[0] == 409
    finally:
        app.run_lock.release()


def test_delete_sessions(served: tuple[str, WebApp, ScriptedChatModel]) -> None:
    base, app, model = served
    model.responses += [AIMessage(content="one"), AIMessage(content="two")]
    stream(base, "first chat")
    first_id, first_path = app.session.session.session_id, app.session.session.path
    call(base, "/api/session/new", {})
    stream(base, "second chat")
    second_id = app.session.session.session_id

    # Deleting another session leaves the open one alone.
    status, raw = call(base, "/api/session/delete", {"id": first_id})
    assert status == 200 and json.loads(raw)["wasCurrent"] is False
    assert first_path is not None and not first_path.exists()
    assert app.session.session.session_id == second_id
    assert [s["id"] for s in json.loads(call(base, "/api/sessions")[1])] == [second_id]

    # Deleting the open session starts a fresh one.
    status, raw = call(base, "/api/session/delete", {"id": second_id})
    data = json.loads(raw)
    assert status == 200 and data["wasCurrent"] is True and data["history"] == []
    assert app.session.session.session_id != second_id
    assert json.loads(call(base, "/api/sessions")[1]) == []

    assert call(base, "/api/session/delete", {"id": second_id})[0] == 400
    assert call(base, "/api/session/delete", {"id": "x"}, token="wrong")[0] == 403
