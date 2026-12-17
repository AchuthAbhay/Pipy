from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from pipy.core.messages import INTERRUPTED_TOOL_RESULT, repair_tool_calls
from pipy.core.session import SessionManager, encode_cwd, list_sessions
from tests.fakes import tool_call


def test_persist_and_reopen(tmp_path: Path, workspace: Path) -> None:
    session = SessionManager.create(workspace, root=tmp_path / "sessions")
    assert session.path is not None and not session.path.exists()  # written lazily
    session.append_message(HumanMessage(content="hi"))
    session.append_message(AIMessage(content="hello"))
    session.append_model_change("openai", "gpt-x")

    reopened = SessionManager.open(session.path)
    assert [m.content for m in reopened.build_context()] == ["hi", "hello"]
    assert reopened.latest_model() == ("openai", "gpt-x")
    assert reopened.session_id == session.session_id
    assert session.path.parent.name == encode_cwd(workspace)


def test_branching_in_place(tmp_path: Path, workspace: Path) -> None:
    session = SessionManager.create(workspace, root=tmp_path)
    first = session.append_message(HumanMessage(content="q1"))
    session.append_message(AIMessage(content="a1"))
    session.append_message(HumanMessage(content="q2"))
    session.set_leaf(first)
    session.append_message(AIMessage(content="a1-alt"))
    assert [m.content for m in session.build_context()] == ["q1", "a1-alt"]
    assert len(session.entries) == 4


def test_fork_creates_new_file_before_message(tmp_path: Path, workspace: Path) -> None:
    session = SessionManager.create(workspace, root=tmp_path)
    session.append_message(HumanMessage(content="q1"))
    session.append_message(AIMessage(content="a1"))
    q2 = session.append_message(HumanMessage(content="q2"))
    session.append_message(AIMessage(content="a2"))
    forked, text = session.fork(q2)
    assert text == "q2"
    assert [m.content for m in forked.build_context()] == ["q1", "a1"]
    assert forked.path != session.path and forked.header["parentSession"] == str(session.path)
    assert [m.content for m in SessionManager.open(forked.path).build_context()] == ["q1", "a1"]  # type: ignore[arg-type]


def test_compaction_entry_replaces_old_messages(tmp_path: Path, workspace: Path) -> None:
    session = SessionManager.create(workspace, root=tmp_path)
    session.append_message(HumanMessage(content="old question"))
    session.append_message(AIMessage(content="old answer"))
    kept = session.append_message(HumanMessage(content="new question"))
    session.append_message(AIMessage(content="new answer"))
    session.append_compaction("SUMMARY", kept, 1000)
    context = session.build_context()
    assert "SUMMARY" in context[0].content
    assert [m.content for m in context[1:]] == ["new question", "new answer"]


def test_list_sessions_newest_first(tmp_path: Path, workspace: Path) -> None:
    a = SessionManager.create(workspace, root=tmp_path)
    a.append_message(HumanMessage(content="first session"))
    b = SessionManager.create(workspace, root=tmp_path)
    b.append_message(HumanMessage(content="second session"))
    b.set_name("named")
    import os

    os.utime(a.path, (1, 1))  # type: ignore[arg-type]
    infos = list_sessions(workspace, tmp_path)
    assert [i.first_message for i in infos] == ["second session", "first session"]
    assert infos[0].name == "named"
    assert SessionManager.continue_recent(workspace, tmp_path).session_id == b.session_id


def test_in_memory_session_writes_nothing(tmp_path: Path, workspace: Path) -> None:
    session = SessionManager.create(workspace, persist=False, root=tmp_path)
    session.append_message(HumanMessage(content="x"))
    assert session.path is None and not any(tmp_path.rglob("*.jsonl"))


def test_repair_tool_calls_after_interrupt() -> None:
    history = [
        HumanMessage(content="go"),
        tool_call("bash", {"command": "sleep 100"}, "c1"),
        HumanMessage(content="never mind"),
        ToolMessage(content="orphan", tool_call_id="zzz"),
    ]
    repaired = repair_tool_calls(history)
    assert isinstance(repaired[2], ToolMessage) and repaired[2].content == INTERRUPTED_TOOL_RESULT
    assert repaired[2].tool_call_id == "c1"
    assert all(getattr(m, "tool_call_id", None) != "zzz" for m in repaired)
