from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from pipy.core.agent import Agent
from pipy.core.events import AgentEnd, AssistantMessage, TextDelta, ToolEnd, ToolStart
from pipy.tools import ToolContext, create_tools
from tests.fakes import ScriptedChatModel, tool_call


def make_agent(model: ScriptedChatModel, workspace: Path, max_turns: int = 10) -> Agent:
    tools = create_tools(["read", "write", "edit", "ls"], ToolContext(cwd=workspace))
    return Agent(model, [t.tool for t in tools], "SYSTEM", max_turns=max_turns)


def test_model_chooses_tools_and_sees_results(workspace: Path) -> None:
    (workspace / "notes.txt").write_text("the answer is 42")
    model = ScriptedChatModel(
        responses=[tool_call("read", {"path": "notes.txt"}), AIMessage(content="The file says 42.")]
    )
    events = list(make_agent(model, workspace).stream([HumanMessage(content="what is in notes.txt?")]))

    assert model.bound_tools == ["read", "write", "edit", "ls"]
    starts = [e for e in events if isinstance(e, ToolStart)]
    ends = [e for e in events if isinstance(e, ToolEnd)]
    assert [(s.name, s.args) for s in starts] == [("read", {"path": "notes.txt"})]
    assert ends[0].result.content == "the answer is 42" and not ends[0].is_error

    # Second request carries system prompt, user message, tool call and tool result.
    second = model.requests[1]
    assert isinstance(second[0], SystemMessage) and second[0].content == "SYSTEM"
    assert isinstance(second[-1], ToolMessage) and second[-1].content == "the answer is 42"

    text = "".join(e.text for e in events if isinstance(e, TextDelta))
    assert text == "The file says 42."
    assert isinstance(events[-1], AgentEnd) and events[-1].reason == "stop"


def test_tool_errors_are_returned_to_the_model(workspace: Path) -> None:
    model = ScriptedChatModel(
        responses=[
            tool_call("read", {"path": "missing.txt"}, "c1"),
            tool_call("nope", {}, "c2"),
            tool_call("edit", {"path": "x"}, "c3"),
            AIMessage(content="done"),
        ]
    )
    events = list(make_agent(model, workspace).stream([HumanMessage(content="go")]))
    ends = [e for e in events if isinstance(e, ToolEnd)]
    assert all(e.is_error for e in ends)
    assert "File not found" in ends[0].result.content
    assert "unknown tool 'nope'" in ends[1].result.content
    assert "Invalid arguments" in ends[2].result.content and "edits" in ends[2].result.content
    assert ends[0].result.status == "error"


def test_multiple_tool_calls_in_one_turn(workspace: Path) -> None:
    calls = AIMessage(
        content="Writing two files.",
        tool_calls=[
            {"name": "write", "args": {"path": "a.txt", "content": "A"}, "id": "1", "type": "tool_call"},
            {"name": "write", "args": {"path": "b.txt", "content": "B"}, "id": "2", "type": "tool_call"},
        ],
    )
    model = ScriptedChatModel(responses=[calls, AIMessage(content="ok")])
    events = list(make_agent(model, workspace).stream([HumanMessage(content="go")]))
    assert (workspace / "a.txt").read_text() == "A" and (workspace / "b.txt").read_text() == "B"
    assert len([e for e in events if isinstance(e, ToolEnd)]) == 2
    assistant = [e for e in events if isinstance(e, AssistantMessage)]
    assert assistant[0].message.content == "Writing two files." and len(assistant[0].message.tool_calls) == 2


def test_max_turns_stops_the_loop(workspace: Path) -> None:
    model = ScriptedChatModel(responses=[tool_call("ls", {}, f"c{i}") for i in range(10)])
    events = list(make_agent(model, workspace, max_turns=3).stream([HumanMessage(content="loop")]))
    assert len(model.requests) == 3
    assert isinstance(events[-1], AgentEnd) and events[-1].reason == "max_turns"


def test_no_tools_plain_chat(workspace: Path) -> None:
    model = ScriptedChatModel(responses=[AIMessage(content="hi there")])
    agent = Agent(model, [], "SYS")
    events = list(agent.stream([HumanMessage(content="hello")]))
    assert model.bound_tools == []
    assert [e.message.content for e in events if isinstance(e, AssistantMessage)] == ["hi there"]


BAD_JSON = RuntimeError("Failed to parse tool call arguments as JSON")


def test_malformed_tool_call_is_retried(workspace: Path) -> None:
    from pipy.core.agent import BAD_TOOL_CALL_NUDGE
    from pipy.core.events import Notice

    model = ScriptedChatModel(responses=[BAD_JSON, tool_call("ls", {}), AIMessage(content="done")])
    agent = make_agent(model, workspace)
    events = list(agent.stream([HumanMessage(content="list")]))
    notices = [e for e in events if isinstance(e, Notice)]
    assert len(notices) == 1 and "retrying (1/2)" in notices[0].text
    assert isinstance(events[-1], AgentEnd) and events[-1].reason == "stop"
    assert any(isinstance(e, ToolEnd) and not e.is_error for e in events)
    # The retry carried a nudge; the turn after the tool ran did not.
    assert model.requests[1][-1].content == BAD_TOOL_CALL_NUDGE
    assert all(m.content != BAD_TOOL_CALL_NUDGE for m in model.requests[2])


def test_malformed_tool_call_gives_up_after_retries(workspace: Path) -> None:
    import pytest

    model = ScriptedChatModel(responses=[BAD_JSON, BAD_JSON, BAD_JSON, AIMessage(content="never")])
    agent = make_agent(model, workspace)
    with pytest.raises(RuntimeError, match="parse tool call"):
        list(agent.stream([HumanMessage(content="list")]))
    assert len(model.requests) == 3


def test_other_errors_are_not_retried(workspace: Path) -> None:
    import pytest

    model = ScriptedChatModel(responses=[RuntimeError("401 invalid api key"), AIMessage(content="x")])
    agent = Agent(model, [], "system")
    with pytest.raises(RuntimeError, match="401"):
        list(agent.stream([HumanMessage(content="hi")]))
    assert len(model.requests) == 1
