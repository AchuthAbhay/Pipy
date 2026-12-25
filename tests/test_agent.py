from __future__ import annotations

from pathlib import Path

import pytest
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
    assert "Nothing to change" in ends[2].result.content and "oldText" in ends[2].result.content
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


def test_groq_parsing_failed_is_retried(workspace: Path) -> None:
    error = RuntimeError("Parsing failed. The model generated output that could not be parsed. Please adjust "
                         "your prompt. See 'failed_generation' for more details.")
    model = ScriptedChatModel(responses=[error, tool_call("ls", {}), AIMessage(content="done")])
    events = list(make_agent(model, workspace).stream([HumanMessage(content="list")]))
    assert isinstance(events[-1], AgentEnd) and events[-1].reason == "stop"
    assert len(model.requests) == 3


@pytest.mark.parametrize("message", [
    "Model called python tool which was not enabled for this request",
    "tool call validation failed: attempted to call tool 'browser.search' which was not in request.tools",
])
def test_call_to_a_missing_tool_is_retried(workspace: Path, message: str) -> None:
    from pipy.core.events import Notice

    model = ScriptedChatModel(responses=[RuntimeError(message), tool_call("ls", {}), AIMessage(content="done")])
    events = list(make_agent(model, workspace).stream([HumanMessage(content="run it")]))
    assert isinstance(events[-1], AgentEnd) and events[-1].reason == "stop"
    notice = next(e for e in events if isinstance(e, Notice))
    assert "tool that does not exist" in notice.text
    nudge = model.requests[1][-1].content
    assert "does not exist" in nudge and "ls" in nudge and "bash" in nudge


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


# ----- unknown tools, and models stuck repeating failed calls ---------------------------------
def test_unknown_tool_hints() -> None:
    from pipy.core.agent import unknown_tool_message

    tools = ["bash", "edit", "read", "write"]
    garbled = unknown_tool_message("EditEdits", {"oldText": "a", "newText": "b"}, tools)
    assert "The only tools are: bash, edit, read, write" in garbled and "call the edit tool" in garbled
    assert "bash tool" in unknown_tool_message("google:python_interpreter", {"code": "]))"}, tools)
    assert "Did you mean 'read'" in unknown_tool_message("Read_File", {"file": "x"}, tools)


def test_flat_edit_form(workspace: Path) -> None:
    (workspace / "a.py").write_text("x = 1\ny = 2\n")
    model = ScriptedChatModel(responses=[
        tool_call("edit", {"path": "a.py", "oldText": "x = 1", "newText": "x = 10"}, "c1"),
        tool_call("edit", {"path": "a.py", "oldText": "y = 2", "newText": "y = 20",
                           "edits": [{"oldText": "\n", "newText": "\n"}]}, "c2"),
        tool_call("edit", {"path": "a.py", "oldText": "only old"}, "c3"),
        AIMessage(content="done"),
    ])
    events = list(make_agent(model, workspace).stream([HumanMessage(content="go")]))
    ends = [e for e in events if isinstance(e, ToolEnd)]
    assert not ends[0].is_error
    assert (workspace / "a.py").read_text().startswith("x = 10")
    assert ends[1].is_error  # edits[0] matches several places; nothing is changed
    assert ends[2].is_error and "both oldText and newText" in ends[2].result.content


def test_repeated_failures_get_a_warning_then_stop(workspace: Path) -> None:
    from pipy.core.agent import STUCK_STOP

    bad = [tool_call("EditEdits", {"oldText": "a", "newText": "b"}, f"c{i}") for i in range(10)]
    model = ScriptedChatModel(responses=[*bad, AIMessage(content="never reached")])
    events = list(make_agent(model, workspace).stream([HumanMessage(content="go")]))
    ends = [e for e in events if isinstance(e, ToolEnd)]
    assert len(ends) == STUCK_STOP
    assert isinstance(events[-1], AgentEnd) and events[-1].reason == "error"
    assert "same failing tool calls" in (events[-1].error or "")
    # From the second identical failure on, the model is told to change approach.
    assert "change your approach" in model.requests[2][-1].content
    assert "change your approach" not in model.requests[1][-1].content


def test_different_failures_do_not_stop_the_run(workspace: Path) -> None:
    calls = [tool_call("read", {"path": f"missing{i}.txt"}, f"c{i}") for i in range(5)]
    model = ScriptedChatModel(responses=[*calls, AIMessage(content="gave up")])
    events = list(make_agent(model, workspace).stream([HumanMessage(content="go")]))
    assert isinstance(events[-1], AgentEnd) and events[-1].reason == "stop"


# ----- tool calls written as text (some Ollama models) -----------------------------------------
@pytest.mark.parametrize("text, expected", [
    ('{"name": "read", "arguments": {"path": "calc.py"}}', [("read", {"path": "calc.py"})]),
    ('```json\n{"name": "bash", "parameters": {"command": "ls"}}\n```', [("bash", {"command": "ls"})]),
    ('<tool_call>\n{"name": "read", "arguments": {"path": "a"}}\n</tool_call>\n'
     '<tool_call>{"name": "read", "arguments": "{\\"path\\": \\"b\\"}"}</tool_call>',
     [("read", {"path": "a"}), ("read", {"path": "b"})]),
    ('[{"name": "read", "arguments": {"path": "a"}}]', [("read", {"path": "a"})]),
    ('Let\'s fix it.\n\n```json\n{"name": "read", "arguments": {"path": "a"}}\n```\n\nThen test:\n\n'
     '```json\n{"name": "bash", "arguments": {"command": "pytest"}}\n```', [("read", {"path": "a"}), ("bash", {"command": "pytest"})]),
])
def test_text_tool_calls_are_recognised(text: str, expected: list) -> None:
    from pipy.core.agent import text_tool_calls

    calls = text_tool_calls(text, ["read", "bash"])
    assert [(c["name"], c["args"]) for c in calls] == expected
    assert all(c["id"] for c in calls)


@pytest.mark.parametrize("text", [
    'Here is the call: {"name": "read", "arguments": {"path": "a"}}',  # prose around it
    '{"name": "delete_everything", "arguments": {}}',                  # not a known tool
    '{"name": "read", "arguments": "not json"}',
    '{"result": 42}',
    'Example config:\n```json\n{"name": "my-app", "version": "1.0"}\n```',      # not a call's shape
    'Steps:\n```json\n{"name": "read", "arguments": {"path": "a"}}\n```\n```json\n{"name": "rm_rf", "arguments": {}}\n```',
    "The answer is 42.",
    "",
])
def test_ordinary_answers_stay_answers(text: str) -> None:
    from pipy.core.agent import text_tool_calls

    assert text_tool_calls(text, ["read", "bash"]) == []


def test_text_tool_call_runs_the_tool(workspace: Path) -> None:
    (workspace / "a.txt").write_text("hello")
    model = ScriptedChatModel(responses=[
        AIMessage(content='{"name": "read", "arguments": {"path": "a.txt"}}'),
        AIMessage(content="It says hello."),
    ])
    events = list(make_agent(model, workspace).stream([HumanMessage(content="read a.txt")]))
    ends = [e for e in events if isinstance(e, ToolEnd)]
    assert len(ends) == 1 and not ends[0].is_error and "hello" in ends[0].result.content
    assert isinstance(events[-1], AgentEnd) and events[-1].reason == "stop"
