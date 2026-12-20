"""The agent loop as a LangGraph state graph.

    START -> model --(tool calls?)--> tools -> model -> ... -> END

The model decides which tools to call. Tool results always go back to the model,
and the loop ends when the model answers without tool calls or ``max_turns`` is
reached. Nodes publish UI events through LangGraph's custom stream channel, so
callers get token deltas and tool progress while the graph runs.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    message_chunk_to_message,
)
from langchain_core.tools import BaseTool
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import ValidationError

from pipy.core.events import (
    AgentEnd,
    AgentEvent,
    AgentStart,
    AssistantMessage,
    Notice,
    TextDelta,
    ToolEnd,
    ToolStart,
    TurnStart,
)
from pipy.core.messages import repair_tool_calls
from pipy.log import get_logger, log_exception
from pipy.tools.paths import ToolError

log = get_logger("tools")

MAX_TOOL_RESULT_CHARS = 100_000

# Some providers reject a reply mid-stream when the model wrote a tool call with invalid JSON
# arguments (Groq: "Failed to parse tool call arguments as JSON" / "tool_use_failed"). Sampling
# again almost always works, so such replies are retried instead of ending the run.
BAD_TOOL_CALL = re.compile(r"failed to parse tool call|tool_use_failed|failed to call a function", re.I)
BAD_TOOL_CALL_RETRIES = 2
BAD_TOOL_CALL_NUDGE = (
    "Your last tool call was rejected because its arguments were not valid JSON. Call the tool again with "
    "valid JSON arguments (escape quotes, backslashes and newlines in strings). For a large file, write it "
    "in smaller parts or use edit."
)


# Called before each tool call with (tool name, args, event writer). Returns None to run the
# tool, or the error text the model gets instead (e.g. "the user declined"). It may block.
ApproveHook = Callable[[str, dict[str, Any], Callable[[Any], None]], str | None]


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    turns: int


def _chunk_text(chunk: BaseMessage) -> str:
    content = chunk.content
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "") for block in content if isinstance(block, dict) and block.get("type") == "text"
    )


def _format_validation_error(error: ValidationError) -> str:
    problems = [f"{'.'.join(str(p) for p in e['loc']) or '(root)'}: {e['msg']}" for e in error.errors()]
    return "Invalid arguments: " + "; ".join(problems)


def execute_tool(tool: BaseTool | None, name: str, args: dict[str, Any]) -> tuple[str, bool]:
    """Run one tool call. Returns (result text, is_error); never raises for tool failures."""
    if tool is None:
        return f"Error: unknown tool {name!r}.", True
    try:
        result = tool.invoke(args)
    except ToolError as error:
        return f"Error: {error}", True
    except ValidationError as error:
        return f"Error: {_format_validation_error(error)}", True
    except KeyboardInterrupt:
        raise
    except Exception as error:  # noqa: BLE001 - report any tool crash to the model
        # A crash (not an expected ToolError) may be a pipy bug: keep the traceback in the log.
        log_exception(log, "Tool %s crashed: %s: %s", name, type(error).__name__, error)
        return f"Error: {type(error).__name__}: {error}", True
    text = result if isinstance(result, str) else str(result)
    if len(text) > MAX_TOOL_RESULT_CHARS:
        text = text[:MAX_TOOL_RESULT_CHARS] + "\n[Tool output truncated.]"
    return text, False


class Agent:
    """A compiled LangGraph agent bound to one model, tool set and system prompt."""

    def __init__(
        self,
        model: BaseChatModel,
        tools: Sequence[BaseTool],
        system_prompt: str,
        *,
        max_turns: int = 50,
        approve: ApproveHook | None = None,
    ) -> None:
        self.model = model
        self.approve = approve
        self.tools = list(tools)
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self._tools_by_name = {tool.name: tool for tool in self.tools}
        self._bound = model.bind_tools(self.tools) if self.tools else model
        self.graph = self._build_graph()

    # ----- graph nodes ---------------------------------------------------
    def _call_model(self, state: AgentState) -> dict[str, Any]:
        write = get_stream_writer()
        turn = state.get("turns", 0) + 1
        write(TurnStart(turn))
        request: list[BaseMessage] = [SystemMessage(content=self.system_prompt), *repair_tool_calls(state["messages"])]
        for attempt in range(BAD_TOOL_CALL_RETRIES + 1):
            try:
                message = self._stream_reply(request, write)
                break
            except Exception as error:
                if attempt == BAD_TOOL_CALL_RETRIES or not BAD_TOOL_CALL.search(str(error)):
                    raise
                log.warning("Model sent a malformed tool call (%s); retrying %d/%d", error, attempt + 1,
                            BAD_TOOL_CALL_RETRIES)
                write(Notice(f"The model sent a malformed tool call; retrying ({attempt + 1}/"
                             f"{BAD_TOOL_CALL_RETRIES})…", level="warning"))
                if attempt == 0:  # the nudge is only sent to the model, not saved in the session
                    request = [*request, HumanMessage(content=BAD_TOOL_CALL_NUDGE)]
        write(AssistantMessage(message))  # type: ignore[arg-type]
        return {"messages": [message], "turns": turn}

    def _stream_reply(self, request: list[BaseMessage], write: Callable[[Any], None]) -> BaseMessage:
        full: BaseMessage | None = None
        for chunk in self._bound.stream(request):
            delta = _chunk_text(chunk)
            if delta:
                write(TextDelta(delta))
            full = chunk if full is None else full + chunk  # type: ignore[operator,assignment]
        if full is None:
            message = AIMessage(content="")
        elif isinstance(full, AIMessageChunk):
            message = message_chunk_to_message(full)  # type: ignore[assignment]
        else:
            message = full  # type: ignore[assignment]
        return message

    def _run_tools(self, state: AgentState) -> dict[str, Any]:
        write = get_stream_writer()
        last = state["messages"][-1]
        results: list[ToolMessage] = []
        for call in getattr(last, "tool_calls", []):
            call_id = call.get("id") or ""
            write(ToolStart(call_id, call["name"], call["args"]))
            denial = self.approve(call["name"], call["args"], write) if self.approve else None
            if denial is not None:
                text, is_error = denial, True
            else:
                text, is_error = execute_tool(self._tools_by_name.get(call["name"]), call["name"], call["args"])
            result = ToolMessage(
                content=text, tool_call_id=call_id, name=call["name"], status="error" if is_error else "success"
            )
            write(ToolEnd(call_id, call["name"], result, is_error))
            results.append(result)
        return {"messages": results}

    def _route(self, state: AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls and state.get("turns", 0) < self.max_turns:
            return "tools"
        return END

    def _build_graph(self):  # type: ignore[no-untyped-def]
        graph = StateGraph(AgentState)
        graph.add_node("model", self._call_model)
        graph.add_node("tools", self._run_tools)
        graph.add_edge(START, "model")
        graph.add_conditional_edges("model", self._route, ["tools", END])
        graph.add_edge("tools", "model")
        return graph.compile()

    # ----- public API ------------------------------------------------------
    def stream(self, messages: Sequence[BaseMessage]) -> Iterator[AgentEvent]:
        """Run the loop over ``messages`` (history plus the new user message)."""
        yield AgentStart()
        last_ai: AIMessage | None = None
        turns = 0
        config = {"recursion_limit": self.max_turns * 2 + 5}
        for event in self.graph.stream(
            {"messages": list(messages), "turns": 0}, config=config, stream_mode="custom"
        ):
            if isinstance(event, AssistantMessage):
                last_ai = event.message
            elif isinstance(event, TurnStart):
                turns = event.turn
            yield event
        hit_limit = last_ai is not None and bool(last_ai.tool_calls) and turns >= self.max_turns
        yield AgentEnd("max_turns" if hit_limit else "stop")
