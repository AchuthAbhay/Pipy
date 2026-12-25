"""The agent loop as a LangGraph state graph.

    START -> model --(tool calls?)--> tools -> model -> ... -> END

The model decides which tools to call. Tool results always go back to the model,
and the loop ends when the model answers without tool calls or ``max_turns`` is
reached. Nodes publish UI events through LangGraph's custom stream channel, so
callers get token deltas and tool progress while the graph runs.
"""

from __future__ import annotations

import difflib
import json
import re
import uuid
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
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

# Some providers reject a reply mid-stream when the model wrote a tool call they cannot parse
# (Groq: "Failed to parse tool call arguments as JSON", "tool_use_failed", or "Parsing failed. The
# model generated output that could not be parsed ... failed_generation"). Sampling again almost
# always works, so such replies are retried instead of ending the run.
BAD_TOOL_CALL = re.compile(
    r"failed to parse tool call|tool_use_failed|failed to call a function|failed_generation"
    r"|output that could not be parsed",
    re.I,
)
BAD_TOOL_CALL_RETRIES = 2
# Models trained with built-in tools (gpt-oss: "python", "browser") sometimes call them although
# they were not offered; Groq then fails the request ("Model called python tool which was not
# enabled for this request", or "attempted to call tool 'x' which was not in request.tools").
UNKNOWN_TOOL = re.compile(
    r"called ['\"]?([\w.-]+)['\"]? tool which was not enabled"
    r"|attempted to call tool ['\"]?([\w.-]+)['\"]? which was not",
    re.I,
)
BAD_TOOL_CALL_NUDGE = (
    "Your last reply was rejected because the tool call in it could not be parsed (for example, arguments "
    "that were not valid JSON). Call the tool again with valid JSON arguments (escape quotes, backslashes "
    "and newlines in strings). For a large file, write it in smaller parts or use edit."
)


# Called before each tool call with (tool name, args, event writer). Returns None to run the
# tool, or the error text the model gets instead (e.g. "the user declined"). It may block.
ApproveHook = Callable[[str, dict[str, Any], Callable[[Any], None]], str | None]


class AgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]
    turns: int
    # Loop guard: the failures of the last all-failed turn, and how many turns in a row had them.
    last_failures: str
    repeats: int


# A model that keeps sending the same failing calls (an unknown tool, the same bad edit) is warned
# after STUCK_WARN identical turns and stopped after STUCK_STOP, instead of using up maxTurns.
STUCK_WARN = 2
STUCK_STOP = 4


@dataclass
class _Stuck:
    """Internal stream event: the loop guard stopped the run."""

    message: str


def unknown_tool_message(name: str, args: dict[str, Any], available: Sequence[str]) -> str:
    """Error text for a call to a tool that does not exist, with a hint toward the right one."""
    offered = ", ".join(sorted(available)) or "none"
    text = f"Error: unknown tool {name!r}. The only tools are: {offered}."
    keys = set(args)
    lowered = name.lower()
    if "edit" in available and keys and keys <= {"oldText", "newText", "path"}:
        text += (" This looks like an edit: call the edit tool with path, oldText and newText (one change per "
                 "call is fine).")
    elif "bash" in available and any(w in lowered for w in ("python", "interpreter", "code", "exec", "shell", "run")):
        text += " To run code, call the bash tool, for example with `python script.py` or `python -c \"...\"`."
    else:
        close = difflib.get_close_matches(lowered, [a.lower() for a in available], n=1, cutoff=0.4)
        if close:
            text += f" Did you mean {close[0]!r}?"
    return text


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


def execute_tool(tool: BaseTool | None, name: str, args: dict[str, Any],
                 available: Sequence[str] | None = None) -> tuple[str, bool]:
    """Run one tool call. Returns (result text, is_error); never raises for tool failures."""
    if tool is None:
        return unknown_tool_message(name, args, available or []), True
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


_TOOL_CALL_TAG = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.S)
_FENCED_BLOCKS = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)
_CALL_KEYS = {"name", "arguments", "parameters"}


def text_tool_calls(text: str, known: Sequence[str]) -> list[dict[str, Any]]:
    """Tool calls a model wrote as text instead of real tool calls (some Ollama models do this).

    Counted: a reply that is nothing but tool calls (one JSON object or a list of them, maybe in a
    ```json fence, or ``<tool_call>`` blocks), or ```json blocks between prose whose objects have
    exactly the keys of a call (``name`` plus ``arguments``). Each needs a known tool ``name`` and
    an object of arguments. Anything else returns [] and the text stays an answer.
    """
    stripped = text.strip()
    if not stripped:
        return []
    whole = _calls_from(stripped, known)
    if whole:
        return whole
    calls: list[dict[str, Any]] = []
    for block in _FENCED_BLOCKS.findall(stripped):
        try:
            data = json.loads(block)
        except ValueError:
            continue
        if isinstance(data, dict) and "name" in data and set(data) <= _CALL_KEYS:
            found = _calls_from(block, known)
            if not found:
                return []  # a call to an unknown tool, or bad arguments: do not run half of them
            calls.extend(found)
    return calls


def _calls_from(stripped: str, known: Sequence[str]) -> list[dict[str, Any]]:
    """Calls when ``stripped`` is nothing but tool calls; else []."""
    tagged = _TOOL_CALL_TAG.findall(stripped)
    if tagged:
        if _TOOL_CALL_TAG.sub("", stripped).strip():
            return []
        chunks = tagged
    else:
        fenced = _FENCE.match(stripped)
        chunks = [fenced.group(1) if fenced else stripped]
    calls: list[dict[str, Any]] = []
    for chunk in chunks:
        try:
            data = json.loads(chunk)
        except ValueError:
            return []
        for item in data if isinstance(data, list) else [data]:
            if not isinstance(item, dict):
                return []
            args = item.get("arguments", item.get("parameters"))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    return []
            if item.get("name") not in known or not isinstance(args, dict):
                return []
            calls.append({"name": item["name"], "args": args, "id": f"text_{uuid.uuid4().hex[:12]}",
                          "type": "tool_call"})
    return calls


def _garbles_nested_arguments(model: BaseChatModel) -> bool:
    """Gemini models turn arrays of objects in tool arguments into calls to made-up tools."""
    return type(model).__name__ == "ChatGoogleGenerativeAI"


def tool_specs(tools: Sequence[BaseTool], model: BaseChatModel) -> list[Any]:
    """What to bind: the tools themselves, or for Gemini, OpenAI-style specs with ``edit`` flattened.

    For Gemini the ``edits`` array is left out of the ``edit`` schema, so the model can only use
    the flat ``oldText``/``newText`` form (``edit`` still accepts ``edits`` if it is sent anyway).
    """
    if not _garbles_nested_arguments(model):
        return list(tools)
    from langchain_core.utils.function_calling import convert_to_openai_tool

    specs: list[Any] = []
    for tool in tools:
        if tool.name != "edit":
            specs.append(tool)
            continue
        spec = convert_to_openai_tool(tool)
        function = spec["function"]
        params = function["parameters"]
        params["properties"] = {
            "path": params["properties"]["path"],
            "oldText": {"type": "string", "description": "The exact text to replace (must be unique in the file)."},
            "newText": {"type": "string", "description": "The replacement text."},
        }
        params.pop("$defs", None)
        params["required"] = ["path", "oldText", "newText"]
        function["description"] = (
            "Edit a single file using exact text replacement: oldText must match a unique region of the "
            "file and is replaced by newText. Make one change per call; call edit again for more changes."
        )
        specs.append(spec)
    return specs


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
        self._bound = model.bind_tools(tool_specs(self.tools, model)) if self.tools else model
        self.graph = self._build_graph()

    # ----- graph nodes ---------------------------------------------------
    def _call_model(self, state: AgentState) -> dict[str, Any]:
        write = get_stream_writer()
        turn = state.get("turns", 0) + 1
        write(TurnStart(turn))
        base: list[BaseMessage] = [SystemMessage(content=self.system_prompt), *repair_tool_calls(state["messages"])]
        request = base
        for attempt in range(BAD_TOOL_CALL_RETRIES + 1):
            try:
                message = self._stream_reply(request, write)
                break
            except Exception as error:
                retry = self._retry_for(error) if attempt < BAD_TOOL_CALL_RETRIES else None
                if retry is None:
                    raise
                problem, nudge = retry
                log.warning("Model sent %s (%s); retrying %d/%d", problem, error, attempt + 1, BAD_TOOL_CALL_RETRIES)
                write(Notice(f"The model sent {problem}; retrying ({attempt + 1}/{BAD_TOOL_CALL_RETRIES})…",
                             level="warning"))
                # The nudge is only sent to the model, not saved in the session.
                request = [*base, HumanMessage(content=nudge)]
        if isinstance(message, AIMessage) and not message.tool_calls and self.tools:
            calls = text_tool_calls(_chunk_text(message), list(self._tools_by_name))
            if calls:
                log.info("Model wrote %d tool call(s) as text; running them", len(calls))
                message = AIMessage(content="", tool_calls=calls, usage_metadata=message.usage_metadata,
                                    response_metadata=message.response_metadata, id=message.id)
        write(AssistantMessage(message))  # type: ignore[arg-type]
        return {"messages": [message], "turns": turn}

    def _retry_for(self, error: Exception) -> tuple[str, str] | None:
        """(what went wrong, note for the model) when sampling again should fix ``error``."""
        text = str(error)
        unknown = UNKNOWN_TOOL.search(text)
        if unknown:
            name = unknown.group(1) or unknown.group(2)
            offered = ", ".join(sorted(self._tools_by_name)) or "none"
            return (f"a call to a tool that does not exist ({name})",
                    f"Your last reply was rejected because it called a tool named {name!r}, which does not exist "
                    f"here. The only tools you can call are: {offered}. To run Python code, save it to a file "
                    "and run it with the bash tool (for example `python script.py`), or use `python -c`.")
        if BAD_TOOL_CALL.search(text):
            return "a malformed tool call", BAD_TOOL_CALL_NUDGE
        return None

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
                text, is_error = execute_tool(self._tools_by_name.get(call["name"]), call["name"], call["args"],
                                              list(self._tools_by_name))
            result = ToolMessage(
                content=text, tool_call_id=call_id, name=call["name"], status="error" if is_error else "success"
            )
            write(ToolEnd(call_id, call["name"], result, is_error))
            results.append(result)
        # The guard's note is added to the results the model sees next (the saved copies keep the plain text).
        return {"messages": results, **self._loop_guard(state, results, write)}

    def _loop_guard(
        self, state: AgentState, results: list[ToolMessage], write: Callable[[Any], None]
    ) -> dict[str, Any]:
        """Count turns in a row whose calls all failed the same way; warn, then stop the run."""
        if not results or any(r.status != "error" for r in results):
            return {"last_failures": "", "repeats": 0}
        failures = "\n".join(sorted({f"{r.name}: {str(r.content).splitlines()[0][:100]}" for r in results}))
        repeats = state.get("repeats", 0) + 1 if failures == state.get("last_failures") else 1
        if repeats >= STUCK_STOP:
            log.warning("Model repeated the same failing tool calls %d times; stopping", repeats)
            write(_Stuck(f"Stopped: the model sent the same failing tool calls {repeats} times in a row "
                         f"({failures.splitlines()[0]}). Try rephrasing, or switch to a stronger model with /model."))
        elif repeats >= STUCK_WARN:
            note = (f"\n\n[This is the {repeats}{'nd' if repeats == 2 else 'rd'} time in a row these calls failed the "
                    "same way. Repeating them will not work: change your approach, check the tool names and "
                    "arguments, or tell the user what is blocking you.]")
            for result in results:
                result.content = f"{result.content}{note}"
        return {"last_failures": failures, "repeats": repeats}

    def _route(self, state: AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls and state.get("turns", 0) < self.max_turns:
            return "tools"
        return END

    def _after_tools(self, state: AgentState) -> str:
        return END if state.get("repeats", 0) >= STUCK_STOP else "model"

    def _build_graph(self):  # type: ignore[no-untyped-def]
        graph = StateGraph(AgentState)
        graph.add_node("model", self._call_model)
        graph.add_node("tools", self._run_tools)
        graph.add_edge(START, "model")
        graph.add_conditional_edges("model", self._route, ["tools", END])
        graph.add_conditional_edges("tools", self._after_tools, ["model", END])
        return graph.compile()

    # ----- public API ------------------------------------------------------
    def stream(self, messages: Sequence[BaseMessage]) -> Iterator[AgentEvent]:
        """Run the loop over ``messages`` (history plus the new user message)."""
        yield AgentStart()
        last_ai: AIMessage | None = None
        turns = 0
        stuck: str | None = None
        config = {"recursion_limit": self.max_turns * 2 + 5}
        for event in self.graph.stream(
            {"messages": list(messages), "turns": 0}, config=config, stream_mode="custom"
        ):
            if isinstance(event, _Stuck):
                stuck = event.message
                continue
            if isinstance(event, AssistantMessage):
                last_ai = event.message
            elif isinstance(event, TurnStart):
                turns = event.turn
            yield event
        if stuck:
            yield AgentEnd("error", stuck)
            return
        hit_limit = last_ai is not None and bool(last_ai.tool_calls) and turns >= self.max_turns
        yield AgentEnd("max_turns" if hit_limit else "stop")
