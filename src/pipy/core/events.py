"""Events emitted while the agent runs. Every UI mode renders the same stream (as in Pi)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from pipy.core.messages import text_of


@dataclass(frozen=True)
class AgentStart:
    type: str = field(default="agent_start", init=False)


@dataclass(frozen=True)
class TurnStart:
    turn: int
    type: str = field(default="turn_start", init=False)


@dataclass(frozen=True)
class TextDelta:
    text: str
    type: str = field(default="text_delta", init=False)


@dataclass(frozen=True)
class AssistantMessage:
    """A complete assistant message (text and/or tool calls) for the current turn."""

    message: AIMessage
    type: str = field(default="assistant_message", init=False)


@dataclass(frozen=True)
class ToolStart:
    call_id: str
    name: str
    args: dict[str, Any]
    type: str = field(default="tool_start", init=False)


@dataclass(frozen=True)
class ToolEnd:
    call_id: str
    name: str
    result: ToolMessage
    is_error: bool
    type: str = field(default="tool_end", init=False)


@dataclass(frozen=True)
class AgentEnd:
    reason: str  # "stop" | "max_turns" | "aborted" | "error"
    error: str | None = None
    type: str = field(default="agent_end", init=False)


@dataclass(frozen=True)
class Notice:
    """Informational message from the harness, e.g. compaction progress."""

    text: str
    level: str = "info"
    type: str = field(default="notice", init=False)


@dataclass
class ApprovalRequest:
    """A tool call is waiting for the user: answer with ``AgentSession.resolve_approval(id, decision)``."""

    id: str
    tool: str
    command: str  # what is asked about: the shell command, or the tool and path
    reason: str
    rule: str  # what "always" allows for the rest of the session, e.g. "git push"
    title: str = "Allow this command?"
    explanation: str = ""  # one sentence for the UI, e.g. "This command deletes files or folders."
    type: str = field(default="approval", init=False)


@dataclass
class UsageReport:
    """Tokens and cost of the run that just ended, and of the whole session so far.

    Sent just before ``AgentEnd``. ``run`` and ``session`` are ``pipy.core.pricing.Usage.to_dict()``.
    """

    run: dict[str, Any]
    session: dict[str, Any]
    type: str = field(default="usage", init=False)


AgentEvent = (
    AgentStart | TurnStart | TextDelta | AssistantMessage | ToolStart | ToolEnd | AgentEnd | Notice | ApprovalRequest
    | UsageReport
)


def event_to_json(event: AgentEvent) -> dict[str, Any]:
    """JSON-safe representation for ``--mode json``."""
    if isinstance(event, AssistantMessage):
        msg = event.message
        return {
            "type": event.type,
            "text": text_of(msg),
            "toolCalls": [{"id": c["id"], "name": c["name"], "args": c["args"]} for c in msg.tool_calls],
            "usage": dict(msg.usage_metadata) if msg.usage_metadata else None,
        }
    if isinstance(event, ToolEnd):
        return {
            "type": event.type,
            "callId": event.call_id,
            "name": event.name,
            "result": text_of(event.result),
            "isError": event.is_error,
        }
    data = asdict(event)
    if "call_id" in data:
        data["callId"] = data.pop("call_id")
    return data
