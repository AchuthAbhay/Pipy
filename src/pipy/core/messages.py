"""Helpers for LangChain message lists: serialisation, repair and token estimates."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
    message_to_dict,
    messages_from_dict,
)

INTERRUPTED_TOOL_RESULT = "Tool call was interrupted before it returned a result."

COMPACTION_PREFIX = (
    "The conversation history before this point was compacted into the following summary:\n\n"
    "<summary>\n"
)
COMPACTION_SUFFIX = "\n</summary>"


def to_dict(message: BaseMessage) -> dict[str, Any]:
    return message_to_dict(message)


def from_dict(data: dict[str, Any]) -> BaseMessage:
    return messages_from_dict([data])[0]


def text_of(message: BaseMessage) -> str:
    """Plain text of a message, flattening content blocks."""
    content = message.content
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts)


def summary_message(summary: str) -> HumanMessage:
    return HumanMessage(content=COMPACTION_PREFIX + summary + COMPACTION_SUFFIX)


def repair_tool_calls(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """Make a history valid for providers after an interrupted run.

    Every AI tool call gets a matching ToolMessage (a synthetic error if missing) and
    ToolMessages that answer no known tool call are dropped.
    """
    repaired: list[BaseMessage] = []
    pending: dict[str, str] = {}

    def flush() -> None:
        for call_id, name in pending.items():
            repaired.append(
                ToolMessage(content=INTERRUPTED_TOOL_RESULT, tool_call_id=call_id, name=name, status="error")
            )
        pending.clear()

    for message in messages:
        if isinstance(message, ToolMessage):
            if message.tool_call_id in pending:
                pending.pop(message.tool_call_id)
                repaired.append(message)
            continue
        flush()
        repaired.append(message)
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                pending[call["id"] or ""] = call["name"]
    flush()
    return repaired


def estimate_tokens(messages: Sequence[BaseMessage]) -> int:
    """Rough token estimate (characters / 4), as Pi does when usage is unknown."""
    chars = 0
    for message in messages:
        chars += len(text_of(message))
        if isinstance(message, AIMessage) and message.tool_calls:
            chars += len(json.dumps([c["args"] for c in message.tool_calls], default=str))
    return chars // 4
