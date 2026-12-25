"""Context compaction: summarise older messages when the context nears the window limit.

Follows Pi: keep roughly ``keep_recent_tokens`` of recent history verbatim, cut at a
user-message boundary (so tool calls and results are never split), and ask the model
for a structured checkpoint summary of everything before the cut. A previous summary
is updated rather than re-created.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from pipy.core.messages import estimate_tokens, from_dict, text_of
from pipy.core.settings import CompactionSettings

SUMMARY_SYSTEM = (
    "You are a context summarization assistant. Read the conversation and produce a structured "
    "summary following the exact format requested. Do not continue the conversation or answer "
    "questions in it."
)

SUMMARY_FORMAT = """Use this EXACT format:

## Goal
[What is the user trying to accomplish?]

## Constraints & Preferences
- [Constraints or preferences the user mentioned, or "(none)"]

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues preventing progress, if any]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [Ordered list of what should happen next]

## Critical Context
- [File paths, function names, error messages and data needed to continue]

Keep each section concise. Preserve exact file paths, function names, and error messages."""

SUMMARY_PROMPT = (
    "The messages above are a conversation to summarize. Create a structured context checkpoint "
    "summary that another LLM will use to continue the work.\n\n" + SUMMARY_FORMAT
)

UPDATE_PROMPT = (
    "The messages above are NEW conversation messages to incorporate into the existing summary "
    "provided in <previous-summary> tags. Update the summary: keep what is still relevant, move "
    "finished items to Done, and add new progress and decisions.\n\n" + SUMMARY_FORMAT
)

MAX_TOOL_TEXT_IN_SUMMARY = 2000


@dataclass(frozen=True)
class CompactionPlan:
    to_summarize: list[BaseMessage]
    first_kept_entry_id: str
    previous_summary: str | None
    tokens_before: int


def should_compact(context_tokens: int, context_window: int, settings: CompactionSettings) -> bool:
    """Compact when the context no longer leaves ``reserve_tokens`` free for the reply.

    The reserve is capped at a quarter of the window: with the default 16,384 reserve, a window of
    16k or less would otherwise leave no room at all and compact after every run.
    """
    reserve = min(settings.reserve_tokens, context_window // 4)
    return settings.enabled and context_tokens > context_window - reserve


def serialize_conversation(messages: list[BaseMessage]) -> str:
    """Render messages as plain text so the summarizer does not try to continue them."""
    lines: list[str] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            lines.append(f"[User]: {text_of(message)}")
        elif isinstance(message, AIMessage):
            text = text_of(message)
            if text:
                lines.append(f"[Assistant]: {text}")
            for call in message.tool_calls:
                lines.append(f"[Assistant tool call]: {call['name']}({call['args']})")
        elif isinstance(message, ToolMessage):
            body = text_of(message)
            if len(body) > MAX_TOOL_TEXT_IN_SUMMARY:
                body = body[:MAX_TOOL_TEXT_IN_SUMMARY] + "... [truncated]"
            lines.append(f"[Tool result {message.name}]: {body}")
    return "\n\n".join(lines)


def plan_compaction(branch: list[dict[str, Any]], keep_recent_tokens: int) -> CompactionPlan | None:
    """Pick the cut point on the active branch. Returns None if nothing can be compacted."""
    start = 0
    previous: str | None = None
    for index in range(len(branch) - 1, -1, -1):
        if branch[index]["type"] == "compaction":
            previous = branch[index]["summary"]
            kept = branch[index].get("firstKeptEntryId")
            ids = [e["id"] for e in branch]
            start = ids.index(kept) if kept in ids else index + 1
            break

    entries = [e for e in branch[start:] if e["type"] == "message"]
    if len(entries) < 2:
        return None
    messages = [from_dict(e["message"]) for e in entries]
    tokens_before = estimate_tokens(messages)

    kept_tokens = 0
    cut = len(entries)
    for index in range(len(entries) - 1, -1, -1):
        kept_tokens += estimate_tokens([messages[index]])
        cut = index
        if kept_tokens >= keep_recent_tokens:
            break
    # Move the cut back to a user message so tool calls stay with their results.
    while cut > 0 and not isinstance(messages[cut], HumanMessage):
        cut -= 1
    if cut == 0:
        # Fall forward: summarise everything before the most recent user message.
        human_indexes = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
        if len(human_indexes) < 2:
            return None
        cut = human_indexes[-1]
    return CompactionPlan(messages[:cut], entries[cut]["id"], previous, tokens_before)


def summarize(
    model: BaseChatModel,
    messages: list[BaseMessage],
    previous_summary: str | None = None,
    instructions: str | None = None,
    on_response: Callable[[BaseMessage], None] | None = None,
) -> str:
    """Ask the model for a summary. ``on_response`` sees the raw reply (for token usage)."""
    prompt = f"<conversation>\n{serialize_conversation(messages)}\n</conversation>\n\n"
    if previous_summary:
        prompt += f"<previous-summary>\n{previous_summary}\n</previous-summary>\n\n"
    prompt += UPDATE_PROMPT if previous_summary else SUMMARY_PROMPT
    if instructions:
        prompt += f"\n\nAdditional focus: {instructions}"
    response = model.invoke([SystemMessage(content=SUMMARY_SYSTEM), HumanMessage(content=prompt)])
    if on_response is not None:
        on_response(response)
    summary = text_of(response).strip()
    if not summary:
        raise RuntimeError("Compaction failed: the model returned an empty summary.")
    return summary
