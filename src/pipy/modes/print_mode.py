"""Non-interactive modes: ``-p`` prints the final answer, ``--mode json`` prints events as JSONL."""

from __future__ import annotations

import json
import sys
from typing import TextIO

from pipy.core.events import AgentEnd, AssistantMessage, TextDelta, event_to_json
from pipy.core.messages import text_of
from pipy.core.runtime import AgentSession


def run_print(session: AgentSession, prompts: list[str], *, stream: bool = True, out: TextIO | None = None) -> int:
    """Run each prompt in order; print the final assistant text. Returns an exit code."""
    out = out or sys.stdout
    code = 0
    for prompt in prompts:
        last_text = ""
        streamed = False
        for event in session.prompt(session.expand_input(prompt)):
            if isinstance(event, TextDelta) and stream:
                out.write(event.text)
                out.flush()
                streamed = True
            elif isinstance(event, AssistantMessage):
                last_text = text_of(event.message)
                if streamed and event.message.tool_calls:
                    out.write("\n")
            elif isinstance(event, AgentEnd) and event.reason in ("error", "aborted"):
                sys.stderr.write(f"pipy: {event.error or event.reason}\n")
                code = 1
        if not stream and last_text:
            out.write(last_text)
        out.write("\n")
    return code


def run_json(session: AgentSession, prompts: list[str], out: TextIO | None = None) -> int:
    out = out or sys.stdout
    code = 0
    out.write(json.dumps({"type": "session", "id": session.session.session_id, "model": session.model_label}) + "\n")
    for prompt in prompts:
        for event in session.prompt(session.expand_input(prompt)):
            out.write(json.dumps(event_to_json(event), default=str) + "\n")
            out.flush()
            if isinstance(event, AgentEnd) and event.reason in ("error", "aborted"):
                code = 1
    return code
