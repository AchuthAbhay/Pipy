"""Short human-readable summaries of tool calls, shared by the REPL and TUI."""

from __future__ import annotations

from typing import Any

from pipy.core.events import ToolEnd
from pipy.core.messages import text_of


def describe_call(name: str, args: dict[str, Any]) -> str:
    if name == "bash":
        return f"$ {args.get('command', '')}"
    if name == "read":
        extra = ""
        if args.get("offset") or args.get("limit"):
            extra = f" [{args.get('offset') or 1}:{args.get('limit') or ''}]"
        return f"read {args.get('path', '')}{extra}"
    if name == "edit":
        count = len(args.get("edits") or []) + (1 if args.get("oldText") is not None else 0)
        return f"edit {args.get('path', '')} ({count} change{'s' if count != 1 else ''})"
    if name == "write":
        lines = str(args.get("content", "")).count("\n") + 1
        return f"write {args.get('path', '')} ({lines} lines)"
    if name == "grep":
        return f"grep {args.get('pattern', '')!r} in {args.get('path') or '.'}"
    if name == "find":
        return f"find {args.get('pattern', '')} in {args.get('path') or '.'}"
    if name == "ls":
        return f"ls {args.get('path') or '.'}"
    return f"{name} {args}"


def preview_result(event: ToolEnd, max_lines: int = 8) -> str:
    lines = text_of(event.result).splitlines()
    if len(lines) <= max_lines:
        return "\n".join(lines)
    return "\n".join(lines[:max_lines]) + f"\n... ({len(lines) - max_lines} more lines)"
