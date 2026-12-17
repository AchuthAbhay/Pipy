"""Output truncation shared by all tools (same limits as Pi)."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_MAX_LINES = 2000
DEFAULT_MAX_BYTES = 50 * 1024
GREP_MAX_LINE_LENGTH = 500


def format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes}B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f}KB"
    return f"{num_bytes / (1024 * 1024):.1f}MB"


@dataclass(frozen=True)
class TruncationResult:
    content: str
    truncated: bool
    total_lines: int
    output_lines: int
    truncated_by: str | None  # "lines" | "bytes" | None


def _byte_len(text: str) -> int:
    return len(text.encode("utf-8"))


def truncate_head(
    text: str, max_lines: int = DEFAULT_MAX_LINES, max_bytes: int = DEFAULT_MAX_BYTES
) -> TruncationResult:
    """Keep the first lines of ``text`` (used for file reads and listings)."""
    lines = text.split("\n")
    kept: list[str] = []
    size = 0
    truncated_by: str | None = None
    for index, line in enumerate(lines):
        if index >= max_lines:
            truncated_by = "lines"
            break
        line_size = _byte_len(line) + (1 if kept else 0)
        if size + line_size > max_bytes:
            truncated_by = "bytes"
            break
        kept.append(line)
        size += line_size
    return TruncationResult("\n".join(kept), truncated_by is not None, len(lines), len(kept), truncated_by)


def truncate_tail(
    text: str, max_lines: int = DEFAULT_MAX_LINES, max_bytes: int = DEFAULT_MAX_BYTES
) -> TruncationResult:
    """Keep the last lines of ``text`` (used for command output)."""
    lines = text.split("\n")
    kept: list[str] = []
    size = 0
    truncated_by: str | None = None
    for count, line in enumerate(reversed(lines)):
        if count >= max_lines:
            truncated_by = "lines"
            break
        line_size = _byte_len(line) + (1 if kept else 0)
        if size + line_size > max_bytes:
            truncated_by = "bytes"
            break
        kept.append(line)
        size += line_size
    kept.reverse()
    return TruncationResult("\n".join(kept), truncated_by is not None, len(lines), len(kept), truncated_by)


def truncate_line(line: str, max_chars: int = GREP_MAX_LINE_LENGTH) -> str:
    if len(line) <= max_chars:
        return line
    return line[:max_chars] + "... [truncated]"
