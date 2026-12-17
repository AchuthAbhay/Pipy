"""``read``: read a text file, with offset/limit paging (Pi's read tool)."""

from __future__ import annotations

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from pipy.tools.base import ToolContext, ToolDefinition
from pipy.tools.paths import ToolError, display_path, is_binary, resolve_path
from pipy.tools.truncate import DEFAULT_MAX_BYTES, DEFAULT_MAX_LINES, format_size, truncate_head

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}


class ReadInput(BaseModel):
    path: str = Field(description="Path to the file to read (relative or absolute)")
    offset: int | None = Field(default=None, description="Line number to start reading from (1-indexed)")
    limit: int | None = Field(default=None, description="Maximum number of lines to read")


def read_file(ctx: ToolContext, path: str, offset: int | None = None, limit: int | None = None) -> str:
    target = resolve_path(path, ctx.cwd, restrict=ctx.restrict_to_workspace)
    shown = display_path(target, ctx.cwd)
    if not target.exists():
        raise ToolError(f"File not found: {shown}")
    if target.is_dir():
        raise ToolError(f"{shown} is a directory. Use ls to list it.")
    if target.suffix.lower() in IMAGE_SUFFIXES:
        return f"[{shown} is an image ({format_size(target.stat().st_size)}). Image input is not supported yet.]"

    data = target.read_bytes()
    if is_binary(data):
        raise ToolError(f"{shown} looks like a binary file ({format_size(len(data))}).")
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n")
    if text.startswith("﻿"):
        text = text[1:]

    lines = text.split("\n")
    total = len(lines)
    start = max(1, offset or 1)
    if start > total:
        raise ToolError(f"Offset {start} is beyond end of file ({total} lines).")
    selected = lines[start - 1 :]
    user_limited = False
    if limit is not None and limit > 0 and limit < len(selected):
        selected = selected[:limit]
        user_limited = True

    first_line = selected[0] if selected else ""
    if len(first_line.encode("utf-8")) > DEFAULT_MAX_BYTES:
        return (
            f"[Line {start} is {format_size(len(first_line.encode()))}, exceeds "
            f"{format_size(DEFAULT_MAX_BYTES)} limit. Use bash: sed -n '{start}p' {shown} "
            f"| head -c {DEFAULT_MAX_BYTES}]"
        )

    result = truncate_head("\n".join(selected))
    output = result.content
    end = start + result.output_lines - 1
    if result.truncated:
        reason = (
            f"{DEFAULT_MAX_LINES} line limit" if result.truncated_by == "lines"
            else f"{format_size(DEFAULT_MAX_BYTES)} limit"
        )
        output += (
            f"\n\n[Showing lines {start}-{end} of {total} ({reason}). "
            f"Use offset={end + 1} to continue.]"
        )
    elif user_limited and end < total:
        output += f"\n\n[{total - end} more lines in file. Use offset={end + 1} to continue.]"
    return output


def create_read_tool(ctx: ToolContext) -> ToolDefinition:
    tool = StructuredTool.from_function(
        func=lambda path, offset=None, limit=None: read_file(ctx, path, offset, limit),
        name="read",
        description=(
            "Read the contents of a file. For text files, output is truncated to "
            f"{DEFAULT_MAX_LINES} lines or {DEFAULT_MAX_BYTES // 1024}KB (whichever is hit first). "
            "Use offset/limit for large files. When you need the full file, continue with offset "
            "until complete."
        ),
        args_schema=ReadInput,
    )
    return ToolDefinition(tool, "Read file contents", ("Use read to examine files instead of cat or sed.",))
