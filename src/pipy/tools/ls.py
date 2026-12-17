"""``ls``: list one directory (Pi's ls tool)."""

from __future__ import annotations

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from pipy.tools.base import ToolContext, ToolDefinition
from pipy.tools.paths import ToolError, display_path, resolve_path
from pipy.tools.truncate import DEFAULT_MAX_BYTES, format_size

DEFAULT_LIMIT = 500


class LsInput(BaseModel):
    path: str | None = Field(default=None, description="Directory to list (default: current directory)")
    limit: int | None = Field(default=None, description="Maximum number of entries to return (default: 500)")


def list_directory(ctx: ToolContext, path: str | None = None, limit: int | None = None) -> str:
    target = resolve_path(path or ".", ctx.cwd, restrict=ctx.restrict_to_workspace)
    if not target.exists():
        raise ToolError(f"Path not found: {path}")
    if not target.is_dir():
        raise ToolError(f"Not a directory: {display_path(target, ctx.cwd)}")
    try:
        children = sorted(target.iterdir(), key=lambda p: p.name.casefold())
    except PermissionError as error:
        raise ToolError(f"Permission denied: {display_path(target, ctx.cwd)}") from error
    if not children:
        return "(empty directory)"
    max_entries = max(1, int(limit or DEFAULT_LIMIT))
    lines: list[str] = []
    size = 0
    notice = ""
    for child in children:
        name = child.name + ("/" if child.is_dir() else "")
        size += len(name.encode("utf-8")) + 1
        if size > DEFAULT_MAX_BYTES:
            notice = f"{format_size(DEFAULT_MAX_BYTES)} limit reached"
            break
        lines.append(name)
        if len(lines) >= max_entries and len(children) > max_entries:
            notice = f"{max_entries} entry limit reached, {len(children)} entries total"
            break
    text = "\n".join(lines)
    return f"{text}\n\n[{notice}]" if notice else text


def create_ls_tool(ctx: ToolContext) -> ToolDefinition:
    tool = StructuredTool.from_function(
        func=lambda path=None, limit=None: list_directory(ctx, path, limit),
        name="ls",
        description=(
            "List directory contents. Returns entries sorted alphabetically, with '/' suffix for "
            f"directories. Includes dotfiles. Output is truncated to {DEFAULT_LIMIT} entries or "
            f"{DEFAULT_MAX_BYTES // 1024}KB (whichever is hit first)."
        ),
        args_schema=LsInput,
    )
    return ToolDefinition(tool, "List directory contents")
