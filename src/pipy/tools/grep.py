"""``grep``: search file contents for a regex or literal (Pi's grep tool)."""

from __future__ import annotations

import fnmatch
import re

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from pipy.core.approval import is_secret_path
from pipy.tools.base import ToolContext, ToolDefinition
from pipy.tools.paths import ToolError, display_path, is_binary, resolve_path
from pipy.tools.truncate import DEFAULT_MAX_BYTES, format_size, truncate_line
from pipy.tools.walk import walk_files

DEFAULT_LIMIT = 100
MAX_FILE_BYTES = 2 * 1024 * 1024


class GrepInput(BaseModel):
    pattern: str = Field(description="Search pattern (regex or literal string)")
    path: str | None = Field(default=None, description="Directory or file to search (default: current directory)")
    glob: str | None = Field(
        default=None, description="Filter files by glob pattern, e.g. '*.py' or 'src/**/*.ts'"
    )
    ignoreCase: bool | None = Field(default=None, description="Case-insensitive search (default: false)")  # noqa: N815
    literal: bool | None = Field(
        default=None, description="Treat pattern as literal string instead of regex (default: false)"
    )
    context: int | None = Field(
        default=None, description="Number of lines to show before and after each match (default: 0)"
    )
    limit: int | None = Field(default=None, description="Maximum number of matches to return (default: 100)")


def grep_files(
    ctx: ToolContext,
    pattern: str,
    path: str | None = None,
    glob: str | None = None,
    ignoreCase: bool | None = None,  # noqa: N803
    literal: bool | None = None,
    context: int | None = None,
    limit: int | None = None,
) -> str:
    root = resolve_path(path or ".", ctx.cwd, restrict=ctx.restrict_to_workspace)
    if not root.exists():
        raise ToolError(f"Path not found: {path}")
    flags = re.IGNORECASE if ignoreCase else 0
    try:
        regex = re.compile(re.escape(pattern) if literal else pattern, flags)
    except re.error as error:
        raise ToolError(f"Invalid regex: {error}. Set literal=true to search for plain text.") from error

    max_matches = max(1, int(limit or DEFAULT_LIMIT))
    ctx_lines = max(0, int(context or 0))
    base = root if root.is_dir() else root.parent
    out: list[str] = []
    size = 0
    matches = 0
    notices: list[str] = []

    skipped_secrets = 0
    for file in walk_files(root):
        rel = file.relative_to(base).as_posix()
        if root.is_dir() and is_secret_path(rel):
            # Searching a folder never prints .env files or keys; grep such a file by name to see it
            # (which asks the user first).
            skipped_secrets += 1
            continue
        if glob and not (fnmatch.fnmatch(rel, glob) or fnmatch.fnmatch(file.name, glob)):
            continue
        try:
            if file.stat().st_size > MAX_FILE_BYTES:
                continue
            data = file.read_bytes()
        except OSError:
            continue
        if is_binary(data):
            continue
        lines = data.decode("utf-8", errors="replace").splitlines()
        shown = display_path(file, ctx.cwd)
        last_printed = -1
        for index, line in enumerate(lines):
            if not regex.search(line):
                continue
            matches += 1
            lo, hi = max(0, index - ctx_lines), min(len(lines), index + ctx_lines + 1)
            if ctx_lines and last_printed >= 0 and lo > last_printed + 1:
                out.append("--")
            for j in range(max(lo, last_printed + 1), hi):
                sep = ":" if j == index else "-"
                entry = f"{shown}{sep}{j + 1}{sep} {truncate_line(lines[j])}"
                size += len(entry.encode("utf-8")) + 1
                if size > DEFAULT_MAX_BYTES:
                    notices.append(f"{format_size(DEFAULT_MAX_BYTES)} limit reached")
                    break
                out.append(entry)
            last_printed = hi - 1
            if notices or matches >= max_matches:
                break
        if notices:
            break
        if matches >= max_matches:
            notices.append(f"{max_matches} match limit reached. Refine the pattern or raise limit")
            break

    note = ""
    if skipped_secrets:
        note = f"\n\n[Skipped {skipped_secrets} file(s) that usually hold secrets, such as .env]"
    if not out:
        return "No matches found." + note
    text = "\n".join(out)
    if notices:
        text += "\n\n[" + "; ".join(notices) + "]"
    return text + note


def create_grep_tool(ctx: ToolContext) -> ToolDefinition:
    tool = StructuredTool.from_function(
        func=lambda **kwargs: grep_files(ctx, **kwargs),
        name="grep",
        description=(
            "Search file contents for a pattern. Returns matching lines with file paths and line "
            f"numbers. Respects .gitignore. Output is truncated to {DEFAULT_LIMIT} matches or "
            f"{DEFAULT_MAX_BYTES // 1024}KB (whichever is hit first). Long lines are truncated."
        ),
        args_schema=GrepInput,
    )
    return ToolDefinition(tool, "Search file contents for patterns (respects .gitignore)")
