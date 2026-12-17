"""``find``: find files by glob pattern (Pi's find tool)."""

from __future__ import annotations

import fnmatch

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from pipy.tools.base import ToolContext, ToolDefinition
from pipy.tools.paths import ToolError, resolve_path
from pipy.tools.truncate import DEFAULT_MAX_BYTES, format_size
from pipy.tools.walk import walk_files

DEFAULT_LIMIT = 1000


class FindInput(BaseModel):
    pattern: str = Field(
        description="Glob pattern to match files, e.g. '*.py', '**/*.json', or 'src/**/test_*.py'"
    )
    path: str | None = Field(default=None, description="Directory to search in (default: current directory)")
    limit: int | None = Field(default=None, description="Maximum number of results (default: 1000)")


def glob_match(rel: str, pattern: str) -> bool:
    """Match a POSIX relative path; patterns without '/' match the file name at any depth."""
    if "/" not in pattern:
        return fnmatch.fnmatch(rel.rsplit("/", 1)[-1], pattern)
    if fnmatch.fnmatch(rel, pattern):
        return True
    # Let '**/' also match zero directories, as in most glob implementations.
    return pattern.startswith("**/") and fnmatch.fnmatch(rel, pattern[3:])


def find_files(ctx: ToolContext, pattern: str, path: str | None = None, limit: int | None = None) -> str:
    root = resolve_path(path or ".", ctx.cwd, restrict=ctx.restrict_to_workspace)
    if not root.is_dir():
        raise ToolError(f"Not a directory: {path}")
    max_results = max(1, int(limit or DEFAULT_LIMIT))
    results: list[str] = []
    size = 0
    notice = ""
    for file in walk_files(root):
        rel = file.relative_to(root).as_posix()
        if not glob_match(rel, pattern):
            continue
        size += len(rel.encode("utf-8")) + 1
        if size > DEFAULT_MAX_BYTES:
            notice = f"{format_size(DEFAULT_MAX_BYTES)} limit reached"
            break
        results.append(rel)
        if len(results) >= max_results:
            notice = f"{max_results} result limit reached"
            break
    if not results:
        return "No files found matching pattern."
    text = "\n".join(results)
    return f"{text}\n\n[{notice}]" if notice else text


def create_find_tool(ctx: ToolContext) -> ToolDefinition:
    tool = StructuredTool.from_function(
        func=lambda pattern, path=None, limit=None: find_files(ctx, pattern, path, limit),
        name="find",
        description=(
            "Search for files by glob pattern. Returns matching file paths relative to the search "
            f"directory. Respects .gitignore. Output is truncated to {DEFAULT_LIMIT} results or "
            f"{DEFAULT_MAX_BYTES // 1024}KB (whichever is hit first)."
        ),
        args_schema=FindInput,
    )
    return ToolDefinition(tool, "Find files by glob pattern (respects .gitignore)")
