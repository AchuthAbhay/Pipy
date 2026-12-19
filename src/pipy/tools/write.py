"""``write``: create or overwrite a file (Pi's write tool)."""

from __future__ import annotations

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from pipy.tools.base import ToolContext, ToolDefinition
from pipy.tools.paths import ToolError, display_path, resolve_path


class WriteInput(BaseModel):
    path: str = Field(description="Path to the file to write (relative or absolute)")
    content: str = Field(description="Content to write to the file")


def write_file(ctx: ToolContext, path: str, content: str) -> str:
    target = resolve_path(path, ctx.cwd, restrict=ctx.restrict_to_workspace)
    if target.is_dir():
        raise ToolError(f"{display_path(target, ctx.cwd)} is a directory.")
    if ctx.before_write:
        ctx.before_write(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    existed = target.exists()
    with target.open("w", encoding="utf-8", newline="") as handle:
        handle.write(content)
    verb = "Overwrote" if existed else "Created"
    size = len(content.encode("utf-8"))
    return f"{verb} {display_path(target, ctx.cwd)} ({size} bytes)."


def create_write_tool(ctx: ToolContext) -> ToolDefinition:
    tool = StructuredTool.from_function(
        func=lambda path, content: write_file(ctx, path, content),
        name="write",
        description=(
            "Write content to a file. Creates the file if it doesn't exist, overwrites if it "
            "does. Automatically creates parent directories."
        ),
        args_schema=WriteInput,
    )
    return ToolDefinition(
        tool, "Create or overwrite files", ("Use write only for new files or complete rewrites.",)
    )
