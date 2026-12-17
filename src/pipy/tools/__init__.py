"""Built-in tools, ported from Pi: read, write, edit, bash, grep, find, ls."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from pipy.tools.base import ToolContext, ToolDefinition
from pipy.tools.bash import create_bash_tool
from pipy.tools.edit import create_edit_tool
from pipy.tools.find import create_find_tool
from pipy.tools.grep import create_grep_tool
from pipy.tools.ls import create_ls_tool
from pipy.tools.paths import ToolError
from pipy.tools.read import create_read_tool
from pipy.tools.write import create_write_tool

TOOL_FACTORIES: dict[str, Callable[[ToolContext], ToolDefinition]] = {
    "read": create_read_tool,
    "bash": create_bash_tool,
    "edit": create_edit_tool,
    "write": create_write_tool,
    "grep": create_grep_tool,
    "find": create_find_tool,
    "ls": create_ls_tool,
}


def create_tools(names: Iterable[str], ctx: ToolContext) -> list[ToolDefinition]:
    """Instantiate the named tools, in the order given. Unknown names raise ValueError."""
    tools: list[ToolDefinition] = []
    for name in names:
        factory = TOOL_FACTORIES.get(name)
        if factory is None:
            known = ", ".join(TOOL_FACTORIES)
            raise ValueError(f"Unknown tool {name!r}. Available tools: {known}")
        tools.append(factory(ctx))
    return tools


__all__ = ["TOOL_FACTORIES", "ToolContext", "ToolDefinition", "ToolError", "create_tools"]
