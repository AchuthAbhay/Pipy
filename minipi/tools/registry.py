from langchain_core.tools import StructuredTool

from minipi.tools.filesystem import list_files


def _run_list_files(path: str = ".") -> str:
    print("\n[Tool Call] list_files")
    print(f"[Arguments] {{'path': {path!r}}}")

    result = list_files(path)
    print(f"[Tool Result]\n{result}")
    return result


LANGCHAIN_TOOLS = [
    StructuredTool.from_function(
        func=_run_list_files,
        name="list_files",
        description=(
            "List files and directories in one directory within the current "
            "workspace. Use '.' to inspect the workspace root."
        ),
    )
]

TOOL_FUNCTIONS = {"list_files": list_files}


def execute_tool(name: str, arguments: dict) -> str:
    """Validate and execute a registered workspace tool."""
    tool_function = TOOL_FUNCTIONS.get(name)
    if tool_function is None:
        return f"Error: Unknown tool '{name}'."

    if not isinstance(arguments, dict):
        return "Error: Invalid arguments supplied to the tool."

    unexpected = set(arguments) - {"path"}
    if unexpected:
        return (
            "Error: Invalid arguments supplied to the tool: "
            + ", ".join(sorted(unexpected))
        )

    path = arguments.get("path", ".")
    if not isinstance(path, str):
        return "Error: Invalid argument 'path'; expected a string."

    try:
        return tool_function(path=path)
    except Exception as error:
        return f"Tool execution failed: {error}"
