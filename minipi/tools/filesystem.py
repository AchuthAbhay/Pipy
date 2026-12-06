
from pathlib import Path

from minipi.config import WORKSPACE_ROOT


EXCLUDED_DIRECTORIES = {
    ".git",
    ".venv",
    "__pycache__",
    "node_modules",
}


def list_files(path: str = ".") -> str:
    """
    List files and directories in the workspace.

    This tool only lists one directory level.
    It does not recursively inspect subdirectories.
    """

    target_path = (WORKSPACE_ROOT / path).resolve()

    # Restrict access to the configured workspace.
    try:
        target_path.relative_to(WORKSPACE_ROOT)
    except ValueError:
        return "Error: Access outside the workspace is not allowed."

    if not target_path.exists():
        return f"Error: Path does not exist: {path}"

    if not target_path.is_dir():
        return f"Error: Not a directory: {path}"

    try:
        entries = []

        for item in sorted(target_path.iterdir()):
            if item.name in EXCLUDED_DIRECTORIES:
                continue

            if item.is_dir():
                entries.append(f"[DIR]  {item.name}")
            else:
                entries.append(f"[FILE] {item.name}")

        if not entries:
            return "The directory is empty."

        return "\n".join(entries[:100])

    except PermissionError:
        return "Error: Permission denied."
