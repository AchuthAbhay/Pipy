"""Path resolution for tools.

Like Pi, tools accept relative paths (resolved against the working directory),
absolute paths and ``~``. Unlike Pi, an optional workspace restriction (kept
from minipi) rejects paths that escape the working directory.
"""

from __future__ import annotations

from pathlib import Path

# Directories skipped by recursive tools (grep/find) when no .gitignore says otherwise.
IGNORED_DIRS = frozenset(
    {".git", ".hg", ".svn", ".venv", "venv", "__pycache__", "node_modules", ".mypy_cache",
     ".pytest_cache", ".ruff_cache", ".tox", "dist", "build"}
)


class ToolError(Exception):
    """Raised by a tool for an expected failure; the message goes back to the model."""


def resolve_path(path: str, cwd: Path, *, restrict: bool = False) -> Path:
    if not isinstance(path, str) or not path.strip():
        raise ToolError("Path must be a non-empty string.")
    candidate = Path(path.strip()).expanduser()
    if not candidate.is_absolute():
        candidate = cwd / candidate
    try:
        resolved = candidate.resolve()
    except (OSError, RuntimeError) as error:
        raise ToolError(f"Could not resolve path {path!r}: {error}") from error
    if restrict:
        try:
            resolved.relative_to(cwd.resolve())
        except ValueError as error:
            raise ToolError(f"Path {path!r} is outside the workspace {cwd}.") from error
    return resolved


def display_path(path: Path, cwd: Path) -> str:
    """Workspace-relative path with forward slashes when possible."""
    try:
        return path.relative_to(cwd.resolve()).as_posix() or "."
    except ValueError:
        return path.as_posix()


def is_binary(data: bytes) -> bool:
    return b"\x00" in data[:8192]
