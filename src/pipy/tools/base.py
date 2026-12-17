"""Tool definition: a LangChain tool plus the system-prompt metadata Pi attaches."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.tools import BaseTool


@dataclass(frozen=True)
class ToolContext:
    """Runtime context shared by tools of one agent session."""

    cwd: Path
    restrict_to_workspace: bool = False
    shell_path: str | None = None
    bash_timeout_default: float | None = None


@dataclass(frozen=True)
class ToolDefinition:
    tool: BaseTool
    snippet: str
    guidelines: tuple[str, ...] = field(default_factory=tuple)

    @property
    def name(self) -> str:
        return self.tool.name
