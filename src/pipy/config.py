"""Application-wide paths and constants.

Mirrors Pi's layout: a global agent directory (``~/.pi/agent`` in Pi,
``~/.pipy/agent`` here) and a per-project ``.pipy`` directory.
"""

from __future__ import annotations

import os
from pathlib import Path

APP_NAME = "pipy"
CONFIG_DIR_NAME = ".pipy"
ENV_AGENT_DIR = "PIPY_AGENT_DIR"

# Context files discovered from the working directory up to the filesystem root,
# in priority order within one directory (first match wins), as in Pi.
CONTEXT_FILE_NAMES = ("AGENTS.override.md", "AGENTS.md", "AGENTS.MD", "CLAUDE.md", "CLAUDE.MD")

DEFAULT_TOOLS = ("read", "bash", "edit", "write")
ALL_TOOLS = ("read", "bash", "edit", "write", "grep", "find", "ls")


def agent_dir() -> Path:
    """Global configuration directory (settings, sessions, skills, prompts)."""
    override = os.environ.get(ENV_AGENT_DIR)
    if override:
        return Path(override).expanduser()
    return Path.home() / CONFIG_DIR_NAME / "agent"


def project_dir(cwd: Path) -> Path:
    """Project-local configuration directory."""
    return cwd / CONFIG_DIR_NAME


def sessions_dir() -> Path:
    return agent_dir() / "sessions"
