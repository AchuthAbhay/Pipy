"""Minimal ``.env`` loader, so API keys need not be set in the shell.

Files read, highest priority first:

1. variables already set in the environment (never overwritten);
2. ``<cwd>/.env``, only if the folder is trusted (see :mod:`pipy.core.trust`);
3. ``~/.pipy/agent/.env`` (global, for keys used in every project).

Supported syntax: ``KEY=value``, ``export KEY=value``, ``#`` comments, blank lines, single or
double quotes (double quotes understand ``\\n``, ``\\t``, ``\\"`` and ``\\\\``), and inline
``# comments`` after unquoted values.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from pipy.config import agent_dir

_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}


def _unquote(raw: str) -> str:
    if len(raw) >= 2 and raw[0] == raw[-1] == "'":
        return raw[1:-1]
    if len(raw) >= 2 and raw[0] == raw[-1] == '"':
        return re.sub(r"\\(.)", lambda m: _ESCAPES.get(m.group(1), m.group(0)), raw[1:-1])
    # Unquoted: drop an inline comment (a # preceded by whitespace).
    return re.split(r"\s+#", raw, maxsplit=1)[0].strip()


def parse_dotenv(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = _LINE.match(line)
        if match:
            values[match.group(1)] = _unquote(match.group(2))
    return values


def dotenv_paths(cwd: Path, *, project: bool = True) -> list[Path]:
    """Highest priority first."""
    return [cwd / ".env", agent_dir() / ".env"] if project else [agent_dir() / ".env"]


def load_dotenv(cwd: Path, *, project: bool = True) -> list[Path]:
    """Load ``.env`` files into ``os.environ`` without overriding existing variables.

    ``project=False`` skips ``<cwd>/.env`` (an untrusted folder). Returns the files that were read.
    """
    loaded: list[Path] = []
    for path in dotenv_paths(cwd, project=project):
        if not path.is_file():
            continue
        try:
            values = parse_dotenv(path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError):
            continue
        for key, value in values.items():
            if key not in os.environ:
                os.environ[key] = value
        loaded.append(path)
    return loaded
