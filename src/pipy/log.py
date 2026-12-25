"""Logging for pipy: a readable, coloured log in the terminal plus a detailed log file.

* Terminal (stderr): one line per step at INFO: runs, turns, tool calls, model changes,
  web requests that change something, with timings. Errors show a short message there.
* File (``~/.pipy/agent/logs/pipy.log``, rotated at 2 MB, 3 kept): everything at DEBUG,
  including full tracebacks, so an error seen in the terminal can be looked up afterwards.

Default terminal level depends on the UI: INFO for ``--ui web`` (the terminal is otherwise idle),
WARNING for the REPL and print modes (the terminal shows the chat), none for the TUI (it owns the
screen). Override with ``--log-level`` or ``PIPY_LOG_LEVEL``.

API keys are never logged; prompts are logged as short previews only.
"""

from __future__ import annotations

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from pipy.config import agent_dir

ROOT = "pipy"
LEVELS = ("debug", "info", "warning", "error")
_NOISY = ("httpx", "httpcore", "openai", "anthropic", "urllib3", "langchain", "langsmith", "ollama", "google_genai")
_INSTALLED = "_pipy_handler"


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"{ROOT}.{name}")


def default_log_file() -> Path:
    return agent_dir() / "logs" / "pipy.log"


def preview(text: str, limit: int = 80) -> str:
    """One-line, shortened text for log messages."""
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def describe_tool(name: str, args: dict[str, Any]) -> str:
    """Short label for a tool call, e.g. ``bash: python check.py`` or ``edit calc.py``."""
    if name == "bash":
        return f"bash: {preview(args.get('command', ''), 70)}"
    target = args.get("path") or args.get("pattern") or ""
    return f"{name} {preview(str(target), 70)}".rstrip()


def log_exception(logger: logging.Logger, message: str, *args: Any) -> None:
    """ERROR line for the terminal; the traceback goes to DEBUG.

    DEBUG reaches the log file, and the terminal too with ``--log-level debug``.
    """
    files = [h.baseFilename for h in logging.getLogger(ROOT).handlers if isinstance(h, RotatingFileHandler)]
    hint = f"  (traceback in {files[0]})" if files else ""
    logger.error(message + hint, *args)
    logger.debug("Traceback for the error above:", exc_info=True)


def setup_logging(console_level: str | None, *, log_file: Path | None = None, file_logging: bool = True) -> Path | None:
    """Install pipy's handlers (replacing any from an earlier call). Returns the log file path, if any."""
    root = logging.getLogger(ROOT)
    for handler in list(root.handlers):
        if getattr(handler, _INSTALLED, False):
            root.removeHandler(handler)
            handler.close()
    root.setLevel(logging.DEBUG)
    root.propagate = False

    level_name = (console_level or os.environ.get("PIPY_LOG_LEVEL") or "").lower()
    if level_name and level_name not in ("off", "none"):
        if level_name not in LEVELS:
            raise ValueError(f"Unknown log level {level_name!r}. Choose one of: {', '.join(LEVELS)}, off")
        level = getattr(logging, level_name.upper())
        root.addHandler(_console_handler(level))
        # Library logs (HTTP requests etc.) only when debugging.
        for name in _NOISY:
            logging.getLogger(name).setLevel(logging.DEBUG if level <= logging.DEBUG else logging.WARNING)

    path: Path | None = None
    if file_logging:
        path = log_file or default_log_file()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            handler = RotatingFileHandler(path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        except OSError as error:
            print(f"pipy: cannot write log file {path}: {error}", file=sys.stderr)
            return None
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
        setattr(handler, _INSTALLED, True)
        root.addHandler(handler)
    return path


def _console_handler(level: int) -> logging.Handler:
    handler: logging.Handler
    try:
        from rich.console import Console
        from rich.logging import RichHandler

        handler = RichHandler(
            console=Console(stderr=True),
            show_path=False,
            markup=False,
            rich_tracebacks=True,
            tracebacks_show_locals=False,
            log_time_format="%H:%M:%S",
            omit_repeated_times=False,
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
    except ImportError:  # pragma: no cover - rich is a dependency, but stay safe
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S"))
    handler.setLevel(level)
    setattr(handler, _INSTALLED, True)
    return handler
