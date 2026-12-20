"""Command-line entry point: ``pipy [options] [@files...] [messages...]``.

Mirrors Pi's CLI: interactive by default, ``-p`` for print mode, ``--mode json``
for an event stream, ``-c``/``-r``/``--session`` to continue, resume or open a session.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from pipy import __version__
from pipy.config import ALL_TOOLS
from pipy.core import trust
from pipy.core.dotenv import load_dotenv
from pipy.core.models import PROVIDERS, ModelConfigError, parse_model_ref
from pipy.core.runtime import AgentSession
from pipy.core.sandbox import SandboxError
from pipy.core.session import SessionManager, list_sessions
from pipy.core.settings import Settings, apply_tool_selection, load_settings
from pipy.log import get_logger, setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pipy", description="A minimal coding agent (Python port of Pi).")
    parser.add_argument("messages", nargs="*", help="Messages to send. Arguments starting with @ attach files.")
    parser.add_argument("-p", "--print", action="store_true", help="Run the messages, print the answer, exit")
    parser.add_argument("--mode", choices=["text", "json"], default="text", help="Output mode for -p (default: text)")
    parser.add_argument(
        "--ui", choices=["repl", "tui", "web"], default="repl", help="Interactive interface (default: repl)"
    )
    parser.add_argument(
        "--launcher", action=argparse.BooleanOptionalAction, default=None,
        help="Show the provider/model picker at start (default: when no model or session is given)",
    )
    parser.add_argument("--port", type=int, help="Port for --ui web (default: 8765, or a free one)")
    parser.add_argument("--no-browser", action="store_true", help="With --ui web, do not open a browser")
    parser.add_argument(
        "--log-level",
        choices=["debug", "info", "warning", "error", "off"],
        help="Terminal log detail (default: info for --ui web, warning otherwise; env PIPY_LOG_LEVEL)",
    )
    parser.add_argument("--log-file", type=Path, help="Log file (default: ~/.pipy/agent/logs/pipy.log)")
    parser.add_argument("--no-log-file", action="store_true", help="Do not write a log file")
    parser.add_argument(
        "-c", "--continue", dest="continue_", action="store_true", help="Continue the most recent session"
    )
    parser.add_argument("-r", "--resume", action="store_true", help="Pick a session to resume")
    parser.add_argument("--session", type=Path, help="Open a specific session file")
    parser.add_argument("--no-session", action="store_true", help="Do not save the session")
    parser.add_argument(
        "--provider", help=f"Model provider: {', '.join(PROVIDERS)}, or one defined in settings.json"
    )
    parser.add_argument("--model", help="Model id, optionally provider/model")
    parser.add_argument(
        "--base-url", help="Base URL for the ollama, openai or anthropic provider (presets have their own)"
    )
    parser.add_argument(
        "--tools", help=f"Comma-separated tools; +name adds, -name removes. Available: {','.join(ALL_TOOLS)}"
    )
    parser.add_argument("--no-tools", action="store_true", help="Disable all built-in tools")
    parser.add_argument("--system-prompt", help="Replace the default system prompt (text or path to a file)")
    parser.add_argument("--append-system-prompt", help="Append text (or a file's contents) to the system prompt")
    parser.add_argument(
        "--confirm", choices=["risky", "all", "off"],
        help="Ask before risky actions (default: deleting, git push, uploads, secret files...), "
             "before every shell command (all), or never (off)",
    )
    parser.add_argument(
        "--trust", action="store_true",
        help="Use this folder's AGENTS.md, .pipy/settings.json, .env, skills and prompts for this run "
             "without asking (to trust it for good, answer the start-up question or use /trust)",
    )
    parser.add_argument(
        "--sandbox", action=argparse.BooleanOptionalAction, default=None,
        help="Run shell commands in a Docker container that sees only this folder, with no network "
             "(--no-sandbox: run them on this computer). Default: the sandbox setting, off",
    )
    parser.add_argument("--max-turns", type=int, help="Maximum model turns per prompt")
    parser.add_argument("--version", action="version", version=f"pipy {__version__}")
    return parser


def _text_or_file(value: str | None) -> str | None:
    if value and len(value) < 4096:
        path = Path(value).expanduser()
        if path.is_file():
            return path.read_text(encoding="utf-8")
    return value


def apply_cli_overrides(settings: Settings, args: argparse.Namespace) -> None:
    if args.provider:
        settings.provider = args.provider
    if args.model:
        settings.provider, settings.model = parse_model_ref(args.model, settings.provider, settings)
    if args.base_url:
        settings.base_url = args.base_url
    if args.no_tools:
        settings.default_tools = []
    elif args.tools:
        settings.default_tools = apply_tool_selection(settings.default_tools, args.tools.split(","))
    if args.system_prompt:
        settings.system_prompt = _text_or_file(args.system_prompt)
    if args.append_system_prompt:
        settings.append_system_prompt = _text_or_file(args.append_system_prompt)
    if args.max_turns:
        settings.max_turns = args.max_turns
    if args.confirm:
        settings.confirm_commands = args.confirm
    if getattr(args, "sandbox", None) is not None:
        settings.sandbox.enabled = args.sandbox


def build_initial_messages(raw: list[str], cwd: Path, stdin_text: str | None = None) -> list[str]:
    """Attach ``@file`` arguments (and piped stdin) to the first message, as Pi does."""
    attachments: list[str] = []
    messages: list[str] = []
    for item in raw:
        if item.startswith("@") and len(item) > 1:
            path = (cwd / Path(item[1:]).expanduser()).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"File not found: {item[1:]}")
            content = path.read_text(encoding="utf-8", errors="replace")
            attachments.append(f'<file name="{path.as_posix()}">\n{content}\n</file>')
        else:
            messages.append(item)
    if stdin_text and stdin_text.strip():
        attachments.append(stdin_text.strip())
    if attachments:
        first = messages[0] if messages else ""
        combined = "\n\n".join(attachments) + (f"\n\n{first}" if first else "")
        messages = [combined, *messages[1:]]
    return messages


def pick_session(cwd: Path) -> SessionManager:
    sessions = [s for s in list_sessions(cwd) if s.message_count]
    if not sessions:
        print("No saved sessions for this folder; starting a new one.")
        return SessionManager.create(cwd)
    for index, info in enumerate(sessions[:20], start=1):
        label = info.name or info.first_message or "(no messages)"
        print(f"{index:>2}. {info.modified:%Y-%m-%d %H:%M}  {info.message_count:>3} msgs  {label}")
    choice = input("Resume which session? [1] ").strip() or "1"
    try:
        return SessionManager.open(sessions[int(choice) - 1].path)
    except (ValueError, IndexError):
        print("Invalid choice; starting a new session.")
        return SessionManager.create(cwd)


def open_session(args: argparse.Namespace, cwd: Path) -> SessionManager:
    if args.no_session:
        return SessionManager.create(cwd, persist=False)
    if args.session:
        return SessionManager.open(args.session.expanduser())
    if args.continue_:
        return SessionManager.continue_recent(cwd)
    if args.resume:
        return pick_session(cwd)
    return SessionManager.create(cwd)


def _make_output_unicode_safe() -> None:
    """Model replies often contain characters (e.g. U+2011) that Windows' cp1252 cannot encode.

    Pipes and files get UTF-8; a console that still lacks a character prints a replacement
    instead of crashing.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        if stream.isatty():
            reconfigure(errors="replace")
        else:
            reconfigure(encoding="utf-8", errors="replace")


def _setup_logging(args: argparse.Namespace) -> Path | None:
    level = args.log_level
    if level is None and not os.environ.get("PIPY_LOG_LEVEL"):
        level = "info" if args.ui == "web" and not args.print else "warning"
    if args.ui == "tui" and not (args.print or args.mode == "json"):
        level = "off"  # the TUI owns the screen; use the log file
    try:
        return setup_logging(level, log_file=args.log_file, file_logging=not args.no_log_file)
    except ValueError as error:
        print(f"pipy: {error}", file=sys.stderr)
        return None


def _wants_launcher(args: argparse.Namespace) -> bool:
    if args.launcher is not None:
        return bool(args.launcher) and not (args.print or args.mode == "json" or args.ui == "web")
    if args.print or args.mode == "json" or args.ui not in ("repl", "tui") or args.messages:
        return False
    if args.model or args.provider or args.continue_ or args.resume or args.session:
        return False
    if os.environ.get("PIPY_NO_LAUNCHER"):
        return False
    return sys.stdin.isatty() and sys.stdout.isatty()


def _can_ask_trust(args: argparse.Namespace) -> bool:
    if args.print or args.mode == "json":
        return False
    return sys.stdin.isatty() and sys.stdout.isatty()


def _decide_trust(args: argparse.Namespace, cwd: Path) -> tuple[bool, list[Path]]:
    """Whether to use this folder's project files, and the files ignored if not."""
    if args.trust or trust.is_trusted(cwd):
        return True, []
    files = trust.project_files(cwd)
    if not files:
        return False, []
    if _can_ask_trust(args):
        from pipy.modes.interactive import ask_trust

        answer = ask_trust(cwd, files)
        if answer == "always":
            trust.trust(cwd)
        if answer in ("always", "once"):
            return True, []
    return False, files


def main(argv: list[str] | None = None) -> int:
    _make_output_unicode_safe()
    args = build_parser().parse_args(argv)
    cwd = Path.cwd().resolve()
    trusted, ignored = _decide_trust(args, cwd)
    # API keys from .env (the project's only in a trusted folder); real environment variables win.
    dotenv_files = load_dotenv(cwd, project=trusted)
    log_file = _setup_logging(args)
    log = get_logger("cli")
    log.debug("pipy %s started in %s with %s", __version__, cwd, sys.argv[1:])
    if log_file:
        log.info("Log file: %s", log_file)
    if dotenv_files:
        log.info("Loaded .env: %s", ", ".join(str(p) for p in dotenv_files))
    if ignored:
        names = ", ".join(trust.describe(p, cwd) for p in ignored)
        log.info("This folder is not trusted, so pipy ignores: %s", names)
        if not _can_ask_trust(args):
            print(f"pipy: this folder is not trusted, so these files are ignored: {names}. "
                  "Use --trust to use them for this run.", file=sys.stderr)
    try:
        settings = load_settings(cwd, project=trusted)
        apply_cli_overrides(settings, args)
        if _wants_launcher(args):
            from pipy.modes.launcher import run_launcher

            choice = run_launcher(settings)
            if choice is None:
                return 0
            settings.provider, settings.model = choice
        stdin_text = sys.stdin.read() if args.print and not sys.stdin.isatty() else None
        messages = build_initial_messages(args.messages, cwd, stdin_text)
        session = AgentSession(cwd, settings, open_session(args, cwd), trusted=trusted)
        if args.model or args.provider:
            # CLI choice wins over the model stored in a resumed session.
            settings.provider, settings.model = parse_model_ref(
                args.model or settings.model, args.provider or settings.provider, settings
            )
        _ = session.model  # Fail fast on provider configuration errors.
        if session.sandbox is not None:
            # Start now, so a missing Docker stops pipy here instead of at the first command.
            quiet = args.mode == "json"
            if not quiet:
                print(f"pipy: starting the {session.sandbox.describe()}...", file=sys.stderr)
            session.sandbox.start(notify=None if quiet else lambda text: print(f"pipy: {text}", file=sys.stderr))
            if session.sandbox.hidden and not quiet:
                print(f"pipy: hidden from the sandbox: {', '.join(session.sandbox.hidden)}", file=sys.stderr)
    except (ValueError, FileNotFoundError, ModelConfigError, SandboxError) as error:
        log.debug("Start-up failed", exc_info=True)
        print(f"pipy: {error}", file=sys.stderr)
        return 2
    try:
        return _run_mode(args, session, messages)
    finally:
        session.close()


def _run_mode(args: argparse.Namespace, session: AgentSession, messages: list[str]) -> int:
    if args.print or args.mode == "json":
        if not messages:
            print("pipy: -p needs a message", file=sys.stderr)
            return 2
        from pipy.modes.print_mode import run_json, run_print

        return run_json(session, messages) if args.mode == "json" else run_print(session, messages, stream=False)

    if args.ui == "web":
        from pipy.modes.web import run_web

        return run_web(session, port=args.port, open_browser=not args.no_browser)
    if args.ui == "tui":
        from pipy.modes.tui import run_tui

        return run_tui(session)
    from pipy.modes.interactive import run_interactive

    return run_interactive(session, messages)


if __name__ == "__main__":
    raise SystemExit(main())
