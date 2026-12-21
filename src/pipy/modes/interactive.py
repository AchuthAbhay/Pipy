"""Interactive REPL built on Rich: streamed Markdown answers, tool progress and slash commands."""

from __future__ import annotations

import importlib
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.status import Status
from rich.style import Style
from rich.table import Table
from rich.text import Text

from pipy import __version__
from pipy.core.events import (
    AgentEnd,
    AgentEvent,
    ApprovalRequest,
    AssistantMessage,
    Notice,
    TextDelta,
    ToolEnd,
    ToolStart,
    UsageReport,
)
from pipy.core.runtime import AgentSession
from pipy.modes import style as S
from pipy.modes.commands import run_command
from pipy.modes.render import describe_call, preview_result

# Optional line editing / history. Loaded dynamically: the module only exists on POSIX, and
# a static import would make type checks fail on one platform or the other.
readline: Any
try:
    readline = importlib.import_module("readline")
except ImportError:  # pragma: no cover - Windows
    readline = None

TOOL_COLOURS = {"bash": "#f5c542", "read": "#00d7ff", "edit": "#ff5fd7", "write": "#ff5fd7"}


def _short_path(path: Path) -> str:
    try:
        return "~/" + path.relative_to(Path.home()).as_posix()
    except ValueError:
        return str(path)


def _tokens(count: int) -> str:
    return f"{count / 1000:.1f}k" if count >= 1000 else str(count)


def _prompt_header(session: AgentSession) -> Text:
    """``╭─ groq/openai/gpt-oss-120b · 1.2k / 32k ctx · ~/project``."""
    line = Text("╭─ ", Style(color=S.FAINT))
    line.append(session.model_label, Style(color=S.ACCENT))
    try:
        used = session.context_tokens()
        line.append(f" · {_tokens(used)} / {_tokens(session.settings.context_window)} ctx", Style(color=S.DIM))
    except Exception:  # noqa: BLE001 - the header must never break the prompt
        pass
    line.append(f" · {_short_path(session.cwd)}", Style(color=S.DIM))
    return line


def _read_input(console: Console, session: AgentSession, prefill: str | None) -> str:
    """Read one message; a trailing backslash continues on the next line."""
    console.print()
    console.print(_prompt_header(session), overflow="ellipsis", no_wrap=True)
    if prefill and readline is not None:
        readline.set_startup_hook(lambda: readline.insert_text(prefill))
    elif prefill:
        console.print(Text(f"(message to edit) {prefill}", style="dim"))
    try:
        lines = [console.input(f"[{S.FAINT}]╰─[/][bold {S.PINK}]❯[/] ")]
    finally:
        if readline is not None:
            readline.set_startup_hook(None)
    while lines[-1].endswith("\\"):
        lines[-1] = lines[-1][:-1]
        lines.append(console.input(f"[{S.FAINT}]  ·[/] "))
    return "\n".join(lines).strip()


def _tool_line(event: ToolStart) -> Text:
    line = Text("● ", Style(color=TOOL_COLOURS.get(event.name, S.VIOLET)))
    line.append(describe_call(event.name, event.args), Style(color="#e6e6ef", bold=True))
    return line


def _result_text(event: ToolEnd) -> Text:
    body = preview_result(event) or "(no output)"
    out = Text()
    for i, line in enumerate(body.splitlines() or [""]):
        colour = S.OFFLINE if event.is_error else S.DIM
        if not event.is_error and event.name in ("edit", "write"):
            if line.startswith("+") and not line.startswith("+++"):
                colour = "#5fd787"
            elif line.startswith("-") and not line.startswith("---"):
                colour = "#ff5f87"
            elif line.startswith("@@"):
                colour = S.VIOLET
        out.append(("  ⎿  " if i == 0 else "     "), Style(color=S.FAINT))
        out.append(line + "\n", Style(color=colour))
    out.rstrip()
    return out


def ask_trust(cwd: Path, files: list[Path], console: Console | None = None) -> str:
    """Ask whether to use a folder's project files: "always", "once" or "no" (the default)."""
    from pipy.core.trust import describe

    console = console or Console()
    body = Text()
    body.append("This folder has files that change what pipy does:\n\n", Style(color="#e6e6ef"))
    for path in files[:12]:
        body.append(f"  {describe(path, cwd)}\n", Style(color=S.ACCENT))
    if len(files) > 12:
        body.append(f"  … and {len(files) - 12} more\n", Style(color=S.DIM))
    body.append(
        "\nInstructions (AGENTS.md) are followed by the model, and .pipy/settings.json and .env can change "
        "settings, API endpoints and the environment of every command. Only trust folders whose files "
        "you wrote or checked. Not trusting is safe: pipy still works, it just ignores these files.",
        Style(color=S.DIM),
    )
    console.print(Panel(body, title=f"Trust {_short_path(cwd)}?", title_align="left",
                        border_style=S.WAITING, padding=(0, 1)))
    console.print(S.key_hints([("y", "yes, trust this folder"), ("o", "only this time"), ("n", "no (default)")]))
    while True:
        try:
            answer = console.input(f"[{S.WAITING}]?[/] ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            answer = "n"
        decision = {"y": "always", "yes": "always", "o": "once", "once": "once", "": "no", "n": "no", "no": "no"}
        if answer in decision:
            result = decision[answer]
            label = {"always": "Trusted. pipy will use these files here from now on.",
                     "once": "Using these files for this run only.",
                     "no": "Not trusted: pipy ignores these files. Use /trust later if you change your mind."}
            console.print(Text(f"  {label[result]}", Style(color=S.OFFLINE if result == "no" else S.READY)))
            return result
        console.print(Text("  Type y, o or n.", Style(color=S.DIM)))


def ask_approval(console: Console, request: ApprovalRequest) -> str:
    """Show a risky action and ask: returns "yes", "always" or "no" (the default)."""
    body = Text()
    body.append(request.command + "\n\n", Style(color="#e6e6ef", bold=True))
    body.append(request.explanation or f"This command {request.reason}.", Style(color=S.WAITING))
    console.print(Panel(body, title=request.title, title_align="left", border_style=S.WAITING,
                        padding=(0, 1)))
    hint = S.key_hints([("y", "yes, once"), ("a", f"always allow {request.rule!r} until pipy exits"),
                        ("n", "no (default)")])
    console.print(hint)
    while True:
        try:
            answer = console.input(f"[{S.WAITING}]?[/] ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            answer = "n"
        decision = {"y": "yes", "yes": "yes", "a": "always", "always": "always", "": "no", "n": "no", "no": "no"}
        if answer in decision:
            result = decision[answer]
            colour = S.OFFLINE if result == "no" else S.READY
            label = {"yes": "Allowed once", "always": f"Allowed {request.rule!r} until pipy exits", "no": "Denied"}
            console.print(Text(f"  {label[result]}", Style(color=colour)))
            return result
        console.print(Text("  Type y, a or n.", Style(color=S.DIM)))


def render_events(console: Console, events: Iterator[AgentEvent], session: AgentSession | None = None) -> None:
    buffer = ""
    live: Live | None = None
    status: Status | None = None
    started = time.monotonic()
    tools = 0
    report: UsageReport | None = None

    def thinking(label: str = "Thinking") -> None:
        nonlocal status
        if status is None and live is None:
            status = console.status(Text(f"{label}…", Style(color=S.VIOLET)), spinner="dots", spinner_style=S.VIOLET)
            status.start()

    def stop_status() -> None:
        nonlocal status
        if status is not None:
            status.stop()
            status = None

    def stop_live() -> None:
        nonlocal live, buffer
        if live is not None:
            live.update(Markdown(buffer))
            live.stop()
            if not console.is_terminal:  # Rich only ends the line itself on a real terminal
                console.line()
            live = None
        buffer = ""

    console.print()
    thinking()
    try:
        for event in events:
            if isinstance(event, TextDelta):
                stop_status()
                buffer += event.text
                if live is None:
                    if tools:
                        console.print()
                    live = Live(Markdown(buffer), console=console, refresh_per_second=12, transient=False)
                    live.start()
                else:
                    live.update(Markdown(buffer))
            elif isinstance(event, AssistantMessage):
                stop_live()
            elif isinstance(event, ToolStart):
                stop_status()
                stop_live()
                tools += 1
                console.print(_tool_line(event), overflow="ellipsis", no_wrap=True)
                thinking(f"Running {event.name}")
            elif isinstance(event, ToolEnd):
                stop_status()
                console.print(_result_text(event), soft_wrap=False, overflow="ellipsis")
                thinking()
            elif isinstance(event, ApprovalRequest):
                stop_status()
                stop_live()
                decision = ask_approval(console, event)
                if session is not None:
                    session.resolve_approval(event.id, decision)
                if decision != "no":
                    thinking(f"Running {event.tool}")
            elif isinstance(event, Notice):
                stop_status()
                colour = S.OFFLINE if event.level == "error" else S.WAITING
                console.print(Text(f"▲ {event.text}", Style(color=colour)))
            elif isinstance(event, UsageReport):
                report = event
            elif isinstance(event, AgentEnd):
                stop_status()
                stop_live()
                if event.reason == "error":
                    console.print(Panel(Text(str(event.error)), title="Error", title_align="left",
                                        border_style=S.OFFLINE, padding=(0, 1)))
                elif event.reason == "aborted":
                    console.print(Text("■ Interrupted.", Style(color=S.WAITING)))
                elif event.reason == "max_turns":
                    console.print(Text("■ Stopped: reached the max turn limit.", Style(color=S.WAITING)))
    except KeyboardInterrupt:
        console.print(Text("■ Interrupted.", Style(color=S.WAITING)))
    finally:
        stop_status()
        stop_live()
        close = getattr(events, "close", None)
        if close:
            close()
    summary = f"✓ {time.monotonic() - started:.1f}s"
    if tools:
        summary += f" · {tools} tool call{'s' if tools != 1 else ''}"
    if report is not None and report.run["calls"]:
        summary += f" · {report.run['text']}"
        if report.session["calls"] > report.run["calls"]:
            summary += f" · session {report.session['costText']}"
    console.print(Text(summary, Style(color=S.DIM)))


def welcome(session: AgentSession, width: int) -> Group:
    info = Table.grid(padding=(0, 2))
    info.add_column(style=Style(color=S.DIM), no_wrap=True)
    info.add_column()
    info.add_row("model", Text(session.model_label, Style(color=S.ACCENT, bold=True)))
    info.add_row("folder", _short_path(session.cwd))
    info.add_row("tools", ", ".join(session.tool_names) or "none")
    if session.sandbox is not None:
        info.add_row("sandbox", Text(session.sandbox.describe(), Style(color=S.READY)))
    extras = []
    if session.context_files:
        extras.append(", ".join(f.path.name for f in session.context_files))
    if session.skills:
        extras.append(f"{len(session.skills)} skills")
    if extras:
        info.add_row("context", " · ".join(extras))
    hints = S.key_hints([("/help", "commands"), ("/model", "switch model"), ("\\", "new line"),
                         ("Ctrl+C", "interrupt"), ("/quit", "exit")])
    if width >= S.banner_width() + 2:
        title: Text = S.banner()
    else:
        title = S.gradient_text("PIPY")
    version = Text(f"v{__version__} · a minimal coding agent", Style(color=S.DIM))
    return Group(title, version, Text(""),
                 Panel(Group(info, Text(""), hints), border_style=S.FAINT, padding=(0, 1)))


def run_interactive(session: AgentSession, initial: list[str] | None = None) -> int:
    console = Console()
    session.can_ask = True
    console.print(welcome(session, console.size.width))
    for text in initial or []:
        render_events(console, session.prompt(session.expand_input(text)), session)

    prefill: str | None = None
    while True:
        try:
            line = _read_input(console, session, prefill)
        except (KeyboardInterrupt, EOFError):
            console.print(Text("\nBye.", Style(color=S.DIM)))
            return 0
        prefill = None
        if not line:
            continue
        outcome = run_command(session, line)
        if outcome is not None:
            if outcome.cleared:
                console.clear()
            if outcome.output:
                console.print(Text(outcome.output))
            if outcome.quit:
                return 0
            prefill = outcome.prefill
            continue
        try:
            expanded = session.expand_input(line)
        except ValueError as error:
            console.print(Text(str(error), Style(color=S.OFFLINE)))
            continue
        render_events(console, session.prompt(expanded), session)
