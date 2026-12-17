"""Interactive REPL built on Rich: streamed Markdown answers, tool progress and slash commands."""

from __future__ import annotations

from collections.abc import Iterator

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from pipy import __version__
from pipy.core.events import AgentEnd, AgentEvent, AssistantMessage, Notice, TextDelta, ToolEnd, ToolStart
from pipy.core.runtime import AgentSession
from pipy.modes.commands import run_command
from pipy.modes.render import describe_call, preview_result

try:  # Optional line editing / history on POSIX.
    import readline
except ImportError:  # pragma: no cover - Windows
    readline = None  # type: ignore[assignment]


def _read_input(console: Console, prefill: str | None) -> str:
    """Read one message; a trailing backslash continues on the next line."""
    if prefill and readline is not None:
        readline.set_startup_hook(lambda: readline.insert_text(prefill))
    elif prefill:
        console.print(Text(f"(message to edit) {prefill}", style="dim"))
    try:
        lines = [console.input("[bold green]> [/]")]
    finally:
        if readline is not None:
            readline.set_startup_hook(None)
    while lines[-1].endswith("\\"):
        lines[-1] = lines[-1][:-1]
        lines.append(console.input("[green]. [/]"))
    return "\n".join(lines).strip()


def render_events(console: Console, events: Iterator[AgentEvent]) -> None:
    buffer = ""
    live: Live | None = None

    def stop_live() -> None:
        nonlocal live, buffer
        if live is not None:
            live.update(Markdown(buffer))
            live.stop()
            live = None
        buffer = ""

    try:
        for event in events:
            if isinstance(event, TextDelta):
                buffer += event.text
                if live is None:
                    live = Live(Markdown(buffer), console=console, refresh_per_second=12, transient=False)
                    live.start()
                else:
                    live.update(Markdown(buffer))
            elif isinstance(event, AssistantMessage):
                stop_live()
            elif isinstance(event, ToolStart):
                stop_live()
                console.print(Text(f"● {describe_call(event.name, event.args)}", style="bold cyan"))
            elif isinstance(event, ToolEnd):
                style = "red" if event.is_error else "dim"
                console.print(Text(preview_result(event), style=style), soft_wrap=False)
            elif isinstance(event, Notice):
                console.print(Text(event.text, style="red" if event.level == "error" else "yellow"))
            elif isinstance(event, AgentEnd):
                stop_live()
                if event.reason == "error":
                    console.print(Text(f"Error: {event.error}", style="bold red"))
                elif event.reason == "aborted":
                    console.print(Text("Interrupted.", style="yellow"))
                elif event.reason == "max_turns":
                    console.print(Text("Stopped: reached the max turn limit.", style="yellow"))
    except KeyboardInterrupt:
        console.print(Text("Interrupted.", style="yellow"))
    finally:
        stop_live()
        close = getattr(events, "close", None)
        if close:
            close()


def run_interactive(session: AgentSession, initial: list[str] | None = None) -> int:
    console = Console()
    tools = ", ".join(session.tool_names) or "none"
    extras = []
    if session.context_files:
        extras.append(f"context: {', '.join(f.path.name for f in session.context_files)}")
    if session.skills:
        extras.append(f"{len(session.skills)} skills")
    console.print(
        Panel(
            f"[bold cyan]pipy {__version__}[/]  {session.model_label}\n"
            f"cwd: {session.cwd}\ntools: {tools}" + ("\n" + " · ".join(extras) if extras else "")
            + "\n[dim]/help for commands, Ctrl+C to interrupt, /quit to exit[/]",
            border_style="cyan",
        )
    )
    for text in initial or []:
        render_events(console, session.prompt(session.expand_input(text)))

    prefill: str | None = None
    while True:
        try:
            line = _read_input(console, prefill)
        except (KeyboardInterrupt, EOFError):
            console.print()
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
            console.print(Text(str(error), style="red"))
            continue
        render_events(console, session.prompt(expanded))
