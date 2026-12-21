"""Full-screen Textual UI (kept from minipi, now driven by AgentSession)."""

from __future__ import annotations

from rich.markdown import Markdown
from rich.text import Text

try:
    from textual import work
    from textual.app import App, ComposeResult
    from textual.containers import Vertical
    from textual.widgets import Footer, Header, Input, RichLog, Static
except ImportError as error:  # pragma: no cover
    raise ImportError("The TUI needs Textual: pip install 'pipy-agent[tui]'") from error

from pipy.core.events import (
    AgentEnd,
    ApprovalRequest,
    AssistantMessage,
    Notice,
    TextDelta,
    ToolEnd,
    ToolStart,
    UsageReport,
)
from pipy.core.messages import text_of
from pipy.core.runtime import AgentSession
from pipy.modes.commands import run_command
from pipy.modes.render import describe_call, preview_result


class PipyApp(App[None]):
    TITLE = "pipy"
    CSS = """
    #conversation { height: 1fr; margin: 0 1; border: round $primary; }
    #current { height: auto; max-height: 12; margin: 0 2; }
    #prompt { margin: 0 1; }
    """
    BINDINGS = [("ctrl+c", "quit", "Quit"), ("ctrl+l", "new_session", "New session")]

    def __init__(self, session: AgentSession) -> None:
        super().__init__()
        self.session = session
        self.sub_title = f"{session.model_label} | {session.cwd}" + (" | sandbox" if session.sandbox else "")
        self._buffer = ""
        self._busy = False
        self._approval: ApprovalRequest | None = None
        session.can_ask = True

    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical():
            yield RichLog(id="conversation", wrap=True, markup=False)
            yield Static(id="current")
            yield Input(placeholder="Message pipy  |  /help for commands", id="prompt")
        yield Footer()

    @property
    def log_view(self) -> RichLog:
        return self.query_one("#conversation", RichLog)

    def on_mount(self) -> None:
        self.log_view.write(Text(f"pipy ready. Tools: {', '.join(self.session.tool_names)}", style="dim"))
        self.query_one("#prompt", Input).focus()

    def action_new_session(self) -> None:
        if not self._busy:
            self.session.new_session()
            self.log_view.clear()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        line = event.value.strip()
        prompt = self.query_one("#prompt", Input)
        prompt.value = ""
        if self._approval is not None:
            self._answer_approval(line.lower())
            return
        if not line or self._busy:
            return
        outcome = run_command(self.session, line)
        if outcome is not None:
            if outcome.quit:
                self.exit()
                return
            if outcome.cleared:
                self.log_view.clear()
            if outcome.output:
                self.log_view.write(Text(outcome.output, style="yellow"))
            if outcome.prefill:
                prompt.value = outcome.prefill
            return
        try:
            expanded = self.session.expand_input(line)
        except ValueError as error:
            self.log_view.write(Text(str(error), style="red"))
            return
        self.log_view.write(Text(f"> {line}", style="bold green"))
        self._busy = True
        prompt.disabled = True
        self._run(expanded)

    @work(thread=True, exclusive=True)
    def _run(self, text: str) -> None:
        for event in self.session.prompt(text):
            self.call_from_thread(self._handle, event)
        self.call_from_thread(self._finish)

    def _handle(self, event: object) -> None:
        current = self.query_one("#current", Static)
        if isinstance(event, TextDelta):
            self._buffer += event.text
            current.update(Markdown(self._buffer))
        elif isinstance(event, AssistantMessage):
            text = text_of(event.message)
            if text.strip():
                self.log_view.write(Markdown(text))
            self._buffer = ""
            current.update("")
        elif isinstance(event, ToolStart):
            self.log_view.write(Text(f"● {describe_call(event.name, event.args)}", style="bold cyan"))
        elif isinstance(event, ToolEnd):
            self.log_view.write(Text(preview_result(event), style="red" if event.is_error else "dim"))
        elif isinstance(event, ApprovalRequest):
            self._ask_approval(event)
        elif isinstance(event, Notice):
            self.log_view.write(Text(event.text, style="yellow"))
        elif isinstance(event, UsageReport) and event.run["calls"]:
            self.log_view.write(Text(f"{event.run['text']} · session {event.session['costText']}", style="dim"))
        elif isinstance(event, AgentEnd) and event.reason != "stop":
            self.log_view.write(Text(f"[{event.reason}] {event.error or ''}", style="red"))

    def _ask_approval(self, request: ApprovalRequest) -> None:
        self._approval = request
        explanation = request.explanation or f"This command {request.reason}."
        self.log_view.write(Text(f"{request.title} {explanation}\n  {request.command}", style="bold yellow"))
        prompt = self.query_one("#prompt", Input)
        prompt.placeholder = f"y = yes once · a = always allow {request.rule!r} · n = no (default)"
        prompt.disabled = False
        prompt.focus()

    def _answer_approval(self, answer: str) -> None:
        request = self._approval
        assert request is not None
        decision = {"y": "yes", "yes": "yes", "a": "always", "always": "always"}.get(answer, "no")
        self._approval = None
        self.session.resolve_approval(request.id, decision)
        allowed = decision != "no"
        self.log_view.write(Text("Allowed" if allowed else "Denied", style="green" if allowed else "red"))
        prompt = self.query_one("#prompt", Input)
        prompt.placeholder = "Message pipy  |  /help for commands"
        prompt.disabled = True

    def _finish(self) -> None:
        if self._approval is not None:  # the run ended (stopped) while asking
            self._approval = None
            self.query_one("#prompt", Input).placeholder = "Message pipy  |  /help for commands"
        self._busy = False
        prompt = self.query_one("#prompt", Input)
        prompt.disabled = False
        prompt.focus()


def run_tui(session: AgentSession) -> int:
    PipyApp(session).run()
    return 0
