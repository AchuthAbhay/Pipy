"""Built-in slash commands shared by the REPL and the TUI."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from pipy.core.models import provider_status
from pipy.core.runtime import AgentSession
from pipy.core.session import SessionManager, list_sessions
from pipy.core.settings import save_global_setting
from pipy.log import get_logger, log_exception

log = get_logger("commands")


@dataclass
class CommandOutcome:
    output: str = ""
    quit: bool = False
    prefill: str | None = None  # text to place back in the input box (e.g. after /fork)
    cleared: bool = False       # the transcript should be cleared


Handler = Callable[[AgentSession, str], CommandOutcome]
COMMANDS: dict[str, tuple[Handler, str]] = {}


def command(name: str, help_text: str, *aliases: str) -> Callable[[Handler], Handler]:
    def register(func: Handler) -> Handler:
        for key in (name, *aliases):
            COMMANDS[key] = (func, help_text)
        return func

    return register


@command("help", "Show commands")
def _help(session: AgentSession, _: str) -> CommandOutcome:
    seen: set[str] = set()
    lines = ["Commands:"]
    for name, (func, text) in COMMANDS.items():
        if func.__name__ in seen:
            continue
        seen.add(func.__name__)
        lines.append(f"  /{name:<10} {text}")
    for name, template in session.templates.items():
        lines.append(f"  /{name:<10} {template.description} (template)")
    for skill in session.skills:
        lines.append(f"  /skill:{skill.name}  {skill.description[:60]}")
    return CommandOutcome("\n".join(lines))


@command("quit", "Quit", "exit", "q")
def _quit(_: AgentSession, __: str) -> CommandOutcome:
    return CommandOutcome(quit=True)


@command("new", "Start a new session", "clear")
def _new(session: AgentSession, _: str) -> CommandOutcome:
    session.new_session()
    return CommandOutcome("Started a new session.", cleared=True)


@command("resume", "List sessions for this folder, or /resume N to open one")
def _resume(session: AgentSession, arg: str) -> CommandOutcome:
    sessions = [s for s in list_sessions(session.cwd, session.session.root) if s.message_count]
    if not sessions:
        return CommandOutcome("No saved sessions for this folder.")
    if not arg.strip():
        lines = ["Sessions (newest first). Use /resume N:"]
        for index, info in enumerate(sessions[:20], start=1):
            label = info.name or info.first_message or "(no messages)"
            lines.append(f"  {index:>2}. {info.modified:%Y-%m-%d %H:%M}  {info.message_count:>3} msgs  {label}")
        return CommandOutcome("\n".join(lines))
    try:
        info = sessions[int(arg) - 1]
    except (ValueError, IndexError):
        return CommandOutcome(f"No session {arg!r}.")
    session.switch_session(SessionManager.open(info.path))
    return CommandOutcome(f"Resumed {info.name or info.first_message or info.id}.", cleared=True)


@command("fork", "List your messages, or /fork N to branch a new session from one")
def _fork(session: AgentSession, arg: str) -> CommandOutcome:
    messages = session.session.user_messages()
    if not messages:
        return CommandOutcome("Nothing to fork yet.")
    if not arg.strip():
        lines = ["Your messages. /fork N starts a new session just before message N:"]
        for index, (_, text) in enumerate(messages, start=1):
            first = text.strip().splitlines()[0][:70] if text.strip() else ""
            lines.append(f"  {index:>2}. {first}")
        return CommandOutcome("\n".join(lines))
    try:
        entry_id, _ = messages[int(arg) - 1]
    except (ValueError, IndexError):
        return CommandOutcome(f"No message {arg!r}.")
    text = session.fork(entry_id)
    return CommandOutcome("Forked into a new session. Edit and resend the message.", prefill=text, cleared=True)


@command("model", "Show the model, or /model [provider/]name to switch")
def _model(session: AgentSession, arg: str) -> CommandOutcome:
    if not arg.strip():
        return CommandOutcome(f"Model: {session.model_label}")
    session.set_model(arg.strip())
    save_global_setting("defaultProvider", session.settings.provider)
    save_global_setting("defaultModel", session.settings.model)
    return CommandOutcome(f"Switched to {session.model_label}.")


@command("confirm", "Ask before risky actions: /confirm risky|all|off, or /confirm reset")
def _confirm(session: AgentSession, args: str) -> CommandOutcome:
    choice = args.strip().lower()
    if choice in ("risky", "all", "off"):
        session.settings.confirm_commands = choice
        return CommandOutcome(f"Confirm mode: {choice} (for this run of pipy; set confirmCommands in settings.json "
                              "to keep it).")
    if choice == "reset":
        session.approvals.allowed.clear()
        return CommandOutcome("Cleared the command kinds you allowed with 'always'.")
    if choice:
        return CommandOutcome("Usage: /confirm risky|all|off|reset")
    explain = {
        "risky": "asks before risky commands (deleting files, git push/reset/clean, sudo, inline code, uploads, "
                 "uninstall, publish...), touching secret files (.env, ~/.ssh...) and writing outside this folder",
        "all": "asks before every shell command, and before secret files and writes outside this folder",
        "off": "never asks",
    }[session.confirm_mode]
    allowed = ", ".join(sorted(session.approvals.allowed)) or "none"
    return CommandOutcome(f"Confirm mode: {session.confirm_mode}: {explain}.\nAllowed with 'always': {allowed}")


@command("trust", "Show or change whether pipy uses this folder's AGENTS.md, settings, .env, skills: /trust yes|no")
def _trust(session: AgentSession, args: str) -> CommandOutcome:
    from pipy.core.trust import describe, project_files

    choice = args.strip().lower()
    files = project_files(session.cwd)
    names = ", ".join(describe(p, session.cwd) for p in files) or "none"
    if choice in ("yes", "y"):
        if session.trusted:
            return CommandOutcome("This folder is already trusted.")
        restart = session.trust_folder()
        text = f"Trusted {session.cwd}. Now using: {names}."
        if restart:
            text += (f"\n{', '.join(describe(p, session.cwd) for p in restart)} take effect the next time "
                     "pipy starts here.")
        return CommandOutcome(text)
    if choice in ("no", "n"):
        removed = session.forget_trust()
        if session.trusted:
            return CommandOutcome("A parent folder is trusted, so this folder still is. Run /trust no there.")
        if not removed:
            return CommandOutcome("This folder was not trusted.")
        return CommandOutcome("No longer trusted: AGENTS.md, skills and prompts are ignored from now on, and "
                              ".pipy/settings.json and .env from the next start.")
    if choice:
        return CommandOutcome("Usage: /trust yes|no")
    if session.trusted:
        return CommandOutcome(f"This folder is trusted. Project files in use: {names}.\nStop with /trust no.")
    if not files:
        return CommandOutcome("This folder is not trusted, but it has no project files, so nothing is ignored.")
    return CommandOutcome(f"This folder is not trusted, so pipy ignores: {names}.\n"
                          "Check them, then use /trust yes to trust the folder.")


@command("sandbox", "Show or change whether shell commands run in a Docker container: /sandbox on|off")
def _sandbox(session: AgentSession, args: str) -> CommandOutcome:
    from pipy.core.sandbox import SandboxError

    choice = args.strip().lower()
    if choice in ("on", "yes", "y"):
        if session.sandbox is not None:
            return CommandOutcome(f"The sandbox is already on: {session.sandbox.describe()}.")
        try:
            session.set_sandbox(True)
        except SandboxError as error:
            return CommandOutcome(f"The sandbox could not start, so it is still off: {error}")
        described = session.sandbox.describe() if session.sandbox is not None else "Docker sandbox"
        return CommandOutcome(f"Sandbox on: shell commands now run in a {described} "
                              f"that sees only {session.cwd}.{_hidden_note(session)}\n"
                              "(For this run of pipy; set \"sandbox\": true in settings.json to keep it.)")
    if choice in ("off", "no", "n"):
        if session.sandbox is None:
            return CommandOutcome("The sandbox is already off.")
        session.set_sandbox(False)
        return CommandOutcome("Sandbox off: shell commands now run directly on this computer.")
    if choice:
        return CommandOutcome("Usage: /sandbox on|off")
    if session.sandbox is None:
        return CommandOutcome("Sandbox off: shell commands run directly on this computer. "
                              "Use /sandbox on to run them in a Docker container.")
    state = "running" if session.sandbox.running else "starts with the first command"
    return CommandOutcome(f"Sandbox on ({state}): {session.sandbox.describe()}, project mounted at "
                          f"/workspace.{_hidden_note(session)}")


def _hidden_note(session: AgentSession) -> str:
    hidden = session.sandbox.hidden if session.sandbox is not None else []
    return f" Hidden from it: {', '.join(hidden)}." if hidden else ""


@command("usage", "Show tokens used and the estimated cost of this session, per model", "cost")
def _usage(session: AgentSession, _: str) -> CommandOutcome:
    from pipy.core.pricing import PRICES_AS_OF, format_cost_of, format_tokens, format_usage, price_for

    usage = session.usage()
    if not usage.calls:
        return CommandOutcome("No model calls in this session yet.")
    lines = [f"This session: {format_usage(usage)} ({usage.calls} model call{'s' if usage.calls != 1 else ''})"]
    if len(usage.by_model) > 1:
        for model, part in sorted(usage.by_model.items(), key=lambda kv: -kv[1].cost):
            lines.append(f"  {model}: {format_tokens(part.total_tokens)} tokens · {format_cost_of(part)}")
    price = price_for(session.model_label, session.settings)
    if price is None:
        lines.append(f"No price known for {session.model_label}, so its cost is not counted. Add it under "
                     f"\"pricing\" in settings.json, e.g. \"{session.model_label}\": "
                     "{\"input\": 0.5, \"output\": 1.5} (US dollars per million tokens).")
    elif price.input or price.output:
        lines.append(f"{session.model_label}: ${price.input:g} in / ${price.output:g} out per million tokens.")
    lines.append(f"Costs are estimates from prices of {PRICES_AS_OF}; your provider's bill is what counts.")
    return CommandOutcome("\n".join(lines))


@command("providers", "List model providers (local and cloud) and whether their API keys are set")
def _providers(session: AgentSession, _: str) -> CommandOutcome:
    rows = provider_status(session.settings)
    width = max(len(name) for name, _, _ in rows)
    lines = [f"  {name:<{width}}  {where:<5}  {ready}" for name, where, ready in rows]
    lines.append(
        "Switch with /model provider/model, e.g. /model groq/openai/gpt-oss-120b or /model ollama/qwen3:8b"
    )
    return CommandOutcome("\n".join(lines))


@command("compact", "Summarise older messages, optionally with focus instructions")
def _compact(session: AgentSession, arg: str) -> CommandOutcome:
    before = session.context_tokens()
    summary = session.compact(arg.strip() or None)
    if summary is None:
        return CommandOutcome("Nothing to compact yet.")
    return CommandOutcome(f"Compacted ~{before:,} -> ~{session.context_tokens():,} tokens.")


@command("session", "Show session info")
def _session(session: AgentSession, _: str) -> CommandOutcome:
    stats = session.session.stats()
    lines = [
        f"Session: {session.session.session_id}",
        f"Name:    {session.session.name or '-'}",
        f"File:    {session.session.path or '(not saved)'}",
        f"Model:   {session.model_label}",
        f"Tools:   {', '.join(session.tool_names) or '(none)'}",
        f"Messages: {stats['user']} user, {stats['assistant']} assistant, {stats['tool']} tool results",
        f"Context: ~{session.context_tokens():,} / {session.settings.context_window:,} tokens",
    ]
    if session.context_files:
        lines.append("Context files: " + ", ".join(str(f.path) for f in session.context_files))
    return CommandOutcome("\n".join(lines))


@command("name", "Set the session name")
def _name(session: AgentSession, arg: str) -> CommandOutcome:
    if not arg.strip():
        return CommandOutcome(f"Name: {session.session.name or '-'}")
    session.session.set_name(arg.strip())
    return CommandOutcome(f"Session named {arg.strip()!r}.")


@command("reload", "Reload AGENTS.md, skills and prompt templates")
def _reload(session: AgentSession, _: str) -> CommandOutcome:
    session.reload_resources()
    return CommandOutcome(
        f"Reloaded: {len(session.context_files)} context files, {len(session.skills)} skills, "
        f"{len(session.templates)} templates."
    )


def run_command(session: AgentSession, line: str) -> CommandOutcome | None:
    """Run a built-in command. Returns None when ``line`` is not one (send it to the model)."""
    if not line.startswith("/"):
        return None
    name, _, arg = line[1:].partition(" ")
    entry = COMMANDS.get(name)
    if entry is None:
        return None
    log.info("Command /%s %s", name, arg.strip())
    try:
        return entry[0](session, arg)
    except Exception as error:  # noqa: BLE001 - show command errors, keep the UI alive
        log_exception(log, "Command /%s failed: %s", name, error)
        return CommandOutcome(f"Error: {error}")
