"""Built-in slash commands shared by the REPL and the TUI."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from weakref import WeakKeyDictionary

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


# The numbered list the last /model showed, per session, so /model 3 can pick from it.
_MODEL_LISTS: WeakKeyDictionary[AgentSession, list[str]] = WeakKeyDictionary()


def _available_models(session: AgentSession) -> list[tuple[str, str, list[str]]]:
    """(provider, "local"/"cloud", model ids) for every provider that answers."""
    from pipy.core.models import list_available_models, list_provider_models

    found = [(name, info["where"], list(info["models"]))
             for name, info in list_available_models(session.settings).items() if info.get("models")]
    for name in ("openai", "anthropic"):  # vertex comes from list_available_models
        try:
            models = list_provider_models(session.settings, name)
        except Exception:  # noqa: BLE001 - no key, offline...: just leave it out
            continue
        if models:
            found.append((name, "cloud", models))
    return found


def _list_models(session: AgentSession) -> CommandOutcome:
    from pipy.core.models import recommended_models

    lines = [f"Model: {session.model_label}", ""]
    numbered: list[str] = []
    chosen = recommended_models(session.settings)
    order = list(chosen)

    def why(provider: str, model: str) -> str | None:
        ref = f"{provider}/{model}"
        return chosen.get(ref) or chosen.get(ref.removesuffix(":latest"))

    starred = False
    for provider, where, models in _available_models(session):
        lines.append(f"{provider} ({where})")
        # Recommended models first, best first; the rest keep the provider's order.
        ranked = sorted(models, key=lambda m: order.index(f"{provider}/{m}".removesuffix(":latest"))
                        if f"{provider}/{m}".removesuffix(":latest") in chosen else len(order))
        for model in ranked:
            numbered.append(f"{provider}/{model}")
            note = why(provider, model)
            star = "*" if note else " "
            starred = starred or bool(note)
            mark = f"  - {note}" if note else ""
            if numbered[-1] == session.model_label:
                mark += "  <- current"
            lines.append(f"  {len(numbered):>3} {star} {model}{mark}")
    _MODEL_LISTS[session] = numbered
    if starred:
        lines.append("")
        source = ("from \"recommended\" in your settings" if session.settings.recommended is not None
                  else "finished pipy's multi-step coding test")
        lines.append(f"* recommended for coding ({source}). See /recommend.")
    no_key = [name for name, where, ready in provider_status(session.settings)
              if where == "cloud" and "not set" in ready]
    if no_key:
        lines.append("")
        lines.append(f"Not listed, no API key set: {', '.join(no_key)}. Put keys in ~/.pipy/agent/.env "
                     "(see /providers).")
    if not numbered:
        lines.append("No models found: start Ollama, or set an API key (see /providers).")
    else:
        lines.append("")
        lines.append("Switch with /model <number> (e.g. /model 1) or /model provider/name.")
    return CommandOutcome("\n".join(lines))


def _check_model(session: AgentSession, ref: str) -> str | None:
    """Why ``ref`` is not a model the provider offers (None if it is, or if pipy cannot tell)."""
    from difflib import get_close_matches

    from pipy.core.models import list_provider_models, parse_model_ref

    if any(ch.isspace() for ch in ref):
        return f"{ref!r} is not a model name (names have no spaces). Use /model to list the models."
    provider, model = parse_model_ref(ref, session.settings.provider, session.settings)
    try:
        models = list_provider_models(session.settings, provider, timeout=4.0)
    except Exception:  # noqa: BLE001 - offline or no key: let the switch itself report problems
        return None
    if not models or model in models or f"{model}:latest" in models:
        return None
    close = get_close_matches(model, models, n=3, cutoff=0.4)
    hint = f" Did you mean {', '.join(close)}?" if close else ""
    return f"{provider} has no model {model!r}.{hint} Use /model to list the models."


@command("model", "List models, or switch: /model <number> or /model [provider/]name")
def _model(session: AgentSession, arg: str) -> CommandOutcome:
    ref = arg.strip()
    if not ref:
        return _list_models(session)
    if ref.isdigit():
        numbered = _MODEL_LISTS.get(session)
        if numbered is None:
            _list_models(session)
            numbered = _MODEL_LISTS.get(session, [])
        index = int(ref) - 1
        if not 0 <= index < len(numbered):
            return CommandOutcome(f"No model number {ref}. Use /model to list the models.")
        ref = numbered[index]
    else:
        problem = _check_model(session, ref)
        if problem:
            return CommandOutcome(problem)
    session.set_model(ref)
    save_global_setting("defaultProvider", session.settings.provider)
    save_global_setting("defaultModel", session.settings.model)
    return CommandOutcome(f"Switched to {session.model_label}.")


@command("recommend", "Models recommended for coding, and how to get them", "recommended")
def _recommend(session: AgentSession, _: str) -> CommandOutcome:
    from concurrent.futures import ThreadPoolExecutor

    from pipy.core.models import list_provider_models, parse_model_ref, recommended_models

    chosen = recommended_models(session.settings)
    if not chosen:
        return CommandOutcome('No recommended models: "recommended" in your settings.json is empty.')
    refs = {ref: parse_model_ref(ref, session.settings.provider, session.settings) for ref in chosen}
    status = {name: (where, ready) for name, where, ready in provider_status(session.settings)}
    # Ask each provider (once, in parallel) which models this user's key can use.
    keyed = {p for p, _ in refs.values() if "not set" not in status.get(p, ("", ""))[1]}

    def ask(provider: str) -> list[str] | Exception:
        try:
            return list_provider_models(session.settings, provider, timeout=4.0)
        except Exception as error:  # noqa: BLE001 - offline, no access...: reported per model
            return error

    with ThreadPoolExecutor(max_workers=8) as pool:
        offered = dict(zip(keyed, pool.map(ask, keyed), strict=True))

    lines = ["Recommended for coding (best first):", ""]
    width = max(len(ref) for ref in chosen)
    for ref, note in chosen.items():
        provider, model = refs[ref]
        ready = status.get(provider, ("", ""))[1]
        models = offered.get(provider)
        if ref == session.model_label:
            state = "current"
        elif "not set" in ready:
            state = ready.split("  (")[0] + ": add it to ~/.pipy/agent/.env"  # "GROQ_API_KEY not set: ..."
        elif isinstance(models, Exception) or models is None:
            state = ("Ollama is not running: start it, then ollama pull " + model if provider == "ollama"
                     else f"could not check {provider}: {str(models)[:80]}")
        elif model in models or f"{model}:latest" in models:
            state = "ready"
        elif provider == "ollama":
            state = f"not installed: ollama pull {model}"
        else:
            state = f"not available to your {provider} key"
        lines.append(f"  {ref:<{width}}  {note}")
        lines.append(f"  {'':<{width}}  [{state}]")
    lines += ["", "Switch with /model provider/name, e.g. /model " + next(iter(chosen)) + ".",
              'Set your own list with "recommended" in settings.json.']
    if session.settings.recommended is None:
        lines.append("Small local models (7B) often fail multi-step tasks; use a cloud model for real work.")
    return CommandOutcome("\n".join(lines))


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
        f"Context: ~{session.context_tokens():,} / {session.context_window:,} tokens",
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
