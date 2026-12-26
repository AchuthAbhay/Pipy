"""AgentSession: the runtime every mode drives.

It ties together settings, the session file, resources (context files, skills,
prompt templates), the chat model and the LangGraph agent, and persists each
message as it is produced so an interrupted run still leaves a usable session.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from pipy.core import trust
from pipy.core.agent import Agent
from pipy.core.approval import MODES as CONFIRM_MODES
from pipy.core.approval import Approvals, check_tool_call
from pipy.core.changes import ChangeTracker
from pipy.core.compaction import plan_compaction, should_compact, summarize
from pipy.core.events import (
    AgentEnd,
    AgentEvent,
    ApprovalRequest,
    AssistantMessage,
    Notice,
    ToolEnd,
    ToolStart,
    TurnStart,
    UsageReport,
)
from pipy.core.messages import estimate_tokens
from pipy.core.models import context_window_for, create_chat_model, ollama_model_loaded, parse_model_ref
from pipy.core.pricing import Usage, format_usage, session_usage, stamp
from pipy.core.resources import (
    ContextFile,
    PromptTemplate,
    Skill,
    expand_template,
    load_context_files,
    load_prompt_templates,
    load_skills,
    parse_frontmatter,
    split_args,
)
from pipy.core.sandbox import DockerSandbox, SandboxConfig
from pipy.core.session import SessionManager, list_sessions
from pipy.core.settings import Settings
from pipy.core.system_prompt import PromptInputs, build_system_prompt
from pipy.log import describe_tool, get_logger, log_exception, preview
from pipy.tools import ToolContext, ToolDefinition, create_tools

log = get_logger("agent")

ModelFactory = Callable[[Settings], BaseChatModel]


# Provider errors for a model the API key cannot use: OpenAI-style "model_not_found" (Groq,
# OpenRouter...), Ollama's "model 'x' not found", Google's 404 NOT_FOUND for Gemini.
_MODEL_MISSING = re.compile(
    r"model_not_found|model ['\"`]?[\w.:/-]+['\"`]? not found|\b404\b.*\bmodel|\bmodel\b.*\b404\b"
    r"|NOT_FOUND|does not exist or you do not have access",
    re.I,
)


class AgentSession:
    def __init__(
        self,
        cwd: Path,
        settings: Settings,
        session: SessionManager,
        *,
        model_factory: ModelFactory = create_chat_model,
        trusted: bool | None = None,
    ) -> None:
        self.cwd = cwd.resolve()
        # Project files (AGENTS.md, .pipy/settings.json, .env, skills, prompts) are only used in a
        # trusted folder. None: look it up in ~/.pipy/agent/trusted-folders.json.
        self.trusted = trust.is_trusted(self.cwd) if trusted is None else trusted
        self.settings = settings
        self.session = session
        self._model_factory = model_factory
        self._model: BaseChatModel | None = None
        self._agent: Agent | None = None
        self.context_files: list[ContextFile] = []
        self.skills: list[Skill] = []
        self.templates: dict[str, PromptTemplate] = {}
        self.changes = ChangeTracker()
        self.approvals = Approvals()
        # Set by UIs that answer ApprovalRequest events. Without one (print / JSON mode), commands
        # that need approval are refused instead of waiting forever.
        self.can_ask = False
        # Shell commands run in this container when the sandbox is on (started on first use).
        self.sandbox: DockerSandbox | None = None
        if settings.sandbox.enabled:
            self.sandbox = self._new_sandbox()
        self._restore_model_from_session()
        self.reload_resources()

    # ----- configuration ---------------------------------------------------
    @property
    def model_label(self) -> str:
        return f"{self.settings.provider}/{self.settings.model}"

    @property
    def context_window(self) -> int:
        """Tokens the current model can take (``contextWindow``, or the model's own window)."""
        return context_window_for(self.settings)

    @property
    def tool_names(self) -> list[str]:
        return list(self.settings.default_tools)

    def _restore_model_from_session(self) -> None:
        latest = self.session.latest_model()
        if latest:
            self.settings.provider, self.settings.model = latest

    def reload_resources(self) -> None:
        self.context_files = load_context_files(self.cwd, project=self.trusted)
        self.skills = load_skills(self.cwd, project=self.trusted)
        self.templates = load_prompt_templates(self.cwd, project=self.trusted)
        self._agent = None

    # ----- folder trust -------------------------------------------------------
    def untrusted_files(self) -> list[Path]:
        """Project files pipy is ignoring because this folder is not trusted (empty if trusted)."""
        return [] if self.trusted else trust.project_files(self.cwd)

    def trust_folder(self) -> list[Path]:
        """Trust this folder from now on and load its instructions, skills and prompt templates.

        Returns the files that only take effect after a restart (``.env``, ``.pipy/settings.json``).
        """
        pending = [p for p in self.untrusted_files() if p.name in (".env", "settings.json")]
        trust.trust(self.cwd)
        self.trusted = True
        self.reload_resources()
        return pending

    def forget_trust(self) -> bool:
        """Stop trusting this folder (from the next start, or now for instructions and skills)."""
        removed = trust.forget(self.cwd)
        self.trusted = trust.is_trusted(self.cwd)
        self.reload_resources()
        return removed

    # ----- sandbox ----------------------------------------------------------------
    def _new_sandbox(self) -> DockerSandbox:
        s = self.settings.sandbox
        return DockerSandbox(self.cwd, SandboxConfig(image=s.image, network=s.network, memory=s.memory,
                                                     cpus=s.cpus))

    def set_sandbox(self, enabled: bool) -> None:
        """Turn the Docker sandbox on or off for this run. Raises SandboxError if Docker is unusable."""
        if enabled and self.sandbox is None:
            sandbox = self._new_sandbox()
            sandbox.start()
            self.sandbox = sandbox
        elif not enabled and self.sandbox is not None:
            self.sandbox.stop()
            self.sandbox = None
        self.settings.sandbox.enabled = enabled
        self._agent = None  # the bash tool's description changes
        log.info("Sandbox %s", "on" if enabled else "off")

    def close(self) -> None:
        """Release what the session holds outside Python (the sandbox container)."""
        if self.sandbox is not None:
            self.sandbox.stop()

    def tool_definitions(self) -> list[ToolDefinition]:
        ctx = ToolContext(
            cwd=self.cwd,
            restrict_to_workspace=self.settings.restrict_to_workspace,
            shell_path=self.settings.shell_path,
            bash_timeout_default=self.settings.bash_timeout or None,  # 0 means no limit
            before_write=self.changes.before_write,
            sandbox=self.sandbox,
        )
        return create_tools(self.tool_names, ctx)

    def system_prompt(self, tools: list[ToolDefinition] | None = None) -> str:
        return build_system_prompt(
            PromptInputs(
                cwd=self.cwd,
                tools=tools if tools is not None else self.tool_definitions(),
                context_files=self.context_files,
                skills=self.skills,
                custom_prompt=self.settings.system_prompt,
                append_prompt=self.settings.append_system_prompt,
                model_label=self.model_label,
            )
        )

    @property
    def model(self) -> BaseChatModel:
        if self._model is None:
            self._model = self._model_factory(self.settings)
        return self._model

    @property
    def agent(self) -> Agent:
        if self._agent is None:
            tools = self.tool_definitions()
            self._agent = Agent(
                self.model,
                [t.tool for t in tools],
                self.system_prompt(tools),
                max_turns=self.settings.max_turns,
                approve=self._approve,
            )
        return self._agent

    # ----- approvals -----------------------------------------------------------
    @property
    def confirm_mode(self) -> str:
        mode = (self.settings.confirm_commands or "risky").lower()
        return mode if mode in CONFIRM_MODES else "risky"

    def _approve(self, name: str, args: dict[str, Any], write: Callable[[Any], None]) -> str | None:
        """Agent hook: ask the user before risky tool calls. Returns the denial text, if any."""
        check = check_tool_call(name, args, self.cwd, mode=self.confirm_mode,
                                restrict_to_workspace=self.settings.restrict_to_workspace)
        if check is None:
            return None
        what = "command" if name == "bash" else "action"
        if self.approvals.is_allowed(check.rule):
            log.info("Allowed for this session (%s): %s", check.rule, preview(check.subject))
            return None
        if not self.can_ask:
            log.warning("Refused without asking (%s, nobody can approve here): %s", check.rule, preview(check.subject))
            return (
                f"Error: not done. {check.explanation} It needs the user's approval, but nobody can approve "
                f"in this mode. Do not try to work around this; tell the user the {what} you wanted to do. "
                "(The user can turn these checks off with --confirm off.)"
            )
        ticket = self.approvals.open(check.rule)
        log.info("Waiting for approval (%s): %s", check.rule, preview(check.subject))
        reason = check.explanation.removeprefix("This command ").rstrip(".")
        write(ApprovalRequest(ticket.id, name, check.subject, reason, check.rule, check.title, check.explanation))
        if self.approvals.wait(ticket) == "no":
            return (
                f"Error: the user declined this {what}. Do not retry it or work around it; "
                "explain what you wanted to do and ask the user how to continue."
            )
        return None

    def resolve_approval(self, ticket_id: str, decision: str) -> bool:
        """Answer an ApprovalRequest: "yes" (this once), "always" (this kind, until pipy exits) or "no"."""
        return self.approvals.resolve(ticket_id, decision)

    def set_model(self, ref: str) -> None:
        provider, model = parse_model_ref(ref, self.settings.provider, self.settings)
        old = (self.settings.provider, self.settings.model)
        self.settings.provider, self.settings.model = provider, model
        try:
            self._model = self._model_factory(self.settings)
        except Exception:
            self.settings.provider, self.settings.model = old
            raise
        self._agent = None
        self.session.append_model_change(provider, model)
        log.info("Model switched: %s/%s -> %s", old[0], old[1], self.model_label)

    # ----- input expansion ---------------------------------------------------
    def expand_input(self, text: str) -> str:
        """Expand ``/template args`` and ``/skill:name args``; other text is returned unchanged."""
        if not text.startswith("/"):
            return text
        command, _, rest = text[1:].partition(" ")
        if command.startswith("skill:"):
            name = command[len("skill:"):]
            skill = next((s for s in self.skills if s.name == name), None)
            if skill is None:
                raise ValueError(f"Unknown skill: {name}")
            _, body = parse_frontmatter(skill.file_path.read_text(encoding="utf-8"))
            expanded = (
                f'<skill name="{skill.name}" location="{skill.file_path.as_posix()}">\n'
                f"References are relative to {skill.base_dir.as_posix()}.\n\n{body.strip()}\n</skill>"
            )
            return f"{expanded}\n\n{rest.strip()}" if rest.strip() else expanded
        template = self.templates.get(command)
        if template is not None:
            return expand_template(template.body, split_args(rest))
        return text

    # ----- running ------------------------------------------------------------
    def context_tokens(self) -> int:
        return estimate_tokens(self.session.build_context()) + len(self.agent.system_prompt) // 4

    def prompt(self, text: str) -> Iterator[AgentEvent]:
        """Send a user message and stream the agent's events until the run ends."""
        self.session.append_message(HumanMessage(content=text))
        if self.settings.provider == "ollama" and ollama_model_loaded(self.settings, self.settings.model) is False:
            yield Notice(f"Loading {self.settings.model} into memory; the first reply can take a minute.")
        stats = _RunStats(self.model_label)
        log.info("▶ Run started  %s  %r", self.model_label, preview(text))
        finished = False
        try:
            for event in self.agent.stream(self.session.build_context()):
                if isinstance(event, AssistantMessage):
                    stats.usage.add(*stamp(event.message, self.model_label, self.settings), self.model_label)
                    self.session.append_message(event.message)
                elif isinstance(event, ToolEnd):
                    self.session.append_message(event.result)
                elif isinstance(event, AgentEnd):
                    yield self._usage_report(stats.usage)
                stats.observe(event)
                yield event
            finished = True
        except KeyboardInterrupt:
            stats.end("aborted")
            yield self._usage_report(stats.usage)
            yield AgentEnd("aborted")
            return
        except Exception as error:  # noqa: BLE001 - surface provider errors to the UI
            message = self._describe_error(error)
            log_exception(log, "✖ Run failed after %s: %s", stats.elapsed(), message)
            stats.end("error", log_it=False)
            yield self._usage_report(stats.usage)
            yield AgentEnd("error", message)
            return
        finally:
            self.approvals.cancel_all()  # a stopped run must not leave a tool waiting
            if not finished and not stats.ended:
                stats.end("stopped by the UI")
        yield from self._auto_compact()

    # ----- token usage and cost ----------------------------------------------------
    def usage(self) -> Usage:
        """Tokens and cost of every model call saved in this session (all branches)."""
        return session_usage(self.session.entries, self.model_label, self.settings)

    def _usage_report(self, run: Usage) -> UsageReport:
        return UsageReport(run.to_dict(), self.usage().to_dict())

    def _describe_error(self, error: Exception) -> str:
        text = f"{type(error).__name__}: {error}"
        if "does not support tools" in text.lower():
            text += (f" ({self.settings.model} cannot use tools, so it cannot work as an agent. Pick another model "
                     "with /model, for example qwen2.5-coder:7b or qwen3:8b, or start pipy with --no-tools to chat.)")
        elif _MODEL_MISSING.search(text):
            model, provider = self.settings.model, self.settings.provider
            if provider == "ollama":
                text += f" ({model} is not installed in Ollama. Install it with `ollama pull {model}`, or pick an"
                text += " installed model with /model.)"
            else:
                text += (f" ({model} is not available to your {provider} API key: it may not exist, be"
                         " retired, or need other access. Pick a model your key can use with /model; /recommend"
                         " checks the recommended ones.)")
        elif self.settings.provider == "ollama" and "connect" in text.lower():
            text += " (is Ollama running? Start it with `ollama serve`, or set baseUrl / OLLAMA_HOST)"
        elif self.settings.provider in ("lmstudio", "llamacpp", "vllm") and "connect" in text.lower():
            text += f" (is the {self.settings.provider} server running? Set providers.{self.settings.provider}.baseUrl)"
        elif "413" in text and "tokens per minute" in text.lower():
            text += (
                " (this request is larger than the provider's per-minute token limit; start a new session or"
                " /compact to shrink the context, ask for less at once, or switch model with /model)"
            )
        elif "failed to parse tool call" in text.lower() or "tool_use_failed" in text.lower():
            text += (
                " (the model kept writing tool calls with invalid JSON, even after retries; try again, ask for"
                " smaller changes at once, or switch to a stronger model with /model)"
            )
        elif "429" in text or "rate limit" in text.lower():
            text += " (the provider's rate limit was hit; wait a moment, or switch model with /model)"
        return text

    def _auto_compact(self) -> Iterator[AgentEvent]:
        tokens = self.context_tokens()
        if not should_compact(tokens, self.context_window, self.settings.compaction):
            return
        yield Notice(f"Context is ~{tokens:,} tokens; compacting older messages...")
        log.info("Context is ~%s tokens (window %s); compacting", f"{tokens:,}", f"{self.context_window:,}")
        try:
            summary = self.compact()
        except Exception as error:  # noqa: BLE001
            log_exception(log, "Auto-compaction failed: %s", error)
            yield Notice(f"Auto-compaction failed: {error}", level="error")
            return
        if summary:
            yield Notice(f"Compacted. Context is now ~{self.context_tokens():,} tokens.")

    def compact(self, instructions: str | None = None) -> str | None:
        """Summarise older history into a compaction entry. Returns the summary or None."""
        plan = plan_compaction(self.session.branch(), self.settings.compaction.keep_recent_tokens)
        if plan is None or not plan.to_summarize:
            return None
        replies: list[Any] = []
        summary = summarize(self.model, plan.to_summarize, plan.previous_summary, instructions,
                            on_response=replies.append)
        used = None
        if replies:
            tokens_in, tokens_out, cached, cost = stamp(replies[0], self.model_label, self.settings)
            used = {"model": self.model_label, "inputTokens": tokens_in, "outputTokens": tokens_out,
                    "cachedTokens": cached, "cost": cost}
            log.info("Compaction used %s", format_usage(_one_call(tokens_in, tokens_out, cached, cost)))
        self.session.append_compaction(summary, plan.first_kept_entry_id, plan.tokens_before, used)
        return summary

    # ----- session switching -----------------------------------------------------
    def switch_session(self, session: SessionManager) -> None:
        self.session = session
        latest = session.latest_model()
        if latest and latest != (self.settings.provider, self.settings.model):
            self.settings.provider, self.settings.model = latest
            self._model = None
        self._agent = None

    def new_session(self) -> None:
        self.switch_session(
            SessionManager.create(self.cwd, persist=self.session.path is not None, root=self.session.root)
        )

    def open_folder(self, folder: Path) -> None:
        """Switch the working folder: tools, context files, skills and sessions follow it.

        Starts a new session in the new folder. Settings (model, tools...) are kept as they are;
        pending change reviews are kept too, since they hold absolute paths.
        """
        target = folder.expanduser().resolve()
        if not target.is_dir():
            raise ValueError(f"Not a folder: {folder}")
        old = self.cwd
        self.cwd = target
        self.trusted = trust.is_trusted(target)
        if self.sandbox is not None:  # the container mounts the old folder; use a new one
            self.sandbox.stop()
            self.sandbox = self._new_sandbox()
        self.reload_resources()
        self.switch_session(
            SessionManager.create(target, persist=self.session.path is not None, root=self.session.root)
        )
        log.info("Opened folder %s (was %s)", target, old)

    def delete_session(self, session_id: str) -> bool:
        """Delete one saved session of this folder for good.

        Deleting the open session starts a new, empty one. Returns True when that happened.
        """
        for info in list_sessions(self.cwd, self.session.root):
            if info.id != session_id:
                continue
            was_current = info.id == self.session.session_id
            info.path.unlink()
            log.info("Deleted session %s (%s)", info.id[:8], info.name or info.first_message[:50] or "untitled")
            if was_current:
                self.new_session()
            return was_current
        raise ValueError(f"No saved session {session_id!r} for this folder.")

    def fork(self, entry_id: str) -> str:
        """Fork into a new session before ``entry_id``; returns that user message's text."""
        new, text = self.session.fork(entry_id)
        self.switch_session(new)
        return text


def _one_call(tokens_in: int, tokens_out: int, cached: int, cost: float | None) -> Usage:
    usage = Usage()
    usage.add(tokens_in, tokens_out, cached, cost)
    return usage


class _RunStats:
    """Turns, tool calls, tokens and timings of one run, logged as it goes."""

    def __init__(self, model_label: str) -> None:
        self.model_label = model_label
        self.start = time.monotonic()
        self.turn_start = self.start
        self.turns = 0
        self.tools = 0
        self.tool_errors = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self.usage = Usage()  # filled by AgentSession.prompt, with costs
        self.ended = False
        self._tool_started: dict[str, tuple[float, str]] = {}

    def elapsed(self) -> str:
        return f"{time.monotonic() - self.start:.1f}s"

    def observe(self, event: AgentEvent) -> None:
        now = time.monotonic()
        if isinstance(event, TurnStart):
            self.turns = event.turn
            self.turn_start = now
            log.debug("Turn %d: calling %s", event.turn, self.model_label)
        elif isinstance(event, AssistantMessage):
            usage: Any = event.message.usage_metadata or {}
            self.tokens_in += int(usage.get("input_tokens", 0) or 0)
            self.tokens_out += int(usage.get("output_tokens", 0) or 0)
            calls = len(event.message.tool_calls)
            tokens = ""
            if usage:
                tokens = f", {usage.get('input_tokens', '?')} in / {usage.get('output_tokens', '?')} out tokens"
            what = f"{calls} tool call{'s' if calls != 1 else ''}" if calls else "final answer"
            log.info("  turn %d: model replied in %.1fs (%s%s)", self.turns, now - self.turn_start, what, tokens)
        elif isinstance(event, ToolStart):
            label = describe_tool(event.name, event.args)
            self._tool_started[event.call_id] = (now, label)
            log.debug("    tool started: %s", label)
        elif isinstance(event, ToolEnd):
            started, label = self._tool_started.pop(event.call_id, (now, event.name))
            self.tools += 1
            result = event.result.content if isinstance(event.result.content, str) else str(event.result.content)
            if event.is_error:
                self.tool_errors += 1
                log.warning("    ✖ %s  failed in %.1fs: %s", label, now - started, preview(result, 160))
            else:
                log.info("    ✓ %s  (%.1fs, %s chars)", label, now - started, f"{len(result):,}")
        elif isinstance(event, AgentEnd):
            self.end(event.reason, log_it=event.reason != "error")

    def end(self, reason: str, *, log_it: bool = True) -> None:
        if self.ended:
            return
        self.ended = True
        if not log_it:
            return
        errors = f", {self.tool_errors} failed" if self.tool_errors else ""
        tokens = ""
        if self.usage.calls:
            tokens = f", {format_usage(self.usage)}"
        elif self.tokens_in or self.tokens_out:
            tokens = f", {self.tokens_in:,} in / {self.tokens_out:,} out tokens"
        summary = f"{self.turns} turns, {self.tools} tool calls{errors}{tokens}, {self.elapsed()}"
        if reason == "stop":
            log.info("■ Run finished  (%s)", summary)
        elif reason == "max_turns":
            log.warning("■ Run stopped: reached the turn limit  (%s)", summary)
        else:
            log.warning("■ Run %s  (%s)", reason, summary)
