from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from pipy.core import trust
from pipy.core.compaction import plan_compaction, serialize_conversation
from pipy.core.events import AgentEnd, Notice
from pipy.core.runtime import AgentSession
from pipy.core.session import SessionManager
from pipy.core.settings import Settings
from pipy.modes.commands import run_command
from tests.fakes import ScriptedChatModel, tool_call


def make_session(workspace: Path, settings: Settings, model: ScriptedChatModel, tmp_path: Path) -> AgentSession:
    manager = SessionManager.create(workspace, root=tmp_path / "sessions")
    return AgentSession(workspace, settings, manager, model_factory=lambda _: model)


def test_prompt_persists_every_message(workspace: Path, settings: Settings, tmp_path: Path) -> None:
    (workspace / "a.txt").write_text("A")
    model = ScriptedChatModel(responses=[tool_call("read", {"path": "a.txt"}), AIMessage(content="It says A.")])
    session = make_session(workspace, settings, model, tmp_path)
    events = list(session.prompt("read a.txt"))
    assert isinstance(events[-1], AgentEnd) and events[-1].reason == "stop"

    reopened = SessionManager.open(session.session.path)  # type: ignore[arg-type]
    kinds = [m.type for m in reopened.build_context()]
    assert kinds == ["human", "ai", "tool", "ai"]

    # The next prompt sends the full history back to the model.
    model.responses.append(AIMessage(content="again"))
    list(session.prompt("and again?"))
    assert [m.type for m in model.requests[-1]] == ["system", "human", "ai", "tool", "ai", "human"]


def test_provider_errors_become_events(workspace: Path, settings: Settings, tmp_path: Path) -> None:
    class Boom(ScriptedChatModel):
        def _next(self, messages):  # type: ignore[no-untyped-def]
            raise ConnectionError("ollama is not running")

    session = make_session(workspace, settings, Boom(), tmp_path)
    end = list(session.prompt("hi"))[-1]
    assert isinstance(end, AgentEnd) and end.reason == "error" and "ollama is not running" in (end.error or "")


def test_expand_templates_and_skills(workspace: Path, settings: Settings, tmp_path: Path) -> None:
    (workspace / ".pipy" / "prompts").mkdir(parents=True)
    (workspace / ".pipy" / "prompts" / "fix.md").write_text("Fix $1 now")
    skill_dir = workspace / ".pipy" / "skills" / "deploy"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("---\nname: deploy\ndescription: Deploy it\n---\nRun ./deploy.sh")
    trust.trust(workspace)
    session = make_session(workspace, settings, ScriptedChatModel(), tmp_path)
    assert session.expand_input("/fix tests") == "Fix tests now"
    expanded = session.expand_input("/skill:deploy to staging")
    assert "Run ./deploy.sh" in expanded and expanded.endswith("to staging")
    assert session.expand_input("plain text") == "plain text"
    with pytest.raises(ValueError, match="Unknown skill"):
        session.expand_input("/skill:missing")
    assert "<available_skills>" in session.system_prompt() and "deploy" in session.system_prompt()


def test_manual_and_auto_compaction(workspace: Path, settings: Settings, tmp_path: Path) -> None:
    settings.compaction.enabled = False
    settings.compaction.keep_recent_tokens = 10
    model = ScriptedChatModel()
    session = make_session(workspace, settings, model, tmp_path)
    for i in range(3):
        model.responses.append(AIMessage(content=f"answer {i} " + "x" * 400))
        list(session.prompt(f"question {i}"))

    # Enable auto-compaction with a window the next run will exceed.
    settings.compaction.enabled = True
    settings.context_window = session.context_tokens() + 50
    settings.compaction.reserve_tokens = 60
    model.responses.append(AIMessage(content="answer 3"))
    model.responses.append(AIMessage(content="## Goal\nsummary text"))
    events = list(session.prompt("question 3"))
    notices = [e.text for e in events if isinstance(e, Notice)]
    assert any("compacting" in n for n in notices)
    context = session.session.build_context()
    assert "summary text" in context[0].content
    assert [m.content for m in context[1:]][0] == "question 2"  # ~keep_recent_tokens kept verbatim
    assert context[-1].content == "answer 3"


def test_plan_compaction_cuts_at_user_message(workspace: Path, tmp_path: Path) -> None:
    manager = SessionManager.create(workspace, root=tmp_path)
    from langchain_core.messages import HumanMessage, ToolMessage

    manager.append_message(HumanMessage(content="q1 " + "x" * 200))
    manager.append_message(tool_call("ls", {}, "c1"))
    manager.append_message(ToolMessage(content="files", tool_call_id="c1", name="ls"))
    kept = manager.append_message(HumanMessage(content="q2"))
    manager.append_message(AIMessage(content="a2"))
    plan = plan_compaction(manager.branch(), keep_recent_tokens=1)
    assert plan is not None and plan.first_kept_entry_id == kept
    assert len(plan.to_summarize) == 3
    text = serialize_conversation(plan.to_summarize)
    assert "[User]: q1" in text and "[Assistant tool call]: ls" in text and "[Tool result ls]: files" in text


def test_slash_commands(workspace: Path, settings: Settings, tmp_path: Path) -> None:
    model = ScriptedChatModel(responses=[AIMessage(content="a1"), AIMessage(content="a2")])
    session = make_session(workspace, settings, model, tmp_path)
    list(session.prompt("first"))
    list(session.prompt("second"))

    assert run_command(session, "hello") is None
    assert run_command(session, "/unknown-thing") is None
    assert "/model" in run_command(session, "/help").output  # type: ignore[union-attr]
    assert "test-model" in run_command(session, "/model").output  # type: ignore[union-attr]
    assert "Messages: 2 user" in run_command(session, "/session").output  # type: ignore[union-attr]
    run_command(session, "/name my work")
    assert session.session.name == "my work"

    listing = run_command(session, "/fork").output  # type: ignore[union-attr]
    assert "1. first" in listing and "2. second" in listing
    outcome = run_command(session, "/fork 2")
    assert outcome is not None and outcome.prefill == "second"
    assert [m.content for m in session.session.build_context()] == ["first", "a1"]

    assert "Started a new session" in run_command(session, "/new").output  # type: ignore[union-attr]
    assert session.session.build_context() == []
    resume_list = run_command(session, "/resume").output  # type: ignore[union-attr]
    assert "my work" in resume_list
    assert run_command(session, "/quit").quit  # type: ignore[union-attr]


def test_set_model_records_change(workspace: Path, settings: Settings, tmp_path: Path) -> None:
    session = make_session(workspace, settings, ScriptedChatModel(), tmp_path)
    session.set_model("openai/gpt-test")
    assert session.model_label == "openai/gpt-test"
    assert session.session.latest_model() == ("openai", "gpt-test")


def test_request_too_large_gets_a_hint(workspace: Path, settings: Settings, tmp_path: Path) -> None:
    class TooBig(ScriptedChatModel):
        def _next(self, messages):  # type: ignore[no-untyped-def]
            raise RuntimeError("Error code: 413 - Request too large ... on tokens per minute (TPM): Limit 8000")

    session = make_session(workspace, settings, TooBig(), tmp_path)
    end = list(session.prompt("hi"))[-1]
    assert isinstance(end, AgentEnd) and end.error is not None and "/compact" in end.error


def test_small_windows_do_not_compact_every_run() -> None:
    from pipy.core.compaction import should_compact
    from pipy.core.settings import CompactionSettings

    defaults = CompactionSettings()
    assert not should_compact(900, 8192, defaults)
    assert not should_compact(900, 16384, defaults)
    assert should_compact(7000, 8192, defaults)       # past 3/4 of a small window
    assert not should_compact(20000, 32768, defaults)  # reserve 8k (a quarter) at 32k
    assert should_compact(25000, 32768, defaults)
    assert not should_compact(110000, 131072, defaults)  # big windows keep the full 16k reserve
    assert should_compact(115000, 131072, defaults)


def test_models_without_tool_support_get_advice(workspace: Path, settings: Settings, tmp_path: Path) -> None:
    error = RuntimeError("registry.ollama.ai/library/phi3:mini does not support tools (status code: 400)")
    session = make_session(workspace, settings, ScriptedChatModel(responses=[error]), tmp_path)
    end = list(session.prompt("hi"))[-1]
    assert isinstance(end, AgentEnd) and end.reason == "error"
    assert "cannot use tools" in (end.error or "") and "/model" in (end.error or "")


@pytest.mark.parametrize(("provider", "error", "advice"), [
    ("groq", "NotFoundError: Error code: 404 - {'error': {'message': 'The model `x` does not exist or you do not "
     "have access to it.', 'code': 'model_not_found'}}", "not available to your groq API key"),
    ("vertex", "ChatGoogleGenerativeAIError: 404 NOT_FOUND. Publisher Model was not found",
     "not available to your vertex API key"),
    ("ollama", "ResponseError: model 'x' not found (status code: 404)", "ollama pull x"),
])
def test_advice_for_models_the_key_cannot_use(workspace: Path, tmp_path: Path, provider: str, error: str,
                                              advice: str) -> None:
    manager = SessionManager.create(workspace, root=tmp_path / "sessions")
    session = AgentSession(workspace, Settings(provider=provider, model="x"), manager,
                           model_factory=lambda _: ScriptedChatModel(responses=[]))
    assert advice in session._describe_error(RuntimeError(error))
    assert "not available" not in session._describe_error(RuntimeError("ValueError: bad JSON"))
