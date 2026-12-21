"""Token usage and cost: prices, cost maths, session totals, the usage event and /usage."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from pipy.core.events import AgentEnd, UsageReport, event_to_json
from pipy.core.pricing import (
    FREE,
    Price,
    Usage,
    cost_of,
    format_cost,
    format_tokens,
    format_usage,
    price_for,
    session_usage,
    stamp,
)
from pipy.core.runtime import AgentSession
from pipy.core.session import SessionManager
from pipy.core.settings import Settings
from pipy.modes.commands import run_command
from tests.fakes import ScriptedChatModel, tool_call


def usage(inp: int, out: int, cached: int = 0) -> dict[str, Any]:
    data: dict[str, Any] = {"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out}
    if cached:
        data["input_token_details"] = {"cache_read": cached}
    return data


def reply(text: str = "", inp: int = 0, out: int = 0, cached: int = 0, **kwargs: Any) -> AIMessage:
    return AIMessage(content=text, usage_metadata=usage(inp, out, cached), **kwargs)  # type: ignore[arg-type]


# ----- prices ------------------------------------------------------------------------
def test_price_lookup() -> None:
    assert price_for("groq/openai/gpt-oss-120b") == Price(0.33, 0.71)
    assert price_for("anthropic/claude-sonnet-4-5-20250929") == price_for("anthropic/claude-sonnet-4-5")
    assert price_for("ollama/qwen3:8b") is FREE
    assert price_for("lmstudio/anything") is FREE
    assert price_for("groq/llama-3.3-70b-versatile") is None  # no public price
    assert price_for("mystery/model") is None


def test_price_overrides_and_local_providers() -> None:
    settings = Settings()
    settings.pricing = {"groq/llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79, "cachedInput": 0.3},
                        "groq/openai/gpt-oss-120b": {"input": 1, "output": 2},
                        "broken/model": {"input": "lots"}}
    settings.providers = {"homelab": {"base_url": "http://box:8000/v1", "local": True}}
    assert price_for("groq/llama-3.3-70b-versatile", settings) == Price(0.59, 0.79, 0.3)
    assert price_for("groq/openai/gpt-oss-120b", settings) == Price(1.0, 2.0)
    assert price_for("broken/model", settings) is None
    assert price_for("homelab/qwen", settings) is FREE


def test_cost_maths() -> None:
    price = Price(2.0, 10.0, 0.5)
    assert cost_of(price, 1_000_000, 0, 0) == pytest.approx(2.0)
    assert cost_of(price, 0, 1_000_000, 0) == pytest.approx(10.0)
    # 400k of the 1M input came from the prompt cache.
    assert cost_of(price, 1_000_000, 0, 400_000) == pytest.approx(0.6 * 2 + 0.4 * 0.5)
    assert cost_of(Price(1.0, 1.0), 1000, 0, 1000) == pytest.approx(0.001)  # no cached price: full price
    assert cost_of(price, 10, 0, 50) == pytest.approx(10 * 0.5 / 1e6)  # cached never exceeds input
    assert cost_of(None, 10, 10, 0) is None


def test_long_prompts_use_the_long_price() -> None:
    haiku = price_for("anthropic/claude-haiku-5-5")
    assert haiku is not None
    assert cost_of(haiku, 100_000, 0, 0) == pytest.approx(0.01)
    assert cost_of(haiku, 200_000, 0, 0) == pytest.approx(0.1)


def test_formatting() -> None:
    assert [format_tokens(n) for n in (0, 999, 1000, 3400, 1_250_000)] == ["0", "999", "1k", "3.4k", "1.25M"]
    assert [format_cost(c) for c in (0, 0.00123, 0.5, 12.345)] == ["$0", "$0.0012", "$0.50", "$12.35"]
    u = Usage()
    u.add(3400, 85, 0, 0.00118)
    assert format_usage(u) == "3.4k in · 85 out · $0.0012"
    local = Usage()
    local.add(100, 10, 0, 0.0)
    assert format_usage(local).endswith("free")
    unknown = Usage()
    unknown.add(100, 10, 0, None)
    assert format_usage(unknown).endswith("cost unknown")
    unknown.add(100, 10, 50, 0.5)
    assert "1 (some prices unknown)" not in format_usage(unknown)
    assert format_usage(unknown).endswith("$0.50+ (some prices unknown)")
    assert "50 cached" in format_usage(unknown)


def test_stamp_records_model_and_cost() -> None:
    message = reply("hi", 1_000_000, 1_000_000)
    counts = stamp(message, "groq/openai/gpt-oss-120b")
    assert counts[:3] == (1_000_000, 1_000_000, 0)
    assert counts[3] == pytest.approx(1.04)
    assert message.response_metadata["pipy"] == {"model": "groq/openai/gpt-oss-120b", "cost": pytest.approx(1.04)}


def test_session_usage_counts_every_branch_and_model() -> None:
    def ai(message: AIMessage) -> dict[str, Any]:
        return {"type": "message", "message": {"type": "ai", "data": message.model_dump()}}

    stamped = reply("a", 1_000_000, 0)
    stamp(stamped, "openai/gpt-4o")
    entries = [
        {"type": "message", "message": {"type": "human", "data": {"content": "hi"}}},
        ai(stamped),                                                    # stamped: $2.50
        {"type": "model_change", "provider": "ollama", "modelId": "qwen3"},
        ai(reply("b", 500, 50)),                                        # unstamped, local: free
        {"type": "compaction", "summary": "...", "usage": {"model": "openai/gpt-4o", "inputTokens": 1_000_000,
                                                            "outputTokens": 0, "cachedTokens": 0, "cost": 2.5}},
        ai(AIMessage(content="no usage")),                              # not counted
    ]
    total = session_usage(entries, "groq/openai/gpt-oss-120b")
    assert total.calls == 3
    assert total.input_tokens == 2_000_500 and total.output_tokens == 50
    assert total.cost == pytest.approx(5.0) and total.cost_known
    assert set(total.by_model) == {"openai/gpt-4o", "ollama/qwen3"}
    assert total.by_model["openai/gpt-4o"].calls == 2


# ----- the session: usage event, saved stamps, /usage ------------------------------------
def make_session(workspace: Path, settings: Settings, model: ScriptedChatModel, tmp_path: Path) -> AgentSession:
    manager = SessionManager.create(workspace, root=tmp_path / "sessions")
    return AgentSession(workspace, settings, manager, model_factory=lambda _: model)


def test_run_reports_usage_before_it_ends(workspace: Path, tmp_path: Path) -> None:
    (workspace / "a.txt").write_text("A")
    settings = Settings(provider="groq", model="openai/gpt-oss-120b")
    first = AIMessage(content="", tool_calls=tool_call("read", {"path": "a.txt"}).tool_calls,
                      usage_metadata=usage(1_000_000, 0))
    model = ScriptedChatModel(responses=[first, reply("It says A.", 0, 1_000_000)])
    session = make_session(workspace, settings, model, tmp_path)
    events = list(session.prompt("read a.txt"))
    report = next(e for e in events if isinstance(e, UsageReport))
    assert events.index(report) == len(events) - 2 and isinstance(events[-1], AgentEnd)
    assert report.run["calls"] == 2
    assert report.run["inputTokens"] == 1_000_000 and report.run["outputTokens"] == 1_000_000
    assert report.run["cost"] == pytest.approx(1.04) and report.run["costText"] == "$1.04"
    assert report.session["cost"] == pytest.approx(1.04)
    assert event_to_json(report)["type"] == "usage"

    # A second run adds to the session; the totals survive reopening the file.
    model.responses.append(reply("again", 1_000_000, 0))
    events = list(session.prompt("again"))
    report = next(e for e in events if isinstance(e, UsageReport))
    assert report.run["cost"] == pytest.approx(0.33)
    assert report.session["cost"] == pytest.approx(1.37)
    reopened = SessionManager.open(session.session.path)  # type: ignore[arg-type]
    assert session_usage(reopened.entries, "x/y").cost == pytest.approx(1.37)

    out = run_command(session, "/usage").output  # type: ignore[union-attr]
    assert "$1.37" in out and "3 model calls" in out and "$0.33 in / $0.71 out" in out
    assert run_command(session, "/cost").output == out  # type: ignore[union-attr]


def test_errors_still_report_usage(workspace: Path, tmp_path: Path) -> None:
    model = ScriptedChatModel(responses=[RuntimeError("provider down")])
    session = make_session(workspace, Settings(provider="ollama", model="m"), model, tmp_path)
    events = list(session.prompt("hi"))
    assert isinstance(events[-2], UsageReport) and events[-2].run["calls"] == 0
    assert isinstance(events[-1], AgentEnd) and events[-1].reason == "error"


def test_usage_command_for_unpriced_models(workspace: Path, tmp_path: Path) -> None:
    settings = Settings(provider="groq", model="llama-3.3-70b-versatile")
    session = make_session(workspace, settings, ScriptedChatModel(responses=[reply("hi", 100, 10)]), tmp_path)
    assert "No model calls" in run_command(session, "/usage").output  # type: ignore[union-attr]
    list(session.prompt("hi"))
    out = run_command(session, "/usage").output  # type: ignore[union-attr]
    assert "cost unknown" in out and '"pricing"' in out


def test_compaction_counts_its_model_call(workspace: Path, tmp_path: Path) -> None:
    settings = Settings(provider="groq", model="openai/gpt-oss-120b")
    model = ScriptedChatModel(responses=[reply(f"answer {i}", 1000, 10) for i in range(3)])
    session = make_session(workspace, settings, model, tmp_path)
    for i in range(3):
        list(session.prompt(f"question {i} " + "x" * 4000))
    before = session.usage().calls
    settings.compaction.keep_recent_tokens = 10
    model.responses.append(reply("summary", 5000, 200))
    assert session.compact() == "summary"
    after = session.usage()
    assert after.calls == before + 1
    assert after.input_tokens == 3000 + 5000
