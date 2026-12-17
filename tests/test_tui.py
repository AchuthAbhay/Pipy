from __future__ import annotations

import asyncio
from pathlib import Path

from langchain_core.messages import AIMessage

from pipy.core.runtime import AgentSession
from pipy.core.session import SessionManager
from pipy.core.settings import Settings
from pipy.modes.tui import PipyApp
from tests.fakes import ScriptedChatModel


def test_tui_sends_message_and_runs_commands(workspace: Path, settings: Settings) -> None:
    model = ScriptedChatModel(responses=[AIMessage(content="Hello from the TUI")])
    session = AgentSession(workspace, settings, SessionManager.create(workspace, persist=False), model_factory=lambda _: model)
    app = PipyApp(session)

    async def scenario() -> None:
        async with app.run_test() as pilot:
            prompt = app.query_one("#prompt")
            prompt.value = "hi"  # type: ignore[attr-defined]
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert [m.content for m in session.session.build_context()] == ["hi", "Hello from the TUI"]
            prompt.value = "/session"  # type: ignore[attr-defined]
            await pilot.press("enter")
            await pilot.pause()
            prompt.value = "/quit"  # type: ignore[attr-defined]
            await pilot.press("enter")

    asyncio.run(scenario())
