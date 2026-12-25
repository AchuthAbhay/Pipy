"""The start-screen launcher, the shared terminal style and the REPL rendering (no terminal needed)."""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from rich.console import Console

from pipy import cli
from pipy.core.models import PRESETS
from pipy.core.settings import Settings
from pipy.modes import style
from pipy.modes.keys import normalise
from pipy.modes.launcher import Launcher, LauncherStore, build_rows


@pytest.fixture(autouse=True)
def no_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for preset in PRESETS.values():
        if preset.api_key_env:
            monkeypatch.delenv(preset.api_key_env, raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("PIPY_NO_LAUNCHER", raising=False)


MODELS = {"groq": ["llama-a", "openai/gpt-oss-120b", "qwen/qwen3"], "ollama": ["qwen3:8b"], "lmstudio": []}


def fake_fetch(settings: Settings, name: str) -> list[str]:
    if name in ("llamacpp", "vllm"):
        raise OSError("connection refused")
    return MODELS.get(name, ["m1"])


def make(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **settings_kw: str) -> Launcher:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    settings = Settings(**settings_kw)  # type: ignore[arg-type]
    launcher = Launcher(settings, LauncherStore(tmp_path / "launcher.json"), fetch_models=fake_fetch, background=False)
    launcher.probe_local()
    return launcher


def press(launcher: Launcher, *keys: str) -> object:
    result = None
    for key in keys:
        result = launcher.handle(key)
    return result


def names(launcher: Launcher) -> list[str]:
    return [r.name for r in launcher.visible_rows()]


def test_rows_reflect_keys_and_local_servers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    launcher = make(tmp_path, monkeypatch)
    rows = {r.name: r for r in launcher.rows}
    assert rows["groq"].status == "ready" and rows["groq"].where == "cloud"
    assert rows["openrouter"].status == "missing" and "OPENROUTER_API_KEY" in rows["openrouter"].note
    assert rows["ollama"].status == "ready" and rows["ollama"].note == "1 model"
    assert rows["vllm"].status == "offline"
    # A fresh build (before probing) marks local servers as being checked.
    assert {r.name: r.status for r in build_rows(Settings())}["ollama"] == "checking"


def test_cursor_starts_on_last_used_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    launcher = make(tmp_path, monkeypatch, provider="groq")
    assert launcher.current_row().name == "groq"  # type: ignore[union-attr]


def test_pick_provider_then_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    launcher = make(tmp_path, monkeypatch, provider="groq", model="openai/gpt-oss-120b")
    assert press(launcher, "enter") is None
    assert launcher.screen == "models"
    assert launcher.visible_models()[launcher.models.cursor] == "openai/gpt-oss-120b"  # preselected
    assert press(launcher, "j", "enter") == ("groq", "qwen/qwen3")
    store = LauncherStore(tmp_path / "launcher.json")
    assert store.last == "groq" and store.models["groq"] == "qwen/qwen3"


def test_missing_key_and_offline_server_do_not_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    launcher = make(tmp_path, monkeypatch)
    launcher.providers.cursor = names(launcher).index("openrouter")
    press(launcher, "enter")
    assert launcher.screen == "providers" and "OPENROUTER_API_KEY" in launcher.message
    launcher.providers.cursor = names(launcher).index("vllm")
    press(launcher, "enter")
    assert launcher.screen == "providers" and "not running" in launcher.message


def test_search_sort_ready_only_and_favorites(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    launcher = make(tmp_path, monkeypatch)
    press(launcher, "/", "g", "r", "o")
    assert names(launcher) == ["groq"]
    press(launcher, "esc")
    assert len(names(launcher)) == len(launcher.rows)

    press(launcher, "v")
    assert "openrouter" not in names(launcher) and "vllm" not in names(launcher) and "groq" in names(launcher)
    press(launcher, "v")

    launcher.providers.cursor = names(launcher).index("mistral")
    press(launcher, "f", "s", "s")  # favourite mistral; sort: Ready first -> Name -> Favorites first
    assert launcher.store.sort == "Favorites first"
    assert names(launcher)[0] == "mistral"
    assert launcher.current_row().name == "mistral"  # type: ignore[union-attr]
    saved = LauncherStore(tmp_path / "launcher.json")
    assert saved.favorites == ["mistral"] and saved.sort == "Favorites first"


def test_number_keys_custom_model_and_navigation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    launcher = make(tmp_path, monkeypatch)
    index = names(launcher).index("lmstudio")
    press(launcher, str((index + 1) % 10))
    assert launcher.screen == "models" and launcher.model_provider.name == "lmstudio"  # type: ignore[union-attr]
    assert launcher.visible_models() == []
    # No models listed: typing an id and pressing Enter uses it.
    assert press(launcher, "/", *"my-model", "enter") == ("lmstudio", "my-model")

    launcher = make(tmp_path, monkeypatch)
    press(launcher, "?")
    assert launcher.screen == "help"
    press(launcher, "x")
    assert launcher.screen == "providers"
    launcher.providers.cursor = names(launcher).index("groq")
    press(launcher, "enter", "esc")
    assert launcher.screen == "providers"
    assert press(launcher, "q") == "quit"
    assert press(launcher, "ctrl+c") == "quit"


@pytest.mark.parametrize("size", [(140, 45), (80, 24), (50, 15)])
def test_render_every_screen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: tuple[int, int]) -> None:
    launcher = make(tmp_path, monkeypatch, provider="groq")
    console = Console(file=io.StringIO(), width=size[0], height=size[1], color_system="truecolor")
    for keys in ([], ["i"], ["?"], ["x", "i", "enter"], ["/", "z", "z", "z"]):
        press(launcher, *keys)
        console.print(launcher.render(*size))
    text = console.file.getvalue()  # type: ignore[attr-defined]
    assert "groq" in text and "openai/gpt-oss-120b" in text


def test_style_helpers() -> None:
    assert style.gradient_colour(0) == style.GRADIENT[0]
    assert style.gradient_colour(1) == style.GRADIENT[-1]
    lines = style.banner().plain.split("\n")
    assert len({len(line) for line in lines}) == 1 and len(lines[0]) == style.banner_width()
    assert normalise("\r") == "enter" and normalise("\x7f") == "backspace" and normalise("a") == "a"


def args(*argv: str) -> argparse.Namespace:
    return cli.build_parser().parse_args(list(argv))


def test_when_the_launcher_shows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True, raising=False)
    assert cli._wants_launcher(args())
    assert cli._wants_launcher(args("--ui", "tui"))
    for argv in (["hi"], ["-p", "x"], ["--ui", "web"], ["--model", "groq/x"], ["-c"], ["--no-launcher"]):
        assert not cli._wants_launcher(args(*argv)), argv
    assert cli._wants_launcher(args("--launcher", "-c"))
    monkeypatch.setenv("PIPY_NO_LAUNCHER", "1")
    assert not cli._wants_launcher(args())


def test_cli_uses_the_launcher_choice(monkeypatch: pytest.MonkeyPatch, workspace: Path) -> None:
    from pipy.core import runtime
    from pipy.modes import launcher as launcher_mod

    seen: dict[str, str] = {}
    monkeypatch.chdir(workspace)
    monkeypatch.setattr(launcher_mod, "run_launcher", lambda settings: ("ollama", "picked:1b"))

    def fake_repl(session: runtime.AgentSession, messages: list[str]) -> int:
        seen["model"] = session.model_label
        return 0

    monkeypatch.setattr("pipy.modes.interactive.run_interactive", fake_repl)
    monkeypatch.setattr(runtime.AgentSession, "model", property(lambda self: object()))
    assert cli.main(["--launcher", "--no-session", "--no-log-file"]) == 0
    assert seen["model"] == "ollama/picked:1b"

    monkeypatch.setattr(launcher_mod, "run_launcher", lambda settings: None)
    assert cli.main(["--launcher", "--no-session", "--no-log-file"]) == 0  # quit from the launcher


def test_repl_rendering(workspace: Path) -> None:
    from pipy.core.runtime import AgentSession
    from pipy.core.session import SessionManager
    from pipy.modes.interactive import render_events, welcome
    from tests.fakes import ScriptedChatModel, tool_call

    model = ScriptedChatModel(responses=[tool_call("ls", {}), AIMessage(content="**Done**")])
    session = AgentSession(workspace, Settings(), SessionManager.create(workspace, persist=False), model_factory=lambda _: model)
    console = Console(file=io.StringIO(), width=100, color_system=None)
    console.print(welcome(session, 100))
    render_events(console, session.prompt("list files"))
    text = console.file.getvalue()  # type: ignore[attr-defined]
    assert "● ls ." in text and "⎿" in text and "Done" in text and "1 tool call" in text


def test_recommended_models_come_first_with_a_star(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(MODELS, "groq", ["llama-a", "openai/gpt-oss-20b", "qwen/qwen3"])
    launcher = make(tmp_path, monkeypatch, provider="groq")
    press(launcher, "enter")
    assert launcher.visible_models() == ["openai/gpt-oss-20b", "llama-a", "qwen/qwen3"]
    console = Console(file=io.StringIO(), width=120, height=30, record=True)
    console.print(launcher.render(120, 30))
    assert "★ fastest and cheapest" in console.export_text()
