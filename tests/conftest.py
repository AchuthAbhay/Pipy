from __future__ import annotations

from pathlib import Path

import pytest

from pipy.core.settings import Settings
from pipy.tools import ToolContext


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep tests away from the real ~/.pipy and environment overrides."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("PIPY_AGENT_DIR", str(home / ".pipy" / "agent"))
    for name in ("PIPY_PROVIDER", "PIPY_MODEL", "PIPY_BASE_URL", "OPENAI_API_KEY", "GROQ_API_KEY", "VERTEX_API_KEY", "ANTHROPIC_API_KEY", "OLLAMA_HOST", "PIPY_LOG_LEVEL"):
        monkeypatch.delenv(name, raising=False)
    return home


@pytest.fixture(autouse=True)
def no_ollama_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never ask a real Ollama whether a model is loaded (tests that care patch it themselves)."""
    from pipy.core import runtime

    monkeypatch.setattr(runtime, "ollama_model_loaded", lambda settings, model: None)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "work"
    root.mkdir()
    return root.resolve()


@pytest.fixture
def ctx(workspace: Path) -> ToolContext:
    return ToolContext(cwd=workspace)


@pytest.fixture
def settings() -> Settings:
    return Settings(provider="ollama", model="test-model")
