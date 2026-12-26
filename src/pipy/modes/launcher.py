"""Full-screen start screen: pick a provider, then a model, then start chatting.

The state machine (:class:`Launcher`) is independent of the terminal: it takes key names and
renders to a Rich renderable, so tests drive it without a TTY. :func:`run_launcher` wires it to
the real keyboard and screen.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.padding import Padding
from rich.panel import Panel
from rich.rule import Rule
from rich.style import Style
from rich.table import Table
from rich.text import Text

from pipy import __version__
from pipy.config import agent_dir
from pipy.core.models import (
    NATIVE_CLOUD,
    ModelConfigError,
    known_providers,
    list_provider_models,
    ollama_base_url,
    recommendation,
    resolve_openai_compatible,
)
from pipy.core.settings import Settings
from pipy.log import get_logger
from pipy.modes import style as S

log = get_logger("launcher")

DESCRIPTIONS = {
    "ollama": "Local models through Ollama",
    "openai": "OpenAI API: GPT models",
    "anthropic": "Anthropic API: Claude models",
    "vertex": "Google Vertex AI: Gemini models",
    "groq": "Groq cloud: very fast open models",
    "openrouter": "OpenRouter: hundreds of models, one key",
    "together": "Together AI: open models",
    "deepseek": "DeepSeek API",
    "cerebras": "Cerebras inference cloud",
    "fireworks": "Fireworks AI: open models",
    "mistral": "Mistral AI: Devstral, Codestral, Mistral",
    "lmstudio": "LM Studio local server",
    "llamacpp": "llama.cpp local server",
    "vllm": "vLLM local server",
}
SORTS = ("Ready first", "Name", "Favorites first", "Local first")
Choice = tuple[str, str]  # (provider, model)


@dataclass
class ProviderRow:
    name: str
    description: str
    where: str  # "local" | "cloud"
    base_url: str
    key_env: str | None
    status: str = "checking"  # ready | missing | offline | checking
    note: str = ""


def build_rows(settings: Settings) -> list[ProviderRow]:
    """One row per provider. Cloud readiness = key is set; local servers start as "checking"."""
    rows: list[ProviderRow] = []
    for name in known_providers(settings):
        own = settings.providers.get(name) or {}
        description = str(own.get("description") or DESCRIPTIONS.get(name, "Custom OpenAI-compatible endpoint"))
        if name == "ollama":
            rows.append(ProviderRow(name, description, "local", ollama_base_url(settings), None))
            continue
        if name in NATIVE_CLOUD:
            env, default_url = NATIVE_CLOUD[name]
            url = own.get("base_url") or default_url
            rows.append(ProviderRow(name, description, "cloud", str(url), env))
        else:
            try:
                endpoint = resolve_openai_compatible(settings, name)
            except ModelConfigError as error:
                rows.append(ProviderRow(name, description, "cloud", "", None, "offline", str(error)))
                continue
            assert endpoint is not None
            where = "local" if endpoint.local else "cloud"
            rows.append(ProviderRow(name, description, where, endpoint.base_url, endpoint.api_key_env))
        row = rows[-1]
        if row.where == "cloud":
            if row.key_env and not os.environ.get(row.key_env):
                row.status, row.note = "missing", f"set {row.key_env} in .env"
            else:
                row.status = "ready"
    return rows


class LauncherStore:
    """Favourites, the last choice and the last model per provider, in ~/.pipy/agent/launcher.json."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or agent_dir() / "launcher.json"
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        self.favorites: list[str] = [str(x) for x in data.get("favorites", [])]
        self.last: str | None = data.get("last")
        self.models: dict[str, str] = {str(k): str(v) for k, v in (data.get("models") or {}).items()}
        self.sort: str = data.get("sort") if data.get("sort") in SORTS else SORTS[0]
        self.ready_only: bool = bool(data.get("readyOnly", False))

    def save(self) -> None:
        data = {
            "favorites": self.favorites, "last": self.last, "models": self.models,
            "sort": self.sort, "readyOnly": self.ready_only,
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except OSError as error:
            log.warning("Could not save %s: %s", self.path, error)


class _ListState:
    """Cursor, scroll offset and search box of one list."""

    def __init__(self) -> None:
        self.cursor = 0
        self.offset = 0
        self.query = ""
        self.searching = False

    def clamp(self, count: int) -> None:
        self.cursor = max(0, min(self.cursor, count - 1)) if count else 0

    def window(self, count: int, height: int) -> range:
        height = max(height, 1)
        if self.cursor < self.offset:
            self.offset = self.cursor
        elif self.cursor >= self.offset + height:
            self.offset = self.cursor - height + 1
        self.offset = max(0, min(self.offset, max(count - height, 0)))
        return range(self.offset, min(count, self.offset + height))


ModelFetcher = Callable[[Settings, str], list[str]]


class Launcher:
    def __init__(
        self,
        settings: Settings,
        store: LauncherStore | None = None,
        fetch_models: ModelFetcher | None = None,
        background: bool = True,
    ) -> None:
        self.settings = settings
        self.store = store or LauncherStore()
        self.fetch_models: ModelFetcher = fetch_models or (lambda s, name: list_provider_models(s, name))
        self.background = background  # False in tests: work runs inline
        self.lock = threading.RLock()
        self.rows = build_rows(settings)
        self.screen = "providers"  # providers | models | help
        self.details = False
        self.message = ""
        self.providers = _ListState()
        self.models = _ListState()
        self.model_provider: ProviderRow | None = None
        self.model_ids: list[str] | None = None  # None while loading
        self.model_error = ""
        self.list_height = 12
        self._generation = 0
        start = self.store.last or settings.provider
        names = [r.name for r in self.visible_rows()]
        if start in names:
            self.providers.cursor = names.index(start)

    # ----- background work ---------------------------------------------------
    def _run(self, job: Callable[[], None]) -> None:
        if self.background:
            threading.Thread(target=job, daemon=True).start()
        else:
            job()

    def probe_local(self) -> None:
        """Check which local servers are running (and how many models they have)."""
        for row in self.rows:
            if row.where != "local":
                continue
            row.status, row.note = "checking", ""

            def job(row: ProviderRow = row) -> None:
                try:
                    count = len(self.fetch_models(self.settings, row.name))
                    status, note = "ready", f"{count} model{'s' if count != 1 else ''}"
                except Exception as error:  # noqa: BLE001 - any failure means "not running"
                    log.debug("%s not reachable: %s", row.name, error)
                    status, note = "offline", "not running"
                with self.lock:
                    row.status, row.note = status, note

            self._run(job)

    def _load_models(self, row: ProviderRow) -> None:
        self._generation += 1
        generation = self._generation
        self.model_ids, self.model_error = None, ""

        def job() -> None:
            try:
                ids, error = self.fetch_models(self.settings, row.name), ""
            except Exception as exc:  # noqa: BLE001 - shown to the user
                ids, error = [], str(exc) or exc.__class__.__name__
            with self.lock:
                if generation != self._generation:
                    return
                self.model_ids, self.model_error = ids, error
                preferred = self.store.models.get(row.name) or (
                    self.settings.model if self.settings.provider == row.name else None
                )
                visible = self.visible_models()
                if preferred in visible:
                    self.models.cursor = visible.index(preferred)

        self._run(job)

    # ----- data views --------------------------------------------------------
    def visible_rows(self) -> list[ProviderRow]:
        rows = list(self.rows)
        query = self.providers.query.lower()
        if query:
            rows = [r for r in rows if query in r.name.lower() or query in r.description.lower()]
        if self.store.ready_only:
            rows = [r for r in rows if r.status != "missing" and r.status != "offline"]
        favs = self.store.favorites
        order = {
            "Name": lambda r: (r.name,),
            "Ready first": lambda r: (r.status != "ready", r.name),
            "Favorites first": lambda r: (r.name not in favs, r.name),
            "Local first": lambda r: (r.where != "local", r.name),
        }[self.store.sort]
        return sorted(rows, key=order)

    def visible_models(self) -> list[str]:
        ids = self.model_ids or []
        if self.model_provider is not None:  # recommended for coding first (stable sort keeps the rest)
            name = self.model_provider.name
            ids = sorted(ids, key=lambda m: recommendation(name, m, self.settings) is None)
        query = self.models.query.lower()
        return [m for m in ids if query in m.lower()] if query else list(ids)

    def current_row(self) -> ProviderRow | None:
        rows = self.visible_rows()
        self.providers.clamp(len(rows))
        return rows[self.providers.cursor] if rows else None

    # ----- input -------------------------------------------------------------
    def handle(self, key: str) -> Choice | str | None:
        """Apply one key. Returns a (provider, model) choice, "quit", or None to keep going."""
        with self.lock:
            self.message = ""
            if key == "ctrl+c":
                return "quit"
            if self.screen == "help":
                self.screen = "models" if self.model_provider else "providers"
                return None
            if self.screen == "models":
                return self._handle_models(key)
            return self._handle_providers(key)

    def _move(self, state: _ListState, key: str, count: int) -> bool:
        steps = {"up": -1, "down": 1, "pageup": -self.list_height, "pagedown": self.list_height}
        if not state.searching:
            steps.update({"k": -1, "j": 1})
        if key in steps:
            state.cursor += steps[key]
        elif key == "home" or (key == "g" and not state.searching):
            state.cursor = 0
        elif key == "end" or (key == "G" and not state.searching):
            state.cursor = count - 1
        else:
            return False
        state.clamp(count)
        return True

    def _search_key(self, state: _ListState, key: str) -> bool:
        """Typing into the search box. Returns True when the key was consumed."""
        if not state.searching:
            if key == "/":
                state.searching = True
                return True
            return False
        if key == "esc":
            state.query, state.searching = "", False
        elif key == "backspace":
            state.query = state.query[:-1]
        elif len(key) == 1 and key.isprintable():
            state.query += key
        else:
            return False
        state.cursor = 0
        return True

    def _handle_providers(self, key: str) -> Choice | str | None:
        rows = self.visible_rows()
        state = self.providers
        if self._move(state, key, len(rows)) or self._search_key(state, key):
            return None
        if key == "enter" and state.searching:
            state.searching = False
            return None
        if state.searching and key != "enter":
            return None
        if key in ("q", "esc"):
            return "quit"
        if key.isdigit() and len(key) == 1:
            index = (int(key) or 10) - 1
            if index < len(rows):
                state.cursor = index
                self._open(rows[index])
            return None
        row = self.current_row()
        if key in ("enter", "right", "l") and row:
            self._open(row)
            return None
        if key == "?":
            self.screen = "help"
        elif key == "f" and row:
            if row.name in self.store.favorites:
                self.store.favorites.remove(row.name)
                self.message = f"Removed {row.name} from favorites"
            else:
                self.store.favorites.append(row.name)
                self.message = f"Added {row.name} to favorites"
            self.store.save()
        elif key == "s":
            self.store.sort = SORTS[(SORTS.index(self.store.sort) + 1) % len(SORTS)]
            self.store.save()
            self._keep_cursor_on(row)
        elif key == "v":
            self.store.ready_only = not self.store.ready_only
            self.store.save()
            self._keep_cursor_on(row)
        elif key == "i":
            self.details = not self.details
        elif key == "r":
            self.rows = build_rows(self.settings)
            self.probe_local()
            self.message = "Refreshed"
        return None

    def _keep_cursor_on(self, row: ProviderRow | None) -> None:
        names = [r.name for r in self.visible_rows()]
        if row and row.name in names:
            self.providers.cursor = names.index(row.name)
        self.providers.clamp(len(names))

    def _open(self, row: ProviderRow) -> None:
        if row.status == "missing":
            self.message = f"{row.name} needs an API key: {row.note}"
            return
        if row.status == "offline":
            self.message = f"{row.name} is not running at {row.base_url}"
            return
        self.screen = "models"
        self.model_provider = row
        self.models = _ListState()
        self._load_models(row)

    def _handle_models(self, key: str) -> Choice | str | None:
        row = self.model_provider
        assert row is not None
        models = self.visible_models()
        state = self.models
        if self._move(state, key, len(models)) or self._search_key(state, key):
            return None
        if key == "enter":
            if models:
                return self._choose(row, models[state.cursor])
            if state.query.strip():  # nothing matches: use the typed id as is
                return self._choose(row, state.query.strip())
            return None
        if state.searching:
            return None
        if key in ("esc", "left", "h", "backspace"):
            self.screen, self.model_provider = "providers", None
        elif key == "q":
            return "quit"
        elif key == "?":
            self.screen = "help"
        elif key == "r":
            self._load_models(row)
        elif key.isdigit() and len(key) == 1:
            index = (int(key) or 10) - 1
            if index < len(models):
                return self._choose(row, models[index])
        return None

    def _choose(self, row: ProviderRow, model: str) -> Choice:
        self.store.last = row.name
        self.store.models[row.name] = model
        self.store.save()
        log.info("Launcher chose %s/%s", row.name, model)
        return row.name, model

    # ----- rendering ---------------------------------------------------------
    def render(self, width: int, height: int) -> RenderableType:
        with self.lock:
            return self._render(width, height)

    def _render(self, width: int, height: int) -> RenderableType:
        tall = height >= 30 and width >= S.banner_width() + 4
        parts: list[RenderableType] = []
        if tall:
            parts += [S.banner(), Text("")]
        else:
            title = S.gradient_text("PIPY")
            title.append(f"  v{__version__}", Style(color=S.DIM))
            parts.append(title)
        if self.screen == "help":
            parts.append(self._help())
            return Padding(Group(*parts), (1, 2))

        if self.screen == "models":
            row = self.model_provider
            assert row is not None
            subtitle = Text("Choose a model from ", Style(color=S.DIM))
            subtitle.append(row.name, Style(color=S.ACCENT, bold=True))
            subtitle.append(f"  {row.where} · {row.base_url}", Style(color=S.FAINT))
        else:
            subtitle = Text("Pick a provider, then a model, and start coding", Style(color=S.DIM))
        parts.append(subtitle)
        parts.append(Text(""))
        parts.append(self._status_line(width - 4))
        parts.append(Text(""))

        fixed = (8 if tall else 2) + 4 + 1 + 6 + (7 if self.details and self.screen == "providers" else 0)
        self.list_height = max(height - fixed - 4, 3)
        parts.append(self._provider_table() if self.screen == "providers" else self._model_table())
        if self.details and self.screen == "providers":
            parts.append(self._details())
        parts.append(Rule(style=S.FAINT))
        parts.append(self._footer())
        return Padding(Group(*parts), (1, 2))

    def _status_line(self, width: int) -> Table:
        grid = Table.grid(expand=True)
        grid.add_column(ratio=1)
        grid.add_column(justify="right")
        left = Text()
        state = self.models if self.screen == "models" else self.providers
        if state.searching or state.query:
            left.append("Search: ", Style(color=S.DIM))
            left.append(state.query, Style(color="white", bold=True))
            if state.searching:
                left.append("▏", Style(color=S.ACCENT, blink=True))
        elif self.screen == "providers":
            left.append("Sort: ", Style(color=S.DIM))
            left.append(self.store.sort, Style(color=S.ACCENT))
            if self.store.ready_only:
                left.append("   Showing: ", Style(color=S.DIM))
                left.append("ready only", Style(color=S.ACCENT))
        else:
            count = "loading…" if self.model_ids is None else f"{len(self.visible_models())} models"
            left.append(count, Style(color=S.DIM))
        if self.message:
            left.append("   " + self.message, Style(color=S.WAITING))
        right = Text("Press ", Style(color=S.DIM))
        right.append("?", Style(color=S.ACCENT, bold=True))
        right.append(" for help", Style(color=S.DIM))
        grid.add_row(left, right)
        return grid

    def _dot(self, status: str) -> Text:
        if status == "ready":
            return Text("●", Style(color=S.READY))
        if status == "checking":
            return Text("◌", Style(color=S.WAITING))
        return Text("○", Style(color=S.OFFLINE))

    def _provider_table(self) -> RenderableType:
        rows = self.visible_rows()
        if not rows:
            return Text("  No providers match.", Style(color=S.DIM))
        self.providers.clamp(len(rows))
        table = Table.grid(padding=(0, 1), expand=True)
        table.add_column(width=2, justify="right")  # number
        table.add_column(width=1)  # cursor
        table.add_column(width=1)  # status
        table.add_column(min_width=12, no_wrap=True)  # name
        table.add_column(width=3, no_wrap=True)  # badges
        table.add_column(width=5, no_wrap=True)  # local / cloud
        table.add_column(ratio=3, no_wrap=True, overflow="ellipsis")  # description
        table.add_column(ratio=2, no_wrap=True, overflow="ellipsis")  # model / note
        for i in self.providers.window(len(rows), self.list_height):
            row = rows[i]
            selected = i == self.providers.cursor
            number = Text(str((i + 1) % 10) if i < 10 else "", Style(color=S.FAINT))
            cursor = Text(">" if selected else "", Style(color=S.ACCENT, bold=True))
            name = Text(row.name, Style(color=S.ACCENT, bold=True) if selected else Style(color="#e6e6ef"))
            badges = Text()
            if row.name in self.store.favorites:
                badges.append("★", Style(color="#ffaf00"))
            if row.name == self.store.last:
                badges.append("↺", Style(color=S.VIOLET))
            where = Text(row.where, Style(color="#5fafff" if row.where == "cloud" else "#87d787"))
            description = Text(row.description, Style(color="#a8a8b8" if selected else S.DIM))
            if row.status in ("missing", "offline"):
                extra = Text(row.note, Style(color=S.OFFLINE))
            elif row.status == "checking":
                extra = Text("checking…", Style(color=S.WAITING))
            else:
                remembered = self.store.models.get(row.name) or (
                    self.settings.model if row.name == self.settings.provider else ""
                )
                extra = Text(remembered or row.note, Style(color=S.VIOLET if remembered else S.DIM))
            table.add_row(
                number, cursor, self._dot(row.status), name, badges, where, description, extra,
                style=Style(bgcolor=S.SELECTED_BG) if selected else None,
            )
        return table

    def _model_table(self) -> RenderableType:
        row = self.model_provider
        assert row is not None
        if self.model_ids is None:
            return Text(f"  Asking {row.name} for its models…", Style(color=S.WAITING))
        models = self.visible_models()
        if not models:
            lines = Text()
            if self.model_error:
                lines.append(f"  Could not list models: {self.model_error}\n", Style(color=S.OFFLINE))
            elif self.models.query:
                lines.append("  No model matches. ", Style(color=S.DIM))
            else:
                lines.append("  This provider listed no models. ", Style(color=S.DIM))
            lines.append("  Press / and type a model id, then Enter to use it.", Style(color=S.DIM))
            return lines
        self.models.clamp(len(models))
        remembered = self.store.models.get(row.name)
        table = Table.grid(padding=(0, 1), expand=True)
        table.add_column(width=2, justify="right")
        table.add_column(width=1)
        table.add_column(width=1)
        table.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
        for i in self.models.window(len(models), self.list_height):
            model = models[i]
            selected = i == self.models.cursor
            label = Text(model, Style(color=S.ACCENT, bold=True) if selected else Style(color="#e6e6ef"))
            note = recommendation(row.name, model, self.settings)
            if note:
                label.append(f"  ★ {note}", Style(color="#ffaf00"))
            if model == remembered:
                label.append("  ↺ last used", Style(color=S.VIOLET))
            table.add_row(
                Text(str((i + 1) % 10) if i < 10 else "", Style(color=S.FAINT)),
                Text(">" if selected else "", Style(color=S.ACCENT, bold=True)),
                Text("●", Style(color=S.READY)),
                label,
                style=Style(bgcolor=S.SELECTED_BG) if selected else None,
            )
        hidden = len(models) - len(self.models.window(len(models), self.list_height))
        if hidden > 0:
            return Group(table, Text(f"     … {hidden} more, scroll or press / to search", Style(color=S.FAINT)))
        return table

    def _details(self) -> RenderableType:
        row = self.current_row()
        if row is None:
            return Text("")
        info = Table.grid(padding=(0, 2))
        info.add_column(style=Style(color=S.DIM))
        info.add_column()
        info.add_row("Provider", Text(f"{row.name} ({row.where})", Style(bold=True)))
        info.add_row("Endpoint", row.base_url or "-")
        if row.key_env:
            ok = bool(os.environ.get(row.key_env))
            info.add_row("API key", Text(f"{row.key_env} {'is set' if ok else 'is not set'}",
                                         Style(color=S.READY if ok else S.OFFLINE)))
        else:
            info.add_row("API key", "none needed")
        info.add_row("Status", f"{row.status}{' · ' + row.note if row.note else ''}")
        info.add_row("Last model", self.store.models.get(row.name) or "-")
        return Panel(info, border_style=S.FAINT, padding=(0, 1))

    def _footer(self) -> RenderableType:
        if self.screen == "models":
            lines = [
                [("↑↓/jk", "Navigate"), ("/", "Search or type an id"), ("1-0", "Pick"), ("Enter", "Start chat")],
                [("Esc", "Back"), ("r", "Refresh"), ("?", "Help"), ("q", "Quit")],
            ]
        else:
            lines = [
                [("↑↓/jk", "Navigate"), ("/", "Search"), ("1-0", "Select"), ("Enter", "Open"),
                 ("?", "Help"), ("q", "Quit")],
                [("f", "Favorite"), ("s", "Sort"), ("v", "Ready only"), ("i", "Details"), ("r", "Refresh")],
            ]
        legend = Text()
        for symbol, colour, label in (
            ("●", S.READY, "Ready"), ("○", S.OFFLINE, "Unavailable"), ("◌", S.WAITING, "Checking"),
            ("★", "#ffaf00", "Favorite"), ("↺", S.VIOLET, "Last used"),
        ):
            legend.append(symbol, Style(color=colour))
            legend.append(f" {label}   ", Style(color=S.DIM))
        return Group(Text(""), *(S.key_hints(line) for line in lines), Text(""), legend)

    def _help(self) -> RenderableType:
        table = Table.grid(padding=(0, 3))
        table.add_column(style=Style(color=S.ACCENT, bold=True), no_wrap=True)
        table.add_column(style=Style(color="#d0d0dc"))
        for key, text in (
            ("↑ ↓  j k", "Move the selection (PgUp/PgDn, g/G or Home/End to jump)"),
            ("Enter  →", "Open a provider's model list / start the chat with the model"),
            ("1 … 0", "Open the 1st … 10th item directly"),
            ("/", "Search; in the model list, type any model id and press Enter to use it"),
            ("Esc  ←", "Back to the providers (or clear the search)"),
            ("f", "Mark the provider as a favorite ★"),
            ("s", "Sort: " + " → ".join(SORTS)),
            ("v", "Show only providers that are ready"),
            ("i", "Show the endpoint and API-key status of the selected provider"),
            ("r", "Check local servers and API keys again"),
            ("q  Ctrl+C", "Quit without starting"),
        ):
            table.add_row(key, text)
        notes = Text(
            "\nCloud providers are ready when their API key is set (in .env or the environment). Local servers\n"
            "(Ollama, LM Studio, llama.cpp, vLLM) are ready when they answer. Skip this screen with\n"
            "--model provider/model or --no-launcher.\n\nPress any key to go back.",
            Style(color=S.DIM),
        )
        return Panel(Group(table, notes), title="Keys", title_align="left", border_style=S.VIOLET, padding=(1, 2))


def run_launcher(settings: Settings, console: Console | None = None) -> Choice | None:
    """Show the launcher full-screen; returns the chosen (provider, model) or None if the user quit."""
    from pipy.modes.keys import raw_keys

    console = console or Console()
    launcher = Launcher(settings)
    launcher.probe_local()

    def current() -> RenderableType:
        return launcher.render(console.size.width, console.size.height)

    result: Choice | str | None = None
    with raw_keys() as keys, Live(get_renderable=current, console=console, screen=True,
                                  refresh_per_second=12, redirect_stderr=False):
        while True:
            key = keys.read()
            if not key:
                continue
            result = launcher.handle(key)
            if result is not None:
                break
    return result if isinstance(result, tuple) else None

