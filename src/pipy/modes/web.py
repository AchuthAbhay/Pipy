"""Local web UI: ``pipy --ui web``.

A small standard-library HTTP server bound to 127.0.0.1 that serves one page and a JSON API.
Agent runs stream back as newline-delimited JSON (the same events as ``--mode json``).

Security: the agent can run shell commands, so every API request must carry the random token
printed in the start-up URL (in an ``X-Pipy-Token`` header, which also forces a CORS preflight
that this server never approves), and the Host header must name this server, which blocks
DNS-rebinding pages.
"""

from __future__ import annotations

import gzip
import hmac
import json
import secrets
import socket
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from pipy import __version__
from pipy.core.events import AgentEnd, event_to_json
from pipy.core.messages import from_dict, text_of
from pipy.core.models import list_available_models, provider_status, recommended_models
from pipy.core.runtime import AgentSession
from pipy.core.session import SessionManager, list_sessions
from pipy.core.trust import describe
from pipy.log import get_logger, log_exception
from pipy.modes.commands import COMMANDS, run_command
from pipy.modes.web_files import (
    ConflictError,
    FileApiError,
    browse,
    change_detail,
    list_changes,
    list_dir,
    load_recent,
    read_file,
    remember_folder,
    stat_files,
    tracked_path,
    write_file,
)

log = get_logger("web")

ASSETS = Path(__file__).with_name("web_assets")
ASSET = ASSETS / "index.html"
STATIC = {"app.js": "text/javascript; charset=utf-8", "codemirror.js": "text/javascript; charset=utf-8"}
DEFAULT_PORT = 8765
MAX_BODY = 8 * 1024 * 1024  # file saves from the editor
CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "connect-src 'self'; img-src 'self' data:; font-src 'self'; base-uri 'none'; form-action 'none'; "
    "frame-ancestors 'none'"
)
MODELS_TTL = 60.0


class WebApp:
    """State shared by request threads. One agent run at a time."""

    def __init__(self, session: AgentSession, token: str) -> None:
        self.session = session
        session.can_ask = True  # the page answers approval requests
        self.token = token
        self.run_lock = threading.Lock()
        self.abort = threading.Event()
        self._models: tuple[float, dict[str, Any]] | None = None
        self.allowed_hosts: set[str] = set()
        self._gzip_cache: dict[str, tuple[float, bytes]] = {}

    @property
    def root(self) -> Path:
        return self.session.cwd

    def static(self, name: str, gzipped: bool) -> bytes:
        path = ASSETS / name
        if not gzipped:
            return path.read_bytes()
        mtime = path.stat().st_mtime
        cached = self._gzip_cache.get(name)
        if cached is None or cached[0] != mtime:
            cached = (mtime, gzip.compress(path.read_bytes(), 6))
            self._gzip_cache[name] = cached
        return cached[1]

    # ----- views ---------------------------------------------------------------
    def state(self) -> dict[str, Any]:
        s = self.session
        try:
            context_tokens: int | None = s.context_tokens()
            model_error = None
        except Exception as error:  # noqa: BLE001 - e.g. a missing API key; show it, keep the UI up
            context_tokens, model_error = None, str(error)
        seen_funcs: set[int] = set()
        unique = []
        for name, (func, text) in COMMANDS.items():
            if id(func) in seen_funcs:
                continue
            seen_funcs.add(id(func))
            unique.append({"name": name, "help": text})
        return {
            "version": __version__,
            "cwd": str(s.cwd),
            "rootName": s.cwd.name or str(s.cwd),
            "recent": load_recent(),
            "changes": len(s.changes.pending()),
            "model": s.model_label,
            "provider": s.settings.provider,
            "modelId": s.settings.model,
            "modelError": model_error,
            "tools": s.tool_names,
            "contextTokens": context_tokens,
            "contextWindow": s.context_window,
            "running": self.run_lock.locked(),
            "session": {
                "id": s.session.session_id,
                "name": s.session.name,
                "saved": s.session.path is not None,
            },
            "contextFiles": [f.path.name for f in s.context_files],
            "trusted": s.trusted,
            "untrusted": [describe(path, s.cwd) for path in s.untrusted_files()],
            "usage": s.usage().to_dict(),
            "sandbox": None if s.sandbox is None else {
                "image": s.sandbox.config.image,
                "network": s.sandbox.config.network,
                "running": s.sandbox.running,
                "hidden": s.sandbox.hidden,
            },
            "commands": unique,
            "templates": [{"name": name, "help": t.description} for name, t in sorted(s.templates.items())],
            "skills": [{"name": sk.name, "help": sk.description} for sk in s.skills],
        }

    def sessions(self) -> list[dict[str, Any]]:
        current = self.session.session.session_id
        return [
            {
                "id": info.id,
                "name": info.name,
                "title": info.name or info.first_message or "(empty)",
                "modified": info.modified.isoformat(timespec="seconds"),
                "messages": info.message_count,
                "current": info.id == current,
            }
            for info in list_sessions(self.session.cwd, self.session.session.root)
            if info.message_count or info.id == current
        ]

    def history(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for entry in self.session.session.branch():
            if entry["type"] == "compaction":
                items.append({"role": "notice", "text": "Earlier messages were summarised to save context."})
                continue
            if entry["type"] != "message":
                continue
            message = from_dict(entry["message"])
            kind = entry["message"].get("type")
            if kind == "human":
                items.append({"role": "user", "text": text_of(message)})
            elif kind == "ai":
                calls = getattr(message, "tool_calls", []) or []
                items.append({
                    "role": "assistant",
                    "text": text_of(message),
                    "toolCalls": [{"id": c["id"], "name": c["name"], "args": c["args"]} for c in calls],
                })
            elif kind == "tool":
                items.append({
                    "role": "tool",
                    "callId": getattr(message, "tool_call_id", ""),
                    "name": getattr(message, "name", "") or "",
                    "result": text_of(message),
                    "isError": getattr(message, "status", "") == "error",
                })
        return items

    def models(self, refresh: bool) -> dict[str, Any]:
        now = time.monotonic()
        if refresh or self._models is None or now - self._models[0] > MODELS_TTL:
            self._models = (now, list_available_models(self.session.settings))
        return {"current": self.session.model_label, "providers": self._models[1],
                "recommended": recommended_models(self.session.settings)}

    def providers(self) -> list[dict[str, str]]:
        return [{"name": n, "where": w, "status": st} for n, w, st in provider_status(self.session.settings)]

    # ----- actions ---------------------------------------------------------------
    def open_session(self, session_id: str) -> None:
        for info in list_sessions(self.session.cwd, self.session.session.root):
            if info.id == session_id:
                self.session.switch_session(SessionManager.open(info.path))
                log.info("Opened session %s (%s)", info.id[:8], info.name or info.first_message[:50] or "untitled")
                return
        raise ValueError(f"No session {session_id!r} for this folder.")


def _q(query: dict[str, list[str]], name: str) -> str:
    values = query.get(name)
    return values[0] if values else ""


class Handler(BaseHTTPRequestHandler):
    server_version = f"pipy/{__version__}"
    app: WebApp  # set on the subclass made in serve()

    # Quiet access log.
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    # ----- helpers ---------------------------------------------------------------
    _started = 0.0

    def _ms(self) -> str:
        return f"{(time.monotonic() - self._started) * 1000:.0f} ms"

    def _send(self, status: int, body: bytes, content_type: str, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)
        level = log.warning if status >= 400 else log.debug
        level("%s %s -> %d (%s)", self.command, urlparse(self.path).path, status, self._ms())

    def _json(self, data: Any, status: int = 200) -> None:
        self._send(status, json.dumps(data, default=str).encode("utf-8"), "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        self._json({"error": message}, status)

    def _host_ok(self) -> bool:
        return self.headers.get("Host", "") in self.app.allowed_hosts

    def _authorised(self) -> bool:
        supplied = self.headers.get("X-Pipy-Token", "")
        return self._host_ok() and hmac.compare_digest(supplied.encode(), self.app.token.encode())

    def _drain(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        if 0 < length <= MAX_BODY:
            self.rfile.read(length)

    def _body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            raise ValueError("Request too large")
        raw = self.rfile.read(length) if length else b"{}"
        data = json.loads(raw.decode("utf-8") or "{}")
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        return data

    # ----- routing ---------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        self._started = time.monotonic()
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            if not self._host_ok():
                self._error(HTTPStatus.FORBIDDEN, "Bad host")
                return
            self._send(200, ASSET.read_bytes(), "text/html; charset=utf-8", {"Content-Security-Policy": CSP})
            return
        if url.path.startswith("/assets/"):
            name = url.path[len("/assets/"):]
            if name not in STATIC or not self._host_ok():
                self._error(HTTPStatus.NOT_FOUND, "Not found")
                return
            gzipped = "gzip" in self.headers.get("Accept-Encoding", "")
            extra = {"Content-Encoding": "gzip", "Vary": "Accept-Encoding"} if gzipped else {}
            self._send(200, self.app.static(name, gzipped), STATIC[name], extra)
            return
        if url.path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
            return
        if not url.path.startswith("/api/"):
            self._error(HTTPStatus.NOT_FOUND, "Not found")
            return
        if not self._authorised():
            log.warning("Refused %s: missing/wrong token or foreign Host %r", url.path, self.headers.get("Host"))
            self._error(HTTPStatus.FORBIDDEN, "Missing or wrong token. Open the link pipy printed in the terminal.")
            return
        query = parse_qs(url.query)
        try:
            if url.path == "/api/state":
                self._json(self.app.state())
            elif url.path == "/api/sessions":
                self._json(self.app.sessions())
            elif url.path == "/api/history":
                self._json(self.app.history())
            elif url.path == "/api/models":
                self._json(self.app.models(refresh="refresh" in query))
            elif url.path == "/api/providers":
                self._json(self.app.providers())
            elif url.path == "/api/fs/list":
                self._json(list_dir(self.app.root, _q(query, "path")))
            elif url.path == "/api/fs/read":
                self._json(read_file(self.app.root, _q(query, "path")))
            elif url.path == "/api/fs/stat":
                self._json(stat_files(self.app.root, query.get("path", [])))
            elif url.path == "/api/fs/browse":
                self._json(browse(_q(query, "path")))
            elif url.path == "/api/changes":
                self._json(list_changes(self.app.session.changes, self.app.root))
            elif url.path == "/api/changes/file":
                self._json(change_detail(self.app.session.changes, self.app.root, _q(query, "path")))
            else:
                self._error(HTTPStatus.NOT_FOUND, "Not found")
        except FileApiError as error:
            self._error(HTTPStatus.BAD_REQUEST, str(error))
        except Exception as error:  # noqa: BLE001
            log_exception(log, "GET %s failed: %s: %s", url.path, type(error).__name__, error)
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(error).__name__}: {error}")

    def do_POST(self) -> None:  # noqa: N802
        self._started = time.monotonic()
        url = urlparse(self.path)
        if not self._authorised():
            log.warning("Refused %s: missing/wrong token or foreign Host %r", url.path, self.headers.get("Host"))
            self._drain()  # read the unwanted body, or Windows may reset the connection before the reply
            self.close_connection = True
            self._error(HTTPStatus.FORBIDDEN, "Missing or wrong token. Open the link pipy printed in the terminal.")
            return
        try:
            body = self._body()
        except (ValueError, json.JSONDecodeError) as error:
            self._error(HTTPStatus.BAD_REQUEST, str(error))
            return
        if url.path == "/api/prompt":
            self._prompt(str(body.get("text", "")))
            return
        if url.path == "/api/abort":
            log.info("Stop requested from the browser")
            self.app.abort.set()
            self.app.session.approvals.cancel_all()  # a run waiting for approval must not block the stop
            self._json({"ok": True})
            return
        if url.path == "/api/approve":  # answered while the run is waiting, so allowed while busy
            try:
                ok = self.app.session.resolve_approval(str(body.get("id", "")), str(body.get("decision", "")))
            except ValueError as error:
                self._error(HTTPStatus.BAD_REQUEST, str(error))
                return
            self._json({"ok": ok})
            return
        if url.path == "/api/fs/write":  # allowed while the agent works; mtime checks catch clashes
            try:
                saved = write_file(
                    self.app.root, str(body.get("path", "")), str(body.get("content", "")),
                    eol=str(body.get("eol") or "\n"), bom=bool(body.get("bom")),
                    mtime=body.get("mtime"), force=bool(body.get("force")),
                )
                log.info("Saved %s from the editor", saved["path"])
                self._json({"ok": True, **saved})
            except ConflictError as error:
                self._json({"error": str(error), "conflict": True}, HTTPStatus.CONFLICT)
            except (FileApiError, OSError) as error:
                self._error(HTTPStatus.BAD_REQUEST, str(error))
            return
        if self.app.run_lock.locked():
            self._error(HTTPStatus.CONFLICT, "The agent is busy. Stop it first.")
            return
        try:
            if url.path == "/api/model":
                outcome = run_command(self.app.session, f"/model {str(body.get('ref', '')).strip()}")
                text = outcome.output if outcome else ""
                if text.startswith("Error:"):
                    self._error(HTTPStatus.BAD_REQUEST, text[len("Error: "):])
                    return
                self._json({"ok": True, "message": text, "state": self.app.state()})
            elif url.path == "/api/session/new":
                self.app.session.new_session()
                log.info("New session %s", self.app.session.session.session_id[:8])
                self._json({"ok": True, "state": self.app.state()})
            elif url.path == "/api/session/open":
                self.app.open_session(str(body.get("id", "")))
                self._json({"ok": True, "state": self.app.state(), "history": self.app.history()})
            elif url.path == "/api/workspace/open":
                folder = Path(str(body.get("path", ""))).expanduser()
                self.app.session.open_folder(folder)
                remember_folder(self.app.root)
                self._json({"ok": True, "state": self.app.state(), "history": []})
            elif url.path == "/api/trust":
                outcome = run_command(self.app.session, "/trust yes" if body.get("trust") else "/trust no")
                self._json({"ok": True, "message": outcome.output if outcome else "", "state": self.app.state()})
            elif url.path == "/api/sandbox":
                outcome = run_command(self.app.session, "/sandbox on" if body.get("on") else "/sandbox off")
                self._json({"ok": True, "message": outcome.output if outcome else "", "state": self.app.state()})
            elif url.path in ("/api/changes/accept", "/api/changes/undo"):
                tracker = self.app.session.changes
                if url.path.endswith("accept") and body.get("all"):
                    tracker.accept_all()
                else:
                    target = tracked_path(tracker, self.app.root, str(body.get("path", "")))
                    tracker.accept(target) if url.path.endswith("accept") else tracker.undo(target)
                self._json({"ok": True, "changes": list_changes(tracker, self.app.root)})
            elif url.path == "/api/session/delete":
                was_current = self.app.session.delete_session(str(body.get("id", "")))
                data: dict[str, Any] = {"ok": True, "wasCurrent": was_current, "state": self.app.state()}
                if was_current:
                    data["history"] = []
                self._json(data)
            else:
                self._error(HTTPStatus.NOT_FOUND, "Not found")
        except ValueError as error:
            self._error(HTTPStatus.BAD_REQUEST, str(error))
        except Exception as error:  # noqa: BLE001
            log_exception(log, "POST %s failed: %s: %s", url.path, type(error).__name__, error)
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(error).__name__}: {error}")

    # ----- streaming run -----------------------------------------------------------
    def _write_line(self, data: dict[str, Any]) -> None:
        self.wfile.write((json.dumps(data, default=str) + "\n").encode("utf-8"))
        self.wfile.flush()

    def _prompt(self, text: str) -> None:
        app = self.app
        text = text.strip()
        if not text:
            self._error(HTTPStatus.BAD_REQUEST, "Empty message")
            return
        if not app.run_lock.acquire(blocking=False):
            self._error(HTTPStatus.CONFLICT, "The agent is already working. Stop it or wait.")
            return
        app.abort.clear()
        try:
            # No Content-Length: the response is streamed and the connection closes at the end.
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.close_connection = True

            outcome = run_command(app.session, text)
            if outcome is not None:
                self._write_line({
                    "type": "command",
                    "output": outcome.output,
                    "cleared": outcome.cleared,
                    "prefill": outcome.prefill,
                    "quit": outcome.quit,
                })
                self._write_line({"type": "state", "state": app.state()})
                return
            try:
                expanded = app.session.expand_input(text)
            except ValueError as error:
                self._write_line({"type": "notice", "text": str(error), "level": "error"})
                return
            events = app.session.prompt(expanded)
            close = getattr(events, "close", lambda: None)  # a generator: closing it stops the run
            try:
                for event in events:
                    self._write_line(event_to_json(event))
                    if app.abort.is_set():
                        close()
                        self._write_line(event_to_json(AgentEnd("aborted")))
                        break
            finally:
                close()
            self._write_line({"type": "state", "state": app.state()})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # The page went away (closed or reloaded); closing the generator above stopped the run.
            log.warning("Browser disconnected during a run; the run was stopped")
        except Exception as error:  # noqa: BLE001 - keep the server alive, but make it visible
            log_exception(log, "Prompt handling failed: %s: %s", type(error).__name__, error)
        finally:
            app.abort.clear()
            app.run_lock.release()


def _free_port(preferred: int) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
            return int(probe.getsockname()[1])
    raise OSError("No free port")


def make_server(session: AgentSession, port: int = 0, token: str | None = None) -> tuple[ThreadingHTTPServer, WebApp]:
    app = WebApp(session, token or secrets.token_urlsafe(24))
    handler = type("PipyHandler", (Handler,), {"app": app})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    bound = server.server_address[1]
    app.allowed_hosts = {f"127.0.0.1:{bound}", f"localhost:{bound}"}
    return server, app


def run_web(session: AgentSession, port: int | None = None, open_browser: bool = True) -> int:
    server, app = make_server(session, _free_port(port or DEFAULT_PORT))
    url = f"http://127.0.0.1:{server.server_address[1]}/#token={app.token}"
    print(f"pipy web UI for {session.cwd}")
    print(f"  {url}")
    print("Keep this window open. Press Ctrl+C to stop.", flush=True)
    log.info("Web UI listening on http://127.0.0.1:%d  (model %s)", server.server_address[1], session.model_label)
    if open_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        log.info("Web UI stopped (Ctrl+C)")
        print("\nStopped.")
    finally:
        app.abort.set()
        session.approvals.cancel_all()
        server.server_close()
    return 0
