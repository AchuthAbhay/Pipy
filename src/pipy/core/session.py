"""JSONL session storage with tree structure, modelled on Pi's session format.

File: ``~/.pipy/agent/sessions/--<cwd>--/<timestamp>_<uuid>.jsonl``.

Line 1 is a header ``{"type": "session", "version": 1, "id", "timestamp", "cwd"}``.
Every other line is an entry with ``id``/``parentId``; the newest entry is the leaf
and the path from the root to the leaf is the active branch. Appending after
moving the leaf to an earlier entry creates a branch in the same file.

Entry types: ``message`` (a LangChain message dict), ``model_change``,
``compaction`` and ``session_info``. Message payloads use LangChain's dict format
rather than Pi's TypeScript message shape.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.messages import BaseMessage

from pipy.config import sessions_dir
from pipy.core.messages import from_dict, summary_message, text_of, to_dict

SESSION_VERSION = 1


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _new_id(existing: Iterable[str]) -> str:
    taken = set(existing)
    while True:
        candidate = uuid.uuid4().hex[:8]
        if candidate not in taken:
            return candidate


def encode_cwd(cwd: Path) -> str:
    text = str(cwd).lstrip("/\\")
    return "--" + re.sub(r"[/\\:]", "-", text) + "--"


def session_dir_for(cwd: Path, root: Path | None = None) -> Path:
    return (root or sessions_dir()) / encode_cwd(cwd)


@dataclass(frozen=True)
class SessionInfo:
    path: Path
    id: str
    cwd: str
    modified: datetime
    name: str | None
    first_message: str
    message_count: int


class SessionManager:
    """Owns one session file. ``path=None`` keeps everything in memory (``--no-session``)."""

    def __init__(self, cwd: Path, path: Path | None, header: dict[str, Any], entries: list[dict[str, Any]]):
        self.cwd = cwd
        self.path = path
        self.header = header
        self.entries = entries
        self._by_id = {e["id"]: e for e in entries}
        self.leaf_id: str | None = entries[-1]["id"] if entries else None
        self._header_written = path is not None and path.exists()

    # ----- construction -------------------------------------------------
    @classmethod
    def create(
        cls, cwd: Path, *, persist: bool = True, root: Path | None = None, parent_session: Path | None = None
    ) -> SessionManager:
        session_id = str(uuid.uuid4())
        timestamp = _now()
        header: dict[str, Any] = {
            "type": "session",
            "version": SESSION_VERSION,
            "id": session_id,
            "timestamp": timestamp,
            "cwd": str(cwd),
        }
        if parent_session:
            header["parentSession"] = str(parent_session)
        path = None
        if persist:
            stamp = timestamp.replace(":", "-").replace(".", "-")
            path = session_dir_for(cwd, root) / f"{stamp}_{session_id}.jsonl"
        return cls(cwd, path, header, [])

    @classmethod
    def open(cls, path: Path) -> SessionManager:
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            raise ValueError(f"Empty session file: {path}")
        header = json.loads(lines[0])
        if header.get("type") != "session":
            raise ValueError(f"Not a pipy session file: {path}")
        entries = []
        for line in lines[1:]:
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # A partially written last line after a crash.
        return cls(Path(header.get("cwd", ".")), path, header, entries)

    @classmethod
    def continue_recent(cls, cwd: Path, root: Path | None = None) -> SessionManager:
        sessions = list_sessions(cwd, root)
        return cls.open(sessions[0].path) if sessions else cls.create(cwd, root=root)

    # ----- properties ---------------------------------------------------
    @property
    def session_id(self) -> str:
        return self.header["id"]

    @property
    def root(self) -> Path | None:
        """Sessions root directory this file lives under (None when in-memory)."""
        return self.path.parent.parent if self.path else None

    @property
    def name(self) -> str | None:
        for entry in reversed(self.entries):
            if entry["type"] == "session_info" and entry.get("name"):
                return entry["name"]
        return None

    # ----- writing ------------------------------------------------------
    def _append(self, entry_type: str, **data: Any) -> dict[str, Any]:
        entry = {
            "type": entry_type,
            "id": _new_id(self._by_id),
            "parentId": self.leaf_id,
            "timestamp": _now(),
            **data,
        }
        self.entries.append(entry)
        self._by_id[entry["id"]] = entry
        self.leaf_id = entry["id"]
        self._persist(entry)
        return entry

    def _persist(self, entry: dict[str, Any]) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            if not self._header_written:
                handle.write(json.dumps(self.header) + "\n")
                self._header_written = True
            handle.write(json.dumps(entry, default=str) + "\n")

    def append_message(self, message: BaseMessage) -> str:
        return self._append("message", message=to_dict(message))["id"]

    def append_model_change(self, provider: str, model: str) -> str:
        return self._append("model_change", provider=provider, modelId=model)["id"]

    def append_compaction(
        self, summary: str, first_kept_entry_id: str | None, tokens_before: int,
        usage: dict[str, Any] | None = None,
    ) -> str:
        extra = {"usage": usage} if usage else {}
        return self._append(
            "compaction", summary=summary, firstKeptEntryId=first_kept_entry_id, tokensBefore=tokens_before,
            **extra,
        )["id"]

    def set_name(self, name: str) -> str:
        return self._append("session_info", name=name)["id"]

    # ----- reading ------------------------------------------------------
    def set_leaf(self, entry_id: str | None) -> None:
        """Move the active position; the next append starts a branch from here."""
        if entry_id is not None and entry_id not in self._by_id:
            raise KeyError(f"No entry {entry_id}")
        self.leaf_id = entry_id

    def branch(self, leaf_id: str | None = None) -> list[dict[str, Any]]:
        """Entries from the root to ``leaf_id`` (default: current leaf)."""
        path: list[dict[str, Any]] = []
        current = self._by_id.get(leaf_id or self.leaf_id or "")
        while current is not None:
            path.append(current)
            current = self._by_id.get(current.get("parentId") or "")
        path.reverse()
        return path

    def build_context(self) -> list[BaseMessage]:
        """Messages for the next model request, honoring the latest compaction on the branch."""
        path = self.branch()
        start = 0
        prefix: list[BaseMessage] = []
        for index in range(len(path) - 1, -1, -1):
            entry = path[index]
            if entry["type"] == "compaction":
                prefix = [summary_message(entry["summary"])]
                kept = entry.get("firstKeptEntryId")
                ids = [e["id"] for e in path]
                start = ids.index(kept) if kept in ids else index + 1
                break
        messages = [from_dict(e["message"]) for e in path[start:] if e["type"] == "message"]
        return prefix + messages

    def latest_model(self) -> tuple[str, str] | None:
        for entry in reversed(self.branch()):
            if entry["type"] == "model_change":
                return entry["provider"], entry["modelId"]
        return None

    def user_messages(self) -> list[tuple[str, str]]:
        """(entry id, text) of user messages on the active branch, for /fork."""
        out = []
        for entry in self.branch():
            if entry["type"] == "message" and entry["message"].get("type") == "human":
                out.append((entry["id"], text_of(from_dict(entry["message"]))))
        return out

    def fork(self, entry_id: str) -> tuple[SessionManager, str]:
        """New session holding the branch up to (not including) ``entry_id``.

        Returns the new manager and the text of the forked user message, so the
        caller can offer it for editing, as Pi does.
        """
        entry = self._by_id[entry_id]
        new = SessionManager.create(
            self.cwd, persist=self.path is not None, root=self.root, parent_session=self.path
        )
        # Entries keep their ids so references such as firstKeptEntryId stay valid.
        for item in self.branch(entry["parentId"]) if entry.get("parentId") else []:
            copied = dict(item)
            new.entries.append(copied)
            new._by_id[copied["id"]] = copied
            new.leaf_id = copied["id"]
            new._persist(copied)
        text = text_of(from_dict(entry["message"])) if entry["type"] == "message" else ""
        return new, text

    def stats(self) -> dict[str, int]:
        counts = {"user": 0, "assistant": 0, "tool": 0}
        for entry in self.branch():
            if entry["type"] != "message":
                continue
            kind = entry["message"].get("type")
            if kind == "human":
                counts["user"] += 1
            elif kind == "ai":
                counts["assistant"] += 1
            elif kind == "tool":
                counts["tool"] += 1
        counts["entries"] = len(self.entries)
        return counts


def list_sessions(cwd: Path, root: Path | None = None) -> list[SessionInfo]:
    """Sessions for ``cwd``, most recently modified first."""
    directory = session_dir_for(cwd, root)
    if not directory.is_dir():
        return []
    infos = []
    for path in directory.glob("*.jsonl"):
        try:
            manager = SessionManager.open(path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        users = manager.user_messages()
        first = users[0][1] if users else ""
        infos.append(
            SessionInfo(
                path=path,
                id=manager.session_id,
                cwd=manager.header.get("cwd", ""),
                modified=datetime.fromtimestamp(path.stat().st_mtime),
                name=manager.name,
                first_message=first.strip().splitlines()[0][:80] if first.strip() else "",
                message_count=sum(1 for e in manager.entries if e["type"] == "message"),
            )
        )
    infos.sort(key=lambda info: info.modified, reverse=True)
    return infos

