"""File, folder and change-review helpers for the web UI's editor.

Every path from the browser is resolved against the open folder and must stay inside it.
The agent itself is not limited this way; this only keeps the editor API from becoming a
general-purpose file server. Folder browsing (to pick a folder to open) lists directory
names only.
"""

from __future__ import annotations

import json
import os
import string
from pathlib import Path
from typing import Any

from pipy.config import agent_dir
from pipy.core.changes import ChangeTracker, PendingChange

MAX_EDIT_BYTES = 2 * 1024 * 1024  # larger files open read-only as a preview
MAX_LIST = 3000
RECENT_LIMIT = 10
HIDDEN = {".git", "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache"}


class FileApiError(ValueError):
    """A request the editor should show as a message (HTTP 400)."""


class ConflictError(FileApiError):
    """The file changed on disk since the editor loaded it (HTTP 409)."""


def _norm(path: Path) -> str:
    return os.path.normcase(str(path))


def is_inside(path: Path, root: Path) -> bool:
    p, r = _norm(path), _norm(root)
    return p == r or p.startswith(r.rstrip("\\/") + os.sep)


def resolve_in_root(root: Path, path: str) -> Path:
    """Resolve a relative or absolute path; refuse anything outside ``root``."""
    raw = Path(path or ".").expanduser()
    target = (raw if raw.is_absolute() else root / raw).resolve()
    if not is_inside(target, root):
        raise FileApiError("That path is outside the open folder.")
    return target


def rel_path(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix() if is_inside(path, root) and path != root else str(path)


# ----- reading the tree and files -----------------------------------------------------
def list_dir(root: Path, path: str) -> dict[str, Any]:
    folder = resolve_in_root(root, path)
    if not folder.is_dir():
        raise FileApiError(f"Not a folder: {path}")
    entries: list[tuple[str, bool]] = []
    try:
        children = list(os.scandir(folder))
    except OSError as error:
        raise FileApiError(f"Cannot list {path or '.'}: {error.strerror or error}") from error
    for entry in children:
        if entry.name in HIDDEN:
            continue
        try:
            is_dir = entry.is_dir()
        except OSError:
            continue
        entries.append((entry.name, is_dir))
    entries.sort(key=lambda e: (not e[1], e[0].lower()))
    listed = [{"name": name, "dir": is_dir} for name, is_dir in entries[:MAX_LIST]]
    return {"path": rel_path(folder, root) if folder != root else "", "entries": listed,
            "truncated": len(entries) > MAX_LIST}


def _decode(data: bytes) -> tuple[str, bool, str, bool]:
    """Bytes -> (text with \\n line ends, had BOM, line ending, lossless)."""
    bom = data.startswith(b"\xef\xbb\xbf")
    if bom:
        data = data[3:]
    try:
        text, lossless = data.decode("utf-8"), True
    except UnicodeDecodeError:
        text, lossless = data.decode("utf-8", errors="replace"), False
    eol = "\r\n" if "\r\n" in text else "\n"
    return text.replace("\r\n", "\n"), bom, eol, lossless


def read_file(root: Path, path: str) -> dict[str, Any]:
    target = resolve_in_root(root, path)
    if not target.is_file():
        raise FileApiError(f"File not found: {path}")
    stat = target.stat()
    info: dict[str, Any] = {"path": rel_path(target, root), "abs": str(target), "size": stat.st_size,
                            "mtime": str(stat.st_mtime_ns)}
    with target.open("rb") as handle:
        head = handle.read(min(stat.st_size, MAX_EDIT_BYTES) + 1)
    if b"\0" in head[:8192]:
        return {**info, "binary": True, "content": "", "readonly": True}
    too_large = stat.st_size > MAX_EDIT_BYTES
    text, bom, eol, lossless = _decode(head[:MAX_EDIT_BYTES])
    return {**info, "content": text, "bom": bom, "eol": eol, "binary": False,
            "readonly": too_large or not lossless, "tooLarge": too_large, "lossless": lossless}


def write_file(root: Path, path: str, content: str, *, eol: str = "\n", bom: bool = False,
               mtime: str | None = None, force: bool = False) -> dict[str, Any]:
    target = resolve_in_root(root, path)
    if target.is_dir():
        raise FileApiError(f"{path} is a folder.")
    if target.exists() and mtime and not force and str(target.stat().st_mtime_ns) != mtime:
        raise ConflictError(f"{rel_path(target, root)} changed on disk since you opened it.")
    text = content.replace("\r\n", "\n")
    if eol == "\r\n":
        text = text.replace("\n", "\r\n")
    data = (b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return {"path": rel_path(target, root), "abs": str(target), "mtime": str(target.stat().st_mtime_ns),
            "size": len(data)}


def stat_files(root: Path, paths: list[str]) -> dict[str, str | None]:
    """mtime (or None when missing) for each path, so the editor can reload changed tabs."""
    out: dict[str, str | None] = {}
    for path in paths[:200]:
        try:
            target = resolve_in_root(root, path)
            out[path] = str(target.stat().st_mtime_ns) if target.is_file() else None
        except (FileApiError, OSError):
            out[path] = None
    return out


# ----- picking a folder ---------------------------------------------------------------
def _drives() -> list[str]:
    if os.name != "nt":
        return []
    return [f"{letter}:\\" for letter in string.ascii_uppercase if os.path.exists(f"{letter}:\\")]


def browse(path: str) -> dict[str, Any]:
    """Sub-folders of ``path`` (home when empty), for the Open folder dialog."""
    folder = Path(path).expanduser() if path else Path.home()
    try:
        folder = folder.resolve()
        names = sorted(
            (e.name for e in os.scandir(folder)
             if e.is_dir() and not e.name.startswith(("$", ".")) and e.name not in HIDDEN | {"node_modules"}),
            key=str.lower,
        )
    except OSError as error:
        raise FileApiError(f"Cannot open {folder}: {error.strerror or error}") from error
    parent = folder.parent if folder.parent != folder else None
    return {"path": str(folder), "parent": str(parent) if parent else None, "dirs": names[:MAX_LIST],
            "drives": _drives(), "home": str(Path.home())}


def _recent_file() -> Path:
    return agent_dir() / "web-recent.json"


def load_recent() -> list[str]:
    try:
        data = json.loads(_recent_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [p for p in data if isinstance(p, str) and Path(p).is_dir()][:RECENT_LIMIT] if isinstance(data, list) else []


def remember_folder(folder: Path) -> list[str]:
    recent = [str(folder)] + [p for p in load_recent() if _norm(Path(p)) != _norm(folder)]
    recent = recent[:RECENT_LIMIT]
    try:
        _recent_file().parent.mkdir(parents=True, exist_ok=True)
        _recent_file().write_text(json.dumps(recent, indent=2), encoding="utf-8")
    except OSError:
        pass
    return recent


# ----- reviewing the agent's changes --------------------------------------------------
def change_summary(change: PendingChange, root: Path) -> dict[str, Any]:
    return {"path": str(change.path), "rel": rel_path(change.path, root), "status": change.status,
            "inside": is_inside(change.path, root)}


def list_changes(tracker: ChangeTracker, root: Path) -> list[dict[str, Any]]:
    return [change_summary(c, root) for c in tracker.pending()]


def _tracked(tracker: ChangeTracker, root: Path, path: str) -> PendingChange | None:
    """Look up a tracked change by absolute path, or by a path relative to the open folder."""
    raw = Path(path).expanduser()
    return tracker.get(raw if raw.is_absolute() else root / raw)


def change_detail(tracker: ChangeTracker, root: Path, path: str) -> dict[str, Any]:
    change = _tracked(tracker, root, path)
    if change is None:
        raise FileApiError("No pending change for that file.")
    original = _decode(change.original)[0] if change.original is not None else ""
    current, bom, eol, lossless = _decode(change.current) if change.current is not None else ("", False, "\n", True)
    mtime = str(change.path.stat().st_mtime_ns) if change.path.is_file() else None
    return {**change_summary(change, root), "original": original, "content": current, "bom": bom, "eol": eol,
            "mtime": mtime, "readonly": not lossless or not is_inside(change.path, root) or change.current is None}


def tracked_path(tracker: ChangeTracker, root: Path, path: str) -> Path:
    change = _tracked(tracker, root, path)
    if change is None:
        raise FileApiError("No pending change for that file.")
    return change.path
