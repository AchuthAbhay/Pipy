"""Track files the agent changes so the user can review, accept or undo them.

The ``write`` and ``edit`` tools call :meth:`ChangeTracker.before_write` before touching a file.
The first call per file stores its original bytes (or ``None`` for a new file); later edits to
the same file keep that first original, so a review shows everything the agent changed since the
last accept or undo. Changes made through ``bash`` are not tracked.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

from pipy.log import get_logger

log = get_logger("changes")


@dataclass(frozen=True)
class PendingChange:
    path: Path
    original: bytes | None  # None: the agent created the file
    current: bytes | None  # None: the file no longer exists

    @property
    def status(self) -> str:
        if self.original is None:
            return "added"
        return "deleted" if self.current is None else "modified"


def _read(path: Path) -> bytes | None:
    try:
        return path.read_bytes() if path.is_file() else None
    except OSError:
        return None


class ChangeTracker:
    def __init__(self) -> None:
        self._originals: dict[Path, bytes | None] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _key(path: Path) -> Path:
        return path.resolve()

    def before_write(self, path: Path) -> None:
        key = self._key(path)
        with self._lock:
            if key not in self._originals:
                self._originals[key] = _read(key)

    def pending(self) -> list[PendingChange]:
        """Tracked files whose content differs from their original, sorted by path."""
        with self._lock:
            items = list(self._originals.items())
        out = []
        for path, original in sorted(items, key=lambda item: str(item[0]).lower()):
            current = _read(path)
            if current != original:
                out.append(PendingChange(path, original, current))
        return out

    def get(self, path: Path) -> PendingChange | None:
        key = self._key(path)
        with self._lock:
            if key not in self._originals:
                return None
            original = self._originals[key]
        return PendingChange(key, original, _read(key))

    def accept(self, path: Path) -> None:
        with self._lock:
            self._originals.pop(self._key(path), None)
        log.info("Accepted changes to %s", path)

    def accept_all(self) -> int:
        with self._lock:
            count = len(self._originals)
            self._originals.clear()
        log.info("Accepted all changes (%d files)", count)
        return count

    def undo(self, path: Path) -> None:
        """Restore the original content (or delete a file the agent created)."""
        key = self._key(path)
        with self._lock:
            if key not in self._originals:
                raise KeyError(f"No tracked change for {path}")
            original = self._originals.pop(key)
        if original is None:
            key.unlink(missing_ok=True)
        else:
            key.parent.mkdir(parents=True, exist_ok=True)
            key.write_bytes(original)
        log.info("Undid changes to %s", path)
