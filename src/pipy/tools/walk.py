"""Recursive file walking shared by grep and find, with light .gitignore support."""

from __future__ import annotations

import fnmatch
import os
from collections.abc import Iterator
from pathlib import Path

from pipy.tools.paths import IGNORED_DIRS


def _load_gitignore(directory: Path) -> list[str]:
    path = directory / ".gitignore"
    if not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return [line.strip() for line in lines if line.strip() and not line.startswith(("#", "!"))]


def _ignored(rel: str, name: str, is_dir: bool, patterns: list[str]) -> bool:
    for pattern in patterns:
        dir_only = pattern.endswith("/")
        pat = pattern.rstrip("/").lstrip("/")
        if dir_only and not is_dir:
            continue
        target = rel if "/" in pat else name
        if fnmatch.fnmatch(target, pat):
            return True
    return False


def walk_files(root: Path) -> Iterator[Path]:
    """Yield files under ``root`` in sorted order, skipping ignored directories.

    Honors simple ``.gitignore`` patterns (no negation) in ``root`` and nested directories.
    """
    if root.is_file():
        yield root
        return
    stack: list[tuple[Path, list[str]]] = [(root, _load_gitignore(root))]
    while stack:
        directory, patterns = stack.pop()
        try:
            entries = sorted(os.scandir(directory), key=lambda e: e.name)
        except OSError:
            continue
        subdirs: list[tuple[Path, list[str]]] = []
        for entry in entries:
            path = Path(entry.path)
            rel = path.relative_to(root).as_posix()
            is_dir = entry.is_dir(follow_symlinks=False)
            if is_dir:
                if entry.name in IGNORED_DIRS or _ignored(rel, entry.name, True, patterns):
                    continue
                subdirs.append((path, patterns + _load_gitignore(path)))
            elif entry.is_file() and not _ignored(rel, entry.name, False, patterns):
                yield path
        stack.extend(reversed(subdirs))
