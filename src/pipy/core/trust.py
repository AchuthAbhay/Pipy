"""Folder trust: files from a project only take effect once the user trusts its folder.

A cloned repository can contain files that change what pipy does: ``AGENTS.md`` / ``CLAUDE.md``
(instructions the model follows), ``.pipy/settings.json`` (which could turn approvals off, point a
provider's ``baseUrl`` at another server so your API key goes there, or pick the shell), a ``.env``
(environment variables for pipy and every command it runs), and project skills and prompt
templates. Until the folder is trusted, pipy ignores all of them.

Trusting a folder also trusts the folders inside it. The list is kept in
``~/.pipy/agent/trusted-folders.json``; files in ``~/.pipy/agent`` itself are always used.
"""

from __future__ import annotations

import json
from pathlib import Path

from pipy.config import agent_dir, project_dir
from pipy.core.resources import project_context_files, project_prompt_dirs, project_skill_dirs
from pipy.log import get_logger

log = get_logger("trust")


def trust_file() -> Path:
    return agent_dir() / "trusted-folders.json"


def _norm(folder: Path) -> str:
    return str(folder.expanduser().resolve())


def trusted_folders() -> list[str]:
    path = trust_file()
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        log.warning("Ignoring an unreadable %s", path)
        return []
    folders = data.get("folders") if isinstance(data, dict) else None
    return [str(f) for f in folders] if isinstance(folders, list) else []


def _save(folders: list[str]) -> None:
    path = trust_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"folders": sorted(set(folders))}, indent=2) + "\n", encoding="utf-8")


def is_trusted(folder: Path) -> bool:
    """True if ``folder`` or one of its parents is trusted."""
    target = Path(_norm(folder))
    for entry in trusted_folders():
        trusted = Path(entry)
        if target == trusted or trusted in target.parents:
            return True
    return False


def trust(folder: Path) -> None:
    entry = _norm(folder)
    folders = trusted_folders()
    if entry not in folders:
        _save([*folders, entry])
    log.info("Trusted folder %s", entry)


def forget(folder: Path) -> bool:
    """Stop trusting exactly this folder. Returns False if it was not in the list."""
    entry = _norm(folder)
    folders = trusted_folders()
    if entry not in folders:
        return False
    _save([f for f in folders if f != entry])
    log.info("No longer trusting folder %s", entry)
    return True


def project_files(cwd: Path) -> list[Path]:
    """The files in (and above) ``cwd`` that would change pipy's behaviour if the folder were trusted."""
    found: list[Path] = list(project_context_files(cwd))
    for path in (cwd / ".env", project_dir(cwd) / "settings.json"):
        if path.is_file():
            found.append(path)
    for root in project_skill_dirs(cwd):
        if root.is_dir():
            found.extend(sorted(root.rglob("SKILL.md")))
    for root in project_prompt_dirs(cwd):
        if root.is_dir():
            found.extend(sorted(root.glob("*.md")))
    seen: set[Path] = set()
    unique = []
    for path in found:
        if path not in seen:
            seen.add(path)
            unique.append(path)
    return unique


def describe(path: Path, cwd: Path) -> str:
    """A short label for a project file, relative to cwd when possible."""
    try:
        return path.relative_to(cwd).as_posix()
    except ValueError:
        return str(path)
