"""Discovery of context files (AGENTS.md / CLAUDE.md), skills and prompt templates.

Locations follow Pi:
- context files: global ``~/.pipy/agent/AGENTS.md``, then every ancestor of cwd down to cwd.
- skills: ``~/.pipy/agent/skills``, ``~/.agents/skills``, ``.pipy/skills``, ``.agents/skills``
  (directories containing ``SKILL.md``, found recursively).
- prompt templates: ``~/.pipy/agent/prompts/*.md`` and ``.pipy/prompts/*.md``.

Project locations are only used when the folder is trusted (see :mod:`pipy.core.trust`); the
loaders take ``project=False`` otherwise.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass
from pathlib import Path

from pipy.config import CONTEXT_FILE_NAMES, agent_dir, project_dir

MAX_CONTEXT_FILE_BYTES = 64 * 1024


@dataclass(frozen=True)
class ContextFile:
    path: Path
    content: str


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    file_path: Path
    disable_model_invocation: bool = False

    @property
    def base_dir(self) -> Path:
        return self.file_path.parent


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    description: str
    body: str
    path: Path


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Parse a minimal ``---`` YAML frontmatter block of ``key: value`` lines."""
    if not text.startswith("---"):
        return {}, text
    match = re.match(r"^---\s*\n(.*?)\n---\s*(?:\n|$)", text, re.DOTALL)
    if not match:
        return {}, text
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" not in line or line.startswith((" ", "\t", "#")):
            continue
        key, _, value = line.partition(":")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        meta[key.strip()] = value
    return meta, text[match.end():]


def _read_text(path: Path, limit: int | None = None) -> str | None:
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if limit is not None and len(data) > limit:
        data = data[:limit]
    return data.decode("utf-8", errors="replace")


def _first_existing(directory: Path) -> Path | None:
    for name in CONTEXT_FILE_NAMES:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def project_context_files(cwd: Path) -> list[Path]:
    """Context files from the filesystem root down to cwd (most specific last), not the global one."""
    global_file = _first_existing(agent_dir())
    found: list[Path] = []
    for directory in reversed([cwd, *cwd.parents]):
        candidate = _first_existing(directory)
        if candidate and candidate != global_file and candidate not in found:
            found.append(candidate)
    return found


def load_context_files(cwd: Path, *, project: bool = True) -> list[ContextFile]:
    """Global file first, then (if ``project``) the project's files from the root down to cwd."""
    found: list[Path] = []
    global_file = _first_existing(agent_dir())
    if global_file:
        found.append(global_file)
    if project:
        found.extend(project_context_files(cwd))
    files = []
    for path in found:
        content = _read_text(path, MAX_CONTEXT_FILE_BYTES)
        if content and content.strip():
            files.append(ContextFile(path, content.strip()))
    return files


def project_skill_dirs(cwd: Path) -> list[Path]:
    return [project_dir(cwd) / "skills", cwd / ".agents" / "skills"]


def project_prompt_dirs(cwd: Path) -> list[Path]:
    return [project_dir(cwd) / "prompts"]


def skill_dirs(cwd: Path, *, project: bool = True) -> list[Path]:
    dirs = [agent_dir() / "skills", Path.home() / ".agents" / "skills"]
    return dirs + project_skill_dirs(cwd) if project else dirs


def load_skills(cwd: Path, *, project: bool = True) -> list[Skill]:
    """Later locations override earlier ones with the same name (project beats global)."""
    skills: dict[str, Skill] = {}
    for root in skill_dirs(cwd, project=project):
        if not root.is_dir():
            continue
        for skill_file in sorted(root.rglob("SKILL.md")):
            text = _read_text(skill_file)
            if text is None:
                continue
            meta, body = parse_frontmatter(text)
            name = meta.get("name") or skill_file.parent.name
            description = meta.get("description", "").strip()
            if not description:
                first = next((ln.strip("# ").strip() for ln in body.splitlines() if ln.strip()), "")
                description = first or name
            skills[name] = Skill(
                name=name,
                description=description,
                file_path=skill_file.resolve(),
                disable_model_invocation=meta.get("disable-model-invocation", "").lower() == "true",
            )
    return list(skills.values())


def load_prompt_templates(cwd: Path, *, project: bool = True) -> dict[str, PromptTemplate]:
    templates: dict[str, PromptTemplate] = {}
    for root in [agent_dir() / "prompts", *(project_prompt_dirs(cwd) if project else [])]:
        if not root.is_dir():
            continue
        for path in sorted(root.glob("*.md")):
            text = _read_text(path)
            if text is None:
                continue
            meta, body = parse_frontmatter(text)
            description = meta.get("description") or next(
                (ln.strip() for ln in body.splitlines() if ln.strip()), ""
            )
            templates[path.stem] = PromptTemplate(path.stem, description[:80], body.strip(), path)
    return templates


def split_args(text: str) -> list[str]:
    try:
        return shlex.split(text)
    except ValueError:
        return text.split()


_PLACEHOLDER = re.compile(
    r"\$\{@:(\d+)(?::(\d+))?\}"      # ${@:N} / ${@:N:L}
    r"|\$\{(\d+|@):-([^}]*)\}"       # ${1:-default} / ${@:-default}
    r"|\$(ARGUMENTS|@|\d+)"          # $ARGUMENTS / $@ / $1
)


def expand_template(body: str, args: list[str]) -> str:
    """Expand Pi's template placeholders: $1, $@, $ARGUMENTS, ${1:-x}, ${@:N}, ${@:N:L}."""

    def arg(index: int) -> str:
        return args[index - 1] if 0 < index <= len(args) else ""

    def replace(match: re.Match[str]) -> str:
        start, length, ref, default, simple = match.groups()
        if start is not None:
            begin = int(start) - 1
            sliced = args[begin:] if length is None else args[begin:begin + int(length)]
            return " ".join(sliced)
        if ref is not None:
            value = " ".join(args) if ref == "@" else arg(int(ref))
            return value or default
        if simple in ("@", "ARGUMENTS"):
            return " ".join(args)
        return arg(int(simple))

    return _PLACEHOLDER.sub(replace, body)
