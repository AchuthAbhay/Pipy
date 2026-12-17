"""System prompt construction, following Pi's section layout.

Sections: preamble, <tools>, <rules>, <addendum>, <project_context>, <skills>,
<model>, <cwd>, <date>. A custom prompt replaces preamble/tools/rules.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape

from pipy.core.resources import ContextFile, Skill
from pipy.tools.base import ToolDefinition

PREAMBLE = (
    "You are a coding assistant running inside pipy, a coding agent harness. "
    "Help users inspect files, run commands, and modify code."
)


@dataclass
class PromptInputs:
    cwd: Path
    tools: Sequence[ToolDefinition] = ()
    context_files: Sequence[ContextFile] = ()
    skills: Sequence[Skill] = ()
    custom_prompt: str | None = None
    append_prompt: str | None = None
    model_label: str | None = None
    today: date = field(default_factory=date.today)


def _rules(tools: Sequence[ToolDefinition]) -> str:
    names = {t.name for t in tools}
    rules: list[str] = []

    def add(rule: str) -> None:
        if rule and rule not in rules:
            rules.append(rule)

    if "bash" in names and not names & {"grep", "find", "ls"}:
        add("Use bash for file operations like ls, rg, find")
    for tool in tools:
        for rule in tool.guidelines:
            add(rule)
    if "edit" in names or "write" in names:
        add("Read a file before editing it, and verify changes (tests, linters) when you can")
    add("Call tools instead of guessing file contents or command output; never invent results")
    add("Be concise in your responses")
    add("Show file paths clearly when working with files")
    return "\n".join(f"- {rule}" for rule in rules)


def _skills(skills: Sequence[Skill], has_read: bool) -> str:
    visible = [s for s in skills if not s.disable_model_invocation]
    if not visible:
        return ""
    how = "Use the read tool" if has_read else "Use bash"
    lines = [
        "The following skills provide specialized instructions for specific tasks.",
        f"{how} to load a skill's file when the task matches its description.",
        "Resolve relative paths against the skill's directory (parent of SKILL.md). "
        "Use absolute paths in tool calls.",
        "",
        "<available_skills>",
    ]
    for skill in visible:
        lines += [
            "  <skill>",
            f"    <name>{escape(skill.name)}</name>",
            f"    <description>{escape(skill.description)}</description>",
            f"    <location>{escape(skill.file_path.as_posix())}</location>",
            "  </skill>",
        ]
    lines.append("</available_skills>")
    return "\n".join(lines)


def build_sections(inputs: PromptInputs) -> dict[str, str]:
    sections: dict[str, str] = {}
    tools = list(inputs.tools)
    if inputs.custom_prompt:
        sections["preamble"] = inputs.custom_prompt.strip()
    else:
        sections["preamble"] = PREAMBLE
        listing = "\n".join(f"- {t.name}: {t.snippet}" for t in tools) or "(none)"
        sections["tools"] = listing
        sections["rules"] = _rules(tools)
    if inputs.append_prompt:
        sections["addendum"] = inputs.append_prompt.strip()
    if inputs.context_files:
        blocks = [
            f'<project_instructions path="{f.path.as_posix()}">\n{f.content}\n</project_instructions>'
            for f in inputs.context_files
        ]
        sections["project_context"] = "Project-specific instructions and guidelines:\n\n" + "\n\n".join(blocks)
    names = {t.name for t in tools}
    if names & {"read", "bash"}:
        skills_text = _skills(inputs.skills, "read" in names)
        if skills_text:
            sections["skills"] = skills_text
    if inputs.model_label:
        sections["model"] = f"You are powered by the model {inputs.model_label}."
    sections["cwd"] = inputs.cwd.as_posix()
    sections["date"] = inputs.today.isoformat()
    return sections


def build_system_prompt(inputs: PromptInputs) -> str:
    sections = build_sections(inputs)
    parts = [sections.pop("preamble")]
    parts += [f"<{name}>\n{body}\n</{name}>" for name, body in sections.items()]
    return "\n\n".join(parts)
