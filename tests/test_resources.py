from __future__ import annotations

from datetime import date
from pathlib import Path

from pipy.config import agent_dir
from pipy.core.resources import (
    expand_template,
    load_context_files,
    load_prompt_templates,
    load_skills,
    parse_frontmatter,
)
from pipy.core.system_prompt import PromptInputs, build_system_prompt
from pipy.tools import ToolContext, create_tools


def test_context_files_global_then_ancestors(workspace: Path) -> None:
    agent_dir().mkdir(parents=True)
    (agent_dir() / "AGENTS.md").write_text("global rules")
    (workspace.parent / "AGENTS.md").write_text("parent rules")
    sub = workspace / "pkg"
    sub.mkdir()
    (sub / "CLAUDE.md").write_text("claude rules")
    (sub / "AGENTS.md").write_text("agents rules wins")
    files = load_context_files(sub)
    assert [f.content for f in files] == ["global rules", "parent rules", "agents rules wins"]


def test_skills_discovery_and_override(workspace: Path) -> None:
    global_skill = agent_dir() / "skills" / "pdf"
    global_skill.mkdir(parents=True)
    (global_skill / "SKILL.md").write_text("---\nname: pdf\ndescription: global pdf\n---\nbody")
    project_skill = workspace / ".pipy" / "skills" / "nested" / "pdf"
    project_skill.mkdir(parents=True)
    (project_skill / "SKILL.md").write_text("---\nname: pdf\ndescription: project pdf\n---\nbody")
    hidden = workspace / ".agents" / "skills" / "secret"
    hidden.mkdir(parents=True)
    (hidden / "SKILL.md").write_text("---\ndescription: 'hidden'\ndisable-model-invocation: true\n---\n")
    skills = {s.name: s for s in load_skills(workspace)}
    assert skills["pdf"].description == "project pdf"
    assert skills["secret"].disable_model_invocation


def test_prompt_templates_and_expansion(workspace: Path) -> None:
    prompts = workspace / ".pipy" / "prompts"
    prompts.mkdir(parents=True)
    (prompts / "review.md").write_text("---\ndescription: Review code\n---\nReview ${1:-everything}. Extra: ${@:2}")
    templates = load_prompt_templates(workspace)
    assert templates["review"].description == "Review code"
    body = templates["review"].body
    assert expand_template(body, []) == "Review everything. Extra: "
    assert expand_template(body, ["api", "fast", "safe"]) == "Review api. Extra: fast safe"
    assert expand_template("$1|$@|$ARGUMENTS|${@:1:1}", ["a", "b"]) == "a|a b|a b|a"


def test_frontmatter_without_block() -> None:
    assert parse_frontmatter("no meta") == ({}, "no meta")


def test_system_prompt_sections(workspace: Path) -> None:
    tools = create_tools(["read", "bash", "edit", "write"], ToolContext(cwd=workspace))
    (workspace / "AGENTS.md").write_text("Use pytest.")
    prompt = build_system_prompt(
        PromptInputs(
            cwd=workspace,
            tools=tools,
            context_files=load_context_files(workspace),
            append_prompt="Extra rule.",
            model_label="ollama/test",
            today=date(2026, 1, 2),
        )
    )
    assert prompt.startswith("You are a coding assistant running inside pipy")
    assert "- edit: Make precise file edits" in prompt
    assert "Use bash for file operations like ls, rg, find" in prompt
    assert "Use pytest." in prompt and "<addendum>\nExtra rule.\n</addendum>" in prompt
    assert "<date>\n2026-01-02\n</date>" in prompt and f"<cwd>\n{workspace.as_posix()}\n</cwd>" in prompt


def test_custom_prompt_replaces_default(workspace: Path) -> None:
    prompt = build_system_prompt(PromptInputs(cwd=workspace, custom_prompt="Be a pirate."))
    assert prompt.startswith("Be a pirate.") and "<tools>" not in prompt
