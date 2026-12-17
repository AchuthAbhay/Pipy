from __future__ import annotations

import sys
from pathlib import Path

import pytest

from pipy.tools import ToolContext, ToolError, create_tools
from pipy.tools.bash import run_bash
from pipy.tools.edit import edit_file
from pipy.tools.find import find_files, glob_match
from pipy.tools.grep import grep_files
from pipy.tools.ls import list_directory
from pipy.tools.read import read_file
from pipy.tools.truncate import DEFAULT_MAX_LINES, truncate_head, truncate_tail
from pipy.tools.write import write_file


def test_truncate_head_and_tail_by_lines() -> None:
    text = "\n".join(str(i) for i in range(5000))
    head = truncate_head(text)
    tail = truncate_tail(text)
    assert head.truncated and head.output_lines == DEFAULT_MAX_LINES
    assert head.content.startswith("0\n1")
    assert tail.content.endswith("4999") and tail.truncated_by == "lines"


def test_read_with_offset_limit(ctx: ToolContext, workspace: Path) -> None:
    (workspace / "a.txt").write_text("\n".join(f"line {i}" for i in range(1, 11)))
    out = read_file(ctx, "a.txt", offset=3, limit=2)
    assert out.startswith("line 3\nline 4")
    assert "Use offset=5 to continue" in out


def test_read_large_file_reports_continuation(ctx: ToolContext, workspace: Path) -> None:
    (workspace / "big.txt").write_text("\n".join("x" for _ in range(3000)))
    out = read_file(ctx, "big.txt")
    assert "Showing lines 1-2000 of 3000" in out and "offset=2001" in out


def test_read_errors(ctx: ToolContext, workspace: Path) -> None:
    (workspace / "bin.dat").write_bytes(b"\x00\x01\x02")
    with pytest.raises(ToolError, match="not found"):
        read_file(ctx, "missing.txt")
    with pytest.raises(ToolError, match="binary"):
        read_file(ctx, "bin.dat")
    with pytest.raises(ToolError, match="directory"):
        read_file(ctx, ".")


def test_restrict_to_workspace(workspace: Path) -> None:
    strict = ToolContext(cwd=workspace, restrict_to_workspace=True)
    with pytest.raises(ToolError, match="outside the workspace"):
        read_file(strict, "../secret.txt")


def test_write_creates_parents(ctx: ToolContext, workspace: Path) -> None:
    out = write_file(ctx, "pkg/sub/mod.py", "x = 1\n")
    assert "Created pkg/sub/mod.py" in out
    assert (workspace / "pkg/sub/mod.py").read_text() == "x = 1\n"
    assert "Overwrote" in write_file(ctx, "pkg/sub/mod.py", "x = 2\n")


def test_edit_multiple_disjoint_edits(ctx: ToolContext, workspace: Path) -> None:
    path = workspace / "m.py"
    path.write_text("a = 1\nb = 2\nc = 3\n")
    out = edit_file(ctx, "m.py", [{"oldText": "a = 1", "newText": "a = 10"}, {"oldText": "c = 3", "newText": "c = 30"}])
    assert path.read_text() == "a = 10\nb = 2\nc = 30\n"
    assert "Applied 2 edits" in out and "+a = 10" in out


@pytest.mark.parametrize(
    ("edits", "message"),
    [
        ([{"oldText": "missing", "newText": "x"}], "not found"),
        ([{"oldText": "x", "newText": "y"}], "matches 2 places"),
        ([{"oldText": "x = 1\nx", "newText": "a"}, {"oldText": "x = 2", "newText": "b"}], "overlap"),
        ([{"oldText": "x = 1", "newText": "x = 1"}], "no change"),
    ],
)
def test_edit_rejects_bad_edits(ctx: ToolContext, workspace: Path, edits: list[dict], message: str) -> None:
    path = workspace / "m.py"
    path.write_text("x = 1\nx = 2\n")
    with pytest.raises(ToolError, match=message):
        edit_file(ctx, "m.py", edits)
    assert path.read_text() == "x = 1\nx = 2\n"


def test_edit_preserves_crlf_and_bom(ctx: ToolContext, workspace: Path) -> None:
    path = workspace / "w.txt"
    path.write_bytes("﻿one\r\ntwo\r\n".encode())
    edit_file(ctx, "w.txt", [{"oldText": "one\ntwo", "newText": "uno\ndos"}])
    assert path.read_bytes() == "﻿uno\r\ndos\r\n".encode()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell commands")
def test_bash_output_exit_code_and_timeout(ctx: ToolContext) -> None:
    assert run_bash(ctx, "echo hello").strip() == "hello"
    failing = run_bash(ctx, "echo oops >&2; exit 3")
    assert "oops" in failing and "Exit code 3" in failing
    assert "timed out" in run_bash(ctx, "sleep 5", timeout=0.3)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell commands")
def test_bash_truncates_long_output(ctx: ToolContext) -> None:
    out = run_bash(ctx, "seq 1 5000")
    assert out.splitlines()[0] == "3001" and "Full output:" in out


def _tree(workspace: Path) -> None:
    (workspace / "src").mkdir()
    (workspace / "src/app.py").write_text("def main():\n    return 'Hello'\n")
    (workspace / "src/util.py").write_text("HELLO = 1\n")
    (workspace / "README.md").write_text("hello world\n")
    (workspace / "node_modules").mkdir()
    (workspace / "node_modules/dep.js").write_text("hello\n")
    (workspace / "out").mkdir()
    (workspace / "out/gen.py").write_text("hello\n")
    (workspace / ".gitignore").write_text("out/\n")


def test_grep_regex_literal_glob_and_ignores(ctx: ToolContext, workspace: Path) -> None:
    _tree(workspace)
    out = grep_files(ctx, "hello", ignoreCase=True)
    assert "src/app.py:2:" in out and "README.md:1:" in out and "src/util.py:1:" in out
    assert "node_modules" not in out and "out/gen.py" not in out
    assert "README" not in grep_files(ctx, "hello", glob="*.py", ignoreCase=True)
    assert grep_files(ctx, "main()", literal=True).startswith("src/app.py:1:")
    with pytest.raises(ToolError, match="Invalid regex"):
        grep_files(ctx, "(")
    assert grep_files(ctx, "nothing-here") == "No matches found."


def test_grep_context_and_limit(ctx: ToolContext, workspace: Path) -> None:
    (workspace / "f.txt").write_text("a\nmatch\nb\nc\nmatch\n")
    out = grep_files(ctx, "match", context=1)
    assert "f.txt-1- a" in out and "f.txt:2: match" in out
    limited = grep_files(ctx, "match", limit=1)
    assert "1 match limit reached" in limited


def test_find_and_glob_match(ctx: ToolContext, workspace: Path) -> None:
    _tree(workspace)
    assert find_files(ctx, "*.py").splitlines() == ["src/app.py", "src/util.py"]
    assert find_files(ctx, "src/*.py").splitlines() == ["src/app.py", "src/util.py"]
    assert glob_match("a.py", "**/*.py") and glob_match("x/y/a.py", "**/*.py")
    assert find_files(ctx, "*.rs") == "No files found matching pattern."


def test_ls(ctx: ToolContext, workspace: Path) -> None:
    _tree(workspace)
    lines = list_directory(ctx).splitlines()
    assert lines == [".gitignore", "node_modules/", "out/", "README.md", "src/"]
    assert "2 entry limit reached" in list_directory(ctx, limit=2)


def test_tool_registry_and_schemas(ctx: ToolContext) -> None:
    tools = create_tools(["read", "bash", "edit", "write", "grep", "find", "ls"], ctx)
    assert [t.name for t in tools] == ["read", "bash", "edit", "write", "grep", "find", "ls"]
    edit_schema = tools[2].tool.tool_call_schema.model_json_schema()
    assert "edits" in edit_schema["properties"]
    with pytest.raises(ValueError, match="Unknown tool"):
        create_tools(["nope"], ctx)


def test_structured_tool_invoke_validates(ctx: ToolContext, workspace: Path) -> None:
    (workspace / "m.py").write_text("x = 1\n")
    edit = create_tools(["edit"], ctx)[0].tool
    out = edit.invoke({"path": "m.py", "edits": [{"oldText": "x = 1", "newText": "x = 2"}]})
    assert "Applied 1 edit" in out
