from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from pipy.core import trust
from pipy.core.changes import ChangeTracker
from pipy.core.runtime import AgentSession
from pipy.core.session import SessionManager
from pipy.core.settings import Settings
from pipy.modes.web_files import ConflictError, FileApiError, browse, list_dir, read_file, resolve_in_root, write_file
from tests.fakes import ScriptedChatModel, tool_call
from tests.test_web import call, served, stream  # noqa: F401 - fixture reuse


# ----- change tracking -----------------------------------------------------------------
def test_tracker_keeps_first_original_and_undoes(tmp_path: Path) -> None:
    f = tmp_path / "a.txt"
    f.write_bytes(b"one\r\n")
    tracker = ChangeTracker()
    tracker.before_write(f)
    f.write_text("two")
    tracker.before_write(f)  # a second edit keeps the first original
    f.write_text("three")
    new = tmp_path / "new.txt"
    tracker.before_write(new)
    new.write_text("hi")
    assert [(c.path.name, c.status) for c in tracker.pending()] == [("a.txt", "modified"), ("new.txt", "added")]
    tracker.undo(f)
    assert f.read_bytes() == b"one\r\n"  # exact bytes, line endings included
    tracker.undo(new)
    assert not new.exists() and tracker.pending() == []


def test_agent_edits_are_tracked(workspace: Path, settings: Settings) -> None:
    (workspace / "calc.py").write_bytes(b"x = 1\n")
    model = ScriptedChatModel(responses=[
        tool_call("edit", {"path": "calc.py", "edits": [{"oldText": "x = 1", "newText": "x = 2"}]}),
        AIMessage(content="done"),
    ])
    session = AgentSession(workspace, settings, SessionManager.create(workspace, persist=False), model_factory=lambda _: model)
    list(session.prompt("change x"))
    [change] = session.changes.pending()
    assert change.status == "modified" and change.original == b"x = 1\n"


def test_open_folder_switches_everything(workspace: Path, settings: Settings, tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    (other / "AGENTS.md").write_text("Other rules")
    trust.trust(other)
    session = AgentSession(workspace, settings, SessionManager.create(workspace, persist=False), model_factory=lambda _: ScriptedChatModel())
    old_id = session.session.session_id
    session.open_folder(other)
    assert session.cwd == other.resolve() and session.session.session_id != old_id
    assert [f.path.name for f in session.context_files][-1] == "AGENTS.md"
    assert session.tool_definitions()[0].tool is not None
    with pytest.raises(ValueError, match="Not a folder"):
        session.open_folder(other / "missing")


# ----- file helpers ------------------------------------------------------------------------
def test_paths_cannot_escape_the_folder(workspace: Path, tmp_path: Path) -> None:
    (tmp_path / "secret.txt").write_text("s")
    for bad in ("../secret.txt", str(tmp_path / "secret.txt"), "sub/../../secret.txt"):
        with pytest.raises(FileApiError, match="outside"):
            resolve_in_root(workspace, bad)
    assert resolve_in_root(workspace, "a/b.txt") == workspace / "a" / "b.txt"


def test_read_write_round_trip_keeps_line_endings_and_bom(workspace: Path) -> None:
    f = workspace / "w.txt"
    f.write_bytes(b"\xef\xbb\xbfa\r\nb\r\n")
    info = read_file(workspace, "w.txt")
    assert info["content"] == "a\nb\n" and info["eol"] == "\r\n" and info["bom"] and not info["readonly"]
    saved = write_file(workspace, "w.txt", "a\nc\n", eol=info["eol"], bom=info["bom"], mtime=info["mtime"])
    assert f.read_bytes() == b"\xef\xbb\xbfa\r\nc\r\n"
    # A stale mtime is a conflict, unless forced.
    with pytest.raises(ConflictError):
        write_file(workspace, "w.txt", "x", mtime=info["mtime"] + "1")
    write_file(workspace, "w.txt", "x", mtime="1", force=True)
    assert f.read_text() == "x" and saved["path"] == "w.txt"


def test_binary_large_and_listing(workspace: Path) -> None:
    (workspace / "img.png").write_bytes(b"\x89PNG\0\0data")
    assert read_file(workspace, "img.png")["binary"] is True
    (workspace / "bad.txt").write_bytes(b"caf\xe9")
    assert read_file(workspace, "bad.txt")["readonly"] is True  # not UTF-8: no lossy saves
    (workspace / "src").mkdir()
    (workspace / ".git").mkdir()
    names = [(e["name"], e["dir"]) for e in list_dir(workspace, "")["entries"]]
    assert names[0] == ("src", True) and (".git", True) not in names
    with pytest.raises(FileApiError):
        list_dir(workspace, "..")


def test_browse_lists_folders(tmp_path: Path) -> None:
    root = tmp_path / "browse"
    (root / "proj").mkdir(parents=True)
    (root / "file.txt").write_text("x")
    result = browse(str(root))
    assert result["dirs"] == ["proj"] and result["parent"]


# ----- HTTP API ------------------------------------------------------------------------------
def test_editor_api_end_to_end(served, workspace: Path, tmp_path: Path) -> None:  # noqa: F811
    base, app, model = served
    (workspace / "calc.py").write_bytes(b"x = 1\n")
    status, raw = call(base, "/api/fs/read?path=calc.py")
    f = json.loads(raw)
    assert status == 200 and f["content"] == "x = 1\n" and f["abs"].endswith("calc.py")
    assert call(base, "/api/fs/read?path=../x")[0] == 400

    status, raw = call(base, "/api/fs/write", {"path": "calc.py", "content": "x = 3\n", "mtime": f["mtime"]})
    assert status == 200
    status, raw = call(base, "/api/fs/write", {"path": "calc.py", "content": "x = 4\n", "mtime": f["mtime"]})
    assert status == 409 and json.loads(raw)["conflict"] is True

    # The agent edits the file: it shows up for review, and undo restores it.
    model.responses += [
        tool_call("edit", {"path": "calc.py", "edits": [{"oldText": "x = 3", "newText": "x = 5"}]}),
        AIMessage(content="ok"),
    ]
    stream(base, "edit it")
    [change] = json.loads(call(base, "/api/changes")[1])
    assert change["rel"] == "calc.py" and change["status"] == "modified"
    detail = json.loads(call(base, "/api/changes/file?path=calc.py")[1])
    assert detail["original"] == "x = 3\n" and detail["content"] == "x = 5\n"
    assert call(base, "/api/changes/undo", {"path": "calc.py"})[0] == 200
    assert (workspace / "calc.py").read_text() == "x = 3\n"
    assert json.loads(call(base, "/api/changes")[1]) == []
    assert call(base, "/api/changes/accept", {"path": "calc.py"})[0] == 400

    # Open another folder.
    other = tmp_path / "proj2"
    other.mkdir()
    (other / "README.md").write_text("hi")
    status, raw = call(base, "/api/workspace/open", {"path": str(other)})
    assert status == 200 and json.loads(raw)["state"]["rootName"] == "proj2"
    names = [e["name"] for e in json.loads(call(base, "/api/fs/list?path=")[1])["entries"]]
    assert names == ["README.md"]
    assert str(other.resolve()) in json.loads(call(base, "/api/state")[1])["recent"]


def test_static_assets_and_csp(served) -> None:  # noqa: F811
    base, _, _ = served
    import urllib.request

    request = urllib.request.Request(base + "/assets/codemirror.js", headers={"Accept-Encoding": "gzip"})
    with urllib.request.urlopen(request) as response:
        assert response.headers["Content-Encoding"] == "gzip"
        assert len(response.read()) < 500_000
    with urllib.request.urlopen(base + "/") as response:
        csp = response.headers["Content-Security-Policy"]
        assert "script-src 'self'" in csp and "unsafe-inline" not in csp.split("script-src")[1].split(";")[0]
    assert call(base, "/assets/../web.py", token=None)[0] == 404
    assert call(base, "/assets/index.html", token=None)[0] == 404
