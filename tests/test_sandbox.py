"""Docker sandbox: settings checks, docker command lines, secret hiding, the bash tool and /sandbox.

Docker is never needed, except by the tests at the end, which run only when Docker is up.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from pipy.cli import apply_cli_overrides, build_parser
from pipy.core import sandbox as sb
from pipy.core.runtime import AgentSession
from pipy.core.sandbox import DockerSandbox, ExecResult, SandboxConfig, SandboxError, find_secrets
from pipy.core.session import SessionManager
from pipy.core.settings import Settings, load_settings
from pipy.modes.commands import run_command
from pipy.tools import ToolContext
from pipy.tools.bash import create_bash_tool, run_bash
from pipy.tools.paths import ToolError
from tests.fakes import ScriptedChatModel


class FakeSandbox(DockerSandbox):
    """Records commands instead of running Docker."""

    def __init__(self, root: Path, result: ExecResult | None = None, error: str | None = None) -> None:
        super().__init__(root)
        self.result = result or ExecResult(b"hello\n", 0, False, 0.1)
        self.error = error
        self.calls: list[tuple[str, float | None, Path | None]] = []
        self.stopped = False

    def start(self, notify=None) -> None:  # type: ignore[no-untyped-def]
        if self.error:
            raise SandboxError(self.error)
        self._started = True

    def stop(self) -> None:
        self.stopped = True
        self._started = False

    def exec(self, command: str, timeout: float | None = None, cwd: Path | None = None) -> ExecResult:
        self.start()
        self.calls.append((command, timeout, cwd))
        return self.result


# ----- settings are checked before they become docker arguments --------------------
@pytest.mark.parametrize("config", [
    SandboxConfig(image="--privileged"),
    SandboxConfig(image="ubuntu --privileged"),
    SandboxConfig(image="-v/:/host"),
    SandboxConfig(image=""),
    SandboxConfig(network="host"),
    SandboxConfig(network="container:other"),
    SandboxConfig(memory="2g --privileged"),
    SandboxConfig(memory="lots"),
    SandboxConfig(cpus=0),
    SandboxConfig(cpus=-1),
    SandboxConfig(cpus=True),
])
def test_bad_config_is_refused(config: SandboxConfig) -> None:
    with pytest.raises(SandboxError):
        config.validate()


@pytest.mark.parametrize("image", ["python:3.12-slim", "ghcr.io/me/dev-image:1.2", "node@sha256:abc123", "ubuntu"])
def test_good_images_are_accepted(image: str) -> None:
    SandboxConfig(image=image, network="bridge", memory="512m", cpus=1.5).validate()


def test_run_args_lock_the_container_down(workspace: Path) -> None:
    box = DockerSandbox(workspace)
    box.hidden_files, box.hidden_dirs = [".env", "keys/server.pem"], [".ssh"]
    args = box.run_args("/tmp/empty")
    joined = " ".join(args)
    assert args[:2] == ["docker", "run"]
    assert "--network none" in joined
    assert "--cap-drop ALL" in joined
    assert "--security-opt no-new-privileges" in joined
    assert f"--pids-limit {sb.PIDS_LIMIT}" in joined
    assert "--memory 2g" in joined and "--cpus 2" in joined
    assert f"type=bind,source={workspace},target=/workspace" in joined
    assert "type=bind,source=/tmp/empty,target=/workspace/.env,readonly" in joined
    assert "type=bind,source=/tmp/empty,target=/workspace/keys/server.pem,readonly" in joined
    assert "type=tmpfs,target=/workspace/.ssh" in joined
    # Only the project folder is mounted, and no host environment is passed in.
    assert sum(a.startswith("type=bind") for a in args) == 3
    assert "--env-file" not in args and "--privileged" not in args
    assert not any(a.startswith(("GROQ", "OPENAI", "ANTHROPIC")) for a in args)
    # The image comes after every option, so it cannot be read as one.
    image_at = args.index("python:3.12-slim")
    assert all(not a.startswith("-") for a in args[image_at:])


def test_network_can_be_turned_on(workspace: Path) -> None:
    args = DockerSandbox(workspace, SandboxConfig(network="bridge")).run_args("/e")
    assert args[args.index("--network") + 1] == "bridge"


def test_exec_args_follow_the_working_folder(workspace: Path) -> None:
    box = DockerSandbox(workspace)
    (workspace / "src" / "app").mkdir(parents=True)
    args = box.exec_args("ls", "abc", workspace / "src" / "app")
    assert args[args.index("--workdir") + 1] == "/workspace/src/app"
    assert args[-3:] == ["sh", "-c", "ls"]
    assert "PIPY_RUN=abc" in args
    outside = box.exec_args("ls", "abc", workspace.parent)
    assert outside[outside.index("--workdir") + 1] == "/workspace"


def test_kill_args_pass_the_id_as_an_argument(workspace: Path) -> None:
    args = DockerSandbox(workspace).kill_args("abc123")
    assert args[-2:] == ["_", "abc123"]
    assert "abc123" not in args[-3]  # not pasted into the script


def test_find_secrets(workspace: Path) -> None:
    for rel in (".env", ".env.example", "keys/server.pem", "app/.env.local", "node_modules/pkg/.env",
                "deep/a/b/c/d/.env", "src/main.py"):
        path = workspace / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
    (workspace / ".ssh").mkdir()
    (workspace / ".ssh" / "id_rsa").write_text("x")
    files, dirs = find_secrets(workspace)
    assert files == [".env", "app/.env.local", "keys/server.pem"]
    assert dirs == [".ssh"]


# ----- Docker missing or stopped: refuse, never fall back to the host ------------------
def test_missing_docker_is_reported(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sb, "docker_path", lambda: None)
    with pytest.raises(SandboxError, match="Install"):
        DockerSandbox(workspace).start()


def test_windows_containers_are_refused(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sb, "docker_path", lambda: "docker")
    monkeypatch.setattr(sb, "_run", lambda args, timeout=30: subprocess.CompletedProcess(args, 0, "windows\n", ""))
    with pytest.raises(SandboxError, match="Linux containers"):
        DockerSandbox(workspace).start()


def test_stopped_docker_is_reported(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sb, "docker_path", lambda: "docker")
    monkeypatch.setattr(sb, "_run", lambda args, timeout=30: subprocess.CompletedProcess(args, 1, "", "error"))
    with pytest.raises(SandboxError, match="not running"):
        DockerSandbox(workspace).start()


def test_container_is_restarted_once_if_it_stopped(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    box = DockerSandbox(workspace)
    starts: list[int] = []
    results = [ExecResult(b"Error response from daemon: container abc is not running", 1, False, 0.0),
               ExecResult(b"ok", 0, False, 0.0)]
    monkeypatch.setattr(box, "start", lambda notify=None: starts.append(1))
    monkeypatch.setattr(box, "_exec_once", lambda c, t, w: results.pop(0))
    assert box.exec("ls").output == b"ok"
    assert len(starts) == 2


# ----- the bash tool -------------------------------------------------------------------
def test_bash_runs_in_the_sandbox(workspace: Path) -> None:
    box = FakeSandbox(workspace, ExecResult(b"out\r\nline\n", 3, False, 0.5))
    ctx = ToolContext(cwd=workspace, bash_timeout_default=60, sandbox=box)
    output = run_bash(ctx, "make test")
    assert box.calls == [("make test", 60, workspace)]
    assert output.startswith("out\nline")
    assert "[Exit code 3" in output


def test_bash_reports_a_timeout_in_the_sandbox(workspace: Path) -> None:
    box = FakeSandbox(workspace, ExecResult(b"", -9, True, 5.0))
    output = run_bash(ToolContext(cwd=workspace, sandbox=box), "sleep 99", timeout=5)
    assert "timed out after 5s" in output


def test_bash_fails_closed_when_the_sandbox_cannot_start(workspace: Path) -> None:
    box = FakeSandbox(workspace, error="Docker is not running.")
    (workspace / "marker").write_text("x")
    with pytest.raises(ToolError, match="did not run"):
        run_bash(ToolContext(cwd=workspace, sandbox=box), "rm marker")
    assert (workspace / "marker").exists()


def test_bash_description_tells_the_model(workspace: Path) -> None:
    plain = create_bash_tool(ToolContext(cwd=workspace)).tool.description
    boxed = create_bash_tool(ToolContext(cwd=workspace, sandbox=FakeSandbox(workspace))).tool.description
    assert "/workspace" not in plain
    assert "/workspace" in boxed and "Network access is off" in boxed


# ----- settings, CLI and the session ------------------------------------------------------
def test_sandbox_settings(workspace: Path, isolated_home: Path) -> None:
    assert load_settings(workspace).sandbox.enabled is False
    global_file = isolated_home / ".pipy" / "agent" / "settings.json"
    global_file.parent.mkdir(parents=True, exist_ok=True)
    global_file.write_text(json.dumps({"sandbox": True}))
    assert load_settings(workspace).sandbox.enabled is True
    project = workspace / ".pipy" / "settings.json"
    project.parent.mkdir()
    project.write_text(json.dumps({"sandbox": {"enabled": False, "image": "node:22", "network": "bridge"}}))
    assert load_settings(workspace, project=False).sandbox.enabled is True  # untrusted: ignored
    trusted = load_settings(workspace, project=True).sandbox
    assert (trusted.enabled, trusted.image, trusted.network) == (False, "node:22", "bridge")


def test_cli_flag() -> None:
    for argv, expected in ((["--sandbox"], True), (["--no-sandbox"], False), ([], None)):
        settings = Settings()
        settings.sandbox.enabled = None  # type: ignore[assignment]
        apply_cli_overrides(settings, build_parser().parse_args(argv))
        assert settings.sandbox.enabled is expected


def make_session(workspace: Path, settings: Settings, tmp_path: Path) -> AgentSession:
    manager = SessionManager.create(workspace, root=tmp_path / "sessions")
    return AgentSession(workspace, settings, manager, model_factory=lambda _: ScriptedChatModel(responses=[]))


def test_session_gives_the_sandbox_to_bash(workspace: Path, settings: Settings, tmp_path: Path) -> None:
    settings.sandbox.enabled = True
    session = make_session(workspace, settings, tmp_path)
    assert session.sandbox is not None and session.sandbox.root == workspace
    assert not session.sandbox.running  # starts on first use
    bash = next(t for t in session.tool_definitions() if t.name == "bash")
    assert "/workspace" in bash.tool.description

    other = tmp_path / "other"
    other.mkdir()
    old = session.sandbox
    session.open_folder(other)
    assert session.sandbox is not old and session.sandbox.root == other.resolve()


def test_bad_sandbox_settings_stop_the_session(workspace: Path, settings: Settings, tmp_path: Path) -> None:
    settings.sandbox.enabled = True
    settings.sandbox.image = "--privileged"
    with pytest.raises(SandboxError):
        make_session(workspace, settings, tmp_path)


def test_sandbox_command(workspace: Path, settings: Settings, tmp_path: Path,
                         monkeypatch: pytest.MonkeyPatch) -> None:
    session = make_session(workspace, settings, tmp_path)
    assert "off" in run_command(session, "/sandbox").output  # type: ignore[union-attr]

    monkeypatch.setattr(sb, "docker_path", lambda: None)
    out = run_command(session, "/sandbox on").output  # type: ignore[union-attr]
    assert "could not start" in out and session.sandbox is None

    monkeypatch.setattr(session, "_new_sandbox", lambda: FakeSandbox(workspace))
    out = run_command(session, "/sandbox on").output  # type: ignore[union-attr]
    assert "Sandbox on" in out and session.sandbox is not None and session.settings.sandbox.enabled
    box = session.sandbox
    assert isinstance(box, FakeSandbox)
    assert "off" in run_command(session, "/sandbox off").output  # type: ignore[union-attr]
    assert session.sandbox is None and box.stopped


# ----- real Docker (skipped when it is not running) ----------------------------------------
def _docker_up() -> bool:
    if sb.docker_path() is None:
        return False
    try:
        info = subprocess.run(["docker", "info", "--format", "{{.OSType}}"], capture_output=True, text=True,
                              timeout=20, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return info.returncode == 0 and info.stdout.strip() == "linux"  # Windows runners: Windows containers


docker = pytest.mark.skipif(not _docker_up(), reason="Docker is not running")


@pytest.fixture
def real_box(workspace: Path, monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    monkeypatch.setenv("GROQ_API_KEY", "gsk_must_not_leak")
    (workspace / ".env").write_text("GROQ_API_KEY=gsk_must_not_leak\n")
    (workspace / "notes.txt").write_text("hello from the host\n")
    box = DockerSandbox(workspace)
    box.start()
    yield box
    box.stop()


@docker
def test_real_container_sees_only_the_project(real_box: DockerSandbox, workspace: Path) -> None:
    def run(command: str) -> str:
        return run_bash(ToolContext(cwd=workspace, sandbox=real_box), command)

    assert "hello from the host" in run("cat notes.txt")
    assert "gsk_must_not_leak" not in run("cat .env; env")  # hidden file, no host environment
    assert "[Exit code" in run("echo x > .env")  # the hidden file is read-only
    assert "GROQ" in (workspace / ".env").read_text()
    run("echo made-inside > made.txt")
    assert (workspace / "made.txt").read_text().strip() == "made-inside"
    out = run("python3 -c \"import socket; socket.create_connection(('1.1.1.1', 53), 3)\"")
    assert "[Exit code" in out  # no network


@docker
def test_real_timeout_kills_the_command(real_box: DockerSandbox, workspace: Path) -> None:
    out = run_bash(ToolContext(cwd=workspace, sandbox=real_box), "sleep 60 & sleep 60", timeout=2)
    assert "timed out" in out
    left = subprocess.run(["docker", "exec", real_box.name, "sh", "-c", "grep -l -s -a PIPY_RUN= /proc/[0-9]*/environ"],
                          capture_output=True, text=True, check=False).stdout
    assert left.strip() == ""


@docker
def test_real_stop_removes_the_container(workspace: Path) -> None:
    box = DockerSandbox(workspace)
    box.start()
    box.stop()
    names = subprocess.run(["docker", "ps", "-a", "--format", "{{.Names}}"], capture_output=True, text=True,
                           check=False).stdout.split()
    assert box.name not in names
