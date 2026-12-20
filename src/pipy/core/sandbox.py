"""Docker sandbox: run the agent's shell commands in a container instead of on the user's machine.

One container is started per session and every ``bash`` call runs in it with ``docker exec``,
so packages installed by one command are there for the next. The container sees only the
project folder (mounted at ``/workspace``), with secret files in it (``.env``, keys...) hidden
behind empty mounts. It gets no host environment variables (so no API keys), no network by
default, no Linux capabilities, and limits on memory, CPU and processes.

Settings come from ``settings.json`` (possibly a project's), and they end up as ``docker``
arguments, so every value is checked: an image named ``--privileged`` must not become a flag.
"""

from __future__ import annotations

import atexit
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pipy.log import get_logger

log = get_logger("sandbox")

WORKDIR = "/workspace"
NETWORKS = ("none", "bridge")
PIDS_LIMIT = 512
# The container stops by itself after this long, in case pipy dies without removing it.
MAX_LIFETIME_S = 12 * 3600
LABEL = "pipy.sandbox"

_IMAGE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/:@-]{0,254}$")
_MEMORY = re.compile(r"^\d+(\.\d+)?[bkmg]?$", re.IGNORECASE)
# Folders not searched for secret files to hide: big, and not where secrets live.
_SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", ".mypy_cache", ".ruff_cache",
              ".pytest_cache", "dist", "build", ".tox", ".idea", ".vscode"}
_SECRET_SCAN_DEPTH = 4
_NOT_RUNNING = ("is not running", "no such container")


class SandboxError(RuntimeError):
    """Docker is missing or not running, or the container could not be started."""


@dataclass(frozen=True)
class SandboxConfig:
    image: str = "python:3.12-slim"
    network: str = "none"
    memory: str = "2g"
    cpus: float = 2.0

    def validate(self) -> SandboxConfig:
        if not isinstance(self.image, str) or not _IMAGE.match(self.image):
            raise SandboxError(f"Invalid sandbox image name: {self.image!r}")
        if self.network not in NETWORKS:
            raise SandboxError(f"Sandbox network must be one of {', '.join(NETWORKS)}, not {self.network!r}")
        if not isinstance(self.memory, str) or not _MEMORY.match(self.memory):
            raise SandboxError(f"Invalid sandbox memory limit: {self.memory!r} (use e.g. 2g or 512m)")
        if isinstance(self.cpus, bool) or not isinstance(self.cpus, (int, float)) or not 0 < self.cpus <= 256:
            raise SandboxError(f"Invalid sandbox CPU limit: {self.cpus!r}")
        return self


@dataclass(frozen=True)
class ExecResult:
    output: bytes
    returncode: int
    timed_out: bool
    elapsed: float


def docker_path() -> str | None:
    return shutil.which("docker")


def _run(args: list[str], timeout: float = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=timeout, check=False, stdin=subprocess.DEVNULL)


def find_secrets(root: Path, depth: int = _SECRET_SCAN_DEPTH) -> tuple[list[str], list[str]]:
    """Secret files and folders under ``root`` (relative POSIX paths), to hide from the container."""
    from pipy.core.approval import is_secret_path

    files: list[str] = []
    dirs: list[str] = []

    def walk(folder: Path, rel: str, level: int) -> None:
        try:
            entries = sorted(os.scandir(folder), key=lambda e: e.name)
        except OSError:
            return
        for entry in entries:
            path = f"{rel}{entry.name}"
            try:
                is_dir = entry.is_dir(follow_symlinks=False)
            except OSError:
                continue
            if is_secret_path(path):
                (dirs if is_dir else files).append(path)
            elif is_dir and level < depth and entry.name not in _SKIP_DIRS:
                walk(Path(entry.path), f"{path}/", level + 1)

    walk(root, "", 1)
    return files, dirs


class DockerSandbox:
    """A container for one session's shell commands. Started on first use; stopped at exit."""

    def __init__(self, root: Path, config: SandboxConfig | None = None) -> None:
        self.root = root.resolve()
        self.config = (config or SandboxConfig()).validate()
        self.name = f"pipy-{uuid.uuid4().hex[:12]}"
        self.hidden_files: list[str] = []
        self.hidden_dirs: list[str] = []
        self._shell = "sh"
        self._started = False
        self._lock = threading.Lock()
        self._empty_dir: tempfile.TemporaryDirectory[str] | None = None
        atexit.register(self.stop)

    @property
    def hidden(self) -> list[str]:
        """Secret files and folders in the project that the container sees as empty."""
        return [*self.hidden_files, *self.hidden_dirs]

    @property
    def running(self) -> bool:
        return self._started

    def describe(self) -> str:
        net = "network off" if self.config.network == "none" else "network on"
        return f"Docker sandbox ({self.config.image}, {net})"

    # ----- building the docker command lines --------------------------------
    def run_args(self, empty_file: str) -> list[str]:
        """``docker run`` arguments that start the container (``empty_file`` hides secret files)."""
        c = self.config
        args = [
            "docker", "run", "--detach", "--rm", "--init",
            "--name", self.name,
            "--label", f"{LABEL}=1",
            "--network", c.network,
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--pids-limit", str(PIDS_LIMIT),
            "--memory", c.memory,
            "--cpus", f"{c.cpus:g}",
            "--tmpfs", "/tmp:exec,mode=1777",
            "--mount", f"type=bind,source={self.root},target={WORKDIR}",
            "--workdir", WORKDIR,
            "--env", "HOME=/tmp",
            # Bind-mounted repos have another owner; without this git refuses to work in them.
            "--env", "GIT_CONFIG_COUNT=1",
            "--env", "GIT_CONFIG_KEY_0=safe.directory",
            "--env", "GIT_CONFIG_VALUE_0=*",
        ]
        if hasattr(os, "getuid"):  # Linux/macOS: create files as the user, not as root
            args += ["--user", f"{os.getuid()}:{os.getgid()}"]  # type: ignore[attr-defined,unused-ignore]
        for rel in self.hidden_files:
            args += ["--mount", f"type=bind,source={empty_file},target={WORKDIR}/{rel},readonly"]
        for rel in self.hidden_dirs:
            args += ["--mount", f"type=tmpfs,target={WORKDIR}/{rel}"]
        args += [c.image, "sleep", str(MAX_LIFETIME_S)]
        return args

    def exec_args(self, command: str, run_id: str, cwd: Path | None = None) -> list[str]:
        workdir = WORKDIR
        if cwd is not None:
            try:
                rel = cwd.resolve().relative_to(self.root).as_posix()
            except ValueError:
                rel = "."
            if rel != ".":
                workdir = f"{WORKDIR}/{rel}"
        return ["docker", "exec", "--workdir", workdir, "--env", "PIPY=1", "--env", f"PIPY_RUN={run_id}",
                self.name, self._shell, "-c", command]

    def kill_args(self, run_id: str) -> list[str]:
        """Kill every process of one command (they all carry ``PIPY_RUN=<id>`` in their environment)."""
        script = ('for p in $(grep -l -s -a "PIPY_RUN=$1" /proc/[0-9]*/environ | cut -d/ -f3); '
                  'do kill -9 "$p" 2>/dev/null; done')
        return ["docker", "exec", self.name, "sh", "-c", script, "_", run_id]

    # ----- lifecycle --------------------------------------------------------------
    def check_docker(self) -> None:
        if docker_path() is None:
            raise SandboxError("The sandbox needs Docker, but the docker command was not found. Install "
                               "Docker (https://docs.docker.com/get-docker/), or turn the sandbox off.")
        try:
            info = _run(["docker", "info", "--format", "{{.OSType}}"], timeout=20)
        except subprocess.TimeoutExpired as error:
            raise SandboxError("Docker did not answer. Is Docker running?") from error
        if info.returncode != 0:
            raise SandboxError("Docker is not running. Start Docker (Docker Desktop on Windows and macOS), "
                               "or turn the sandbox off.")
        if info.stdout.strip() not in ("linux", ""):
            raise SandboxError(f"Docker runs {info.stdout.strip()} containers; the sandbox needs Linux "
                               "containers (in Docker Desktop: Switch to Linux containers).")

    def start(self, notify: Callable[[str], None] | None = None) -> None:
        """Start the container if it is not running. ``notify(text)`` reports slow steps."""
        with self._lock:
            if self._started:
                return
            self.check_docker()
            image = self.config.image
            if _run(["docker", "image", "inspect", image]).returncode != 0:
                if notify is not None:
                    notify(f"Downloading the sandbox image {image} (first time only)...")
                log.info("Pulling sandbox image %s", image)
                try:
                    pulled = _run(["docker", "pull", image], timeout=1800)
                except subprocess.TimeoutExpired as error:
                    raise SandboxError(f"Downloading {image} took too long.") from error
                if pulled.returncode != 0:
                    raise SandboxError(f"Could not download the sandbox image {image}: "
                                       f"{pulled.stderr.strip()[-400:]}")
            self.hidden_files, self.hidden_dirs = find_secrets(self.root)
            self._empty_dir = tempfile.TemporaryDirectory(prefix="pipy-sandbox-")
            empty = Path(self._empty_dir.name) / "empty"
            empty.write_bytes(b"")
            started = _run(self.run_args(str(empty)), timeout=120)
            if started.returncode != 0:
                raise SandboxError(f"Could not start the sandbox container: {started.stderr.strip()[-400:]}")
            has_bash = _run(["docker", "exec", self.name, "sh", "-c", "command -v bash"])
            self._shell = "bash" if has_bash.returncode == 0 and has_bash.stdout.strip() else "sh"
            self._started = True
            log.info("Sandbox %s started (%s, network %s, hiding %d secret path(s))",
                     self.name, image, self.config.network, len(self.hidden))

    def stop(self) -> None:
        with self._lock:
            if self._started:
                self._started = False
                try:
                    _run(["docker", "rm", "--force", self.name], timeout=30)
                    log.info("Sandbox %s removed", self.name)
                except (OSError, subprocess.SubprocessError):
                    log.warning("Could not remove sandbox container %s", self.name)
            if self._empty_dir is not None:
                self._empty_dir.cleanup()
                self._empty_dir = None

    # ----- running commands --------------------------------------------------------
    def exec(self, command: str, timeout: float | None = None, cwd: Path | None = None) -> ExecResult:
        """Run one shell command in the container. Restarts the container once if it has stopped."""
        self.start()
        result = self._exec_once(command, timeout, cwd)
        text = result.output[-300:].decode("utf-8", errors="replace").lower()
        if result.returncode != 0 and not result.timed_out and any(s in text for s in _NOT_RUNNING):
            log.warning("Sandbox %s stopped; starting a new one", self.name)
            with self._lock:
                self._started = False
            self.start()
            result = self._exec_once(command, timeout, cwd)
        return result

    def _exec_once(self, command: str, timeout: float | None, cwd: Path | None) -> ExecResult:
        run_id = uuid.uuid4().hex[:16]
        kwargs: dict = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, "stdin": subprocess.DEVNULL}
        if sys.platform != "win32":
            kwargs["start_new_session"] = True
        started = time.monotonic()
        process = subprocess.Popen(self.exec_args(command, run_id, cwd), **kwargs)  # noqa: S603
        timed_out = False
        try:
            raw, _ = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            self._kill(run_id, process)
            raw, _ = process.communicate()
        except BaseException:  # KeyboardInterrupt: stop the command inside the container too
            self._kill(run_id, process)
            raise
        return ExecResult(raw, process.returncode, timed_out, time.monotonic() - started)

    def _kill(self, run_id: str, process: subprocess.Popen) -> None:
        try:
            _run(self.kill_args(run_id), timeout=20)
        except (OSError, subprocess.SubprocessError):
            log.warning("Could not stop command %s in sandbox %s", run_id, self.name)
        if process.poll() is None:
            process.kill()
