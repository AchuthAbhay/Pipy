"""``bash``: run a shell command in the working directory (Pi's bash tool).

stdout and stderr are combined. Output is tail-truncated to Pi's limits; when
truncated, the full output is saved to a temp file whose path is reported.
On Windows, Git Bash is used when found, otherwise ``cmd.exe``. With a sandbox in the
context, commands run in its Docker container instead (see ``pipy.core.sandbox``).
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from pipy.core.sandbox import WORKDIR
from pipy.tools.base import ToolContext, ToolDefinition
from pipy.tools.paths import ToolError
from pipy.tools.truncate import DEFAULT_MAX_BYTES, DEFAULT_MAX_LINES, format_size, truncate_tail

if TYPE_CHECKING:
    from pipy.core.sandbox import DockerSandbox

WINDOWS_BASH_CANDIDATES = (
    r"C:\Program Files\Git\bin\bash.exe",
    r"C:\Program Files (x86)\Git\bin\bash.exe",
)


class BashInput(BaseModel):
    command: str = Field(description="Shell command to execute")
    timeout: float | None = Field(
        default=None, description="Timeout in seconds (optional, no default timeout)"
    )


def find_shell(preferred: str | None = None) -> list[str] | None:
    """Return argv prefix for running a command string, or None to use the platform shell."""
    if preferred:
        return [preferred, "-c"]
    if sys.platform == "win32":
        for candidate in WINDOWS_BASH_CANDIDATES:
            if Path(candidate).exists():
                return [candidate, "-c"]
        found = shutil.which("bash")
        # Skip the WSL launcher in System32: it runs in a different filesystem.
        if found and "system32" not in found.lower():
            return [found, "-c"]
        return None
    for candidate in ("/bin/bash", "/usr/bin/bash", shutil.which("bash")):
        if candidate and Path(candidate).exists():
            return [candidate, "-c"]
    return ["/bin/sh", "-c"]


def _kill_tree(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                capture_output=True, check=False,
            )
        else:
            os.killpg(process.pid, signal.SIGKILL)
    except (OSError, ProcessLookupError):
        process.kill()


def run_bash(ctx: ToolContext, command: str, timeout: float | None = None) -> str:
    if not command.strip():
        raise ToolError("Command must not be empty.")
    timeout = timeout if timeout and timeout > 0 else ctx.bash_timeout_default
    if ctx.sandbox is not None:
        from pipy.core.sandbox import SandboxError

        try:
            result = ctx.sandbox.exec(command, timeout, ctx.cwd)
        except SandboxError as error:
            raise ToolError(f"Sandbox: {error} The command did not run.") from error
        return format_output(result.output, result.returncode, result.timed_out, result.elapsed, timeout)
    raw, returncode, timed_out, elapsed = _run_on_host(ctx, command, timeout)
    return format_output(raw, returncode, timed_out, elapsed, timeout)


def _run_on_host(ctx: ToolContext, command: str, timeout: float | None) -> tuple[bytes, int, bool, float]:
    shell = find_shell(ctx.shell_path)
    popen_kwargs: dict = {
        "cwd": str(ctx.cwd),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "stdin": subprocess.DEVNULL,
        "env": {**os.environ, "PIPY": "1"},
    }
    if sys.platform != "win32":
        popen_kwargs["start_new_session"] = True
    args: list[str] | str = [*shell, command] if shell else command

    started = time.monotonic()
    process = subprocess.Popen(args, shell=shell is None, **popen_kwargs)  # noqa: S602
    timed_out = False
    try:
        raw, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_tree(process)
        raw, _ = process.communicate()
    except BaseException:  # KeyboardInterrupt: never leave a child running.
        _kill_tree(process)
        raise
    return raw, process.returncode, timed_out, time.monotonic() - started


def format_output(raw: bytes, returncode: int, timed_out: bool, elapsed: float, timeout: float | None) -> str:
    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").rstrip("\n")
    result = truncate_tail(text)
    output = result.content or "(no output)"
    if result.truncated:
        with tempfile.NamedTemporaryFile(
            "w", delete=False, prefix="pipy-bash-", suffix=".log", encoding="utf-8"
        ) as handle:
            handle.write(text)
        start_line = result.total_lines - result.output_lines + 1
        output += (
            f"\n\n[Showing lines {start_line}-{result.total_lines} of {result.total_lines} "
            f"({format_size(DEFAULT_MAX_BYTES)} / {DEFAULT_MAX_LINES} line limit). "
            f"Full output: {handle.name}]"
        )
    if timed_out:
        output += f"\n\n[Command timed out after {timeout:g}s and was killed.]"
    elif returncode != 0:
        output += f"\n\n[Exit code {returncode}, {elapsed:.1f}s]"
    return output


def sandbox_note(sandbox: DockerSandbox) -> str:
    network = ("Network access is off, so downloads and installs from the internet fail."
               if sandbox.config.network == "none" else "Network access is on.")
    return (
        f" Commands run inside a Linux Docker container ({sandbox.config.image}), not on the user's "
        f"computer. The project folder is mounted at {WORKDIR} and the working directory starts there; "
        "files outside the project are not available, and secret files such as .env look empty. "
        f"{network} Use {WORKDIR} paths in commands; the read, write and edit tools still take "
        "normal project paths."
    )


def create_bash_tool(ctx: ToolContext) -> ToolDefinition:
    tool = StructuredTool.from_function(
        func=lambda command, timeout=None: run_bash(ctx, command, timeout),
        name="bash",
        description=(
            "Execute a bash command in the current working directory. Returns stdout and stderr. "
            f"Output is truncated to last {DEFAULT_MAX_LINES} lines or "
            f"{DEFAULT_MAX_BYTES // 1024}KB (whichever is hit first). If truncated, full output is "
            "saved to a temp file. Optionally provide a timeout in seconds"
            + (f" (default {ctx.bash_timeout_default:g}s)." if ctx.bash_timeout_default else ".")
            + (sandbox_note(ctx.sandbox) if ctx.sandbox is not None else "")
        ),
        args_schema=BashInput,
    )
    return ToolDefinition(tool, "Execute bash commands (ls, grep, find, etc.)")
