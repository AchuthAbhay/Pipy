"""Asking the user before risky tool calls run.

:func:`check_tool_call` decides whether a call needs the user's approval:

- shell commands that delete files, discard git work, push, publish, run inline code, upload data,
  run as administrator and so on (:func:`risky_reason`);
- anything that touches files that usually hold secrets, such as ``.env`` or ``~/.ssh``
  (:func:`is_secret_path`);
- ``write`` / ``edit`` calls on files outside the project folder.

:class:`Approvals` holds the requests a run is waiting on: the agent thread blocks in
:meth:`Approvals.wait` until a UI calls :meth:`Approvals.resolve` (or the run is stopped, which
denies everything still pending).

This is a guard against accidents and casual misuse, not a sandbox.
"""

from __future__ import annotations

import re
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pipy.log import get_logger

log = get_logger("approval")

MODES = ("risky", "all", "off")
DECISIONS = ("yes", "always", "no")


def _rule(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


# (rule name, reason shown to the user, pattern matched against each part of the command)
# A part is the text between ; && || | and newlines, with a leading "sudo"/"env X=1" kept.
RULES: list[tuple[str, str, re.Pattern[str]]] = [
    ("rm", "deletes files or folders",
     _rule(r"^(sudo\s+)?(rm|rmdir|del|erase|rd|unlink|shred|remove-item|ri)\b")),
    ("git push", "pushes to a remote repository", _rule(r"^git\s+(.*\s)?push\b")),
    ("git reset --hard", "throws away uncommitted changes", _rule(r"^git\s+reset\b.*--hard")),
    ("git clean", "deletes untracked files", _rule(r"^git\s+clean\b")),
    ("git checkout --", "throws away uncommitted changes",
     _rule(r"^git\s+(checkout\s+(.*\s)?--(\s|$)|checkout\s+\.(\s|$)|restore\b)")),
    ("git branch -D", "deletes a branch", _rule(r"^git\s+branch\s+(.*\s)?(-D|--delete\s+--force)\b")),
    ("git rewrite", "rewrites git history",
     _rule(r"^git\s+(rebase|filter-branch|filter-repo|commit\s+(.*\s)?--amend|stash\s+(drop|clear))\b")),
    ("sudo", "runs as administrator", _rule(r"^(sudo|su|doas|runas)\b|start-process\b.*-verb\s+runas")),
    ("permissions", "changes file permissions or owners", _rule(r"^(sudo\s+)?(chmod|chown|chgrp|icacls|takeown)\b")),
    ("disk", "works on disks or partitions", _rule(r"^(sudo\s+)?(mkfs\S*|format|diskpart|fdisk|parted|dd)\b")),
    ("shutdown", "shuts down or restarts the computer",
     _rule(r"^(sudo\s+)?(shutdown|reboot|poweroff|halt|stop-computer|restart-computer)\b")),
    ("kill", "stops running programs", _rule(r"^(sudo\s+)?(kill|killall|pkill|taskkill|stop-process)\b")),
    ("uninstall", "uninstalls software",
     _rule(r"^(sudo\s+)?((pip|pip3|npm|pnpm|yarn|choco|winget|brew|cargo)\s+(uninstall|remove|rm)|"
           r"(apt|apt-get|dnf|yum|pacman)\s+(remove|purge|autoremove)|python\s+-m\s+pip\s+uninstall)\b")),
    ("publish", "publishes or changes something outside this computer",
     _rule(r"^((npm|pnpm|yarn|cargo)\s+publish|twine\s+upload|gh\s+(pr\s+merge|release\s+(create|delete)|"
           r"repo\s+delete)|terraform\s+(apply|destroy)|kubectl\s+(delete|apply)|"
           r"docker\s+(rm|rmi|system\s+prune|volume\s+(rm|prune)))\b")),
    ("find -delete", "deletes the files it finds",
     _rule(r"^find\b.*\s(-delete|-exec(dir)?\s+(rm|del|shred|unlink)\b)")),
    ("inline code", "runs a program written inline in the command, which pipy cannot check",
     _rule(r"^(python[\d.]*|py|pypy3?|node|nodejs|deno|bun|ruby|perl|php)(\.exe)?(\s+(-[XW]\s+\S+|-\S+))*?"
           r"\s+(-c|-e|--eval|-p|--print|-r|eval)(\s|$)")),
    ("upload", "sends data to another computer",
     _rule(r"^(curl(\.exe)?\b.*((?-i:\s-[a-zA-Z]*[dFT])|\s--(data\S*|form\S*|upload-file|json)|"
           r"\s(-X\s*|--request[\s=]+)(POST|PUT|PATCH|DELETE))|"
           r"wget\b.*\s--(post-data|post-file|body-data|body-file|method[\s=]+(POST|PUT|PATCH|DELETE))|"
           r"(iwr|irm|invoke-webrequest|invoke-restmethod)\b.*\s-(method\s+(post|put|patch|delete)|body|infile)\b|"
           r"(scp|sftp|ftp|nc|ncat|netcat|socat)\b|rsync\b.*\s\S+@?\S*:)")),
]
DOWNLOAD = ("run downloaded code", "runs code downloaded from the internet")
_FETCH = _rule(r"\b(curl|wget|iwr|invoke-webrequest|irm|invoke-restmethod)\b")
_STDIN_INTERPRETER = _rule(r"^(sh|bash|zsh|python\d?|node|powershell|pwsh)(\s+-\S*)*$")
_WRAPPER = _rule(r"^(sh|bash|zsh|cmd|cmd\.exe|powershell|pwsh)(\s+-\S+)*?\s+(?:-c|/c|-command)\s+(['\"]?)(.*)\3$")
_EVAL = _rule(r"^(iex|invoke-expression)\b")
_SPLIT = re.compile(r"\|\||&&|[;|\n]")


def risky_reason(command: str) -> tuple[str, str] | None:
    """(rule name, reason) for the first risky part of a shell command, or None if it looks safe.

    This is a guard against accidents, not a sandbox: a determined command can always hide.
    """
    parts = [p.strip() for p in _SPLIT.split(command)]
    fetches = bool(_FETCH.search(command))
    for index, part in enumerate(parts):
        part = part.lstrip("({ ").rstrip(")} ")
        part = re.sub(r"^(\w+=\S*\s+)+", "", part)  # FOO=1 cmd
        part = re.sub(r"^(env|command|exec|xargs(\s+-\S+)*|time|nohup)\s+", "", part)
        wrapped = _WRAPPER.match(part)  # bash -c "...", powershell -Command "..."
        if wrapped and (inner := risky_reason(wrapped.group(4))):
            return inner
        if _EVAL.match(part) or (fetches and index > 0 and _STDIN_INTERPRETER.match(part)):
            return DOWNLOAD
        for name, reason, pattern in RULES:
            if pattern.search(part):
                return name, reason
    return None


# Files that usually hold passwords, tokens or private keys.
_SECRET_NAME = re.compile(
    r"^(\.env(\..+)?|\.netrc|_netrc|\.pgpass|\.pypirc|\.npmrc|\.git-credentials|credentials(\.json)?|"
    r"id_(rsa|dsa|ecdsa|ed25519)(_sk)?|.+\.(pem|key|p12|pfx|jks|keystore|kdbx|ppk))$",
    re.IGNORECASE,
)
_NOT_SECRET = {".env.example", ".env.sample", ".env.template", ".env.dist", ".env.defaults"}
_SECRET_DIRS = {".ssh", ".aws", ".gnupg", ".kube", ".docker", ".azure", "gcloud"}
_TOKEN = re.compile(r"[^\s'\"`=<>|;&(),]+")
SECRETS = ("secret files", "usually holds passwords or keys")


def is_secret_path(path: str) -> bool:
    """True for paths like ``.env``, ``~/.ssh/id_rsa``, ``server.pem`` or ``~/.aws/credentials``."""
    parts = [part for part in re.split(r"[\\/]+", path.strip().lstrip("@")) if part]
    if not parts:
        return False
    name = parts[-1].lower()
    if name in _NOT_SECRET:
        return False
    if _SECRET_NAME.match(name):
        return True
    return any(part.lower() in _SECRET_DIRS for part in parts[:-1]) or name in _SECRET_DIRS


def secret_in_command(command: str) -> str | None:
    """The first word of a shell command that names a secret file (``cat .env``), if any."""
    for token in _TOKEN.findall(command):
        if is_secret_path(token):
            return token.lstrip("@")
    return None


@dataclass(frozen=True)
class Check:
    """Why a tool call needs approval, and what the UIs show."""

    rule: str  # what "always" allows for the rest of the session
    title: str  # e.g. "Allow this command?"
    subject: str  # the command, or the tool and path
    explanation: str  # one sentence


_VERBS = {"read": "read", "write": "write", "edit": "edit", "grep": "search"}


def _inside(path: Path, folder: Path) -> bool:
    try:
        path.relative_to(folder)
        return True
    except ValueError:
        return False


def check_tool_call(name: str, args: dict[str, Any], cwd: Path, *, mode: str = "risky",
                    restrict_to_workspace: bool = False) -> Check | None:
    """Whether this tool call needs the user's approval in ``mode`` ("risky", "all" or "off")."""
    if mode == "off":
        return None
    if name == "bash":
        command = str(args.get("command", ""))
        found = risky_reason(command)
        if found is None and (secret := secret_in_command(command)):
            found = (SECRETS[0], f"uses {secret}, a file that {SECRETS[1]}")
        if found is None and mode == "all":
            found = ("bash", "runs a shell command (every command needs approval)")
        if found is None:
            return None
        return Check(found[0], "Allow this command?", command, f"This command {found[1]}.")
    path = args.get("path")
    if name not in _VERBS or not isinstance(path, str) or not path.strip():
        return None
    verb = _VERBS[name]
    subject = f"{name} {path}"
    if is_secret_path(path):
        return Check(SECRETS[0], f"Allow pipy to {verb} this file?", subject,
                     f"This file {SECRETS[1]}; what pipy reads is sent to the model provider.")
    if name in ("write", "edit") and not restrict_to_workspace:
        target = Path(path.strip()).expanduser()
        target = (target if target.is_absolute() else cwd / target).resolve()
        if not _inside(target, cwd.resolve()):
            return Check("outside folder", f"Allow pipy to {verb} this file?", subject,
                         f"This file is outside the project folder ({cwd}).")
    return None


@dataclass
class ApprovalTicket:
    id: str
    rule: str
    done: threading.Event = field(default_factory=threading.Event)
    decision: str = "no"


class Approvals:
    """Pending approval requests and the rules the user allowed for this session."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: dict[str, ApprovalTicket] = {}
        self.allowed: set[str] = set()

    def is_allowed(self, rule: str) -> bool:
        with self._lock:
            return rule in self.allowed

    def open(self, rule: str) -> ApprovalTicket:
        ticket = ApprovalTicket(uuid.uuid4().hex[:12], rule)
        with self._lock:
            self._pending[ticket.id] = ticket
        return ticket

    def wait(self, ticket: ApprovalTicket) -> str:
        """Block until the ticket is resolved; returns "yes", "always" or "no"."""
        ticket.done.wait()
        with self._lock:
            self._pending.pop(ticket.id, None)
            if ticket.decision == "always":
                self.allowed.add(ticket.rule)
        return ticket.decision

    def resolve(self, ticket_id: str, decision: str) -> bool:
        """Answer a pending request. Returns False if there is no such request (any more)."""
        if decision not in DECISIONS:
            raise ValueError(f"decision must be one of {', '.join(DECISIONS)}")
        with self._lock:
            ticket = self._pending.get(ticket_id)
        if ticket is None:
            return False
        ticket.decision = decision
        ticket.done.set()
        log.info("Approval %s: %s (%s)", ticket.id, decision, ticket.rule)
        return True

    def pending(self) -> list[str]:
        with self._lock:
            return list(self._pending)

    def cancel_all(self) -> None:
        """Deny everything still waiting, e.g. when the run is stopped."""
        with self._lock:
            tickets = list(self._pending.values())
        for ticket in tickets:
            ticket.decision = "no"
            ticket.done.set()

    def reset(self) -> None:
        self.cancel_all()
        with self._lock:
            self.allowed.clear()
