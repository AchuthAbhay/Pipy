"""Asking the user before risky shell commands run.

:func:`risky_reason` flags commands that delete files, discard git work, push, publish, run as
administrator and so on. :class:`Approvals` holds the requests a run is waiting on: the agent
thread blocks in :meth:`Approvals.ask` until a UI calls :meth:`Approvals.resolve` (or the run is
stopped, which denies everything still pending).
"""

from __future__ import annotations

import re
import threading
import uuid
from dataclasses import dataclass, field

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
