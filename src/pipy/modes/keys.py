"""Read single key presses from the terminal (Windows and POSIX), as names like "up" or "enter"."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Protocol


class KeyReader(Protocol):
    def read(self) -> str: ...


_WINDOWS_SPECIAL = {
    "H": "up", "P": "down", "K": "left", "M": "right",
    "G": "home", "O": "end", "I": "pageup", "Q": "pagedown", "S": "delete",
}
_ANSI = {
    "[A": "up", "[B": "down", "[C": "right", "[D": "left", "[H": "home", "[F": "end",
    "[1~": "home", "[4~": "end", "[5~": "pageup", "[6~": "pagedown", "[3~": "delete",
    "OA": "up", "OB": "down", "OC": "right", "OD": "left", "OH": "home", "OF": "end",
}


def normalise(char: str) -> str:
    if char in ("\r", "\n"):
        return "enter"
    if char in ("\x7f", "\x08"):
        return "backspace"
    if char == "\x1b":
        return "esc"
    if char == "\t":
        return "tab"
    if char in ("\x03", "\x04"):
        return "ctrl+c"
    return char


class _WindowsKeys:
    def read(self) -> str:
        if sys.platform != "win32":  # pragma: no cover - only built on Windows
            raise OSError("Windows key reader used on another platform")
        import msvcrt

        char = msvcrt.getwch()
        if char in ("\x00", "\xe0"):
            return _WINDOWS_SPECIAL.get(msvcrt.getwch(), "")
        return normalise(char)


class _PosixKeys:
    def __init__(self, fd: int) -> None:
        self.fd = fd

    def _ready(self, timeout: float) -> bool:
        import select

        return bool(select.select([self.fd], [], [], timeout)[0])

    def read(self) -> str:
        char = os.read(self.fd, 4).decode("utf-8", "replace")
        if char.startswith("\x1b") and len(char) == 1 and self._ready(0.03):
            char += os.read(self.fd, 8).decode("utf-8", "replace")
        if char.startswith("\x1b") and len(char) > 1:
            return _ANSI.get(char[1:], "")
        return normalise(char[:1])


@contextmanager
def raw_keys() -> Iterator[KeyReader]:
    """Put the terminal in character mode for the duration of the block."""
    if sys.platform == "win32":
        yield _WindowsKeys()
        return
    import termios
    import tty

    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        yield _PosixKeys(fd)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)
