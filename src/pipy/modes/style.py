"""Terminal look shared by the launcher and the REPL: colours, the gradient pixel banner, key hints."""

from __future__ import annotations

from collections.abc import Iterable

from rich.style import Style
from rich.text import Text

# Gradient stops, left to right: cyan -> blue -> violet -> magenta -> pink.
GRADIENT = ("#00f0ff", "#0099ff", "#5b4bff", "#b23cff", "#ff2bd6")

ACCENT = "#00d7ff"  # keys, selection
VIOLET = "#9d6bff"  # "last used", spinner
PINK = "#ff2bd6"  # prompt
READY = "#8ae234"
OFFLINE = "#ff4f6d"
WAITING = "#f5c542"
DIM = "#7c7c8a"
FAINT = "#4a4a55"
SELECTED_BG = "#262637"

# 5x5 pixel font; each pixel is drawn two characters wide so letters come out square.
_FONT = {
    "P": ("####.", "#...#", "####.", "#....", "#...."),
    "I": ("#####", "..#..", "..#..", "..#..", "#####"),
    "Y": ("#...#", ".#.#.", "..#..", "..#..", "..#.."),
}


def _rgb(hex_colour: str) -> tuple[int, int, int]:
    value = hex_colour.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def gradient_colour(position: float, stops: tuple[str, ...] = GRADIENT, dim: float = 1.0) -> str:
    """The colour at ``position`` (0..1) along the gradient, optionally darkened by ``dim``."""
    position = min(max(position, 0.0), 1.0) * (len(stops) - 1)
    index = min(int(position), len(stops) - 2)
    frac = position - index
    a, b = _rgb(stops[index]), _rgb(stops[index + 1])
    r, g, bl = (round((x + (y - x) * frac) * dim) for x, y in zip(a, b, strict=True))
    return f"#{r:02x}{g:02x}{bl:02x}"


def gradient_text(text: str, bold: bool = True) -> Text:
    out = Text()
    span = max(len(text) - 1, 1)
    for i, char in enumerate(text):
        out.append(char, Style(color=gradient_colour(i / span), bold=bold))
    return out


def banner_width(word: str = "PIPY") -> int:
    return sum(len(_FONT[c][0]) * 2 + 2 for c in word) - 2 + 1  # gaps + shadow


def banner(word: str = "PIPY") -> Text:
    """Block letters with a gradient and a drop shadow, like a retro arcade title."""
    rows = len(next(iter(_FONT.values())))
    grid = [""] * rows
    for n, char in enumerate(word):
        glyph = _FONT[char]
        for r in range(rows):
            grid[r] += ("  " if n else "") + "".join(px * 2 for px in glyph[r])
    width = len(grid[0]) + 1
    filled = [[c == "#" for c in row.ljust(width, ".")] for row in grid]
    filled.append([False] * width)

    out = Text(no_wrap=True, overflow="crop")
    for r in range(rows + 1):
        for c in range(width):
            colour = gradient_colour(c / (width - 1))
            if filled[r][c]:
                out.append("█", Style(color=colour))
            elif r and c and filled[r - 1][c - 1]:
                out.append("▒", Style(color=gradient_colour(c / (width - 1), dim=0.45)))
            else:
                out.append(" ")
        if r < rows:
            out.append("\n")
    return out


def key_hints(pairs: Iterable[tuple[str, str]]) -> Text:
    """``↑↓ Navigate  / Search  q Quit``: keys in the accent colour, labels dimmed."""
    out = Text(no_wrap=False)
    for i, (key, label) in enumerate(pairs):
        if i:
            out.append("   ")
        out.append(key, Style(color=ACCENT, bold=True))
        out.append(" " + label, Style(color=DIM))
    return out
