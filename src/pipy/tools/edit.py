"""``edit``: exact-text replacement with several disjoint edits per call (Pi's edit tool).

Every ``oldText`` is matched against the *original* file and must occur exactly
once. Edits may not overlap. Line endings (CRLF/LF) and a UTF-8 BOM are kept.

One change can also be given flat, as ``oldText`` and ``newText`` (Pi accepts this legacy form
too). Smaller models garble arrays of objects (Gemini 2.5 Flash turns ``edits`` items into calls
to made-up tools), and the flat form avoids the array altogether.
"""

from __future__ import annotations

import difflib

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from pipy.tools.base import ToolContext, ToolDefinition
from pipy.tools.paths import ToolError, display_path, resolve_path

MAX_DIFF_CHARS = 8000


class ReplaceEdit(BaseModel):
    oldText: str = Field(  # noqa: N815 - matches Pi's schema
        description=(
            "Exact text for one targeted replacement. It must be unique in the original file "
            "and must not overlap with any other edits[].oldText in the same call."
        )
    )
    newText: str = Field(description="Replacement text for this targeted edit.")  # noqa: N815


class EditInput(BaseModel):
    path: str = Field(description="Path to the file to edit (relative or absolute)")
    oldText: str | None = Field(  # noqa: N815 - matches Pi's schema
        default=None,
        description="For a single change: the exact text to replace (must be unique in the file). "
                    "Use with newText, instead of edits.",
    )
    newText: str | None = Field(  # noqa: N815
        default=None, description="For a single change: the replacement text. Use with oldText."
    )
    edits: list[ReplaceEdit] | None = Field(
        default=None,
        description=(
            "For several changes to one file: targeted replacements, each matched against the "
            "original file, not incrementally. Do not include overlapping or nested edits. If two "
            "changes touch the same block or nearby lines, merge them into one edit instead."
        ),
    )


def collect_edits(old_text: str | None, new_text: str | None,
                  edits: list[ReplaceEdit] | list[dict] | None) -> list[ReplaceEdit] | list[dict]:
    """The edits of one call, from ``edits`` and/or the flat ``oldText``/``newText``."""
    items: list = list(edits or [])
    if old_text is not None or new_text is not None:
        if old_text is None or new_text is None:
            raise ToolError("Give both oldText and newText (or use edits).")
        items.append({"oldText": old_text, "newText": new_text})
    if not items:
        raise ToolError("Nothing to change: give oldText and newText, or edits: [{oldText, newText}, ...].")
    return items


def apply_edits(original: str, edits: list[tuple[str, str]]) -> str:
    """Apply edits to LF-normalised text. Raises ToolError with a model-friendly message."""
    spans: list[tuple[int, int, str]] = []
    for index, (old, new) in enumerate(edits, start=1):
        label = f"edits[{index - 1}]" if len(edits) > 1 else "oldText"
        if not old:
            raise ToolError(f"{label} must not be empty.")
        count = original.count(old)
        if count == 0:
            hint = ""
            if old.strip() and original.count(old.strip()) == 1:
                hint = " A match exists if leading/trailing whitespace is removed."
            raise ToolError(f"{label} was not found in the file.{hint} Read the file and retry with exact text.")
        if count > 1:
            raise ToolError(
                f"{label} matches {count} places. Include more surrounding context to make it unique."
            )
        start = original.index(old)
        spans.append((start, start + len(old), new))

    spans.sort()
    for (_, prev_end, _), (next_start, _, _) in zip(spans, spans[1:], strict=False):
        if next_start < prev_end:
            raise ToolError("Edits overlap. Merge overlapping or nearby changes into one edit.")

    pieces: list[str] = []
    cursor = 0
    for start, end, new in spans:
        pieces.append(original[cursor:start])
        pieces.append(new)
        cursor = end
    pieces.append(original[cursor:])
    return "".join(pieces)


def edit_file(ctx: ToolContext, path: str, edits: list[ReplaceEdit] | list[dict]) -> str:
    target = resolve_path(path, ctx.cwd, restrict=ctx.restrict_to_workspace)
    shown = display_path(target, ctx.cwd)
    if not target.is_file():
        raise ToolError(f"File not found: {shown}")

    raw = target.read_bytes().decode("utf-8")
    bom = raw.startswith("﻿")
    if bom:
        raw = raw[1:]
    crlf = "\r\n" in raw
    original = raw.replace("\r\n", "\n")

    pairs = []
    for item in edits:
        edit = item if isinstance(item, ReplaceEdit) else ReplaceEdit.model_validate(item)
        pairs.append((edit.oldText.replace("\r\n", "\n"), edit.newText.replace("\r\n", "\n")))

    updated = apply_edits(original, pairs)
    if updated == original:
        raise ToolError("The edits produce no change.")

    output = updated.replace("\n", "\r\n") if crlf else updated
    if ctx.before_write:
        ctx.before_write(target)
    with target.open("w", encoding="utf-8", newline="") as handle:
        handle.write(("﻿" if bom else "") + output)

    diff = "".join(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            updated.splitlines(keepends=True),
            fromfile=f"a/{shown}",
            tofile=f"b/{shown}",
            n=2,
        )
    )
    if len(diff) > MAX_DIFF_CHARS:
        diff = diff[:MAX_DIFF_CHARS] + "\n... [diff truncated]"
    plural = "edit" if len(pairs) == 1 else "edits"
    return f"Applied {len(pairs)} {plural} to {shown}.\n{diff}"


def create_edit_tool(ctx: ToolContext) -> ToolDefinition:
    tool = StructuredTool.from_function(
        func=lambda path, oldText=None, newText=None, edits=None: edit_file(  # noqa: N803
            ctx, path, collect_edits(oldText, newText, edits)
        ),
        name="edit",
        description=(
            "Edit a single file using exact text replacement. For one change pass oldText and newText; "
            "for several changes to the same file pass edits: [{oldText, newText}, ...]. Every oldText "
            "must match a unique, non-overlapping region of the original file. If two changes affect "
            "the same block or nearby lines, merge them into one edit instead of emitting overlapping "
            "edits. Do not include large unchanged regions just to connect distant changes."
        ),
        args_schema=EditInput,
    )
    return ToolDefinition(
        tool,
        "Make precise file edits with exact text replacement, including multiple disjoint edits in one call",
        (
            "Use edit for targeted changes: oldText/newText for one change, edits for several changes to "
            "one file.",
            "Each oldText must exactly and uniquely match the original file. Keep matches short and "
            "non-overlapping; merge nearby changes without including large unchanged regions.",
        ),
    )
