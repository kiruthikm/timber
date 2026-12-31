"""The log sheet of a load: every log with its girth and CFT, worked out from the checked photos.

This takes the place of the hand-written tally. A log's girth is pi times the width of its ring, turned
into centimetres by the photo's scale: the size board in the photo, a calibrated camera, or one log of the
stack measured with a tape. Volumes come from the girth in whole centimetres, as on the team's own sheet,
so the screens and the Excel file always show the same numbers.
"""

from __future__ import annotations

from collections import Counter
import math
import statistics
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from src.export_xlsx import CFT_PER_CBM, ICBM_DIVISOR, JAS_DIVISOR, round_girth_cm
from src.loads import LengthSource, Load, LoadSet, SheetLogRecord, SignedSheet, StackScale, read_json
from src.set_marks import current_marks

NO_BOARD = "No size board was found in the photo"
TILTED = "The size board is tilted or not level with the log ends"
GONE = "The checked marks are no longer on the server"


class SheetRow(BaseModel):
    """One line of the sheet."""

    number: int  # in the consignment, as on the Excel sheet
    stack: int
    stack_log: int  # in its stack
    girth_cm: int
    icbm: float
    jas_cbm: float
    cft: float
    source: str  # how the girth was found: photo, tape or estimate
    length_m: float
    length_source: str
    marked_by: Optional[str] = None  # app, person or hidden
    x: Optional[float] = None  # its ring in the photo of the stack
    y: Optional[float] = None


class PhotoScale(BaseModel):
    """How a photo's pixels become centimetres; ``problem`` says why they cannot."""

    cm_per_px: Optional[float] = None
    source: Optional[str] = None  # reference_board, camera or tape
    problem: Optional[str] = None


class StackSheet(BaseModel):
    """What the sheet holds for one stack; ``logs`` is None until the marks are checked."""

    index: int
    logs: Optional[int] = None
    cft: Optional[float] = None
    middle_girth_cm: Optional[int] = None
    size_source: Optional[str] = None
    size_problem: Optional[str] = None
    length_m: Optional[float] = None  # of the stack; single logs may differ
    length_source: Optional[str] = None
    other_lengths: int = 0  # logs with a length of their own


class LoadSheet(BaseModel):
    factor: float = 1.0
    stacks: list[StackSheet] = Field(default_factory=list)
    rows: list[SheetRow] = Field(default_factory=list)
    total_cft: Optional[float] = None  # once every log of every stack has a size


def photo_scale(outputs_dir: Path, session_id: str, taped: Optional[StackScale] = None) -> PhotoScale:
    """The scale of a photo. A log measured by a person on this very photo comes before the board."""
    if taped is not None and taped.session_id == session_id:
        return PhotoScale(cm_per_px=taped.cm_per_px, source="tape")
    metadata = (read_json(outputs_dir / "reports" / f"{session_id}_rear_report.json") or {}).get("metadata") or {}
    scale = metadata.get("scale") or {}
    if not scale.get("cm_per_px"):
        return PhotoScale(problem=NO_BOARD)
    if scale.get("source") == "reference_board":
        # A board that is not square to the camera gives a wrong girth, and twice that error in the CFT.
        tilted = any(check.get("code") == "board_tilted" for check in metadata.get("photo_checks") or [])
        if tilted or scale.get("warning"):
            return PhotoScale(problem=TILTED)
    return PhotoScale(cm_per_px=scale["cm_per_px"], source=scale.get("source"))


def scale_from_log(outputs_dir: Path, session_id: str, x: float, y: float, girth_cm: float) -> StackScale:
    """The scale from one log measured with a tape; ``x``, ``y`` say which ring it is."""
    marks = (current_marks(outputs_dir, session_id) or {}).get("marks", [])
    # A ring added by a person has a typical size, not the log's own, so it cannot give a scale.
    rings = [m for m in marks if m["source"] == "detected" and not m["removed"] and m["diameter_px"]]
    ring = min(rings, key=lambda m: math.hypot(m["x"] - x, m["y"] - y), default=None)
    if ring is None or math.hypot(ring["x"] - x, ring["y"] - y) > ring["diameter_px"] / 2:
        raise ValueError("Choose a log whose ring was found by the app.")
    return StackScale(session_id=session_id, girth_cm=girth_cm, cm_per_px=girth_cm / math.pi / ring["diameter_px"],
                      x=ring["x"], y=ring["y"])


def _stack_logs(outputs_dir: Path, load: Load, item: LoadSet) -> tuple[StackSheet, list[SheetLogRecord]]:
    stack = StackSheet(index=item.index)
    if item.length is not None:
        stack.length_m, stack.length_source = item.length.length_m, item.length.source
    elif load.length_m is not None:
        stack.length_m, stack.length_source = load.length_m, load.length_source
    if item.photo is None or not item.photo.checked:
        return stack, []
    stack.logs = item.photo.count + len(item.extra_logs)
    record = read_json(outputs_dir / "corrections" / f"{item.photo.session_id}.json")
    if record is None:
        stack.size_problem = GONE
        return stack, []
    scale = photo_scale(outputs_dir, item.photo.session_id, item.scale)
    stack.size_source, stack.size_problem = scale.source, scale.problem
    if scale.cm_per_px is None:
        return stack, []
    marks: list[dict[str, Any]] = record["marks"]
    measured = [m["diameter_px"] for m in marks if m["source"] == "detected" and m["diameter_px"]]
    if not measured:
        stack.size_problem = "No log was measured in the photo"
        return stack, []
    # A log nobody could measure gets the middle size of the measured ones, and says so.
    middle = round_girth_cm(statistics.median(measured) * scale.cm_per_px)
    stack.middle_girth_cm = middle
    if stack.length_m is None:
        return stack, []
    logs = []

    def add(girth: int, source: str, own_length: Optional[float], marked_by: str, x: Optional[float] = None, y: Optional[float] = None) -> None:
        stack.other_lengths += own_length is not None
        typed: LengthSource = "typed"
        logs.append(SheetLogRecord(stack=item.index, girth_cm=girth, source=source, length_m=own_length or stack.length_m,
                                   length_source=typed if own_length else stack.length_source,
                                   marked_by=marked_by, x=x, y=y))

    for mark in marks:
        own = mark["source"] == "detected" and mark["diameter_px"]
        girth = round_girth_cm(mark["diameter_px"] * scale.cm_per_px) if own else middle
        length = next((log.length_m for log in item.log_lengths if log.is_at(mark["x"], mark["y"])), None)
        add(girth, "photo" if own else "estimate", length, "app" if mark["source"] == "detected" else "person", mark["x"], mark["y"])
    for extra in item.extra_logs:
        add(extra.girth_cm or middle, "tape" if extra.girth_cm else "estimate", extra.length_m, "hidden")
    return stack, logs


def _rows(logs: list[SheetLogRecord], factor: float) -> list[SheetRow]:
    rows: list[SheetRow] = []
    in_stack: Counter[int] = Counter()
    for number, log in enumerate(logs, start=1):
        icbm = log.girth_cm * log.girth_cm * log.length_m / ICBM_DIVISOR * factor
        in_stack[log.stack] += 1
        rows.append(SheetRow(number=number, stack=log.stack, stack_log=in_stack[log.stack], marked_by=log.marked_by, x=log.x, y=log.y, girth_cm=log.girth_cm, source=log.source,
                             length_m=log.length_m, length_source=log.length_source,
                             icbm=icbm, jas_cbm=icbm / JAS_DIVISOR, cft=icbm * CFT_PER_CBM))
    return rows


def load_sheet(outputs_dir: Path, load: Load, factor: float = 1.0) -> LoadSheet:
    """The sheet as it stands now, or as it was signed: a signed sheet never changes."""
    signed = load.signed.sheet if load.signed else None
    if signed is not None:
        logs, factor = signed.logs, signed.factor
        stacks = [StackSheet(index=i, logs=sum(log.stack == i for log in logs)) for i in sorted({log.stack for log in logs})]
    elif load.photo_scope != "set_only":
        return LoadSheet()
    else:
        found = [_stack_logs(outputs_dir, load, item) for item in sorted(load.sets, key=lambda s: s.index)]
        stacks = [stack for stack, _ in found]
        logs = [log for _, part in found for log in part]
    sheet = LoadSheet(factor=factor, stacks=stacks, rows=_rows(logs, factor))
    for stack in stacks:
        own = [row.cft for row in sheet.rows if row.stack == stack.index]
        if own and len(own) == stack.logs:
            stack.cft = sum(own)
    if stacks and all(stack.cft is not None for stack in stacks):
        sheet.total_cft = sum(row.cft for row in sheet.rows)
    return sheet


def signed_copy(sheet: LoadSheet) -> SignedSheet:
    """What is kept with the sign-off."""
    if sheet.total_cft is None:
        raise ValueError("Every log needs a size before the consignment can be signed off.")
    return SignedSheet(
        factor=sheet.factor,
        logs=[SheetLogRecord(**row.model_dump(include=set(SheetLogRecord.model_fields))) for row in sheet.rows],
    )
