"""Where a truck stands in the load screens: from the first photo to the signed log sheet.

Used for loads with one photo per stack (``set_only``). The app's own log sheet is the record; the hand
tally is not needed to sign off. It can be added afterwards, to see how well the two agree while both are kept.
"""

from __future__ import annotations

from datetime import datetime
import math
from typing import Literal, Optional, Sequence

from pydantic import BaseModel, Field

from src.export_xlsx import LogSheet, SheetLog, build_log_sheet
from src.loads import Load, LoadSet
from src.log_sheet import LoadSheet, SheetRow, StackSheet

Stage = Literal["photos", "marks", "sizes", "differs", "details", "ready", "signed"]
NOTES = {"photo": "", "tape": "measured by tape", "estimate": "middle size, not measured"}


class Figures(BaseModel):
    """The measures of a stack or of the whole consignment, always worked out from its single logs."""

    logs: int
    min_length_m: float
    max_length_m: float
    mean_girth_cm: float
    min_girth_cm: int
    max_girth_cm: int
    estimated: int  # logs with the middle girth of their stack, because nobody could measure them
    icbm: float
    jas_cbm: float
    cft: float


class Accuracy(BaseModel):
    """The app's own marks beside the marks a person left: how many of the logs in the photos it found."""

    logs: int  # logs in the photos, as checked by a person
    found: int
    added: int  # missed by the app
    removed: int  # marked by the app, but no log
    found_pct: float


class StackCheck(BaseModel):
    """One stack: its logs on the sheet, and the count made on the truck if there is one."""

    index: int
    photo_count: Optional[int] = None
    photo_checked: bool = False
    count: Optional[int] = None  # logs on the sheet, once the marks are checked
    truck_count: Optional[int] = None
    difference: Optional[int] = None  # logs on the sheet minus the count on the truck
    cft: Optional[float] = None
    middle_girth_cm: Optional[int] = None
    size_source: Optional[str] = None
    size_problem: Optional[str] = None
    length_m: Optional[float] = None
    length_source: Optional[str] = None
    other_lengths: int = 0
    figures: Optional[Figures] = None  # once every log of the stack has a size
    accuracy: Optional[Accuracy] = None  # once the stack is checked


class HandTally(BaseModel):
    """The signed sheet beside the team's hand tally."""

    logs: int
    cft: float
    logs_difference: int  # app minus hand
    cft_difference_pct: Optional[float] = None
    mean_girth_cm: Optional[float] = None
    girth_difference_pct: Optional[float] = None


class OverallAccuracy(Accuracy):
    """The same over every checked load."""

    loads: int
    unchanged_loads: int  # nothing added or taken out
    tally_loads: int  # signed loads with a hand tally
    tally_same: int  # of these, with the same number of logs


class SizeAccuracy(BaseModel):
    """Girth and CFT against the hand tallies: how far apart, whichever way, over the signed loads that have one."""

    loads: int
    cft_mean_pct: float
    cft_worst_pct: float
    girth_mean_pct: Optional[float] = None


class LoadCheck(BaseModel):
    """The load as a whole."""

    stage: Stage
    label: str  # a few words for the list
    stacks: list[StackCheck] = Field(default_factory=list)
    total: Optional[int] = None  # once every stack is checked
    cft: Optional[float] = None  # once every log has a size
    totals: Optional[Figures] = None  # with the CFT
    problems: list[str] = Field(default_factory=list)  # what still stops the sign-off
    hand_tally: Optional[HandTally] = None  # only for a signed load
    accuracy: Optional[Accuracy] = None  # once every stack is checked


def _stack(item: LoadSet, sheet: StackSheet, rows: list[SheetRow], own_photo: bool) -> StackCheck:
    photo = item.photo
    compared = sheet.logs is not None and item.hand_count is not None
    return StackCheck(
        index=item.index,
        photo_count=photo.count if photo else None,
        photo_checked=bool(photo and photo.checked),
        count=sheet.logs,
        truck_count=item.hand_count,
        difference=sheet.logs - item.hand_count if compared else None,
        cft=sheet.cft,
        middle_girth_cm=sheet.middle_girth_cm,
        size_source=sheet.size_source,
        size_problem=sheet.size_problem,
        length_m=sheet.length_m,
        length_source=sheet.length_source,
        other_lengths=sheet.other_lengths,
        figures=_figures(rows) if sheet.cft is not None else None,
        accuracy=_accuracy([item]) if own_photo else None,
    )


def _names(stacks: list[StackCheck]) -> str:
    numbers = [str(s.index) for s in stacks]
    if len(numbers) == 1:
        return f"stack {numbers[0]}"
    return f"stacks {', '.join(numbers[:-1])} and {numbers[-1]}"


def _figures(rows: Sequence[SheetRow]) -> Optional[Figures]:
    if not rows:
        return None
    girths = [row.girth_cm for row in rows]
    return Figures(
        logs=len(rows),
        min_length_m=min(row.length_m for row in rows),
        max_length_m=max(row.length_m for row in rows),
        mean_girth_cm=sum(girths) / len(girths),
        min_girth_cm=min(girths),
        max_girth_cm=max(girths),
        estimated=sum(row.source == "estimate" for row in rows),
        icbm=sum(row.icbm for row in rows),
        jas_cbm=sum(row.jas_cbm for row in rows),
        cft=sum(row.cft for row in rows),
    )


def _hand_tally(load: Load, total: Optional[int], cft: Optional[float], totals: Optional[Figures]) -> Optional[HandTally]:
    if load.signed is None or load.tally is None or total is None or cft is None:
        return None
    hand = load.tally
    return HandTally(
        logs=hand.logs,
        cft=hand.total_cft,
        logs_difference=total - hand.logs,
        cft_difference_pct=100.0 * (cft / hand.total_cft - 1.0) if hand.total_cft > 0 else None,
        mean_girth_cm=hand.mean_girth_cm,
        girth_difference_pct=100.0 * (totals.mean_girth_cm / hand.mean_girth_cm - 1.0) if totals and hand.mean_girth_cm else None,
    )


def _found_pct(found: int, logs: int) -> float:
    """Rounded down to a tenth, so that it only says 100 when no log was missed."""
    return math.floor(1000 * found / logs) / 10


def _accuracy(stacks: Sequence[LoadSet]) -> Optional[Accuracy]:
    """How the app's marks held up, once a person has checked these stacks. Logs no photo shows are left out."""
    checks = [item.photo.hand_check if item.photo and item.photo.checked else None for item in stacks]
    if not checks or None in checks:
        return None
    found, added, removed = (sum(getattr(check, name) for check in checks) for name in ("kept", "added", "removed"))
    logs = found + added
    if not logs:
        return None
    return Accuracy(logs=logs, found=found, added=added, removed=removed, found_pct=_found_pct(found, logs))


def overall_accuracy(checks: Sequence[LoadCheck]) -> Optional[OverallAccuracy]:
    """Every checked load together, each log counting once; None before the first one."""
    known = [check for check in checks if check.accuracy is not None]
    if not known:
        return None
    found, added, removed = (sum(getattr(check.accuracy, name) for check in known) for name in ("found", "added", "removed"))
    tallies = [check.hand_tally for check in known if check.hand_tally is not None]
    return OverallAccuracy(
        logs=found + added,
        found=found,
        added=added,
        removed=removed,
        found_pct=_found_pct(found, found + added),
        loads=len(known),
        unchanged_loads=sum(not (check.accuracy.added or check.accuracy.removed) for check in known if check.accuracy),
        tally_loads=len(tallies),
        tally_same=sum(tally.logs_difference == 0 for tally in tallies),
    )


def size_accuracy(checks: Sequence[LoadCheck]) -> Optional[SizeAccuracy]:
    """How far the girths and the CFT are from the hand tallies; None while no load has one."""
    tallies = [check.hand_tally for check in checks if check.hand_tally is not None]
    volumes = [abs(t.cft_difference_pct) for t in tallies if t.cft_difference_pct is not None]
    girths = [abs(t.girth_difference_pct) for t in tallies if t.girth_difference_pct is not None]
    if not volumes:
        return None
    return SizeAccuracy(
        loads=len(volumes),
        cft_mean_pct=sum(volumes) / len(volumes),
        cft_worst_pct=max(volumes),
        girth_mean_pct=sum(girths) / len(girths) if girths else None,
    )


def check_load(load: Load, sheet: LoadSheet) -> LoadCheck:
    """Say what is left to do before the load's sheet can be signed."""
    sheets = {s.index: s for s in sheet.stacks}
    own_photos = load.photo_scope == "set_only"
    stacks = [
        _stack(item, sheets.get(item.index, StackSheet(index=item.index)), [row for row in sheet.rows if row.stack == item.index], own_photos)
        for item in sorted(load.sets, key=lambda s: s.index)
    ]
    total = sum(s.count for s in stacks) if stacks and all(s.count is not None for s in stacks) else None
    no_photo = [s for s in stacks if s.photo_count is None]
    unchecked = [s for s in stacks if s.photo_count is not None and not s.photo_checked]
    unsized = [s for s in stacks if s.size_problem]
    no_length = [s for s in stacks if s.length_m is None]
    differs = [s for s in stacks if s.difference]

    totals = _figures(sheet.rows) if sheet.total_cft is not None else None
    problems: list[str] = []
    if not stacks:
        problems.append("Add a stack.")
    if no_photo:
        problems.append(f"Take the photo of {_names(no_photo)}.")
    if unchecked:
        problems.append(f"Check the marks of {_names(unchecked)}.")
    for stack in unsized:
        problems.append(f"Stack {stack.index} has no sizes. {stack.size_problem}.")
    if no_length:
        problems.append(f"Enter the length of the logs of {_names(no_length)}.")
    for stack in differs:
        logs = "log" if stack.count == 1 else "logs"
        problems.append(f"Stack {stack.index} has {stack.count} {logs} on the sheet, but {stack.truck_count} were counted on the truck.")

    missing = " and ".join(name for name, text in (("party", load.party), ("grade", load.grade)) if not text.strip())
    if missing:
        problems.append(f"Enter the {missing}.")

    if load.signed is not None:
        stage, label, problems = "signed", "Signed off", []
    elif no_photo or not stacks:
        stage, label = "photos", f"{len(stacks) - len(no_photo)} of {len(stacks)} photos"
    elif unchecked:
        stage, label = "marks", f"Check marks, {_names(unchecked)}"
    elif unsized:
        stage, label = "sizes", f"No sizes, {_names(unsized)}"
    elif no_length:
        stage, label = "sizes", "Enter log length"
    elif differs:
        stage, label = "differs", f"Check {_names(differs)}"
    elif missing:
        stage, label = "details", f"Enter {missing}"
    else:
        stage, label = "ready", "Ready to sign off"
    return LoadCheck(
        stage=stage,
        label=label,
        stacks=stacks,
        total=total,
        cft=sheet.total_cft,
        totals=totals,
        problems=problems,
        hand_tally=_hand_tally(load, total, sheet.total_cft, totals),
        accuracy=_accuracy(load.sets) if own_photos else None,
    )


def _note(row: SheetRow) -> str:
    notes = [NOTES[row.source], "length from side photo" if row.length_source == "measured" else ""]
    return ", ".join(note for note in notes if note)


def _level_row(name: str, rows: Sequence[SheetRow], check: StackCheck | LoadCheck) -> list[object]:
    """A stack or the consignment as a line of the Excel file's second page."""
    figures = _figures(rows)
    lengths = sorted({row.length_m for row in rows})
    accuracy = check.accuracy
    return [name, f"{rows[0].number} to {rows[-1].number}", figures.logs, lengths[0], lengths[-1], figures.mean_girth_cm, figures.min_girth_cm,
            figures.max_girth_cm, figures.estimated, figures.icbm, figures.jas_cbm, figures.cft,
            *((accuracy.found, accuracy.added, accuracy.removed, accuracy.found_pct) if accuracy else (None,) * 4)]


def tally_sheet(load: Load, sheet: LoadSheet) -> LogSheet:
    """The signed load as an Excel sheet laid out like the team's tally, with who signed on a second page."""
    if load.signed is None:
        raise ValueError("Sign off the consignment before downloading its sheet.")
    if sheet.total_cft is None:
        raise ValueError("This consignment was signed before the app measured logs. Reopen it and sign it again to get its sheet.")
    signed_at = datetime.fromisoformat(load.signed.at).astimezone().strftime("%d.%m.%Y %H:%M")
    about = [("Truck", load.plate), ("Party", load.party), ("Grade", load.grade), ("Signed off by", load.signed.name),
             ("Signed off at", signed_at)]
    check = check_load(load, sheet)
    levels = [_level_row(f"Stack {stack.index}", [row for row in sheet.rows if row.stack == stack.index], stack) for stack in check.stacks]
    levels.append(_level_row("Consignment", sheet.rows, check))
    return build_log_sheet(
        # The diameter that gives back exactly this girth.
        [SheetLog.from_girth(row.girth_cm, _note(row), row.length_m) for row in sheet.rows],
        sheet.rows[0].length_m,
        vehicle=load.plate,
        party=" ".join(part for part in (load.party, load.grade) if part),
        date_text=datetime.fromisoformat(load.created_at).astimezone().strftime("%d.%m.%Y"),
        factor=sheet.factor,
        sign_off=about,
        levels=levels,
    )
