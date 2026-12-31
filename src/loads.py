"""A truck load made of numbered sets, each counted twice: by the bay camera and by a phone photo.

Loading happens in rounds, called sets. The fixed bay camera counts the logs loaded in a set,
and after the set a phone photo of the rear of the stack gives the count and the diameters.
This module keeps the sets of one truck together and compares the two counts set by set, so a
set that was missed, double counted or mis-photographed shows up while the truck is still there.

A photo can show the whole stack so far (``cumulative``, the usual case: set 3's photo also
shows the logs of sets 1 and 2) or only the logs of its own set (``set_only``). With cumulative
photos the logs new in a set are the photo's count minus the count in the previous photo. That
is a subtraction of counts, and it cannot tell a missed log from a new one. When the logs of the
two photos have been matched one by one (``src/load_matching.py`` does that and stores a
``SetMatch`` on the set) and the match is trustworthy, the matched count of new logs is used
instead, and older logs that can no longer be found are reported.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, ContextManager, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from src.photo_quality import PhotoCheck
from src.size_consensus import SizeFix
from src.storage import LOADS, RecordStore

logger = logging.getLogger(__name__)

MAX_SETS = 200
MAX_SIZE_PICKS = 500
_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")
_PLATE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 -]{0,19}$")

PhotoScope = Literal["cumulative", "set_only"]
SetStatus = Literal["ok", "mismatch", "no_video", "no_photo", "covered", "empty", "check_photo"]
LoadStatus = Literal["empty", "in_progress", "needs_review", "ok"]


class LoadNotFound(LookupError):
    """No load has this id."""


class SetNotFound(LookupError):
    """The load has no set with this number."""


class LoadSigned(RuntimeError):
    """The load is signed off, so nothing in it may change until it is reopened."""


class SetVideo(BaseModel):
    """The bay camera's count of the logs loaded in one set."""

    count: int = Field(ge=0, le=100000)
    source: Literal["manual", "session"] = "manual"
    session_id: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9_.-]+$")


class HandCheck(BaseModel):
    """What a person changed in the app's own marks of a photo."""

    kept: int = Field(ge=0)  # found by the app and left in
    added: int = Field(ge=0)  # missed by the app
    removed: int = Field(ge=0)  # marked by the app, but no log


class SetPhoto(BaseModel):
    """The phone photo taken after one set."""

    session_id: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    count: int = Field(ge=0, le=100000)  # logs in the photo (the whole stack so far if cumulative)
    volume_cft: Optional[float] = Field(default=None, ge=0.0)
    checked: bool = False  # True once a person has saved the checked count for this photo
    hand_check: Optional[HandCheck] = None  # None until checked, and for photos checked before this was kept
    scale_source: Optional[str] = None
    checks: list[PhotoCheck] = Field(default_factory=list)  # what was wrong with the photo itself (blur, dark, ...)


class SetMatch(BaseModel):
    """The logs of a set's photo matched one by one with the logs of the photo before it."""

    session_id: str  # this set's photo
    previous_session_id: str  # the earlier photo it was lined up with
    count: int  # logs in this photo when matched
    previous_count: int  # logs in the earlier photo when matched
    signature: str = ""  # the log positions of both photos; another signature means match again
    method: str  # how the photos were lined up: identity, board, features or pattern
    confident: bool
    matched: int
    new: int
    lost: int
    median_offset: Optional[float] = None
    notes: list[str] = Field(default_factory=list)
    new_logs: list[tuple[float, float, float]] = Field(default_factory=list)  # x, y, diameter in this photo
    lost_logs: list[tuple[float, float, float]] = Field(default_factory=list)  # where earlier logs not found would sit
    overlay: Optional[str] = None  # this photo with the new logs marked, relative to the outputs folder
    # The logs found again: (index in the earlier photo's logs, index in this photo's logs). The size
    # check follows each log through the photos with these.
    pairs: list[tuple[int, int]] = Field(default_factory=list)

    def applies_to(self, photo: SetPhoto, previous_session_id: str, previous_count: int) -> bool:
        """Still describes these two photos (neither was replaced or recounted since)."""
        return (
            self.session_id == photo.session_id
            and self.previous_session_id == previous_session_id
            and self.count == photo.count
            and self.previous_count == previous_count
        )


class SizeCheck(BaseModel):
    """The sizes of a set's photo compared with the same logs in the other photos of the load.

    Never changes the photo's own count, sizes or saved volume; it says which sizes the other
    photos disagree with, and what the volume would be with the clear misreads corrected.
    """

    session_id: str  # this set's photo
    count: int  # logs in this photo when checked
    photos: int  # photos of the load that were compared, this one included
    compared: int  # logs of this photo that were also read in another photo
    corrected: list[SizeFix] = Field(default_factory=list)  # a reading the other photos clearly disagree with
    disagree: list[SizeFix] = Field(default_factory=list)  # the photos disagree and none can be called right
    picked: list[SizeFix] = Field(default_factory=list)  # logs whose size a person chose from the readings
    volume_ratio: float = 1.0  # this photo's volume with the corrections, as a share of its own
    overlay: Optional[str] = None  # this photo with the checked logs marked, relative to the outputs folder

    def applies_to(self, photo: SetPhoto) -> bool:
        """Still describes this photo (it was not replaced or recounted since)."""
        return self.session_id == photo.session_id and self.count == photo.count


class SizePick(BaseModel):
    """The size a person chose for a log the photos disagreed about.

    The log is found by where it sat in its photo (``x``, ``y``), not by its number, so the pick
    survives a photo being recounted; the size holds for that log in every photo of the load.
    """

    session_id: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")  # the photo the pick was made on
    x: float
    y: float
    diameter_px: float = Field(gt=0.0)  # the chosen size, in that photo's pixels


class StackScale(BaseModel):
    """The scale of a stack's photo from one of its logs, measured with a tape."""

    session_id: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")  # the photo it belongs to
    girth_cm: float = Field(gt=0.0)
    cm_per_px: float = Field(gt=0.0)
    x: float
    y: float


LengthSource = Literal["preset", "typed", "measured"]  # a usual length, typed by a person, from a side photo


class BoardSpot(BaseModel):
    """One square of the size board in a side photo."""

    x: float
    y: float
    side_px: float = Field(gt=0.0)
    ratio: float  # shorter / longer side: 1 when it faces the camera


class SidePhoto(BaseModel):
    """A photo of the side of a stack, to measure a log's length in."""

    photo_id: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    width: int
    height: int
    board: list[BoardSpot] = Field(default_factory=list)


class StackLength(BaseModel):
    """The length of a stack's logs, when it is not simply the load's."""

    length_m: float = Field(ge=0.3, le=30.0)
    source: LengthSource
    margin_cm: Optional[int] = None  # only for a measured length
    ends: Optional[tuple[tuple[float, float], tuple[float, float]]] = None  # where it was measured in the side photo


class LogLength(BaseModel):
    """The length of one log that differs from its stack; the log is known by where its ring is."""

    x: float
    y: float
    length_m: float = Field(ge=0.3, le=30.0)

    def is_at(self, x: float, y: float) -> bool:
        return abs(self.x - x) < 0.01 and abs(self.y - y) < 0.01


class ExtraLog(BaseModel):
    """A log the photo does not show."""

    length_m: Optional[float] = Field(default=None, ge=0.3, le=30.0)  # None: as long as its stack

    girth_cm: Optional[int] = Field(default=None, ge=10, le=500)  # by tape; None: the middle size of the stack


class LoadSet(BaseModel):
    """One round of loading."""

    index: int = Field(ge=1, le=MAX_SETS)
    video: Optional[SetVideo] = None
    photo: Optional[SetPhoto] = None
    match: Optional[SetMatch] = None  # this photo against the one before it (cumulative loads)
    sizes: Optional[SizeCheck] = None  # this photo's log sizes against the other photos (cumulative loads)
    hand_count: Optional[int] = Field(default=None, ge=0, le=100000)  # counted on the truck, to check the sheet
    scale: Optional[StackScale] = None  # when the photo has no size board
    extra_logs: list[ExtraLog] = Field(default_factory=list, max_length=100)
    length: Optional[StackLength] = None  # None: the load's length
    log_lengths: list[LogLength] = Field(default_factory=list, max_length=1000)
    side_photo: Optional[SidePhoto] = None


class LoadTally(BaseModel):
    """What the team's tally sheet says about the whole load. The sheet does not say which stack a log is in."""

    filename: str
    logs: int = Field(ge=1)
    total_cft: float = Field(ge=0.0)
    mean_girth_cm: Optional[float] = Field(default=None, gt=0.0)  # None for tallies added before this was kept
    warnings: list[str] = Field(default_factory=list)  # rows that were skipped


class SheetLogRecord(BaseModel):
    """One log as it was signed."""

    stack: int
    girth_cm: int
    source: Literal["photo", "tape", "estimate"]
    length_m: float
    length_source: LengthSource
    # Who marked it, and where its ring is in the stack's photo. None in sheets signed before this was kept.
    marked_by: Optional[Literal["app", "person", "hidden"]] = None  # hidden: the photo does not show it
    x: Optional[float] = None
    y: Optional[float] = None


class SignedSheet(BaseModel):
    """The log sheet as it was signed, so later changes to settings or files cannot alter it."""

    factor: float
    logs: list[SheetLogRecord]


class SignOff(BaseModel):
    """Who said the sheet is right. The name is typed in; it proves nothing until people log in."""

    name: str = Field(min_length=1, max_length=60)
    at: str
    sheet: Optional[SignedSheet] = None  # None for loads signed before the app measured logs


class Load(BaseModel):
    """One truck's load."""

    load_id: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    plate: str
    photo_scope: PhotoScope = "cumulative"
    notes: str = Field(default="", max_length=500)
    party: str = Field(default="", max_length=60)
    grade: str = Field(default="", max_length=30)
    length_m: Optional[float] = Field(default=None, gt=0.0, le=30.0)  # for every stack and log without its own
    length_source: LengthSource = "typed"
    created_at: str
    tally: Optional[LoadTally] = None
    signed: Optional[SignOff] = None
    sets: list[LoadSet] = Field(default_factory=list)
    size_picks: list[SizePick] = Field(default_factory=list, max_length=MAX_SIZE_PICKS)  # oldest first; a later pick wins


class SetResult(BaseModel):
    """The two counts of one set, compared."""

    index: int
    status: SetStatus
    video_count: Optional[int] = None
    photo_count: Optional[int] = None  # as in the photo: cumulative or the set's own
    photo_new_count: Optional[int] = None  # logs new in this set, according to the photo
    photo_new_volume_cft: Optional[float] = None
    difference: Optional[int] = None  # photo minus video, over the sets compared together
    allowed_difference: Optional[int] = None
    covers: list[int] = Field(default_factory=list)  # set numbers compared together
    covered_by: Optional[int] = None  # the later set whose photo also shows this set, which has no photo
    photo_checked: bool = False
    # How the new-log count was found: "match" (logs matched one by one with the earlier photo) or
    # "subtraction" (this photo's count minus the earlier photo's); None for the first photo.
    new_by: Optional[Literal["match", "subtraction"]] = None
    new_by_subtraction: Optional[int] = None  # what subtraction would have said, when matching was used
    lost_count: Optional[int] = None  # earlier logs not found again in this photo
    match_method: Optional[str] = None
    # The size check against the other photos (see SizeCheck): None when there was nothing to compare with.
    sizes_corrected: Optional[int] = None  # logs whose size the other photos clearly disagree with
    sizes_disagree: Optional[int] = None  # logs whose size the photos disagree about, none clearly right
    sizes_picked: Optional[int] = None  # logs whose size a person chose
    photo_volume_checked_cft: Optional[float] = None  # this photo's volume with the corrections; only when some were made
    message: str = ""


class LoadReport(BaseModel):
    """Where a load stands: the sets compared, and the totals."""

    load_id: str
    plate: str
    photo_scope: PhotoScope
    status: LoadStatus
    sets: list[SetResult]
    photo_total: int = 0
    video_total: int = 0
    difference: int = 0  # photo minus video, over the sets that have both
    volume_cft: Optional[float] = None
    volume_complete: bool = False  # every photo had a volume
    # The load's volume with the clear size misreads of its last photo corrected from the other photos;
    # only when some were made. ``volume_cft`` is never changed by the check.
    volume_size_checked_cft: Optional[float] = None
    sets_ok: int = 0
    sets_to_review: int = 0
    message: str = ""


def _allowed(expected: int, tolerance_logs: int, tolerance_pct: float) -> int:
    return max(int(tolerance_logs), int(round(tolerance_pct / 100.0 * expected)))


def _size_fields(item: LoadSet) -> dict:
    """The size-check figures of a set's photo, when its stored check still describes that photo."""
    sizes = item.sizes
    if sizes is None or item.photo is None or not sizes.applies_to(item.photo):
        return {}
    return {
        "sizes_corrected": len(sizes.corrected),
        "sizes_disagree": len(sizes.disagree),
        "sizes_picked": len(sizes.picked),
        "photo_volume_checked_cft": _checked_volume(item),
    }


def _checked_volume(item: LoadSet) -> Optional[float]:
    """The photo's volume with the sizes corrected or chosen; ``None`` when none were."""
    sizes, photo = item.sizes, item.photo
    if photo is None or photo.volume_cft is None or sizes is None or not sizes.applies_to(photo):
        return None
    if not (sizes.corrected or sizes.picked):
        return None
    return round(photo.volume_cft * sizes.volume_ratio, 3)


def _covered_result(waiting: SetResult, by: int) -> SetResult:
    """A set with no photo of its own, once the photo of the later set ``by`` shows its logs."""
    if waiting.video_count is None:
        status, message = "no_video", f"No bay-camera count. The photo of set {by} shows this set's logs too."
    else:
        status, message = "covered", f"No photo of its own: counted together with set {by}, whose photo shows both."
    return waiting.model_copy(update={"status": status, "message": message, "covered_by": by})


def summarize_load(load: Load, tolerance_logs: int = 1, tolerance_pct: float = 5.0) -> LoadReport:
    """Compare the video and photo counts of every set and total the load.

    A set with a photo but no photo before it (cumulative) is compared with the video counts of
    every set since the last photo, because the photo cannot say which of those sets a log
    belongs to. Such sets list each other in ``covers``, and the ones without a photo are ``covered``:
    they no longer wait for one. When any of them has no camera count nothing is compared.
    """
    cumulative = load.photo_scope == "cumulative"
    results: list[SetResult] = []
    previous_count = 0
    previous_volume: Optional[float] = 0.0
    previous_session: Optional[str] = None  # the photo before this one (cumulative loads)
    earlier_count = 0
    pending: list[LoadSet] = []  # sets since the last photo, no photo of their own
    photo_total = 0
    video_total = 0
    difference_total = 0
    volume_total: Optional[float] = 0.0
    volume_complete = True
    saw_photo = False
    checked_total: Optional[float] = None  # the last photo's volume after the size check, when it changed

    for item in sorted(load.sets, key=lambda s: s.index):
        video = item.video.count if item.video else None
        if video is not None:
            video_total += video
        # A set-only photo says nothing about earlier sets, so only cumulative photos cover them.
        group = pending + [item] if cumulative else [item]
        group_indexes = [s.index for s in group]
        group_video = [s.video.count for s in group if s.video]

        if item.photo is None:
            pending = group
            if video is None:
                results.append(SetResult(index=item.index, status="empty", message="No video count and no photo yet."))
            else:
                results.append(
                    SetResult(
                        index=item.index,
                        status="no_photo",
                        video_count=video,
                        covers=[item.index],
                        message="Waiting for the phone photo of this set.",
                    )
                )
            continue

        if cumulative and pending:
            # The stack has grown since, so a photo of those sets can no longer be taken; this one shows them.
            for position in range(len(results) - len(pending), len(results)):
                results[position] = _covered_result(results[position], item.index)

        saw_photo = True
        count = item.photo.count
        new_by: Optional[str] = None
        by_subtraction: Optional[int] = None
        lost_count: Optional[int] = None
        match_method: Optional[str] = None
        match_note = ""
        if cumulative:
            new_count = count - previous_count
            if previous_session is not None:
                new_by = "subtraction"
                found = item.match
                if found is not None and found.applies_to(item.photo, previous_session, previous_count):
                    match_method = found.method
                    if found.confident:
                        by_subtraction, new_count = new_count, found.new
                        lost_count = found.lost
                        new_by = "match"
                    else:
                        match_note = " The logs of the two photos could not be matched reliably, so the counts were subtracted."
            volume = item.photo.volume_cft
            new_volume = (
                None if volume is None or previous_volume is None else round(max(0.0, volume - previous_volume), 3)
            )
            earlier_count = previous_count
            previous_count, previous_volume, previous_session = count, volume, item.photo.session_id
            photo_total = count
            volume_total = volume
            volume_complete = volume is not None
            checked_total = _checked_volume(item)
        else:
            new_count = count
            new_volume = item.photo.volume_cft
            photo_total += count
            if item.photo.volume_cft is None:
                volume_complete = False
            elif volume_total is not None:
                volume_total += item.photo.volume_cft
        pending = []

        base = dict(
            index=item.index,
            photo_count=count,
            photo_new_count=new_count,
            photo_new_volume_cft=new_volume,
            photo_checked=item.photo.checked,
            covers=group_indexes,
            new_by=new_by,
            new_by_subtraction=by_subtraction,
            lost_count=lost_count,
            match_method=match_method,
            **_size_fields(item),
        )
        lost_note = ""
        if lost_count:
            lost_note = f" {lost_count} log(s) of the earlier photo were not found again in this one."
            allowed_lost = _allowed(earlier_count, tolerance_logs, tolerance_pct)
            if lost_count > allowed_lost:
                results.append(
                    SetResult(
                        **base,
                        status="check_photo",
                        video_count=video,
                        message=f"{lost_count} logs of the earlier photo (allowed {allowed_lost}) cannot be found in "
                        "this photo: a log was missed here, wrongly counted in the earlier photo, or taken off.",
                    )
                )
                continue
        if new_count < 0:
            results.append(
                SetResult(
                    **base,
                    status="check_photo",
                    video_count=video,
                    message=f"This photo shows {count} logs, fewer than the {count - new_count} in the earlier photo. "
                    "One of the two photos is wrong.",
                )
            )
            continue
        uncounted = [s.index for s in group if s.video is None]
        if uncounted:
            # A partial camera total would agree or disagree by chance, so it is not compared at all.
            which = f"{'set' if len(uncounted) == 1 else 'sets'} {', '.join(map(str, uncounted))}"
            results.append(
                SetResult(
                    **base,
                    status="no_video",
                    video_count=video,
                    message=f"No bay-camera count for {which}, so the photo count cannot be cross-checked."
                    + lost_note
                    + match_note,
                )
            )
            continue
        expected_video = sum(group_video)
        difference = new_count - expected_video
        difference_total += difference
        allowed = _allowed(new_count, tolerance_logs, tolerance_pct)
        agrees = abs(difference) <= allowed
        spans = f" (sets {group_indexes[0]}-{group_indexes[-1]} together)" if len(group_indexes) > 1 else ""
        results.append(
            SetResult(
                **base,
                status="ok" if agrees else "mismatch",
                video_count=video,
                difference=difference,
                allowed_difference=allowed,
                message=(
                    (
                        f"Photo shows {new_count} new, camera counted {expected_video}{spans}."
                        if agrees
                        else f"Photo shows {new_count} new but the camera counted {expected_video}{spans}: "
                        f"{abs(difference)} {'more' if difference > 0 else 'fewer'} in the photo (allowed {allowed})."
                    )
                    + lost_note
                    + match_note
                ),
            )
        )

    sets_ok = sum(1 for r in results if r.status == "ok" and r.photo_checked)
    to_review = sum(1 for r in results if r.status in ("mismatch", "check_photo"))
    if not load.sets:
        status: LoadStatus = "empty"
    elif to_review:
        status = "needs_review"
    elif all(r.status == "covered" or (r.status == "ok" and r.photo_checked) for r in results):
        status = "ok"
    else:
        status = "in_progress"

    return LoadReport(
        load_id=load.load_id,
        plate=load.plate,
        photo_scope=load.photo_scope,
        status=status,
        sets=results,
        photo_total=photo_total,
        video_total=video_total,
        difference=difference_total,
        volume_cft=round(volume_total, 3) if (saw_photo and volume_total is not None and volume_complete) else None,
        volume_complete=bool(saw_photo and volume_complete),
        volume_size_checked_cft=checked_total if (cumulative and saw_photo and volume_complete) else None,
        sets_ok=sets_ok,
        sets_to_review=to_review,
        message=_load_message(status, results, to_review),
    )


def _load_message(status: LoadStatus, results: list[SetResult], to_review: int) -> str:
    if status == "empty":
        return "No sets yet."
    if status == "needs_review":
        bad = [str(r.index) for r in results if r.status in ("mismatch", "check_photo")]
        return f"Check set {', '.join(bad)}: the photo and the camera disagree."
    if status == "ok":
        return "Every set agrees and every photo count is checked."
    waiting = [r for r in results if r.status in ("no_photo", "empty")]
    unchecked = [r for r in results if r.photo_count is not None and not r.photo_checked]
    parts = []
    if waiting:
        parts.append(f"{len(waiting)} set(s) waiting for a photo")
    if unchecked:
        parts.append(f"{len(unchecked)} photo count(s) not checked yet")
    no_video = [r for r in results if r.status == "no_video"]
    if no_video:
        parts.append(f"{len(no_video)} set(s) with no camera count")
    return "; ".join(parts).capitalize() + "." if parts else "In progress."


def _slug(plate: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", plate.strip()).strip("-").upper() or "LOAD"


class LoadStore:
    """The loads in the app's database, each saved as one record."""

    def __init__(self, records: RecordStore) -> None:
        self._records = records

    def _changing(self) -> ContextManager[None]:
        """Nobody else changes a load in between, here or in another copy of the app."""
        return self._records.change(LOADS)

    def _write(self, load: Load) -> None:
        self._records.put(LOADS, load.load_id, load.model_dump_json())

    def create(
        self, plate: str, photo_scope: PhotoScope = "cumulative", notes: str = "", party: str = "", sets: int = 0,
        grade: str = "", length_m: Optional[float] = None, length_source: LengthSource = "typed",
    ) -> Load:
        plate = plate.strip()
        if not _PLATE_PATTERN.match(plate):
            raise ValueError("The truck plate must be 1-20 letters, digits, spaces or dashes.")
        now = datetime.now(timezone.utc)
        load = Load(
            load_id=f"{_slug(plate)}_{now:%Y%m%d}_{uuid4().hex[:4]}",
            plate=plate,
            photo_scope=photo_scope,
            notes=notes.strip(),
            party=party.strip(),
            grade=grade.strip(),
            length_m=length_m,
            length_source=length_source,
            sets=[LoadSet(index=i + 1) for i in range(sets)],
            created_at=now.isoformat(timespec="seconds"),
        )
        with self._changing():
            self._write(load)
        return load

    def get(self, load_id: str) -> Load:
        body = self._records.get(LOADS, load_id) if _ID_PATTERN.match(load_id) else None
        if body is None:
            raise LoadNotFound(load_id)
        return Load.model_validate_json(body)

    def all_loads(self) -> list[Load]:
        loads: list[Load] = []
        for load_id, body in self._records.all(LOADS).items():
            try:
                loads.append(Load.model_validate_json(body))
            except ValueError:
                logger.error("Load %s is damaged and is not listed.", load_id)
        return sorted(loads, key=lambda item: item.created_at, reverse=True)

    def get_open(self, load_id: str) -> Load:
        """The load, if it may still be changed."""
        load = self.get(load_id)
        if load.signed is not None:
            raise LoadSigned(f"This consignment was signed off by {load.signed.name}. Reopen it to make changes.")
        return load

    def _update(self, load_id: str, change: Callable[[Load], None]) -> Load:
        with self._changing():
            load = self.get_open(load_id)
            change(load)
            self._write(load)
            return load

    def set_tally(self, load_id: str, tally: Optional[LoadTally]) -> Load:
        """Keep (or take out) the hand tally. Only for a signed load, so it cannot sway what is signed."""
        with self._changing():
            load = self.get(load_id)
            if load.signed is None:
                raise ValueError("Sign off the consignment first. The hand tally is compared afterwards.")
            load.tally = tally
            self._write(load)
            return load

    def set_details(self, load_id: str, details: dict[str, object]) -> Load:
        """Change the ``party``, ``grade`` or ``length_m`` (with its ``length_source``) given."""

        def change(load: Load) -> None:
            for name in ("party", "grade", "length_m", "length_source"):
                if name in details:
                    value = details[name]
                    setattr(load, name, value.strip() if isinstance(value, str) else value)

        return self._update(load_id, change)

    def sign_off(self, load_id: str, name: str, sheet_of: Callable[[Load], SignedSheet]) -> Load:
        """Sign the load. ``sheet_of`` is asked under the lock; it raises ValueError while something is left to do."""

        def change(load: Load) -> None:
            sheet = sheet_of(load)
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            load.signed = SignOff(name=name.strip(), at=now, sheet=sheet)

        return self._update(load_id, change)

    def reopen(self, load_id: str) -> Load:
        with self._changing():
            load = self.get(load_id)
            load.signed = None
            self._write(load)
            return load

    def remove_last_set(self, load_id: str, index: int) -> Load:
        """Take out a set added by mistake: only the last one, and only while it is empty."""

        def change(load: Load) -> None:
            last = max(load.sets, key=lambda s: s.index, default=None)
            if not any(s.index == index for s in load.sets):
                raise SetNotFound(f"{load_id} set {index}")
            if last is None or last.index != index:
                raise ValueError("Only the last stack can be removed.")
            if load.photo_scope == "set_only" and len(load.sets) == 1:
                raise ValueError("A consignment has at least one stack.")
            if last != LoadSet(index=index):
                raise ValueError("This stack already has a photo or a count, so it cannot be removed.")
            load.sets.remove(last)

        return self._update(load_id, change)

    def set_hand_count(self, load_id: str, index: int, count: Optional[int]) -> Load:
        return self._update_set(load_id, index, lambda item: setattr(item, "hand_count", count))

    def set_scale(self, load_id: str, index: int, scale: Optional[StackScale]) -> Load:
        def change(item: LoadSet) -> None:
            if scale is not None and (item.photo is None or item.photo.session_id != scale.session_id):
                raise ValueError("The photo of this stack was changed. Choose the log again.")
            item.scale = scale

        return self._update_set(load_id, index, change)

    def set_length(self, load_id: str, index: int, length: Optional[StackLength], photo_id: Optional[str] = None) -> Load:
        """Give a stack its own length, or None for the load's. ``photo_id``: the side photo it was measured in."""

        def change(item: LoadSet) -> None:
            if photo_id is not None and (item.side_photo is None or item.side_photo.photo_id != photo_id):
                raise ValueError("The side photo was changed. Tap both ends again.")
            item.length = length

        return self._update_set(load_id, index, change)

    def set_side_photo(self, load_id: str, index: int, photo: SidePhoto) -> Load:
        def change(item: LoadSet) -> None:
            item.side_photo = photo
            if item.length is not None and item.length.source == "measured":
                item.length = None  # it was measured in the old photo

        return self._update_set(load_id, index, change)

    def set_log_length(self, load_id: str, index: int, session_id: str, x: float, y: float, length_m: Optional[float]) -> Load:
        """Give one log its own length, or None to take it back."""

        def change(item: LoadSet) -> None:
            if item.photo is None or item.photo.session_id != session_id:
                raise ValueError("The photo of this stack was changed. Choose the log again.")
            item.log_lengths = [own for own in item.log_lengths if not own.is_at(x, y)]
            if length_m is not None:
                item.log_lengths.append(LogLength(x=x, y=y, length_m=length_m))

        return self._update_set(load_id, index, change)

    def add_extra_log(self, load_id: str, index: int, log: ExtraLog) -> Load:
        def change(item: LoadSet) -> None:
            if item.photo is None or not item.photo.checked:
                raise ValueError("Check the marks of this stack first.")
            if len(item.extra_logs) >= 100:
                raise ValueError("This stack has too many logs added by hand. Take a better photo.")
            item.extra_logs.append(log)

        return self._update_set(load_id, index, change)

    def remove_extra_log(self, load_id: str, index: int, position: int) -> Load:
        def change(item: LoadSet) -> None:
            if not 0 <= position < len(item.extra_logs):
                raise ValueError("That log is no longer on the sheet.")
            del item.extra_logs[position]

        return self._update_set(load_id, index, change)

    def require_set(self, load_id: str, index: int) -> Load:
        """The load, if it exists and has set ``index``; used to reject a bad request early."""
        load = self.get(load_id)
        if not any(s.index == index for s in load.sets):
            raise SetNotFound(f"{load_id} set {index}")
        return load

    def add_set(self, load_id: str) -> LoadSet:
        with self._changing():
            load = self.get_open(load_id)
            if len(load.sets) >= MAX_SETS:
                raise ValueError(f"A load can have at most {MAX_SETS} sets.")
            item = LoadSet(index=max((s.index for s in load.sets), default=0) + 1)
            load.sets.append(item)
            self._write(load)
            return item

    def _update_set(self, load_id: str, index: int, change) -> Load:
        with self._changing():
            load = self.get_open(load_id)
            for item in load.sets:
                if item.index == index:
                    change(item)
                    self._write(load)
                    return load
            raise SetNotFound(f"{load_id} set {index}")

    def set_video(
        self,
        load_id: str,
        index: int,
        count: int,
        session_id: Optional[str] = None,
    ) -> Load:
        video = SetVideo(count=count, source="session" if session_id else "manual", session_id=session_id)
        return self._update_set(load_id, index, lambda item: setattr(item, "video", video))

    def set_photo(self, load_id: str, index: int, photo: SetPhoto) -> Load:
        def change(item: LoadSet) -> None:
            item.photo = photo
            item.match = None  # it described the old photo
            item.sizes = None
            item.scale = None
            item.log_lengths = []

        return self._update_set(load_id, index, change)

    def set_match(self, load_id: str, index: int, match: Optional[SetMatch]) -> Load:
        """Store (or clear) how this set's photo matched the photo before it."""
        return self._update_set(load_id, index, lambda item: setattr(item, "match", match))

    def set_sizes(self, load_id: str, index: int, sizes: Optional[SizeCheck]) -> Load:
        """Store (or clear) how this set's photo sizes compared with the other photos of the load."""
        return self._update_set(load_id, index, lambda item: setattr(item, "sizes", sizes))

    def set_size_picks(self, load_id: str, picks: list[SizePick]) -> Load:
        """Replace the sizes a person chose for the load's flagged logs (the newest MAX_SIZE_PICKS are kept)."""
        with self._changing():
            load = self.get_open(load_id)
            load.size_picks = list(picks)[-MAX_SIZE_PICKS:]
            self._write(load)
            return load

    def sets_using_photo(self, session_id: str) -> list[tuple[Load, int]]:
        """Every load and set number whose photo is this session."""
        return [
            (load, item.index)
            for load in self.all_loads()
            for item in load.sets
            if item.photo is not None and item.photo.session_id == session_id
        ]

    def update_photo_by_session(
        self, session_id: str, count: int, volume_cft: Optional[float], checked: bool, hand_check: Optional[HandCheck] = None
    ) -> list[tuple[str, int]]:
        """Give every set whose photo is this session the new count (a checked count, usually)."""
        updated: list[tuple[str, int]] = []
        with self._changing():
            for load in self.all_loads():
                if load.signed is not None:
                    continue
                changed = False
                for item in load.sets:
                    if item.photo is not None and item.photo.session_id == session_id:
                        item.photo = item.photo.model_copy(
                            update={"count": count, "volume_cft": volume_cft, "checked": checked, "hand_check": hand_check}
                        )
                        changed = True
                        updated.append((load.load_id, item.index))
                if changed:
                    self._write(load)
        return updated


def read_json(path: Path) -> Optional[dict]:
    """A saved report or record as a dict, or ``None`` when it is missing or unreadable."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None
