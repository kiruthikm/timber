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
import os
import re
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from src.photo_quality import PhotoCheck
from src.size_consensus import SizeFix

MAX_SETS = 200
MAX_SIZE_PICKS = 500
_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")
_PLATE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 -]{0,19}$")

PhotoScope = Literal["cumulative", "set_only"]
SetStatus = Literal["ok", "mismatch", "no_video", "no_photo", "empty", "check_photo"]
LoadStatus = Literal["empty", "in_progress", "needs_review", "ok"]


class LoadNotFound(LookupError):
    """No load has this id."""


class SetNotFound(LookupError):
    """The load has no set with this number."""


class SetVideo(BaseModel):
    """The bay camera's count of the logs loaded in one set."""

    count: int = Field(ge=0, le=100000)
    source: Literal["manual", "session"] = "manual"
    session_id: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9_.-]+$")


class SetPhoto(BaseModel):
    """The phone photo taken after one set."""

    session_id: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    count: int = Field(ge=0, le=100000)  # logs in the photo (the whole stack so far if cumulative)
    volume_cft: Optional[float] = Field(default=None, ge=0.0)
    checked: bool = False  # True once a person has saved the checked count for this photo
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


class LoadSet(BaseModel):
    """One round of loading."""

    index: int = Field(ge=1, le=MAX_SETS)
    video: Optional[SetVideo] = None
    photo: Optional[SetPhoto] = None
    match: Optional[SetMatch] = None  # this photo against the one before it (cumulative loads)
    sizes: Optional[SizeCheck] = None  # this photo's log sizes against the other photos (cumulative loads)


class Load(BaseModel):
    """One truck's load."""

    load_id: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    plate: str
    photo_scope: PhotoScope = "cumulative"
    notes: str = Field(default="", max_length=500)
    created_at: str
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


def summarize_load(load: Load, tolerance_logs: int = 1, tolerance_pct: float = 5.0) -> LoadReport:
    """Compare the video and photo counts of every set and total the load.

    A set with a photo but no photo before it (cumulative) is compared with the video counts of
    every set since the last photo, because the photo cannot say which of those sets a log
    belongs to. Such sets list each other in ``covers``.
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
        group = pending + [item]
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
        if not group_video:
            results.append(
                SetResult(
                    **base,
                    status="no_video",
                    video_count=video,
                    message="No bay-camera count for this set, so the photo count cannot be cross-checked."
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
    elif all(r.status == "ok" and r.photo_checked for r in results):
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
    """Loads saved as one JSON file each under ``<outputs>/loads``."""

    def __init__(self, outputs_dir: Path) -> None:
        self.directory = Path(outputs_dir) / "loads"
        self._lock = threading.RLock()

    def _path(self, load_id: str) -> Path:
        if not _ID_PATTERN.match(load_id):
            raise LoadNotFound(load_id)
        return self.directory / f"{load_id}.json"

    def _write(self, load: Load) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._path(load.load_id)
        fd, tmp = tempfile.mkstemp(dir=self.directory, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(load.model_dump_json(indent=2))
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def create(self, plate: str, photo_scope: PhotoScope = "cumulative", notes: str = "") -> Load:
        plate = plate.strip()
        if not _PLATE_PATTERN.match(plate):
            raise ValueError("The truck plate must be 1-20 letters, digits, spaces or dashes.")
        now = datetime.now(timezone.utc)
        load = Load(
            load_id=f"{_slug(plate)}_{now:%Y%m%d}_{uuid4().hex[:4]}",
            plate=plate,
            photo_scope=photo_scope,
            notes=notes.strip(),
            created_at=now.isoformat(timespec="seconds"),
        )
        with self._lock:
            self._write(load)
        return load

    def get(self, load_id: str) -> Load:
        path = self._path(load_id)
        try:
            return Load.model_validate_json(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise LoadNotFound(load_id) from None

    def all_loads(self) -> list[Load]:
        if not self.directory.is_dir():
            return []
        loads: list[Load] = []
        for path in self.directory.glob("*.json"):
            try:
                loads.append(Load.model_validate_json(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue  # a file that is not a load is not listed
        return sorted(loads, key=lambda item: item.created_at, reverse=True)

    def require_set(self, load_id: str, index: int) -> Load:
        """The load, if it exists and has set ``index``; used to reject a bad request early."""
        load = self.get(load_id)
        if not any(s.index == index for s in load.sets):
            raise SetNotFound(f"{load_id} set {index}")
        return load

    def add_set(self, load_id: str) -> LoadSet:
        with self._lock:
            load = self.get(load_id)
            if len(load.sets) >= MAX_SETS:
                raise ValueError(f"A load can have at most {MAX_SETS} sets.")
            item = LoadSet(index=max((s.index for s in load.sets), default=0) + 1)
            load.sets.append(item)
            self._write(load)
            return item

    def _update_set(self, load_id: str, index: int, change) -> Load:
        with self._lock:
            load = self.get(load_id)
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

        return self._update_set(load_id, index, change)

    def set_match(self, load_id: str, index: int, match: Optional[SetMatch]) -> Load:
        """Store (or clear) how this set's photo matched the photo before it."""
        return self._update_set(load_id, index, lambda item: setattr(item, "match", match))

    def set_sizes(self, load_id: str, index: int, sizes: Optional[SizeCheck]) -> Load:
        """Store (or clear) how this set's photo sizes compared with the other photos of the load."""
        return self._update_set(load_id, index, lambda item: setattr(item, "sizes", sizes))

    def set_size_picks(self, load_id: str, picks: list[SizePick]) -> Load:
        """Replace the sizes a person chose for the load's flagged logs (the newest MAX_SIZE_PICKS are kept)."""
        with self._lock:
            load = self.get(load_id)
            load.size_picks = list(picks)[-MAX_SIZE_PICKS:]
            self._write(load)
            return load

    def update_photo_by_session(
        self, session_id: str, count: int, volume_cft: Optional[float], checked: bool
    ) -> list[tuple[str, int]]:
        """Give every set whose photo is this session the new count (a checked count, usually)."""
        updated: list[tuple[str, int]] = []
        with self._lock:
            for load in self.all_loads():
                changed = False
                for item in load.sets:
                    if item.photo is not None and item.photo.session_id == session_id:
                        item.photo = item.photo.model_copy(
                            update={"count": count, "volume_cft": volume_cft, "checked": checked}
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
