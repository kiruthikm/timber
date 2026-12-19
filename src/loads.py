"""A truck load made of numbered sets, each counted twice: by the bay camera and by a phone photo.

Loading happens in rounds, called sets. The fixed bay camera counts the logs loaded in a set,
and after the set a phone photo of the rear of the stack gives the count and the diameters.
This module keeps the sets of one truck together and compares the two counts set by set, so a
set that was missed, double counted or mis-photographed shows up while the truck is still there.

A photo can show the whole stack so far (``cumulative``, the usual case: set 3's photo also
shows the logs of sets 1 and 2) or only the logs of its own set (``set_only``). With cumulative
photos the logs new in a set are the photo's count minus the count in the previous photo. That
is a subtraction of counts: it does not check *which* logs are new.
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

MAX_SETS = 200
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


class LoadSet(BaseModel):
    """One round of loading."""

    index: int = Field(ge=1, le=MAX_SETS)
    video: Optional[SetVideo] = None
    photo: Optional[SetPhoto] = None


class Load(BaseModel):
    """One truck's load."""

    load_id: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    plate: str
    photo_scope: PhotoScope = "cumulative"
    notes: str = Field(default="", max_length=500)
    created_at: str
    sets: list[LoadSet] = Field(default_factory=list)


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
    sets_ok: int = 0
    sets_to_review: int = 0
    message: str = ""


def _allowed(expected: int, tolerance_logs: int, tolerance_pct: float) -> int:
    return max(int(tolerance_logs), int(round(tolerance_pct / 100.0 * expected)))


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
    pending: list[LoadSet] = []  # sets since the last photo, no photo of their own
    photo_total = 0
    video_total = 0
    difference_total = 0
    volume_total: Optional[float] = 0.0
    volume_complete = True
    saw_photo = False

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
        if cumulative:
            new_count = count - previous_count
            volume = item.photo.volume_cft
            new_volume = (
                None if volume is None or previous_volume is None else round(max(0.0, volume - previous_volume), 3)
            )
            previous_count, previous_volume = count, volume
            photo_total = count
            volume_total = volume
            volume_complete = volume is not None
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
        )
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
                    message="No bay-camera count for this set, so the photo count cannot be cross-checked.",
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
                    f"Photo shows {new_count} new, camera counted {expected_video}{spans}."
                    if agrees
                    else f"Photo shows {new_count} new but the camera counted {expected_video}{spans}: "
                    f"{abs(difference)} {'more' if difference > 0 else 'fewer'} in the photo (allowed {allowed})."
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
        return self._update_set(load_id, index, lambda item: setattr(item, "photo", photo))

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
