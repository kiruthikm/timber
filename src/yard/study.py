"""The field study: logs whose size and identity are known for certain, to find out how good the app really is.

A study log is an ordinary registered log that also carries a temporary label. A second person measures it with a
tape, without looking at what the app said, and photographs its ends again later: other light, further away, wet,
on the truck. Logs that are never registered are photographed too, because the app must also say "unknown".

``export`` writes all of it into a folder of photos and tables. ``src/yard/evaluation.py`` scores such a folder, and it
can just as well be made by hand.
"""

from __future__ import annotations

import csv
from datetime import datetime
import json
import math
from pathlib import Path
import shutil
from typing import Any, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

from src.yard.database import Row, now
from src.yard.errors import Conflict, NotThere, YardError, reason_given
from src.yard.inventory import Inventory, clean
from src.yard.photos import Kept

GOAL = 100  # logs with a tape measurement before any figure means much
Place = Literal["ground", "truck", "left"]
Light = Literal["sun", "shade", "cloud", "dark", "flash"]
State = Literal["clean", "dusty", "muddy", "wet", "dried", "damaged", "painted"]

# One row for each log. "app_" columns hold what was registered, with any correction made by hand.
LOG_COLUMNS = ("log", "girth_a_cm", "girth_b_cm", "length_m", "species", "note", "app_a_cm", "app_b_cm", "app_length_m", "app_cft", "minutes")
# One row for each cut face in a photo. A log without a "reference" row was never registered, so it must come out as unknown.
# x, y is a point on the face. With a diameter the face is taken as that ring; without one it is outlined like in the app.
PHOTO_COLUMNS = ("file", "log", "end", "role", "x", "y", "diameter_px", "place", "light", "state", "distance_m", "slant_deg", "group", "device", "taken_at", "note", "drawn")
# One row for each log that lay in the zone before a truck was loaded, and whether it went on that truck.
TRUCK_COLUMNS = ("truck", "log", "loaded")


class Conditions(BaseModel):
    """How a study photo was taken."""

    place: Place = Field(default="ground", description="On the ground, on a truck, or left on the ground after loading.")
    light: Optional[Light] = None
    state: Optional[State] = None
    distance_m: Optional[float] = Field(default=None, gt=0, le=100)
    slant_deg: Optional[float] = Field(default=None, ge=0, le=85)
    group: Optional[str] = Field(default=None, max_length=40, description="Which truck, for photos of a truck or of what it left.")
    stranger: Optional[str] = Field(default=None, max_length=40, description="The label of a log that is not registered on purpose.")
    note: Optional[str] = Field(default=None, max_length=300)
    tap: Optional[tuple[float, float]] = None


class Truth(BaseModel):
    """What a tape says."""

    girth_a_cm: Optional[float] = Field(default=None, ge=25, le=500)
    girth_b_cm: Optional[float] = Field(default=None, ge=25, le=500)
    length_m: Optional[float] = Field(default=None, ge=0.3, le=20)
    note: Optional[str] = Field(default=None, max_length=300)


class StudyPhoto(BaseModel):
    id: int
    photo_id: int
    end: str
    conditions: Conditions
    at: str
    by: str


class StudyLog(BaseModel):
    log_id: Optional[int]
    name: str  # the log's number, or the label of a stranger
    truth: Optional[Truth] = None
    photos: list[StudyPhoto] = Field(default_factory=list)


class StudySummary(BaseModel):
    goal: int = GOAL
    measured: int  # logs with a tape measurement of both ends
    again: int  # registered logs photographed again
    strangers: int
    photos: int
    items: list[StudyLog]


class Study:
    def __init__(self, inventory: Inventory) -> None:
        self.inventory, self.db, self.photos = inventory, inventory.db, inventory.photos

    def save_truth(self, log_id: int, truth: Truth, by: str) -> None:
        """Keep the tape measurement of a log. It never changes the log itself."""
        with self.db.change() as q:
            log = self.inventory.log(q, log_id)
            if log["status"] in ("incomplete", "void"):
                raise Conflict(f"{log['code']} is not a registered log.", "log_not_registered")
            before = q.one("SELECT girth_a_cm, girth_b_cm, length_m, note FROM study_truth WHERE log_id = ?", log_id)
            values = truth.model_dump() | {"note": clean(truth.note, 300)}
            q.rows("DELETE FROM study_truth WHERE log_id = ?", log_id)
            q.add("study_truth", log_id=log_id, **values, saved_at=now(), saved_by=by)
            q.note(by, "tape measurement saved", "study", log_id, before=before, after=values)

    def add_photo(self, kept: Kept, client_key: str, by: str, *, end: str, conditions: Conditions, log_id: Optional[int] = None) -> int:
        """Keep one more photo of a log whose identity is certain. One photo may show several logs, tapped one by one."""
        if (log_id is None) == (not conditions.stranger):
            raise YardError("Choose the log, or give a label to one that is not registered.", "log_needed")
        with self.db.change() as q:
            known = q.value("SELECT id FROM study_photos WHERE client_key = ?", client_key)
            if known is not None:
                return int(known)
            photo_id = self.photos.record(q, kept, by)
            if log_id is not None:
                self.inventory.log(q, log_id)
                if q.value("SELECT COUNT(*) FROM measurements WHERE log_id = ? AND photo_id = ?", log_id, photo_id):
                    raise Conflict("The log was registered with this very photo. Take a new one.", "photo_used")
            return q.insert("study_photos", client_key=client_key, photo_id=photo_id, log_id=log_id, log_end=end, conditions=conditions.model_dump(exclude_none=True), added_at=now(), added_by=by)

    def remove_photo(self, study_photo_id: int, by: str, reason: Optional[str]) -> None:
        """Take a photo out of the study, for example when it was filed under the wrong log. The photo itself is kept."""
        with self.db.change() as q:
            row = q.one("SELECT * FROM study_photos WHERE id = ?", study_photo_id)
            if row is None:
                raise NotThere("The photo")
            q.rows("DELETE FROM study_photos WHERE id = ?", study_photo_id)
            q.note(by, "photo taken out of the study", "study", row["log_id"] or 0, reason=reason_given(reason, "the photo is taken out"), before={"photo": row["photo_id"], "end": row["log_end"]})

    def view(self, log_id: Optional[int] = None) -> StudySummary:
        """How far the study is. With a log, only that one."""
        with self.db.read() as q:
            codes = {row["id"]: row["code"] for row in q.rows("SELECT id, code FROM logs WHERE status <> 'void' AND (id IN (SELECT log_id FROM study_truth) OR id IN (SELECT log_id FROM study_photos) OR id = ?) ORDER BY id", log_id or 0)}
            truths = {row.pop("log_id"): Truth(**row) for row in q.rows("SELECT log_id, girth_a_cm, girth_b_cm, length_m, note FROM study_truth")}
            rows = q.rows("SELECT * FROM study_photos ORDER BY id")
        items = {code: StudyLog(log_id=known, name=code, truth=truths.get(known)) for known, code in codes.items()}
        for row in rows:
            conditions = Conditions.model_validate_json(row["conditions"])
            name = codes.get(row["log_id"]) if row["log_id"] else conditions.stranger
            if name:
                item = items.setdefault(name, StudyLog(log_id=row["log_id"], name=name))
                item.photos.append(StudyPhoto(id=row["id"], photo_id=row["photo_id"], end=row["log_end"], conditions=conditions, at=row["added_at"], by=row["added_by"]))
        shown = [item for item in items.values() if log_id is None or item.log_id == log_id]
        return StudySummary(measured=sum(bool(i.truth and i.truth.girth_a_cm and i.truth.girth_b_cm) for i in shown), again=sum(bool(i.photos) for i in shown if i.log_id), strangers=sum(i.log_id is None for i in shown),
                            photos=sum(len(i.photos) for i in shown), items=shown)

    # --- the folder that is scored ---

    def export(self, folder: Path) -> dict[str, int]:
        """Write the study as tables and photos. Truck loads (``trucks.csv``) are filled in by hand."""
        folder = Path(folder)
        if folder.exists() and any(folder.iterdir()):
            raise YardError(f"{folder} is not empty. Choose a new folder.", "folder_in_use")
        (folder / "photos").mkdir(parents=True, exist_ok=True)
        logs: list[list[Any]] = []
        photos: list[list[Any]] = []
        for item in self.view().items:
            if item.log_id is not None:
                with self.db.read() as q:
                    log = self.inventory.log(q, item.log_id)
                    ends = {row["log_end"]: row for row in q.rows("SELECT m.*, p.file, p.camera, p.taken_at FROM measurements m LEFT JOIN photos p ON p.id = m.photo_id WHERE m.log_id = ? AND m.state = 'accepted'", item.log_id)}
                truth = item.truth or Truth()
                logs.append([item.name, truth.girth_a_cm, truth.girth_b_cm, truth.length_m, log["species"], truth.note, *(round(ends[end]["tape_cm"], 3) if end in ends else None for end in ("A", "B")),
                             log["length_m"], log["cft"], _minutes(log)])
                for end, row in sorted(ends.items()):
                    if row["file"]:
                        photos.append(self._reference(folder, item.name, end, row))
            for photo in item.photos:
                with self.db.read() as q:
                    row = q.one("SELECT file, camera, taken_at FROM photos WHERE id = ?", photo.photo_id) or {}
                c = photo.conditions
                x, y = c.tap or (None, None)
                photos.append([self._copy(folder, row["file"]), item.name, photo.end, "query", x, y, None, c.place, c.light, c.state, c.distance_m, c.slant_deg, c.group, row["camera"], row["taken_at"] or photo.at, c.note, None])
        write_table(folder / "logs.csv", LOG_COLUMNS, logs)
        write_table(folder / "photos.csv", PHOTO_COLUMNS, photos)
        write_table(folder / "trucks.csv", TRUCK_COLUMNS, [])
        return {"logs": len(logs), "photos": len(photos)}

    def _copy(self, folder: Path, file: str) -> str:
        name = f"photos/{Path(file).name}"
        if not (folder / name).is_file():
            shutil.copy2(self.photos.path(file), folder / name)
        return name

    def _reference(self, folder: Path, log: str, end: str, row: Row) -> list[Any]:
        """The photo an end was registered with, and where the face is in it."""
        reading, asked = json.loads(row["reading"] or "{}"), json.loads(row["asked"] or "{}")
        x = y = drawn = None
        if reading.get("outline"):
            x, y = (round(float(v), 1) for v in np.mean(reading["outline"], axis=0))
        if asked.get("drawn"):
            drawn = " ".join(f"{px:.1f},{py:.1f}" for px, py in asked["drawn"])
        return [self._copy(folder, row["file"]), log, end, "reference", x, y, None, "ground", None, None, None, None, None, row["camera"], row["taken_at"] or row["created_at"], None, drawn]


def _minutes(log: Row) -> Optional[float]:
    """How long a registration took. One that was put aside for hours says nothing, so it is left out."""
    if not log["registered_at"]:
        return None
    start, end = (datetime.fromisoformat(log[name].replace("Z", "+00:00")) for name in ("created_at", "registered_at"))
    minutes = (end - start).total_seconds() / 60.0
    return round(minutes, 1) if math.isfinite(minutes) and minutes <= 30 else None


def write_table(path: Path, columns: tuple[str, ...], rows: list[list[Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows([["" if value is None else value for value in row] for row in rows])
