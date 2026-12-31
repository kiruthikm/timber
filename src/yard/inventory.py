"""The logs of the yard: starting one, measuring its two ends, registering it, correcting it, and finding it again.

A log gets its number when the first photo is started, and keeps it for good. It counts as stock once both ends and
the length are in. Every later change needs a reason and leaves the old figures in the history.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

from src.photo_quality import PhotoCheck
from src.rear_audit import load_image_bgr
from src.schemas import AppConfig
from src.yard.calibration import load_lens
from src.yard.closeup import Closeup, side_picture
from src.yard.commercial import HOPPUS, EndSize, Rule, choose_diameter, volume
from src.yard.database import Row, Tables, YardDatabase, now
from src.yard.errors import Conflict, NotThere, YardError, reason_given
from src.yard.gallery import Enrolled, Gallery
from src.yard.jobs import Handler, Jobs
from src.yard.measure import Camera, EndReading, read_end
from src.yard.photos import Kept, PhotoStore
from src.yard.timberid import EXTRACTOR, WEAK_FEATURES, Candidate, Decision, Fingerprint, compare, decide, fingerprint
from src.yard.views import STATUS_NAMES, End, FaceSaved, Happening, LogLine, LogPage, LogView, Measured, StatusCount, Twin, Zone

IN_YARD = ("available", "allocated", "loading_observed", "loaded_inferred", "verified", "review")
GONE = ("dispatched", "delivered")
ON_A_TRUCK = ("loading_observed", "loaded_inferred", "verified")
LENGTH_RANGE_M = (0.3, 20.0)
GIRTH_RANGE_CM = (25.0, 500.0)
SORTS = {"newest": "l.id DESC", "oldest": "l.id", "diameter": "l.diameter_cm DESC, l.id DESC", "length": "l.length_m DESC, l.id DESC", "cft": "l.cft DESC, l.id DESC"}


def marks(values: Sequence[Any]) -> str:
    return ", ".join("?" * len(values))


def _json(text: Optional[str]) -> Any:
    return json.loads(text) if text else None


def clean(text: Optional[str], most: int = 60) -> Optional[str]:
    """A short text as typed, without stray spaces; None when nothing is left."""
    return " ".join(text.split())[:most] or None if text else None


class Inventory:
    def __init__(self, config: AppConfig, db: YardDatabase, photos: PhotoStore, jobs: Jobs, gallery: Gallery, detector: Callable[[], Any], root: Path) -> None:
        self.config, self.db, self.photos, self.jobs, self.gallery = config, db, photos, jobs, gallery
        self._detector, self._root = detector, root
        jobs.handle("measure", Handler(self.measure, self._not_measured))

    # --- settings ---

    @property
    def rule(self) -> Rule:
        m = self.config.measurement
        return Rule(basis=m.basis, end=m.end, confirmed=m.rule_confirmed)

    def marker(self) -> dict[str, Any]:
        """The marker to look for: its own setting, or the size board of the rear photos."""
        own, board = self.config.measurement, self.config.rear_audit
        size = own.marker_cm or board.reference_marker_cm
        if not size:
            raise YardError("No marker size is set. Set measurement.marker_cm in the settings.", "no_marker_size")
        ids = own.marker_ids if own.marker_ids is not None else board.reference_marker_ids
        return {"marker_cm": size, "dictionary": board.reference_marker_dictionary, "marker_ids": ids}

    # --- zones ---

    def zones(self) -> list[Zone]:
        with self.db.read() as q:
            rows = q.rows(
                f"SELECT z.id, z.name, COUNT(l.id) AS logs, COALESCE(SUM(l.cft), 0) AS cft FROM zones z "
                f"LEFT JOIN logs l ON l.zone_id = z.id AND l.status IN ({marks(IN_YARD)}) "
                "WHERE z.closed_at IS NULL GROUP BY z.id, z.name ORDER BY z.name", *IN_YARD)
        return [Zone(**row) for row in rows]

    def add_zone(self, name: str, by: str) -> int:
        name = clean(name, 40) or ""
        if not name:
            raise YardError("Give the zone a name.", "name_needed")
        with self.db.change() as q:
            known = q.one("SELECT id, closed_at FROM zones WHERE LOWER(name) = LOWER(?)", name)
            if known:
                if known["closed_at"]:
                    q.update("zones", known["id"], closed_at=None)
                return known["id"]
            zone_id = q.insert("zones", name=name, created_at=now(), created_by=by)
            q.note(by, "zone added", "zone", zone_id, after={"name": name})
            return zone_id

    def close_zone(self, zone_id: int, by: str) -> None:
        with self.db.change() as q:
            zone = self.zone(q, zone_id)
            if q.value(f"SELECT COUNT(*) FROM logs WHERE zone_id = ? AND status IN ({marks(IN_YARD)})", zone_id, *IN_YARD):
                raise Conflict(f"{zone['name']} still holds logs. Move them first.", "zone_in_use")
            if q.value("SELECT COUNT(*) FROM sessions WHERE zone_id = ? AND status IN ('open', 'held')", zone_id):
                raise Conflict(f"A truck is loading from {zone['name']}.", "zone_in_use")
            q.update("zones", zone_id, closed_at=now())
            q.note(by, "zone closed", "zone", zone_id)

    @staticmethod
    def zone(q: Tables, zone_id: int) -> Row:
        zone = q.one("SELECT * FROM zones WHERE id = ? AND closed_at IS NULL", zone_id)
        if zone is None:
            raise NotThere("The zone")
        return zone

    # --- registering a log ---

    def start(self, client_key: str, by: str, *, zone_id: Optional[int] = None, species: Optional[str] = None, length_m: Optional[float] = None) -> int:
        """Begin a log. The same key from the phone gives the same log, however often it is sent."""
        with self.db.change() as q:
            known = q.value("SELECT id FROM logs WHERE client_key = ?", client_key)
            if known is not None:
                return int(known)
            if zone_id is not None:
                self.zone(q, zone_id)
            code = f"{self.config.yard.id_prefix}-{q.next_number('log'):06d}"
            log_id = q.insert("logs", code=code, client_key=client_key, status="incomplete", species=clean(species), zone_id=zone_id,
                              length_m=self._length(length_m) if length_m is not None else None, created_at=now(), created_by=by)
            q.note(by, "log started", "log", log_id)
            return log_id

    def draft(self, client_key: str, by: str, fields: dict[str, Any]) -> int:
        """Begin a log or fill in what is known so far. A phone sends this again and again; a finished log stays as it is."""
        log_id = self.start(client_key, by)
        with self.db.change() as q:
            log = self.log(q, log_id)
            if log["status"] != "incomplete":
                return log_id
            new: dict[str, Any] = {name: clean(fields[name], most) for name, most in (("species", 60), ("note", 500)) if name in fields}
            if fields.get("length_m") is not None:
                new["length_m"] = self._length(fields["length_m"])
            if "tag" in fields:
                new["tag"] = self._tag(q, log_id, fields["tag"])
            if fields.get("zone_id") is not None:
                new["zone_id"] = self.zone(q, fields["zone_id"])["id"]
            new = {name: value for name, value in new.items() if value != log[name]}
            if new:
                q.update("logs", log_id, version=log["version"] + 1, **new)
        return log_id

    @staticmethod
    def _length(length_m: float) -> float:
        low, high = LENGTH_RANGE_M
        if not (math.isfinite(length_m) and low <= length_m <= high):
            raise YardError(f"The length must be between {low} and {high:.0f} metres.", "length_unlikely")
        return round(length_m, 3)

    @staticmethod
    def log(q: Tables, log_id: int) -> Row:
        row = q.one("SELECT * FROM logs WHERE id = ?", log_id)
        if row is None:
            raise NotThere("The log")
        return row

    @staticmethod
    def _open_for_change(log: Row, reason: Optional[str]) -> Optional[str]:
        """The reason to keep with a change; a log that is already registered needs one."""
        if log["status"] in GONE:
            raise Conflict(f"{log['code']} has left on a truck. Reopen its loading first.", "log_gone")
        if log["status"] == "void":
            raise Conflict(f"{log['code']} was cancelled.", "log_void")
        return clean(reason, 500) if log["status"] == "incomplete" else reason_given(reason, "the measurement is changed")

    def _new_measurement(self, q: Tables, log: Row, end: str, client_key: str, by: str, **more: Any) -> int:
        q.rows("UPDATE measurements SET state = 'replaced' WHERE log_id = ? AND log_end = ? AND state = 'waiting'", log["id"], end)
        revision = (q.value("SELECT MAX(revision) FROM measurements WHERE log_id = ? AND log_end = ?", log["id"], end) or 0) + 1
        return q.insert("measurements", log_id=log["id"], log_end=end, revision=revision, client_key=client_key, created_at=now(), created_by=by, **more)

    @staticmethod
    def _sent_before(q: Tables, client_key: str, log_id: int, end: str) -> Optional[int]:
        known = q.one("SELECT id, log_id, log_end FROM measurements WHERE client_key = ?", client_key)
        if known is None:
            return None
        if (known["log_id"], known["log_end"]) != (log_id, end):
            raise Conflict("This photo was sent for another log.", "key_reused")
        return int(known["id"])

    def add_photo(self, log_id: int, end: str, kept: Kept, client_key: str, by: str, *, tap: Optional[tuple[float, float]] = None, reason: Optional[str] = None) -> int:
        """Take in a photo of one end. It is measured in the background."""
        with self.db.change() as q:
            known = self._sent_before(q, client_key, log_id, end)
            if known is not None:
                return known
            log = self.log(q, log_id)
            reason = self._open_for_change(log, reason)
            photo_id = self.photos.record(q, kept, by)
            used = q.one("SELECT l.id, l.code, m.log_end FROM measurements m JOIN logs l ON l.id = m.log_id WHERE m.photo_id = ? "
                         "AND l.status <> 'void' AND NOT (m.log_id = ? AND m.log_end = ?) LIMIT 1", photo_id, log_id, end)
            if used:
                raise Conflict(f"This photo was already used for end {used['log_end']} of {used['code']}.", "photo_used")
            made = self._new_measurement(q, log, end, client_key, by, source="photo", photo_id=photo_id, state="waiting", reason=reason,
                                         asked={"tap": list(tap)} if tap else None)
            self.jobs.put(q, "measure", made, "quick")
        self.jobs.wake()
        return made

    def outline_again(self, log_id: int, end: str, client_key: str, by: str, *, tap: Optional[tuple[float, float]] = None,
                      drawn: Optional[list[tuple[float, float]]] = None, same_log: bool = False, reason: Optional[str] = None) -> int:
        """Read the last photo of an end again: from a tap on the face, as drawn by hand, or because a person knows that
        it is this log although its wood looks different. The last two need a reason."""
        if (tap is not None) + (drawn is not None) + same_log != 1:
            raise YardError("Send a tap or an outline.", "nothing_sent")
        with self.db.change() as q:
            known = self._sent_before(q, client_key, log_id, end)
            if known is not None:
                return known
            log = self.log(q, log_id)
            kept = self._open_for_change(log, reason)
            if drawn is not None:
                kept = reason_given(reason, "the outline is drawn by hand")
            if same_log:
                kept = reason_given(reason, "it is this log although its wood looks different")
            last = q.one("SELECT photo_id, asked FROM measurements WHERE log_id = ? AND log_end = ? AND photo_id IS NOT NULL ORDER BY revision DESC LIMIT 1", log_id, end)
            if last is None:
                raise YardError(f"There is no photo of end {end} yet.", "no_photo")
            asked = {"tap": list(tap)} if tap else {"drawn": [list(p) for p in drawn]} if drawn is not None else {**(_json(last["asked"]) or {}), "same_log": True}
            made = self._new_measurement(q, log, end, client_key, by, source="photo", photo_id=last["photo_id"], state="waiting", reason=kept, asked=asked)
            self.jobs.put(q, "measure", made, "quick")
        self.jobs.wake()
        return made

    def add_tape(self, log_id: int, end: str, girth_cm: float, reason: str, client_key: str, by: str) -> int:
        """Take the girth from a tape instead of a photo. A photo of the end still serves to recognise it."""
        low, high = GIRTH_RANGE_CM
        if not (math.isfinite(girth_cm) and low <= girth_cm <= high):
            raise YardError(f"The girth must be between {low:.0f} and {high:.0f} cm.", "girth_unlikely")
        why = reason_given(reason, "the tape is used")
        with self.db.change() as q:
            known = self._sent_before(q, client_key, log_id, end)
            if known is not None:
                return known
            log = self.log(q, log_id)
            self._open_for_change(log, why)
            photo_id = q.value("SELECT photo_id FROM fingerprints WHERE log_id = ? AND log_end = ? AND origin = 'registration' AND retired_at IS NULL ORDER BY id DESC LIMIT 1", log_id, end) \
                or q.value("SELECT photo_id FROM measurements WHERE log_id = ? AND log_end = ? AND photo_id IS NOT NULL ORDER BY revision DESC LIMIT 1", log_id, end)
            size = EndSize.round(girth_cm / math.pi)
            q.rows("UPDATE measurements SET state = 'replaced' WHERE log_id = ? AND log_end = ? AND state = 'accepted'", log_id, end)
            made = self._new_measurement(q, log, end, client_key, by, source="tape", photo_id=photo_id, state="accepted", reason=why, asked={"girth_cm": girth_cm},
                                         area_cm=size.area_cm, tape_cm=size.tape_cm, narrowest_cm=size.narrowest_cm, widest_cm=size.widest_cm)
            self._after_measuring(q, log, by, why)
            return made

    # --- measuring, in the background ---

    def measure(self, measurement_id: int) -> None:
        with self.db.read() as q:
            row = q.one("SELECT m.*, p.file, p.camera, p.focal_35mm, p.width, p.height, l.code, l.registered_at FROM measurements m JOIN photos p ON p.id = m.photo_id "
                        "JOIN logs l ON l.id = m.log_id WHERE m.id = ?", measurement_id)
            own = q.rows("SELECT log_end, data, quality FROM fingerprints WHERE log_id = ? AND surface = 'end' AND extractor = ? AND retired_at IS NULL", row["log_id"], EXTRACTOR) if row else []
        if row is None or row["state"] != "waiting":
            return  # a newer photo has taken its place
        asked = _json(row["asked"]) or {}
        size = (row["width"], row["height"])
        lens = load_lens(self._root / self.config.measurement.lenses_dir, row["camera"], size) if row["camera"] else None
        result = read_end(load_image_bgr(self.photos.path(row["file"])), self._detector(), **self.marker(), camera=Camera(focal_35mm=row["focal_35mm"]), lens=lens,
                          tap=tuple(asked["tap"]) if asked.get("tap") else None, drawn=asked.get("drawn"), min_face_px=self.config.timberid.min_face_px)
        reading, limits = result.reading, self.config.timberid
        print_, twin, picture, readable = None, None, None, False
        if result.closeup is not None:
            print_ = fingerprint(result.closeup)
            readable = self.readable(result.closeup, print_)
            here = [compare(print_, Fingerprint.unpack(one["data"])).points for one in own if one["log_end"] == row["log_end"] and _json(one["quality"])["good"]]
            if max((compare(print_, Fingerprint.unpack(one["data"])).points for one in own if one["log_end"] != row["log_end"]), default=0) >= limits.review_points:
                reading.checks.append(PhotoCheck(code="same_end", severity="retake", message="This is the end you already photographed. Go to the other end of the log.", value=0.0))
                print_ = None
            else:
                twin = decide([found.candidate for found in self.gallery.search(print_, limits.shortlist, leave_out={row["code"]})], limits, readable=readable, spots=len(print_))
                # Measuring a registered log again: the photo must show that log, or the size of one would go to another.
                if row["registered_at"] and readable and here and max(here) < limits.review_points and (twin.state == "accepted" or not asked.get("same_log")):
                    says = f"This is {twin.log_id}, not {row['code']}." if twin.state == "accepted" else f"The wood does not look like end {row['log_end']} of {row['code']}. Check the number of the log."
                    reading.checks.append(PhotoCheck(code="other_log", severity="retake", message=says, value=float(max(here))))
                    print_ = None
                else:
                    picture = self.photos.put_picture(result.closeup.picture)
        added, retired = None, set()
        with self.db.change() as q:
            state = q.value("SELECT state FROM measurements WHERE id = ?", measurement_id)
            log = self.log(q, row["log_id"])
            if state != "waiting":
                return
            if log["status"] in (*GONE, "void"):  # it left or was cancelled meanwhile, and stays as it was
                q.update("measurements", measurement_id, state="replaced")
                return
            if reading.accepted:
                q.rows("UPDATE measurements SET state = 'replaced' WHERE log_id = ? AND log_end = ? AND state = 'accepted'", log["id"], row["log_end"])
            sizes = {f"{name}_cm": getattr(reading.size, f"{name}_cm") for name in ("area", "tape", "narrowest", "widest")} if reading.size else {}
            q.update("measurements", measurement_id, state="accepted" if reading.accepted else "refused", reading=reading.model_dump(mode="json"), error_cm=reading.error_cm,
                     twin=twin.model_dump(mode="json") if twin and twin.state in ("accepted", "review", "ambiguous") else None, **sizes)
            if print_ is not None and result.closeup is not None:
                added, retired = self.save_face(q, log, print_, result.closeup, picture or "", readable, reading.outline, row["photo_id"], end=row["log_end"], measurement_id=measurement_id)
            if reading.accepted:
                self._after_measuring(q, log, row["created_by"], row["reason"])
        self.gallery.remove(retired)
        if added is not None and print_ is not None:
            self.gallery.add(Enrolled(added, row["code"], row["log_end"]), print_)

    def _not_measured(self, measurement_id: int, problem: str) -> None:
        with self.db.change() as q:
            row = q.one("SELECT state FROM measurements WHERE id = ?", measurement_id)
            if row and row["state"] == "waiting":
                check = PhotoCheck(code="not_processed", severity="retake", message=problem, value=0.0)
                q.update("measurements", measurement_id, state="failed", reading={"checks": [check.model_dump()]})

    def readable(self, face: Closeup, print_: Fingerprint) -> bool:
        """The face is good enough to be recognised by."""
        return len(print_) >= WEAK_FEATURES and not any(check.severity == "retake" for check in face.checks(self.config.timberid.min_face_px))

    def save_face(self, q: Tables, log: Row, print_: Fingerprint, face: Closeup, picture: str, readable: bool, outline: Any, photo_id: int, *,
                  end: Optional[str], surface: str = "end", measurement_id: Optional[int] = None) -> tuple[Optional[int], set[int]]:
        """Keep a fingerprint. A new one of the same end takes the place of the old, unless only the old one is good."""
        origin = "extra" if measurement_id is None else "registration"
        retired: set[int] = set()
        if origin == "registration":
            old = q.rows("SELECT id, quality FROM fingerprints WHERE log_id = ? AND log_end = ? AND origin = 'registration' AND retired_at IS NULL", log["id"], end)
            if not readable and any(_json(row["quality"])["good"] for row in old):
                return None, set()
            retired = {row["id"] for row in old}
            for row_id in retired:
                q.update("fingerprints", row_id, retired_at=now())
        quality = {"good": readable, "face_px": round(face.face_px), "focus": round(face.focus, 2), "light": round(face.light), "glare": round(face.glare, 3)}
        added = q.insert("fingerprints", log_id=log["id"], surface=surface, log_end=end, photo_id=photo_id, measurement_id=measurement_id, outline=outline, extractor=EXTRACTOR,
                         spots=len(print_), data=print_.pack(), picture=picture, quality=quality, origin=origin, created_at=now())
        return added, retired

    # --- the commercial figures ---

    def _sizes(self, q: Tables, log_id: int) -> dict[str, EndSize]:
        rows = q.rows("SELECT log_end, area_cm, tape_cm, narrowest_cm, widest_cm FROM measurements WHERE log_id = ? AND state = 'accepted'", log_id)
        return {row.pop("log_end"): EndSize(**row) for row in rows}

    def _figures(self, q: Tables, log_id: int, length_m: Optional[float]) -> dict[str, Any]:
        """Diameter, girth and volume by the present rule. Empty while something is missing."""
        chosen = choose_diameter(self._sizes(q, log_id), self.rule)
        if chosen is None or not length_m:
            return {}
        v = volume(chosen.diameter_cm, length_m)
        return {"diameter_cm": round(chosen.diameter_cm, 3), "chosen_end": chosen.end, "girth_cm": v.girth_cm, "icbm": v.icbm, "cft": v.cft,
                "formula": HOPPUS, "factor": 1.0, "rule": self.rule.model_dump()}

    def _after_measuring(self, q: Tables, log: Row, by: str, reason: Optional[str]) -> None:
        """A registered log whose measurement changed gets new figures; the old ones stay in the history."""
        if log["status"] == "incomplete":
            return
        figures = self._figures(q, log["id"], log["length_m"])
        q.update("logs", log["id"], version=log["version"] + 1, **figures)
        shown = ("diameter_cm", "girth_cm", "cft")
        q.note(by, "measured again", "log", log["id"], reason=reason, before={k: log[k] for k in shown}, after={k: figures.get(k) for k in shown})

    def register(self, log_id: int, by: str, *, length_m: Optional[float] = None, species: Optional[str] = None, zone_id: Optional[int] = None,
                 tag: Optional[str] = None, note: Optional[str] = None, twin_reason: Optional[str] = None, ends_reason: Optional[str] = None) -> None:
        """Finish a log: from now on it is stock. Doing it twice changes nothing."""
        with self.db.change() as q:
            log = self.log(q, log_id)
            if log["status"] == "void":
                raise Conflict(f"{log['code']} was cancelled.", "log_void")
            if log["status"] != "incomplete":
                return
            length = self._length(length_m) if length_m is not None else log["length_m"]
            waiting = q.value("SELECT COUNT(*) FROM measurements WHERE log_id = ? AND state = 'waiting'", log_id)
            if waiting:
                raise Conflict("A photo is still being measured. Wait a moment.", "still_measuring")
            sizes = self._sizes(q, log_id)
            for end in ("A", "B"):
                if end not in sizes:
                    raise YardError(f"End {end} is not measured yet.", f"end_{end.lower()}_missing")
            if not length:
                raise YardError("Enter the length.", "length_missing")
            a, b = (sizes[end].diameter(self.rule.basis) for end in ("A", "B"))
            limit = self.config.measurement.end_difference_pct
            if limit is not None and abs(a - b) > limit / 100 * max(a, b):
                if not clean(ends_reason):
                    raise Conflict(f"End A measures {a:.0f} cm and end B {b:.0f} cm. Check that both ends belong to this log.", "ends_differ")
                q.note(by, "registered with two very different ends", "log", log_id, reason=reason_given(ends_reason, "the ends differ so much"), after={"end_a_cm": round(a, 1), "end_b_cm": round(b, 1)})
            twins = self._twins(q, log_id)
            if twins:
                names = " and ".join(sorted({twin.code for twin in twins}))
                if not clean(twin_reason):
                    raise Conflict(f"This log looks like {names}. Check that it is not registered twice.", "twin")
                q.note(by, "registered although it looks like another log", "log", log_id, reason=reason_given(twin_reason, f"this is not {names}"), after={"looks_like": names})
            zone = zone_id if zone_id is not None else log["zone_id"]
            if zone is not None:
                self.zone(q, zone)
            moment, figures = now(), self._figures(q, log_id, length)
            q.update("logs", log_id, status="available", length_m=length, species=clean(species) or log["species"], zone_id=zone, tag=self._tag(q, log_id, tag) or log["tag"],
                     note=clean(note, 500) or log["note"], registered_at=moment, registered_by=by, version=log["version"] + 1, **figures)
            q.insert("movements", log_id=log_id, kind="registered", basis="recorded", to_zone_id=zone, at=moment, by_name=by)
            q.note(by, "registered", "log", log_id, after={k: figures[k] for k in ("diameter_cm", "girth_cm", "cft")} | {"length_m": length})

    @staticmethod
    def _tag(q: Tables, log_id: int, tag: Optional[str]) -> Optional[str]:
        tag = clean(tag, 40)
        if tag:
            holder = q.value("SELECT code FROM logs WHERE UPPER(tag) = UPPER(?) AND id <> ?", tag, log_id)
            if holder:
                raise Conflict(f"Tag {tag} is already on {holder}.", "tag_used")
        return tag

    def change(self, log_id: int, by: str, version: int, changes: dict[str, Any], reason: Optional[str]) -> None:
        """Change the length, species, tag, note or zone. ``version`` is the one the person was looking at."""
        with self.db.change() as q:
            log = self.log(q, log_id)
            if log["status"] in GONE:
                raise Conflict(f"{log['code']} has left on a truck. Reopen its loading first.", "log_gone")
            if log["status"] == "void":
                raise Conflict(f"{log['code']} was cancelled.", "log_void")
            if log["version"] != version:
                raise Conflict("Someone else changed this log meanwhile. Look at it again.", "changed_meanwhile")
            new: dict[str, Any] = {}
            if changes.get("length_m") is not None:
                new["length_m"] = self._length(changes["length_m"])
            for name, most in (("species", 60), ("note", 500)):
                if name in changes:
                    new[name] = clean(changes[name], most)
            if "tag" in changes:
                new["tag"] = self._tag(q, log_id, changes["tag"])
            if changes.get("zone_id") is not None:
                self.zone(q, changes["zone_id"])
                new["zone_id"] = changes["zone_id"]
            new = {name: value for name, value in new.items() if value != log[name]}
            if not new:
                return
            if "length_m" in new and log["status"] != "incomplete":
                reason = reason_given(reason, "the length is changed")
                new |= self._figures(q, log_id, new["length_m"])
            if "zone_id" in new and log["status"] != "incomplete":
                q.insert("movements", log_id=log_id, kind="moved", basis="recorded", from_zone_id=log["zone_id"], to_zone_id=new["zone_id"], at=now(), by_name=by)
            q.update("logs", log_id, version=log["version"] + 1, **new)
            shown = [name for name in new if name not in ("rule", "formula", "factor", "icbm", "chosen_end")]
            q.note(by, "changed", "log", log_id, reason=clean(reason, 500), before={n: log[n] for n in shown}, after={n: new[n] for n in shown})

    def move(self, log_ids: Sequence[int], zone_id: int, by: str) -> int:
        """Record that logs were moved to another zone. Returns how many were not there already."""
        with self.db.change() as q:
            zone, moved = self.zone(q, zone_id), 0
            for log_id in dict.fromkeys(log_ids):
                log = self.log(q, log_id)
                if log["status"] not in IN_YARD:
                    raise Conflict(f"{log['code']} is not in the yard.", "log_gone")
                if log["zone_id"] != zone_id:
                    q.update("logs", log_id, zone_id=zone_id, version=log["version"] + 1)
                    q.insert("movements", log_id=log_id, kind="moved", basis="recorded", from_zone_id=log["zone_id"], to_zone_id=zone["id"], at=now(), by_name=by)
                    moved += 1
            return moved

    def void(self, log_id: int, by: str, reason: Optional[str], same_as: Optional[str] = None) -> None:
        """Cancel a log that should not be there. It keeps its number and its history."""
        with self.db.change() as q:
            log = self.log(q, log_id)
            if log["status"] == "void":
                return
            if log["status"] in GONE:
                raise Conflict(f"{log['code']} has left on a truck.", "log_gone")
            if log["status"] in ON_A_TRUCK:
                raise Conflict(f"{log['code']} is part of a loading. Settle that first.", "log_loading")
            why = reason_given(reason, "the log is cancelled")
            twin = q.value("SELECT id FROM logs WHERE code = ?", same_as.strip().upper()) if same_as else None
            if same_as and (twin is None or twin == log_id):
                raise NotThere(f"Log {same_as}")
            q.update("logs", log_id, status="void", same_as=twin, tag=None, session_id=None, version=log["version"] + 1)
            retired = {row["id"] for row in q.rows("UPDATE fingerprints SET retired_at = ? WHERE log_id = ? AND retired_at IS NULL RETURNING id", now(), log_id)}
            q.rows("UPDATE measurements SET state = 'replaced' WHERE log_id = ? AND state = 'waiting'", log_id)
            q.insert("movements", log_id=log_id, kind="cancelled", basis="recorded", from_zone_id=log["zone_id"], at=now(), by_name=by, note=why)
            q.note(by, "cancelled", "log", log_id, reason=why, after={"same_as": same_as} if same_as else None)
        self.gallery.remove(retired)

    # --- more pictures of a log, and finding one ---

    def look(self, kept_file: str, tap: Optional[tuple[float, float]] = None, surface: str = "end", drawn: Optional[list[tuple[float, float]]] = None) -> tuple[EndReading, Optional[Closeup]]:
        """Outline the face in a photo without measuring it."""
        result = read_end(load_image_bgr(self.photos.path(kept_file)), self._detector(), **self.marker(), tap=tap, drawn=drawn, min_face_px=self.config.timberid.min_face_px)
        return result.reading, result.closeup

    def recognise(self, face: Closeup) -> tuple[Decision, Fingerprint]:
        """Which log a face belongs to, if any."""
        print_ = fingerprint(face)
        found = self.gallery.search(print_, self.config.timberid.shortlist)
        return decide([f.candidate for f in found], self.config.timberid, readable=self.readable(face, print_), spots=len(print_)), print_

    def add_view(self, log_id: int, end: str, kept: Kept, by: str, tap: Optional[tuple[float, float]] = None) -> int:
        """Keep another picture of an end, taken in other light or from further away, to recognise the log by."""
        reading, face = self.look(kept.file, tap)
        if face is None:
            raise YardError("No cut face was found. Fill the photo with it, or tap on it.", "no_face")
        print_ = fingerprint(face)
        if not self.readable(face, print_):
            raise YardError("The photo is not good enough to recognise the log by.", "low_quality")
        with self.db.read() as q:
            known = q.rows("SELECT data FROM fingerprints WHERE log_id = ? AND log_end = ? AND surface = 'end' AND retired_at IS NULL", log_id, end)
        if known and max(compare(print_, Fingerprint.unpack(row["data"])).points for row in known) < self.config.timberid.review_points:
            raise Conflict(f"This does not look like end {end} of the log, so it was not added.", "other_face")
        picture = self.photos.put_picture(face.picture)
        with self.db.change() as q:
            log = self.log(q, log_id)
            if log["status"] == "void":
                raise Conflict(f"{log['code']} was cancelled.", "log_void")
            added, _ = self.save_face(q, log, print_, face, picture, True, reading.outline, self.photos.record(q, kept, by), end=end)
            q.note(by, "picture added", "log", log_id, after={"end": end})
        assert added is not None
        self.gallery.add(Enrolled(added, log["code"], end), print_)
        return added

    def add_side(self, log_id: int, kept: Kept, by: str) -> int:
        """Keep a picture of the bark. On trial: it is stored apart from the cut faces and never decides anything."""
        face = side_picture(load_image_bgr(self.photos.path(kept.file)))
        print_, picture = fingerprint(face), self.photos.put_picture(face.picture)
        with self.db.change() as q:
            log = self.log(q, log_id)
            if log["status"] == "void":
                raise Conflict(f"{log['code']} was cancelled.", "log_void")
            added, _ = self.save_face(q, log, print_, face, picture, self.readable(face, print_), [], self.photos.record(q, kept, by), end=None, surface="side")
            q.note(by, "side picture added", "log", log_id)
        assert added is not None
        return added

    def load_gallery(self) -> int:
        """Read all fingerprints into memory. Those of an older extractor are made anew first."""
        self.rebuild(only_old=True)
        with self.db.read() as q:
            rows = q.rows("SELECT f.id, f.log_end, f.data, l.code FROM fingerprints f JOIN logs l ON l.id = f.log_id "
                          "WHERE f.retired_at IS NULL AND f.surface = 'end' AND l.status <> 'void' ORDER BY f.id")
        self.gallery.replace((Enrolled(row["id"], row["code"], row["log_end"]), Fingerprint.unpack(row["data"])) for row in rows)
        return len(self.gallery)

    def fetch(self, fingerprint_id: int) -> Fingerprint:
        with self.db.read() as q:
            return Fingerprint.unpack(q.value("SELECT data FROM fingerprints WHERE id = ?", fingerprint_id))

    def rebuild(self, only_old: bool = False) -> int:
        """Make fingerprints again from the kept pictures, after the way they are made has changed."""
        import cv2
        import numpy as np

        from src.yard.closeup import SIDE

        with self.db.read() as q:
            rows = q.rows("SELECT id, picture, quality FROM fingerprints WHERE retired_at IS NULL AND surface = 'end'" + (" AND extractor <> ?" if only_old else ""), *((EXTRACTOR,) if only_old else ()))
        done = 0
        for row in rows:
            picture = cv2.imread(str(self.photos.path(row["picture"])))
            if picture is None or picture.shape[:2] != (SIDE, SIDE):
                continue  # the old one is kept, and simply never matches
            mask = np.zeros((SIDE, SIDE), np.uint8)
            cv2.circle(mask, (SIDE // 2, SIDE // 2), int(0.44 * SIDE), 255, -1)
            print_ = fingerprint(Closeup(picture, mask, SIDE, 1.0, 100.0, 0.0))
            with self.db.change() as q:
                q.update("fingerprints", row["id"], extractor=EXTRACTOR, spots=len(print_), data=print_.pack())
            done += 1
        return done

    # --- looking ---

    @staticmethod
    def picture_url(file: Optional[str]) -> Optional[str]:
        return f"/yard/files/{file}" if file else None

    _LINE = """SELECT l.*, z.name AS zone,
        (SELECT f.picture FROM fingerprints f WHERE f.log_id = l.id AND f.surface = 'end' AND f.retired_at IS NULL ORDER BY f.log_end, f.id LIMIT 1) AS picture,
        (SELECT COUNT(DISTINCT f.log_end) FROM fingerprints f WHERE f.log_id = l.id AND f.surface = 'end' AND f.retired_at IS NULL) AS faces,
        (SELECT COUNT(DISTINCT f.log_end) FROM fingerprints f WHERE f.log_id = l.id AND f.surface = 'end' AND f.retired_at IS NULL AND f.quality LIKE ?) AS good_faces
        FROM logs l LEFT JOIN zones z ON z.id = l.zone_id"""
    _GOOD = '%"good":true%'

    def _line(self, row: Row) -> dict[str, Any]:
        good = "good" if row["good_faces"] == 2 else "weak" if row["faces"] else "none"
        return {name: row[name] for name in LogLine.model_fields if name in row} | {
            "status_name": STATUS_NAMES[row["status"]], "picture": self.picture_url(row["picture"]), "biometric": good}

    def lines(self, q: Tables, log_ids: Iterable[int]) -> dict[int, LogLine]:
        """List entries for some logs, by id."""
        ids = list(log_ids)
        found: dict[int, LogLine] = {}
        for start in range(0, len(ids), 400):
            part = ids[start : start + 400]
            for row in q.rows(f"{self._LINE} WHERE l.id IN ({marks(part)})", self._GOOD, *part):
                found[row["id"]] = LogLine(**self._line(row))
        return found

    def find(self, *, statuses: Sequence[str] = IN_YARD, zone_id: Optional[int] = None, text: Optional[str] = None, species: Optional[str] = None,
             min_cm: Optional[float] = None, max_cm: Optional[float] = None, sort: str = "newest", limit: int = 50, offset: int = 0) -> LogPage:
        """A page of logs."""
        where, values = [f"l.status IN ({marks(statuses)})"], list(statuses)
        for sql, value in (("l.zone_id = ?", zone_id), ("LOWER(l.species) = LOWER(?)", species), ("l.diameter_cm >= ?", min_cm), ("l.diameter_cm <= ?", max_cm)):
            if value is not None:
                where.append(sql)
                values.append(value)
        words = clean(text)
        if words:
            like = "%" + words.lower().replace("\\", "").replace("%", "").replace("_", "") + "%"
            where.append("(LOWER(l.code) LIKE ? OR LOWER(COALESCE(l.tag, '')) LIKE ? OR LOWER(COALESCE(l.species, '')) LIKE ? OR LOWER(COALESCE(l.note, '')) LIKE ?)")
            values += [like] * 4
        condition = " AND ".join(where)
        with self.db.read() as q:
            total = q.one(f"SELECT COUNT(*) AS n, COALESCE(SUM(cft), 0) AS cft FROM logs l WHERE {condition}", *values) or {"n": 0, "cft": 0}
            rows = q.rows(f"{self._LINE} WHERE {condition} ORDER BY {SORTS.get(sort, SORTS['newest'])} LIMIT ? OFFSET ?", self._GOOD, *values, limit, offset)
        return LogPage(items=[LogLine(**self._line(row)) for row in rows], total=total["n"], total_cft=total["cft"], offset=offset)

    def counts(self) -> list[StatusCount]:
        with self.db.read() as q:
            rows = {row["status"]: row for row in q.rows("SELECT status, COUNT(*) AS logs, COALESCE(SUM(cft), 0) AS cft FROM logs GROUP BY status")}
        return [StatusCount(status=status, name=name, logs=rows[status]["logs"], cft=rows[status]["cft"]) for status, name in STATUS_NAMES.items() if status in rows]

    def _twin(self, q: Tables, saved: Optional[str]) -> Optional[Twin]:
        """The log a face looked like when it was photographed, unless that one was cancelled since."""
        if not saved:
            return None
        decision = Decision.model_validate_json(saved)
        first: Optional[Candidate] = decision.candidates[0] if decision.candidates else None
        other = q.one("SELECT id, code, status FROM logs WHERE code = ? AND status <> 'void'", first.log_id) if first else None
        return Twin(log_id=other["id"], code=other["code"], status=other["status"], points=first.points, state=decision.state, reason=decision.reason) if first and other else None

    def _twins(self, q: Tables, log_id: int) -> list[Twin]:
        """Other logs that the present photos of this log look like."""
        rows = q.rows("SELECT twin FROM measurements m WHERE log_id = ? AND twin IS NOT NULL AND photo_id IN (SELECT photo_id FROM fingerprints f WHERE f.log_id = m.log_id AND f.retired_at IS NULL)", log_id)
        return [twin for twin in (self._twin(q, row["twin"]) for row in rows) if twin]

    def measured(self, q: Tables, row: Row) -> Measured:
        reading = _json(row["reading"]) or {}
        size = EndSize(area_cm=row["area_cm"], tape_cm=row["tape_cm"], narrowest_cm=row["narrowest_cm"], widest_cm=row["widest_cm"]) if row["area_cm"] else None
        return Measured(id=row["id"], revision=row["revision"], state=row["state"], source=row["source"], photo_id=row["photo_id"], size=size,
                        diameter_cm=round(size.diameter(self.rule.basis), 2) if size else None, error_cm=row["error_cm"], checks=reading.get("checks", []),
                        photo_size=reading.get("photo_size"), outline=reading.get("outline", []), outlined_by=reading.get("source"), markers=reading.get("markers", []),
                        choices=reading.get("choices", []), twin=self._twin(q, row["twin"]), reason=row["reason"], at=row["created_at"], by=row["created_by"])

    def _face(self, row: Row) -> FaceSaved:
        return FaceSaved(id=row["id"], surface=row["surface"], end=row["log_end"], picture=self.picture_url(row["picture"]) or "", spots=row["spots"], good=_json(row["quality"])["good"], origin=row["origin"])

    def view(self, log_id: int) -> LogView:
        """Everything about one log."""
        with self.db.read() as q:
            row = q.one(f"{self._LINE} WHERE l.id = ?", self._GOOD, log_id)
            if row is None:
                raise NotThere("The log")
            tries = q.rows("SELECT * FROM measurements WHERE log_id = ? ORDER BY revision DESC", log_id)
            faces = q.rows("SELECT id, surface, log_end, picture, spots, quality, origin FROM fingerprints WHERE log_id = ? AND retired_at IS NULL ORDER BY id DESC", log_id)
            ends: dict[str, End] = {}
            for name in ("A", "B"):
                mine = [t for t in tries if t["log_end"] == name]
                accepted = next((t for t in mine if t["state"] == "accepted"), None)
                last = mine[0] if mine and (accepted is None or mine[0]["id"] != accepted["id"]) else None
                face = next((f for f in faces if f["log_end"] == name and f["origin"] == "registration"), None)
                ends[name] = End(accepted=self.measured(q, accepted) if accepted else None, latest=self.measured(q, last) if last else None, face=self._face(face) if face else None)
            figures = {k: row[k] for k in ("diameter_cm", "chosen_end", "girth_cm", "icbm", "cft", "formula", "factor")}
            rule = Rule(**_json(row["rule"])) if row["rule"] else self.rule
            missing: list[str] = []
            if row["status"] == "incomplete":
                figures |= {k: v for k, v in self._figures(q, log_id, row["length_m"]).items() if k != "rule"}
                missing = [f"end {name}" for name in ("A", "B") if ends[name].accepted is None] + ([] if row["length_m"] else ["length"])
            truck = q.one("SELECT s.id, t.plate FROM manifest_items i JOIN manifests m ON m.id = i.manifest_id JOIN sessions s ON s.id = m.session_id JOIN trucks t ON t.id = s.truck_id "
                          "WHERE i.log_id = ? AND i.active = 1", log_id)
            if truck is None and row["status"] in ON_A_TRUCK:  # not released yet: the loading that says so
                truck = q.one("SELECT s.id, t.plate FROM movements m JOIN sessions s ON s.id = m.session_id JOIN trucks t ON t.id = s.truck_id WHERE m.log_id = ? ORDER BY m.id DESC LIMIT 1", log_id)
            return LogView(**(self._line(row) | figures), note=row["note"], version=row["version"], ends=ends, rule=rule.words(), rule_confirmed=rule.confirmed,
                           provisional=row["status"] == "incomplete" or not rule.confirmed, missing=missing, more_faces=[self._face(f) for f in faces if f["origin"] != "registration"],
                           truck=truck["plate"] if truck else None, session_id=truck["id"] if truck else None, history=self._history(q, log_id))

    @staticmethod
    def _history(q: Tables, log_id: int) -> list[Happening]:
        lines = [Happening(at=r["at"], by=r["by_name"], what=r["action"], reason=r["reason"], before=_json(r["before"]), after=_json(r["after"]))
                 for r in q.rows("SELECT * FROM audit WHERE subject = 'log' AND subject_id = ? ORDER BY id", log_id)]
        for r in q.rows("SELECT m.*, a.name AS from_zone, b.name AS to_zone, s.code AS session FROM movements m LEFT JOIN zones a ON a.id = m.from_zone_id LEFT JOIN zones b ON b.id = m.to_zone_id "
                        "LEFT JOIN sessions s ON s.id = m.session_id WHERE m.log_id = ? AND m.kind NOT IN ('registered', 'cancelled') ORDER BY m.id", log_id):
            where = {k: r[k] for k in ("from_zone", "to_zone", "session") if r[k]}
            lines.append(Happening(at=r["at"], by=r["by_name"], what=r["kind"].replace("_", " "), basis=r["basis"], reason=r["note"], after=where or None))
        return sorted(lines, key=lambda line: line.at, reverse=True)
