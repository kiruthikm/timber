"""A truck from the first log to the manifest: its photos, what was left on the ground, the decisions, the approval.

Nobody has to say in which order logs are loaded, or to go near a machine. The truck is photographed when it stands
still, the zone is photographed when it is safe, and ``reconcile`` says what follows from that. The status of a log
in the inventory always follows the evidence of its loading: take a photo or a decision back, and the status goes back.
"""

from __future__ import annotations

from datetime import datetime, timedelta
import json
import re
import threading
from typing import Any, Callable, Iterable, NamedTuple, Optional

import numpy as np

from src.photo_quality import PhotoCheck
from src.rear_audit import load_image_bgr
from src.yard.closeup import Closeup, closeup, disc
from src.yard.commercial import EndSize, Rule
from src.yard.database import Row, Tables, local_time, now
from src.yard.ends import FoundEnds, counted_behind, drop_doubles, find_log_ends
from src.yard.errors import Conflict, NotThere, YardError, reason_given
from src.yard.gallery import Enrolled, Gallery
from src.yard.inventory import GONE, IN_YARD, Inventory, clean, marks
from src.yard.jobs import Handler
from src.yard.photos import Kept
from src.yard.reconcile import FACE_NAMES, Claim, Evidence, FaceSeen, GroundScan, LogFacts, Result, count_doubt, reconcile
from src.yard.timberid import EXTRACTOR, STATE_NAMES, Candidate, Decision, Fingerprint, compare
from src.yard.views import CandidateView, FaceReview, FaceView, Happening, Manifest, ManifestLine, Scan, ScanPhoto, SessionLine, SessionView

VIEWS = ("rear", "front", "side", "close", "ground")
OPEN = ("open", "held")
COUNT_NAMES = {"video": "video", "hand": "count by hand"}


class NewFace(NamedTuple):
    """A face just read from a photo, not saved yet."""

    x: float
    y: float
    d: float
    outline: list[tuple[float, float]]
    picture: str
    print: Fingerprint
    answer: Decision


def plate_of(text: str) -> str:
    plate = re.sub(r"[^A-Z0-9]", "", text.upper())
    if not 4 <= len(plate) <= 14:
        raise YardError("Enter the truck's number plate.", "plate_needed")
    return plate


def taken_too_early(taken_at: Optional[str], loading_began: Optional[str], scan_began: str) -> Optional[PhotoCheck]:
    """Point out a stored photo that is older than what it should show. Phones keep their own time, so minutes do not count."""
    try:
        taken = datetime.fromisoformat(taken_at or "").astimezone()
    except (ValueError, OSError, OverflowError):  # most photos from other apps say nothing, and some say nonsense
        return None
    since = datetime.fromisoformat((loading_began or scan_began).replace("Z", "+00:00"))
    if taken > since - (timedelta(minutes=10) if loading_began else timedelta(hours=12)):
        return None
    return PhotoCheck(code="old_photo", severity="note", message=f"This photo was taken on {taken:%Y-%m-%d} at {taken:%H:%M}, {'before loading began' if loading_began else 'long before this check'}.")


class Dispatch:
    def __init__(self, inventory: Inventory, finder: Callable[..., FoundEnds] = find_log_ends) -> None:
        self.inventory, self.db, self.photos, self.jobs = inventory, inventory.db, inventory.photos, inventory.jobs
        self._find_ends = finder
        self._joining = threading.Lock()  # held while faces of several photos are tied together, or settled together
        self.jobs.handle("scan", Handler(self.read_photo, self._not_read))

    # --- loadings ---

    @staticmethod
    def session(q: Tables, session_id: int, *, open_only: bool = False) -> Row:
        row = q.one("SELECT s.*, t.plate, z.name AS zone FROM sessions s JOIN trucks t ON t.id = s.truck_id LEFT JOIN zones z ON z.id = s.zone_id WHERE s.id = ?", session_id)
        if row is None:
            raise NotThere("The loading")
        if open_only and row["status"] not in OPEN:
            raise Conflict(f"The loading of {row['plate']} is {row['status']}. Reopen it to change it.", "session_closed")
        return row

    def start(self, client_key: str, plate: str, by: str, *, zone_id: Optional[int] = None, party: Optional[str] = None, note: Optional[str] = None) -> int:
        """Begin loading a truck. With a zone, the logs recorded there now are what may leave on it."""
        plate = plate_of(plate)
        with self.db.change() as q:
            known = q.value("SELECT id FROM sessions WHERE client_key = ?", client_key)
            if known is not None:
                return int(known)
            truck = q.value("SELECT id FROM trucks WHERE plate = ?", plate) or q.insert("trucks", plate=plate, created_at=now())
            busy = q.value(f"SELECT code FROM sessions WHERE truck_id = ? AND status IN ({marks(OPEN)})", truck, *OPEN)
            if busy:
                raise Conflict(f"{plate} is already being loaded ({busy}).", "truck_busy")
            if zone_id is not None:
                self.inventory.zone(q, zone_id)
            moment = now()
            session_id = q.insert("sessions", code=f"LS-{q.next_number('session'):05d}", client_key=client_key, truck_id=truck, status="open", zone_id=zone_id,
                                  party=clean(party, 80), note=clean(note, 500), started_at=moment, started_by=by)
            q.insert("scans", kind="truck", session_id=session_id, started_at=moment, started_by=by)
            if zone_id is not None:
                q.rows(f"INSERT INTO session_before (session_id, log_id) SELECT CAST(? AS INTEGER), id FROM logs WHERE zone_id = ? AND status IN ({marks(IN_YARD)})", session_id, zone_id, *IN_YARD)
            q.note(by, "loading started", "session", session_id, after={"truck": plate})
            return session_id

    def edit(self, session_id: int, by: str, *, party: Optional[str] = None, note: Optional[str] = None, counts: Optional[dict[str, Optional[int]]] = None, loaded: Optional[bool] = None) -> None:
        """The buyer, a note, counts made by other means, and whether loading is finished."""
        with self.db.change() as q:
            session = self.session(q, session_id, open_only=True)
            new: dict[str, Any] = {}
            if party is not None:
                new["party"] = clean(party, 80)
            if note is not None:
                new["note"] = clean(note, 500)
            if loaded is not None and bool(session["loaded_at"]) != loaded:
                new["loaded_at"] = now() if loaded else None
            for source, value in (counts or {}).items():
                if source not in COUNT_NAMES or (value is not None and not 0 <= value <= 5000):
                    raise YardError("That count cannot be right.", "count_unlikely")
                q.rows("DELETE FROM session_counts WHERE session_id = ? AND source = ?", session_id, source)
                if value is not None:
                    q.add("session_counts", session_id=session_id, source=source, value=value, made_at=now(), made_by=by)
            if new:
                q.update("sessions", session_id, version=session["version"] + 1, **new)
            if new or counts:
                q.note(by, "loading changed", "session", session_id, before={name: session[name] for name in new}, after=new | (counts or {}))

    def claim(self, session_id: int, codes: Iterable[str], claim: Optional[str], by: str, reason: Optional[str] = None) -> None:
        """What a person says about logs: set aside for this truck, seen loading, on it, or not on it. None takes it back."""
        with self.db.change() as q:
            session = self.session(q, session_id, open_only=True)
            why = reason_given(reason, "you are sure") if claim in ("on_truck", "not_on_truck") else clean(reason, 500)
            for code in dict.fromkeys(code.strip().upper() for code in codes):
                log = q.one("SELECT * FROM logs WHERE code = ? OR UPPER(tag) = ?", code, code)
                if log is None:
                    raise NotThere(f"Log {code}")
                if claim == "expected" and log["session_id"] not in (None, session_id):
                    raise Conflict(f"{log['code']} belongs to another loading.", "log_loading")
                if claim and log["status"] not in IN_YARD:
                    raise Conflict(f"{log['code']} is not in the yard.", "log_gone")
                q.rows("DELETE FROM claims WHERE session_id = ? AND log_id = ?", session_id, log["id"])
                if claim:
                    q.add("claims", session_id=session_id, log_id=log["id"], claim=claim, reason=why, made_at=now(), made_by=by)
                q.note(by, f"log {(claim or 'claim taken back').replace('_', ' ')}", "session", session_id, reason=why, after={"log": log["code"]})
            self._follow(q, session, by)

    # --- photos of the truck and of the ground ---

    def start_ground_scan(self, by: str, *, session_id: Optional[int] = None, zone_id: Optional[int] = None) -> int:
        """Begin to photograph what lies in a zone: after a loading, or to take stock. An earlier scan no longer counts."""
        with self.db.change() as q:
            if session_id is not None:
                session = self.session(q, session_id, open_only=True)
                zone_id = session["zone_id"]
                if zone_id is None:
                    raise YardError("This truck did not load from one zone.", "no_zone")
            elif zone_id is None:
                raise YardError("Choose the zone.", "zone_needed")
            else:
                self.inventory.zone(q, zone_id)
            return q.insert("scans", kind="ground", session_id=session_id, zone_id=zone_id, started_at=now(), started_by=by)

    def finish_ground_scan(self, scan_id: int, complete: bool, by: str, counted: Optional[int] = None) -> None:
        """Say whether every log left in the zone is in the photos. Only then can a missing one mean that it left.

        ``counted`` is how many logs a person sees lying there. If the photos show fewer, the app has missed one, and
        that one would look as if it had gone.
        """
        if complete and counted is None:
            raise YardError("Count the logs that are left and type the number.", "count_needed")
        if counted is not None and not 0 <= counted <= 5000:
            raise YardError("That count cannot be right.", "count_unlikely")
        with self.db.change() as q:
            scan = self._scan(q, scan_id)
            if scan["kind"] != "ground":
                raise YardError("A truck's photos are never complete: logs inside the load cannot be seen.", "not_ground")
            if complete and counted == 0:
                q.note(by, "zone found empty", "scan", scan_id)
            q.update("scans", scan_id, complete=int(complete), counted=counted, finished_at=now(), finished_by=by)
            q.note(by, "ground scan finished", "scan", scan_id, after={"complete": complete, "counted": counted})
            self._follow_scan(q, scan, by)

    def _scan(self, q: Tables, scan_id: int) -> Row:
        scan = q.one("SELECT * FROM scans WHERE id = ?", scan_id)
        if scan is None:
            raise NotThere("The scan")
        if scan["session_id"] is not None:
            self.session(q, scan["session_id"], open_only=True)
        return scan

    def add_photo(self, scan_id: int, kept: Kept, client_key: str, view: str, by: str) -> int:
        """Take in a photo of a truck or of the ground. It is read in the background."""
        if view not in VIEWS:
            raise YardError("Say where the photo was taken from.", "view_needed")
        with self.db.change() as q:
            known = q.one("SELECT id, scan_id FROM scan_photos WHERE client_key = ?", client_key)
            if known is not None:
                if known["scan_id"] != scan_id:
                    raise Conflict("This photo was sent for another truck.", "key_reused")
                return int(known["id"])
            scan = self._scan(q, scan_id)
            photo_id = self.photos.record(q, kept, by)
            used = q.one("SELECT p.id, p.scan_id, p.state, s.code FROM scan_photos p JOIN scans c ON c.id = p.scan_id LEFT JOIN sessions s ON s.id = c.session_id WHERE p.photo_id = ? AND (p.scan_id = ? OR p.state <> 'removed')", photo_id, scan_id)
            if used and used["scan_id"] != scan_id:
                raise Conflict(f"This photo already belongs to {used['code'] or 'another scan'}.", "photo_used")
            if used and used["state"] != "removed":
                return int(used["id"])
            if used:
                made = int(used["id"])
                q.update("scan_photos", made, state="waiting", problem=None)
                q.note(by, "photo added again", "scan", scan_id, after={"photo": photo_id})
            else:
                made = q.insert("scan_photos", scan_id=scan_id, photo_id=photo_id, client_key=client_key, view=view, state="waiting", added_at=now(), added_by=by)
            self.jobs.put(q, "scan", made, "slow")
            if scan["kind"] == "ground" and scan["finished_at"]:  # one more photo after "finished": ask again
                q.update("scans", scan_id, complete=0, counted=None, finished_at=None, finished_by=None)
        self.jobs.wake()
        return made

    def remove_photo(self, scan_photo_id: int, by: str, reason: Optional[str]) -> None:
        """Leave a photo out, for example one of another truck. It is kept, but no longer counts."""
        with self.db.change() as q:
            row = self._scan_photo(q, scan_photo_id)
            scan = self._scan(q, row["scan_id"])
            q.update("scan_photos", scan_photo_id, state="removed", problem=reason_given(reason, "the photo is left out"))
            q.note(by, "photo left out", "scan", scan["id"], reason=reason, after={"photo": row["photo_id"]})
            self._follow_scan(q, scan, by)

    def read_again(self, scan_photo_id: int) -> None:
        with self.db.change() as q:
            row = self._scan_photo(q, scan_photo_id)
            self._scan(q, row["scan_id"])
            if row["state"] == "failed":
                q.update("scan_photos", scan_photo_id, state="waiting", problem=None)
                self.jobs.put(q, "scan", scan_photo_id, "slow")
        self.jobs.wake()

    @staticmethod
    def _scan_photo(q: Tables, scan_photo_id: int) -> Row:
        row = q.one("SELECT s.*, p.file, p.width, p.height, p.taken_at FROM scan_photos s JOIN photos p ON p.id = s.photo_id WHERE s.id = ?", scan_photo_id)
        if row is None:
            raise NotThere("The photo")
        return row

    def read_photo(self, scan_photo_id: int) -> None:
        """Find the cut faces in a photo and look each one up. Runs in the background."""
        with self.db.read() as q:
            row = self._scan_photo(q, scan_photo_id)
            scan = q.one("SELECT c.*, s.started_at AS loading_began FROM scans c LEFT JOIN sessions s ON s.id = c.session_id WHERE c.id = ?", row["scan_id"]) or {}
            known = q.rows("SELECT f.id, f.data, l.code FROM faces f LEFT JOIN logs l ON l.id = f.log_id WHERE f.scan_photo_id = ? ORDER BY f.id", scan_photo_id)
        if row["state"] != "waiting":
            return
        faces: list[NewFace] = []
        found: dict[str, Any] = {}
        if not known:  # a photo that was left out and is added again has been read before
            faces, found = self._read(row, taken_too_early(row["taken_at"], scan["loading_began"], scan["started_at"]))
        with self._joining:
            ties = self._ties(row["scan_id"], scan_photo_id, [(one["code"], Fingerprint.unpack(one["data"])) for one in known] or [(face.answer.log_id, face.print) for face in faces])
            with self.db.change() as q:
                if self._scan_photo(q, scan_photo_id)["state"] != "waiting":
                    return
                q.update("scan_photos", scan_photo_id, state="read", **found)
                ids = [one["id"] for one in known] or [self._save_face(q, scan_photo_id, face) for face in faces]
                self._join_faces(q, row["scan_id"], dict(zip(ids, ties)))
                self._follow_scan(q, scan, row["added_by"])

    def _read(self, row: Row, old: Optional[PhotoCheck]) -> tuple[list[NewFace], dict[str, Any]]:
        """The cut faces in a photo, and what there is to say about it."""
        path = self.photos.path(row["file"])
        ends = self._find_ends(path, self.inventory.config, self.inventory._detector(), self.photos.root / "rear", f"photo-{row['photo_id']}")
        image = load_image_bgr(path)
        faces = self._one_face_per_log([self._face(closeup(image, disc(x, y, d)), x, y, d) for x, y, d in drop_doubles(ends.circles)])
        checks = [*ends.checks, *([old] if old else [])]
        problem = old.message if old else None
        if not faces:
            problem = next((check.message for check in checks if check.severity == "retake"), "No log ends were found. Tap on them, or take the photo from behind or in front of the logs.")
        return faces, {"counted": len(faces), "too_old": int(old is not None), "problem": problem, "checks": [check.model_dump(mode="json") for check in checks]}

    def _not_read(self, scan_photo_id: int, problem: str) -> None:
        with self.db.change() as q:
            row = q.one("SELECT state FROM scan_photos WHERE id = ?", scan_photo_id)
            if row and row["state"] == "waiting":
                q.update("scan_photos", scan_photo_id, state="failed", problem=problem)

    def _face(self, face: Closeup, x: float, y: float, d: float, outline: Any = ()) -> NewFace:
        answer, print_ = self.inventory.recognise(face)
        return NewFace(round(x, 1), round(y, 1), round(d, 1), list(outline), self.photos.put_picture(face.picture), print_, answer)

    @staticmethod
    def _one_face_per_log(faces: list[NewFace]) -> list[NewFace]:
        """A photo shows a log once, and never both of its ends. When two faces match one log, the weaker is left open."""
        best: dict[str, int] = {}
        for place, face in enumerate(faces):
            code = face.answer.log_id
            if code and (code not in best or face.answer.candidates[0].points > faces[best[code]].answer.candidates[0].points):
                best[code] = place
        return [face if not face.answer.log_id or best[face.answer.log_id] == place else face._replace(answer=face.answer.model_copy(update={
                "state": "review", "log_id": None, "end": None, "reason": f"Another log end in this photo matches {face.answer.log_id} better."}))
                for place, face in enumerate(faces)]

    @staticmethod
    def _save_face(q: Tables, scan_photo_id: int, face: NewFace) -> int:
        answer = face.answer
        log_id = q.value("SELECT id FROM logs WHERE code = ?", answer.log_id) if answer.log_id else None
        return q.insert("faces", scan_photo_id=scan_photo_id, place=f"{face.x:.0f},{face.y:.0f}", outline={"x": face.x, "y": face.y, "d": face.d, "points": face.outline}, picture=face.picture,
                        extractor=EXTRACTOR, spots=len(face.print), data=face.print.pack(), state=answer.state, reason=answer.reason, candidates=[c.model_dump() for c in answer.candidates], log_id=log_id)

    def _ties(self, scan_id: int, scan_photo_id: int, faces: list[tuple[Optional[str], Fingerprint]]) -> list[Optional[int]]:
        """For each face of a photo, the one on another photo of this scan that shows the same cut end, if there is one.

        This takes seconds for a whole photo. So it is done before the change that saves the faces, never within it.
        """
        with self.db.read() as q:
            rows = q.rows("SELECT f.id, f.same_as, f.decision, f.data, l.code FROM faces f JOIN scan_photos p ON p.id = f.scan_photo_id LEFT JOIN logs l ON l.id = f.log_id "
                          "WHERE p.scan_id = ? AND p.id <> ? AND p.state = 'read' ORDER BY f.id", scan_id, scan_photo_id)
        prints = {row["id"]: Fingerprint.unpack(row["data"]) for row in rows}
        others = Gallery(prints.__getitem__)
        others.replace((Enrolled(row["id"], str(row["same_as"] or row["id"]), None), prints[row["id"]]) for row in rows)
        ties: list[Optional[int]] = []
        for code, print_ in faces:
            # Two ends that the wood itself gave a log are tied by that log already, or belong to two logs.
            settled = {str(row["same_as"] or row["id"]) for row in rows if code and row["code"] and (row["code"] == code or row["decision"] == "none")}
            best = next(iter(others.search(print_, leave_out=settled)), None)
            ties.append(best.candidate.fingerprint_id if best and best.candidate.points >= self.inventory.config.timberid.accept_points else None)
        return ties

    @staticmethod
    def _join_faces(q: Tables, scan_id: int, ties: dict[int, Optional[int]]) -> None:
        """Let the faces that show one cut end stand and fall together, so that no log counts twice.

        What a person said about an end holds on every photo of it, and stays that person's word. What the wood showed on
        one photo holds on the others too. Only when the wood now names a log that the person was not shown, they are asked.
        """
        rows = {row["id"]: row for row in q.rows(
            "SELECT f.id, f.scan_photo_id, f.state, f.log_id, l.code, f.same_as, f.candidates, f.decision, f.decided_at, f.decided_by, f.decision_note FROM faces f "
            "JOIN scan_photos p ON p.id = f.scan_photo_id LEFT JOIN logs l ON l.id = f.log_id WHERE p.scan_id = ? AND p.state = 'read' ORDER BY f.id", scan_id)}

        def weight(face: Row) -> int:
            settled = face["decision"] in ("confirmed", "rejected") or (face["decision"] == "left_open" and face["state"] == "accepted")
            return 2 if settled else 1 if face["log_id"] else 0

        for new, old in ties.items():
            if new not in rows or old not in rows:
                continue
            known, other = rows[old], rows[new]
            if weight(other) > weight(known):
                known, other = other, known
            if weight(other) == 2:
                continue  # two answers of people: each stays as it was given
            root, end = known["same_as"] or known["id"], other["same_as"] or other["id"]
            shown = {candidate["log_id"] for candidate in json.loads(known["candidates"])}
            for face in [face for face in rows.values() if end in (face["id"], face["same_as"])]:
                if known["log_id"] and any(one["log_id"] == known["log_id"] and one["scan_photo_id"] == face["scan_photo_id"] and one is not face for one in rows.values()):
                    continue  # that log is another end in the same photo
                told: Row = {"same_as": None if face["id"] == root else root}
                if weight(known) == 2 and face["log_id"] and face["code"] not in (known["code"], *shown):
                    told |= {"state": "review", "log_id": None, "reason": f"Its wood looks like {face['code']}, but {known['decided_by']} gave another answer for this log end on another photo."}
                else:
                    told |= {name: known[name] for name in ("log_id", "decision", "decided_at", "decided_by", "decision_note")}
                    if weight(known) == 1:
                        told |= {"state": "accepted", "reason": f"The same cut face as on another photo, where it was recognised as {known['code']}."}
                q.update("faces", face["id"], **told)
                face.update(told, code=known["code"] if told["log_id"] else None)

    def tap_face(self, scan_photo_id: int, x: float, y: float, by: str) -> int:
        """Add a log end that was not found, from a tap on it."""
        with self.db.read() as q:
            row = self._scan_photo(q, scan_photo_id)
        if row["state"] != "read":
            raise Conflict("This photo has not been read yet.", "still_reading")
        reading, face = self.inventory.look(row["file"], (x, y))
        if face is None or not reading.outline:
            raise YardError("No cut face was found there. Tap in the middle of it.", "no_face")
        cx, cy = np.mean(reading.outline, axis=0)
        new = self._face(face, float(cx), float(cy), face.face_px, reading.outline)
        with self._joining:
            return self._add_face(row, new, by)

    def _add_face(self, row: Row, new: NewFace, by: str) -> int:
        scan_photo_id = row["id"]
        tie = self._ties(row["scan_id"], scan_photo_id, [(new.answer.log_id, new.print)])[0]
        with self.db.change() as q:
            scan = self._scan(q, row["scan_id"])
            for other in q.rows("SELECT outline FROM faces WHERE scan_photo_id = ?", scan_photo_id):
                spot = json.loads(other["outline"])
                if ((spot["x"] - new.x) ** 2 + (spot["y"] - new.y) ** 2) ** 0.5 < 0.45 * max(spot["d"], new.d):
                    raise Conflict("This log end is already marked.", "face_known")
            if new.answer.log_id and q.value("SELECT COUNT(*) FROM faces f JOIN logs l ON l.id = f.log_id WHERE f.scan_photo_id = ? AND l.code = ?", scan_photo_id, new.answer.log_id):
                new = new._replace(answer=new.answer.model_copy(update={"state": "review", "log_id": None, "end": None, "reason": f"Another log end in this photo is already {new.answer.log_id}."}))
            face_id = self._save_face(q, scan_photo_id, new)
            self._join_faces(q, row["scan_id"], {face_id: tie})
            q.note(by, "log end marked by hand", "scan", scan["id"], after={"face": face_id})
            self._follow_scan(q, scan, by)
            return face_id

    def decide(self, face_id: int, decision: str, by: str, *, code: Optional[str] = None, reason: Optional[str] = None) -> None:
        """A person settles a cut end: it is this log, it is not that log, or it stays open. It holds on every photo of that end."""
        with self._joining:  # a photo that is just being read may show this end too
            self._decide(face_id, self._same_end(face_id), decision, by, code, reason)

    def _decide(self, face_id: int, also: list[int], decision: str, by: str, code: Optional[str], reason: Optional[str]) -> None:
        with self.db.change() as q:
            face = q.one("SELECT f.*, p.scan_id FROM faces f JOIN scan_photos p ON p.id = f.scan_photo_id WHERE f.id = ?", face_id)
            if face is None:
                raise NotThere("The log end")
            scan = self._scan(q, face["scan_id"])
            accepted = face["state"] == "accepted" and face["decision"] == "none"
            log_id = None
            if decision == "confirmed":
                log = q.one("SELECT * FROM logs WHERE code = ? OR UPPER(tag) = ?", *[(code or "").strip().upper()] * 2)
                if log is None:
                    raise NotThere(f"Log {code or ''}".strip())
                if log["status"] in ("incomplete", "void"):
                    raise Conflict(f"{log['code']} is not a registered log.", "log_not_registered")
                here = [face_id, *also]
                same_photo = q.value(f"SELECT COUNT(*) FROM faces WHERE scan_photo_id IN (SELECT scan_photo_id FROM faces WHERE id IN ({marks(here)})) AND log_id = ? AND id NOT IN ({marks(here)}) AND decision <> 'rejected'",
                                     *here, log["id"], *here)
                if same_photo:
                    raise Conflict(f"Another log end beside this one is already {log['code']}.", "log_taken")
                points = max((c["points"] for c in json.loads(face["candidates"]) if c["log_id"] == log["code"]), default=0)
                if points < self.inventory.config.timberid.review_points:
                    reason = reason_given(reason, "this is that log although the wood does not show it")
                log_id = log["id"]
            elif decision in ("rejected", "left_open"):
                if accepted or decision == "left_open":
                    reason = reason_given(reason, "the match is refused" if decision == "rejected" else "it stays open")
            else:
                raise YardError("Say what you decide.", "decision_needed")
            before = {"state": face["state"], "decision": face["decision"], "log": q.value("SELECT code FROM logs WHERE id = ?", face["log_id"]) if face["log_id"] else None}
            moment, root = now(), face["same_as"] or face_id
            for one in (face_id, *also):
                q.update("faces", one, same_as=None if one == root else root, decision=decision, log_id=log_id, decided_at=moment, decided_by=by, decision_note=clean(reason, 500))
            q.note(by, f"face {decision.replace('_', ' ')}", "scan", scan["id"], reason=reason, before=before, after={"face": face_id, "log": code} | ({"also": also} if also else {}))
            self._follow_scan(q, scan, by)

    def _same_end(self, face_id: int) -> list[int]:
        """The faces on other photos of this scan that show the same cut end, whichever way each was recognised."""
        with self.db.read() as q:
            face = q.one("SELECT f.id, f.same_as, f.log_id, f.data, f.scan_photo_id, p.scan_id FROM faces f JOIN scan_photos p ON p.id = f.scan_photo_id WHERE f.id = ?", face_id)
            if face is None:
                return []
            root = face["same_as"] or face["id"]
            rows = q.rows("SELECT f.id, COALESCE(f.same_as, f.id) AS root, f.data FROM faces f JOIN scan_photos p ON p.id = f.scan_photo_id WHERE p.scan_id = ? AND p.state = 'read' AND p.id <> ? "
                          "AND (COALESCE(f.same_as, f.id) = ? OR f.log_id = ?) ORDER BY f.id", face["scan_id"], face["scan_photo_id"], root, face["log_id"])
        # A log has two ends. Another photo may show the other one, about which nothing was said.
        mine, enough = Fingerprint.unpack(face["data"]), self.inventory.config.timberid.accept_points
        ends = {root} | {row["root"] for row in rows if row["root"] != root and compare(mine, Fingerprint.unpack(row["data"])).points >= enough}
        return [row["id"] for row in rows if row["root"] in ends]

    # --- weighing the evidence ---

    @staticmethod
    def _seen(rows: list[Row]) -> list[FaceSeen]:
        """Faces as they stand after the decisions of people. A log that only a person named is not recognised by its wood."""
        faces = []
        for row in rows:
            state, log_id, said = row["state"], row["log_id"], {}
            if row["decision"] == "confirmed":
                state = "accepted"
                if Dispatch._named_by_person(row):
                    said = {"said_by": row["decided_by"], "said_why": row["decision_note"]}
            elif row["decision"] == "rejected":
                state, log_id = "unknown", None
            elif row["decision"] == "left_open" and state == "accepted":
                state, log_id = "review", None  # the wood says yes and a person is not sure
            elif state != "accepted":
                log_id = None
            faces.append(FaceSeen(face_id=row["id"], state=state, log_id=log_id, same_as=row["same_as"], **said))
        return faces

    @staticmethod
    def _named_by_person(row: Row) -> bool:
        """A person said which log it is, and the wood alone had not said the same."""
        if row["decision"] != "confirmed":
            return False
        best = json.loads(row["candidates"])[:1]
        return row["state"] != "accepted" or not best or best[0]["log_id"] != row["code"]

    def _faces_of(self, q: Tables, scan_id: int) -> list[Row]:
        return q.rows("SELECT f.id, f.state, f.log_id, f.same_as, f.decision, f.decided_by, f.decision_note, f.candidates, l.code, p.photo_id FROM faces f JOIN scan_photos p ON p.id = f.scan_photo_id "
                      "LEFT JOIN logs l ON l.id = f.log_id WHERE p.scan_id = ? AND p.state = 'read' ORDER BY f.id", scan_id)

    def _ground(self, q: Tables, scan: Optional[Row]) -> Optional[GroundScan]:
        if scan is None:
            return None
        rows = self._faces_of(q, scan["id"])
        # An end somebody called "not one of ours" is settled. Any other end without a log may be one that is missed.
        settled = {row["id"] for row in rows if row["decision"] == "rejected"}
        faces = self._seen(rows)
        photos = q.one("SELECT COALESCE(SUM(CASE WHEN state IN ('waiting', 'failed') THEN 1 ELSE 0 END), 0) AS open, COALESCE(SUM(CASE WHEN state = 'read' THEN too_old ELSE 0 END), 0) AS old FROM scan_photos WHERE scan_id = ?", scan["id"]) or {}
        return GroundScan(seen={face.log_id for face in faces if face.log_id is not None}, unread=len({face.same_as or face.face_id for face in faces if face.log_id is None and face.face_id not in settled}),
                          counted=scan["counted"], old_photos=photos["old"], complete=bool(scan["complete"]) and not photos["open"])

    def evidence(self, q: Tables, session: Row) -> Evidence:
        """Everything known about one truck."""
        truck_scan = q.value("SELECT id FROM scans WHERE session_id = ? AND kind = 'truck'", session["id"])
        faces = self._seen(self._faces_of(q, truck_scan))
        claims = {row["log_id"]: Claim(claim=row["claim"], reason=row["reason"], by=row["made_by"]) for row in q.rows("SELECT * FROM claims WHERE session_id = ?", session["id"])}
        before = {row["log_id"] for row in q.rows("SELECT log_id FROM session_before WHERE session_id = ?", session["id"])}
        scan = q.one("SELECT * FROM scans WHERE session_id = ? AND kind = 'ground' ORDER BY id DESC LIMIT 1", session["id"])
        after = self._ground(q, scan)
        until = (scan["finished_at"] or now()) if scan else now()
        arrived: set[int] = set()
        taken: set[int] = set()
        known: dict[int, str] = {}
        if session["zone_id"] is not None:
            for move in q.rows("SELECT log_id, from_zone_id, to_zone_id FROM movements WHERE at > ? AND at <= ? AND kind IN ('registered', 'moved', 'cancelled', 'returned') AND (from_zone_id = ? OR to_zone_id = ?) ORDER BY id",
                               session["started_at"], until, session["zone_id"], session["zone_id"]):
                came = move["to_zone_id"] == session["zone_id"]
                (arrived if came else taken).add(move["log_id"])
                (taken if came else arrived).discard(move["log_id"])
            if after:
                moments = self._last_known(q, session["zone_id"], until)
                known = {log_id: moments.get(log_id, "") for log_id in (before | arrived) - taken}
        ids = {face.log_id for face in faces if face.log_id is not None} | set(claims) | before | arrived
        logs = {row["id"]: LogFacts(code=row["code"], cft=row["cft"] if row["status"] not in ("incomplete", "void") else None)
                for part in _parts(ids) for row in q.rows(f"SELECT id, code, cft, status FROM logs WHERE id IN ({marks(part)})", *part)}
        counts = {COUNT_NAMES[row["source"]]: row["value"] for row in q.rows("SELECT source, value FROM session_counts WHERE session_id = ?", session["id"])}
        behind = counted_behind([(row["view"], row["counted"]) for row in q.rows("SELECT view, counted FROM scan_photos WHERE scan_id = ? AND state = 'read'", truck_scan)])
        if behind:
            counts["rear photo"] = behind
        return Evidence(logs=logs, faces=faces, claims=claims, zone=session["zone"], before=before, arrived=arrived, taken_away=taken, last_known={log_id: _day(moment) for log_id, moment in known.items() if moment},
                        rivals=self._rivals(q, session, until, known), after=after, seen_later=self._seen_later(q, session, truck_scan, scan), elsewhere=self._elsewhere(q, session["id"], ids), counts=counts)

    @staticmethod
    def _last_known(q: Tables, zone_id: int, until: str) -> dict[int, str]:
        """When each log was last known to lie in a zone: registered there, moved there, or recognised in a photo of it."""
        rows = q.rows("SELECT log_id, MAX(at) AS at FROM movements WHERE to_zone_id = ? AND at <= ? GROUP BY log_id", zone_id, until)
        rows += q.rows("SELECT f.log_id, MAX(p.added_at) AS at FROM faces f JOIN scan_photos p ON p.id = f.scan_photo_id JOIN scans c ON c.id = p.scan_id "
                       "WHERE c.kind = 'ground' AND c.zone_id = ? AND p.state = 'read' AND p.too_old = 0 AND p.added_at <= ? AND f.log_id IS NOT NULL GROUP BY f.log_id", zone_id, until)
        last: dict[int, str] = {}
        for row in rows:
            last[row["log_id"]] = max(row["at"], last.get(row["log_id"], ""))
        return last

    @staticmethod
    def _rivals(q: Tables, session: Row, until: str, known: dict[int, str]) -> dict[int, list[str]]:
        """For each log of the zone, the other trucks loaded since it was last known to lie there. Any of them may have it.

        A truck that named no zone may have been here too. Its loading is over when what it left is photographed, or when
        somebody says so, or when it is released.
        """
        if not known:
            return {}
        others = q.rows("SELECT t.plate, s.started_at, COALESCE((SELECT MAX(c.started_at) FROM scans c WHERE c.session_id = s.id AND c.kind = 'ground'), s.loaded_at, s.ended_at) AS over FROM sessions s JOIN trucks t ON t.id = s.truck_id "
                        "WHERE (s.zone_id = ? OR s.zone_id IS NULL) AND s.id <> ? AND s.status <> 'cancelled' AND s.started_at < ? AND (s.ended_at IS NULL OR s.ended_at > ?) ORDER BY s.id",
                        session["zone_id"], session["id"], until, min(known.values()))
        found = {log_id: [f"{row['plate']} ({_day(row['started_at'])})" for row in others if row["over"] is None or row["over"] > moment] for log_id, moment in known.items()}
        return {log_id: trucks for log_id, trucks in found.items() if trucks}

    @staticmethod
    def _seen_later(q: Tables, session: Row, truck_scan: int, scan: Optional[Row]) -> dict[int, str]:
        """Logs recognised on the ground after this loading, in the photos of another truck's zone or when taking stock."""
        on_truck = {row["log_id"]: row["at"] for row in q.rows("SELECT f.log_id, MAX(p.added_at) AS at FROM faces f JOIN scan_photos p ON p.id = f.scan_photo_id WHERE p.scan_id = ? AND p.state = 'read' AND f.log_id IS NOT NULL GROUP BY f.log_id", truck_scan)}
        on_truck |= {row["log_id"]: max(row["made_at"], on_truck.get(row["log_id"], "")) for row in q.rows("SELECT log_id, made_at FROM claims WHERE session_id = ? AND claim = 'on_truck'", session["id"])}
        later: dict[int, str] = {}
        for row in q.rows("SELECT f.log_id, z.name, MAX(p.added_at) AS at FROM faces f JOIN scan_photos p ON p.id = f.scan_photo_id JOIN scans c ON c.id = p.scan_id JOIN zones z ON z.id = c.zone_id "
                          "WHERE c.kind = 'ground' AND (c.session_id IS NULL OR c.session_id <> ?) AND p.state = 'read' AND p.too_old = 0 AND p.added_at > ? AND f.log_id IS NOT NULL GROUP BY f.log_id, z.name ORDER BY MAX(p.added_at)",
                          session["id"], session["started_at"]):
            loaded = on_truck.get(row["log_id"]) or (scan["started_at"] if scan else None)
            if loaded and row["at"] > loaded:
                later[row["log_id"]] = f"{row['name']} on {_day(row['at'])}"
        return later

    @staticmethod
    def _elsewhere(q: Tables, session_id: int, log_ids: set[int]) -> dict[int, str]:
        """Logs that another truck has too: on its manifest, recognised in its photos, or confirmed by a person."""
        rows = q.rows("SELECT i.log_id, t.plate FROM manifest_items i JOIN manifests m ON m.id = i.manifest_id JOIN sessions s ON s.id = m.session_id JOIN trucks t ON t.id = s.truck_id WHERE i.active = 1 AND s.id <> ?", session_id)
        rows += q.rows("SELECT f.log_id, t.plate FROM faces f JOIN scan_photos p ON p.id = f.scan_photo_id JOIN scans c ON c.id = p.scan_id JOIN sessions s ON s.id = c.session_id JOIN trucks t ON t.id = s.truck_id "
                       "WHERE c.kind = 'truck' AND p.state = 'read' AND s.status IN ('open', 'held') AND s.id <> ? AND f.log_id IS NOT NULL AND f.decision <> 'rejected' AND (f.state = 'accepted' OR f.decision = 'confirmed')", session_id)
        rows += q.rows("SELECT k.log_id, t.plate FROM claims k JOIN sessions s ON s.id = k.session_id JOIN trucks t ON t.id = s.truck_id WHERE k.claim = 'on_truck' AND s.status IN ('open', 'held') AND s.id <> ?", session_id)
        return {row["log_id"]: row["plate"] for row in rows if row["log_id"] in log_ids}

    def _follow_scan(self, q: Tables, scan: Row, by: str) -> None:
        if scan.get("session_id") is not None:
            session = self.session(q, scan["session_id"])
            if session["status"] in OPEN:
                self._follow(q, session, by)
        if scan["kind"] == "ground":  # a log seen here may be one that another truck is thought to have
            for other in q.rows("SELECT DISTINCT s.id FROM faces f JOIN scan_photos p ON p.id = f.scan_photo_id JOIN logs l ON l.id = f.log_id JOIN sessions s ON s.id = l.session_id "
                                "WHERE p.scan_id = ? AND s.status IN ('open', 'held') AND s.id <> ? ORDER BY s.id", scan["id"], scan["session_id"] or 0):
                self._follow(q, self.session(q, other["id"]), by, also=False)

    def _follow(self, q: Tables, session: Row, by: str, also: bool = True) -> Result:
        """Let the status of the logs follow the evidence of this loading, and of the others that hold the same logs."""
        evidence = self.evidence(q, session)
        result = reconcile(evidence)
        wanted: dict[int, tuple[str, str]] = {}
        for line in result.lines:
            claim = evidence.claims.get(line.log_id)
            if line.standing == "verified":
                wanted[line.log_id] = ("verified", "observed")
            elif line.standing == "confirmed":
                wanted[line.log_id] = ("verified", "recorded")
            elif line.standing == "inferred":
                wanted[line.log_id] = ("loaded_inferred", "inferred")
            elif line.kind == "conflict":
                wanted[line.log_id] = ("review", "observed")
            elif claim and claim.claim == "loading_seen":
                wanted[line.log_id] = ("loading_observed", "observed")
            elif claim and claim.claim == "expected":
                wanted[line.log_id] = ("allocated", "recorded")
        held = {row["id"] for row in q.rows("SELECT id FROM logs WHERE session_id = ?", session["id"])}
        shared: set[int] = set()
        for part in _parts(held | set(wanted)):
            for log in q.rows(f"SELECT id, status, session_id, version FROM logs WHERE id IN ({marks(part)}) AND status IN ({marks(IN_YARD)})", *part, *IN_YARD):
                status, basis = wanted.get(log["id"], ("available", "recorded"))
                if log["id"] in evidence.elsewhere or log["id"] not in wanted:
                    shared.add(log["id"])
                if log["status"] != status:
                    q.insert("movements", log_id=log["id"], kind=status, basis=basis, session_id=session["id"], at=now(), by_name=by)
                holder = session["id"] if log["id"] in wanted else None
                if (log["status"], log["session_id"]) != (status, holder):
                    q.update("logs", log["id"], status=status, session_id=holder, version=log["version"] + 1)
        if also:
            # Other trucks with the same logs, and those with a contradiction that may just have been settled.
            others = {row["id"] for row in q.rows("SELECT DISTINCT l.session_id AS id FROM logs l JOIN sessions s ON s.id = l.session_id WHERE l.status = 'review' AND s.status IN ('open', 'held') AND s.id <> ?", session["id"])}
            for part in _parts(shared):
                others |= {row["id"] for row in q.rows(
                    "SELECT DISTINCT s.id FROM sessions s JOIN scans c ON c.session_id = s.id AND c.kind = 'truck' LEFT JOIN scan_photos p ON p.scan_id = c.id LEFT JOIN faces f ON f.scan_photo_id = p.id "
                    f"LEFT JOIN claims k ON k.session_id = s.id WHERE s.id <> ? AND s.status IN ('open', 'held') AND (f.log_id IN ({marks(part)}) OR k.log_id IN ({marks(part)}))", session["id"], *part, *part)}
            for other in sorted(others):
                self._follow(q, self.session(q, other), by, also=False)
        return result

    # --- the end of a loading ---

    def _end(self, q: Tables, session: Row, status: str, by: str, reason: Optional[str]) -> None:
        q.update("sessions", session["id"], status=status, reason=reason, ended_at=now() if status in ("approved", "delivered", "cancelled") else None,
                 ended_by=by if status in ("approved", "delivered", "cancelled") else None, version=session["version"] + 1)
        q.note(by, f"loading {status}", "session", session["id"], reason=reason, before={"status": session["status"]}, after={"status": status})

    def hold(self, session_id: int, by: str, reason: Optional[str]) -> None:
        with self.db.change() as q:
            self._end(q, self.session(q, session_id, open_only=True), "held", by, reason_given(reason, "the truck is held"))

    def resume(self, session_id: int, by: str) -> None:
        with self.db.change() as q:
            self._end(q, self.session(q, session_id, open_only=True), "open", by, None)

    def cancel(self, session_id: int, by: str, reason: Optional[str]) -> None:
        """Give up a loading. Its logs are back in the yard."""
        with self.db.change() as q:
            session = self.session(q, session_id, open_only=True)
            self._end(q, session, "cancelled", by, reason_given(reason, "the loading is cancelled"))
            held = q.rows("UPDATE logs SET status = 'available', session_id = NULL, version = version + 1 WHERE session_id = ? AND status <> 'void' RETURNING id", session_id)
            for log in held:
                q.insert("movements", log_id=log["id"], kind="available", basis="recorded", session_id=session_id, at=now(), by_name=by)
            others = q.rows("SELECT id FROM sessions WHERE status IN ('open', 'held') AND id <> ?", session_id)
            for other in others:  # what this truck had may now be free for another
                self._follow(q, self.session(q, other["id"]), by, also=False)

    @staticmethod
    def _version(session: Row, result: Result) -> str:
        return f"{session['version']}-{result.mark()}"

    def approve(self, session_id: int, by: str, version: str, reason: Optional[str]) -> str:
        """Release the truck: freeze the manifest and take its logs out of stock. Anything unresolved needs a reason.

        ``version`` is the one the person was looking at. Nobody has agreed to what was learnt after that.
        """
        with self.db.change() as q:
            session = self.session(q, session_id, open_only=True)
            waiting = q.value("SELECT COUNT(*) FROM scan_photos p JOIN scans c ON c.id = p.scan_id WHERE c.session_id = ? AND p.state = 'waiting'", session_id)
            if waiting:
                raise Conflict("Photos are still being read. Wait until they are done.", "still_reading")
            result = self._follow(q, session, by)
            if self._version(session, result) != version:
                raise Conflict("This loading changed meanwhile. Look at it again.", "changed_meanwhile")
            lines = result.on_truck()
            if not lines:
                raise YardError("No log is known to be on this truck.", "nothing_loaded")
            if result.problems:
                reason = reason_given(reason, "you approve although questions are open")
            photo_of = {row["id"]: row["photo_id"] for row in self._faces_of(q, q.value("SELECT id FROM scans WHERE session_id = ? AND kind = 'truck'", session_id))}
            moment, items = now(), []
            for line in lines:
                log = self.inventory.log(q, line.log_id)
                ends = {row["log_end"]: EndSize(area_cm=row["area_cm"], tape_cm=row["tape_cm"], narrowest_cm=row["narrowest_cm"], widest_cm=row["widest_cm"])
                        for row in q.rows("SELECT * FROM measurements WHERE log_id = ? AND state = 'accepted'", log["id"])}
                basis = Rule(**json.loads(log["rule"])).basis
                items.append(ManifestLine(
                    log_id=log["id"], end_a_cm=round(ends["A"].diameter(basis), 2) if "A" in ends else None, end_b_cm=round(ends["B"].diameter(basis), 2) if "B" in ends else None,
                    standing=line.standing, evidence=" ".join(line.why), photo_ids=sorted({photo_of[face] for face in line.faces if face in photo_of}),  # type: ignore[arg-type]
                    **{name: log[name] for name in ("code", "species", "tag", "diameter_cm", "girth_cm", "length_m", "icbm", "cft", "formula", "factor")}))
            rule = self.inventory.rule
            revision = (q.value("SELECT MAX(revision) FROM manifests WHERE session_id = ?", session_id) or 0) + 1
            manifest = Manifest(number=f"DM-{q.next_number('manifest'):05d}", revision=revision, session=session["code"], truck=session["plate"], party=session["party"], zone=session["zone"], started_at=session["started_at"],
                                approved_at=moment, operator=session["started_by"], supervisor=by, reason=reason, rule=rule.words(), rule_confirmed=rule.confirmed, lines=items, totals=result.totals,
                                problems=result.problems, open_faces=len(result.open_faces), weighed=result)
            manifest_id = q.insert("manifests", number=manifest.number, session_id=session_id, revision=revision, state="issued", body=manifest.model_dump(mode="json"), issued_at=moment, issued_by=by, reason=reason)
            for item in items:
                q.add("manifest_items", manifest_id=manifest_id, log_id=item.log_id, standing=item.standing, active=1)
                q.rows("UPDATE logs SET status = 'dispatched', session_id = ?, version = version + 1 WHERE id = ?", session_id, item.log_id)
                q.insert("movements", log_id=item.log_id, kind="dispatched", basis="inferred" if item.standing == "inferred" else "observed" if item.standing == "verified" else "recorded", session_id=session_id, at=moment, by_name=by, note=manifest.number)
            for log in q.rows("UPDATE logs SET status = 'available', session_id = NULL, version = version + 1 WHERE session_id = ? AND status NOT IN ('dispatched', 'void') RETURNING id", session_id):
                q.insert("movements", log_id=log["id"], kind="available", basis="recorded", session_id=session_id, at=moment, by_name=by, note="Not on the manifest")
            self._end(q, session, "approved", by, reason)
            return manifest.number

    def reopen(self, session_id: int, by: str, reason: Optional[str]) -> None:
        """Take an approval back. The manifest is kept as void, and its logs are stock again until the next approval."""
        with self.db.change() as q:
            session = self.session(q, session_id)
            if session["status"] not in ("approved", "delivered"):
                raise Conflict("Only an approved loading can be reopened.", "not_approved")
            if q.value(f"SELECT COUNT(*) FROM sessions WHERE truck_id = ? AND status IN ({marks(OPEN)})", session["truck_id"], *OPEN):
                raise Conflict(f"{session['plate']} is being loaded again. Finish that first.", "truck_busy")
            why = reason_given(reason, "the approval is taken back")
            manifest = q.value("SELECT id FROM manifests WHERE session_id = ? AND state = 'issued'", session_id)
            q.update("manifests", manifest, state="void", voided_at=now(), voided_by=by, void_reason=why)
            q.rows("UPDATE manifest_items SET active = 0 WHERE manifest_id = ?", manifest)
            for log in q.rows("UPDATE logs SET status = 'available', version = version + 1 WHERE id IN (SELECT log_id FROM manifest_items WHERE manifest_id = ?) RETURNING id", manifest):
                q.insert("movements", log_id=log["id"], kind="returned", basis="recorded", session_id=session_id, at=now(), by_name=by, note=why)
            self._end(q, session, "open", by, why)
            self._follow(q, self.session(q, session_id), by)

    def deliver(self, session_id: int, by: str, note: Optional[str] = None) -> None:
        with self.db.change() as q:
            session = self.session(q, session_id)
            if session["status"] == "delivered":
                return
            if session["status"] != "approved":
                raise Conflict("Only an approved loading can be delivered.", "not_approved")
            for log in q.rows("UPDATE logs SET status = 'delivered', version = version + 1 WHERE session_id = ? AND status = 'dispatched' RETURNING id", session_id):
                q.insert("movements", log_id=log["id"], kind="delivered", basis="recorded", session_id=session_id, at=now(), by_name=by)
            self._end(q, session, "delivered", by, clean(note, 500))

    # --- looking ---

    def manifest(self, session_id: int, number: Optional[str] = None) -> Manifest:
        with self.db.read() as q:
            body = q.value("SELECT body FROM manifests WHERE number = ? AND session_id = ?", number, session_id) if number else q.value("SELECT body FROM manifests WHERE session_id = ? AND state = 'issued'", session_id)
        if body is None:
            raise NotThere("The manifest")
        return Manifest.model_validate_json(body)

    def _face_view(self, row: Row) -> FaceView:
        spot, decided = json.loads(row["outline"]), row["decision"]
        name = {"confirmed": "Confirmed by a person", "rejected": "Not matched, checked by a person", "left_open": "Left open by a person"}.get(decided) or STATE_NAMES[row["state"]]
        return FaceView(id=row["id"], x=spot["x"], y=spot["y"], d=spot["d"], outline=spot["points"], picture=self.inventory.picture_url(row["picture"]) or "", state=row["state"], name=name, reason=row["reason"],
                        log_id=row["log_id"], code=row["code"], same_as=row["same_as"], decision=decided, by_person=self._named_by_person(row), decided_by=row["decided_by"], note=row["decision_note"])

    _FACES = "SELECT f.id, f.scan_photo_id, f.outline, f.picture, f.state, f.reason, f.log_id, f.same_as, f.decision, f.decided_by, f.decision_note, f.candidates, l.code FROM faces f LEFT JOIN logs l ON l.id = f.log_id"

    def scan_view(self, q: Tables, scan: Row) -> Scan:
        photos = q.rows("SELECT s.*, p.width, p.height FROM scan_photos s JOIN photos p ON p.id = s.photo_id WHERE s.scan_id = ? ORDER BY s.id", scan["id"])
        faces: dict[int, list[FaceView]] = {}
        for row in q.rows(f"{self._FACES} JOIN scan_photos p ON p.id = f.scan_photo_id WHERE p.scan_id = ? ORDER BY f.id", scan["id"]):
            faces.setdefault(row["scan_photo_id"], []).append(self._face_view(row))
        return Scan(id=scan["id"], kind=scan["kind"], complete=bool(scan["complete"]), counted=scan["counted"], started_at=scan["started_at"], finished_at=scan["finished_at"], session_id=scan["session_id"],
                    zone=q.value("SELECT name FROM zones WHERE id = ?", scan["zone_id"]) if scan["zone_id"] else None, photos=[self._photo_view(row, faces.get(row["id"], [])) for row in photos])

    @staticmethod
    def _photo_view(row: Row, faces: list[FaceView]) -> ScanPhoto:
        return ScanPhoto(id=row["id"], photo_id=row["photo_id"], view=row["view"], state=row["state"], counted=row["counted"], problem=row["problem"], checks=json.loads(row["checks"] or "[]"),
                         width=row["width"], height=row["height"], at=row["added_at"], by=row["added_by"], faces=faces)

    def scan(self, scan_id: int) -> Scan:
        """A scan. One of a zone also says how what was seen differs from what is recorded there."""
        with self.db.read() as q:
            row = q.one("SELECT * FROM scans WHERE id = ?", scan_id)
            if row is None:
                raise NotThere("The scan")
            view = self.scan_view(q, row)
            if row["kind"] == "ground":
                recorded = {log["id"] for log in q.rows(f"SELECT id FROM logs WHERE zone_id = ? AND status IN ({marks(IN_YARD)})", row["zone_id"], *IN_YARD)}
                ground = self._ground(q, row) or GroundScan()
                lines = self.inventory.lines(q, recorded | ground.seen)
                view.not_seen = [lines[log_id] for log_id in sorted(recorded - ground.seen)]
                strays = [lines[log_id] for log_id in sorted(ground.seen - recorded)]
                view.gone = [log for log in strays if log.status in GONE]
                view.not_recorded = [log for log in strays if log.status not in GONE]
                view.doubt = count_doubt(view.zone, ground, recorded) if ground.complete else None
            return view

    def view(self, session_id: int) -> SessionView:
        """A loading with all its evidence, weighed anew."""
        with self.db.read() as q:
            session = self.session(q, session_id)
            evidence = self.evidence(q, session)
            result = reconcile(evidence)
            truck = q.one("SELECT * FROM scans WHERE session_id = ? AND kind = 'truck'", session_id) or {}
            ground = q.one("SELECT * FROM scans WHERE session_id = ? AND kind = 'ground' ORDER BY id DESC LIMIT 1", session_id)
            scans = [truck["id"], *([ground["id"]] if ground else [])]
            history = [Happening(at=r["at"], by=r["by_name"], what=r["action"], reason=r["reason"], before=json.loads(r["before"] or "null"), after=json.loads(r["after"] or "null")) for r in q.rows(
                f"SELECT * FROM audit WHERE (subject = 'session' AND subject_id = ?) OR (subject = 'scan' AND subject_id IN (SELECT id FROM scans WHERE session_id = ?)) ORDER BY id DESC LIMIT 200", session_id, session_id)]
            manifest = q.one("SELECT number, body FROM manifests WHERE session_id = ? AND state = 'issued'", session_id)
            if manifest:  # what was approved does not change any more, whatever is learnt later
                result = Manifest.model_validate_json(manifest["body"]).weighed
            return SessionView(
                **self._session_line(session, len(result.on_truck()), result.totals.confirmed_cft + result.totals.provisional_cft), note=session["note"], reason=session["reason"], loaded_at=session["loaded_at"], ended_by=session["ended_by"],
                version=self._version(session, result), before=len(evidence.before), reading=q.value(f"SELECT COUNT(*) FROM scan_photos WHERE scan_id IN ({marks(scans)}) AND state = 'waiting'", *scans),
                truck_scan=self.scan_view(q, truck), ground_scan=self.scan_view(q, ground) if ground else None, result=result, manifest=manifest["number"] if manifest else None, history=history,
                counts={row["source"]: row["value"] for row in q.rows("SELECT source, value FROM session_counts WHERE session_id = ?", session_id)})

    @staticmethod
    def _session_line(row: Row, logs: int, cft: float) -> dict[str, Any]:
        return {name: row[name] for name in ("id", "code", "status", "party", "zone_id", "zone", "started_at", "started_by", "ended_at")} | {"truck": row["plate"], "logs": logs, "cft": cft}

    def find(self, *, statuses: Iterable[str] = OPEN, limit: int = 50, offset: int = 0) -> list[SessionLine]:
        """Loadings, newest first."""
        wanted = list(statuses)
        with self.db.read() as q:
            rows = q.rows("SELECT s.*, t.plate, z.name AS zone, (SELECT COUNT(*) FROM logs l WHERE l.session_id = s.id AND l.status IN ('verified', 'loaded_inferred', 'dispatched', 'delivered')) AS logs, "
                          "(SELECT COALESCE(SUM(l.cft), 0) FROM logs l WHERE l.session_id = s.id AND l.status IN ('verified', 'loaded_inferred', 'dispatched', 'delivered')) AS cft "
                          f"FROM sessions s JOIN trucks t ON t.id = s.truck_id LEFT JOIN zones z ON z.id = s.zone_id WHERE s.status IN ({marks(wanted)}) ORDER BY s.id DESC LIMIT ? OFFSET ?", *wanted, limit, offset)
        return [SessionLine(**self._session_line(row, row["logs"], row["cft"])) for row in rows]

    def review(self, face_id: int) -> FaceReview:
        """A face beside the logs it could be, with the points that match, for a person to decide."""
        with self.db.read() as q:
            row = q.one(f"{self._FACES} WHERE f.id = ?", face_id)
            if row is None:
                raise NotThere("The log end")
            photo = q.one("SELECT s.*, p.width, p.height, c.session_id, c.kind FROM scan_photos s JOIN photos p ON p.id = s.photo_id JOIN scans c ON c.id = s.scan_id WHERE s.id = ?", row["scan_photo_id"]) or {}
            print_ = Fingerprint.unpack(q.value("SELECT data FROM faces WHERE id = ?", face_id))
            beside = []
            for candidate in map(Candidate.model_validate, json.loads(row["candidates"])):
                enrolled = q.one("SELECT f.data, f.picture, f.log_id FROM fingerprints f JOIN logs l ON l.id = f.log_id WHERE f.id = ? AND l.status <> 'void'", candidate.fingerprint_id)
                if enrolled:
                    beside.append((candidate, enrolled, self.inventory.lines(q, [enrolled["log_id"]])[enrolled["log_id"]]))
        views = []
        for candidate, enrolled, line in beside:
            match = compare(print_, Fingerprint.unpack(enrolled["data"]))
            views.append(CandidateView(log=line, end=candidate.end, points=match.points, spread=match.spread, picture=self.inventory.picture_url(enrolled["picture"]) or "", pairs=list(match.pairs)))
        limits = self.inventory.config.timberid
        return FaceReview(face=self._face_view(row), photo=self._photo_view(photo, []), also=len(self._same_end(face_id)), session_id=photo["session_id"], ground_scan=photo["scan_id"] if photo["kind"] == "ground" else None,
                          candidates=sorted(views, key=lambda v: -v.points), accept_points=limits.accept_points, review_points=limits.review_points)


def _day(moment: str) -> str:
    return local_time(moment)[:10]


def _parts(ids: Iterable[int], size: int = 400) -> list[list[int]]:
    """Ids in portions a database takes in one statement."""
    ordered = sorted(ids)
    return [ordered[start : start + size] for start in range(0, len(ordered), size)]


__all__ = ["FACE_NAMES", "Dispatch", "plate_of"]
