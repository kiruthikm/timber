"""What went on a truck, worked out from everything that was seen. Rules only: no photos and no database.

Three kinds of knowledge are kept apart, and never added up without saying so:

* **verified**: the wood of the log was recognised in a photo of this truck.
* **confirmed**: a person said so, for the log or for one cut face in a photo, and why.
* **inferred**: nobody saw it on the truck. It was known to lie in a zone, no other truck was loaded since then, and a
  complete scan of that zone after loading, in which every log could be read and which shows as many as somebody
  counted there, no longer has it.

A log hidden inside the load can only ever be inferred or confirmed. A log that could not be read on the ground is no
proof that another one left. When any of several trucks may have taken a log, it is not given to the last one.
"""

from __future__ import annotations

import hashlib
import json
from typing import Literal, Optional

from pydantic import BaseModel, Field

Standing = Literal["verified", "confirmed", "inferred", "unresolved"]
Kind = Literal["verified", "unexpected", "confirmed", "inferred", "conflict", "insufficient", "missing"]
KIND_NAMES: dict[str, str] = {
    "verified": "Directly verified",
    "unexpected": "Unexpected registered log",
    "confirmed": "Manually confirmed",
    "inferred": "Inferred from the ground",
    "conflict": "Contradicting evidence",
    "insufficient": "Insufficient evidence",
    "missing": "Expected but not observed",
}
FACE_NAMES: dict[str, str] = {
    "unknown": "Unknown log",
    "ambiguous": "Ambiguous match",
    "review": "Manual review required",
    "insufficient": "Insufficient evidence",
    "low_quality": "Photo not good enough",
}


class LogFacts(BaseModel):
    code: str
    cft: Optional[float] = None  # None: the log is not registered, or no longer


class FaceSeen(BaseModel):
    """A cut face in a photo of the truck."""

    face_id: int
    state: str  # TimberID's answer, or "accepted" once a person has settled it
    log_id: Optional[int] = None
    same_as: Optional[int] = None  # the same unknown log on an earlier photo
    said_by: Optional[str] = None  # the person who named the log, when the wood alone did not
    said_why: Optional[str] = None


class Claim(BaseModel):
    claim: Literal["expected", "loading_seen", "on_truck", "not_on_truck"]
    reason: Optional[str] = None
    by: str = ""


class GroundScan(BaseModel):
    """What was still lying in the zone after loading."""

    seen: set[int] = Field(default_factory=set)
    unread: int = 0  # cut ends that could not be tied to a log
    counted: Optional[int] = None  # logs a person counted there, because the app may miss one in a photo
    old_photos: int = 0  # taken before loading began, so they do not show what it left
    complete: bool = False  # somebody said that every log left in the zone is in the photos


class Evidence(BaseModel):
    logs: dict[int, LogFacts] = Field(default_factory=dict)
    faces: list[FaceSeen] = Field(default_factory=list)
    claims: dict[int, Claim] = Field(default_factory=dict)
    zone: Optional[str] = None  # the zone this truck loaded from; None when it loaded from anywhere
    before: set[int] = Field(default_factory=set)  # logs recorded in the zone when loading began
    arrived: set[int] = Field(default_factory=set)  # brought into the zone since
    taken_away: set[int] = Field(default_factory=set)  # moved to another zone or cancelled since
    last_known: dict[int, str] = Field(default_factory=dict)  # the day a log was last known to lie in the zone
    rivals: dict[int, list[str]] = Field(default_factory=dict)  # other trucks loaded since then, which may have it too
    after: Optional[GroundScan] = None
    seen_later: dict[int, str] = Field(default_factory=dict)  # where and when a log was seen on the ground after this loading
    elsewhere: dict[int, str] = Field(default_factory=dict)  # logs that other loadings say they have
    counts: dict[str, int] = Field(default_factory=dict)  # "rear photo", "video" and so on


class Line(BaseModel):
    """What is known about one registered log."""

    log_id: int
    code: str
    cft: Optional[float]
    standing: Standing
    kind: Kind
    name: str
    why: list[str]
    faces: list[int] = Field(default_factory=list)


class OpenFace(BaseModel):
    """A cut face on the truck that is not tied to a log."""

    face_id: int
    kind: str
    name: str
    also: list[int] = Field(default_factory=list)  # the same log on other photos


class Problem(BaseModel):
    """Something the supervisor must see, and explain when approving all the same."""

    code: str
    text: str


class Totals(BaseModel):
    verified_logs: int = 0
    confirmed_logs: int = 0
    inferred_logs: int = 0
    unresolved_logs: int = 0  # registered logs that may or may not be on the truck
    open_faces: int = 0
    confirmed_cft: float = 0.0  # recognised by the wood, or confirmed by a person
    provisional_cft: float = 0.0  # inferred only
    repeat_sightings: int = 0


class Result(BaseModel):
    lines: list[Line]
    open_faces: list[OpenFace]
    problems: list[Problem]
    totals: Totals
    zone: Optional[str] = None
    counts: dict[str, int] = Field(default_factory=dict)

    def on_truck(self) -> list[Line]:
        return [line for line in self.lines if line.standing != "unresolved"]

    def mark(self) -> str:
        """Stands for what a person releases: the logs, how each is known, their volumes and the open questions."""
        shown = [[(line.log_id, line.standing, line.cft) for line in self.on_truck()], [problem.text for problem in self.problems]]
        return hashlib.sha256(json.dumps(shown).encode()).hexdigest()[:12]


def _many(count: int, one: str, more: str) -> str:
    return f"{count} {one if count == 1 else more}"


def _codes(lines: list[Line], most: int = 6) -> str:
    names = [line.code for line in lines]
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


def _trucks(names: list[str], most: int = 3) -> str:
    shown = names[:most] + ([f"{len(names) - most} more"] if len(names) > most else [])
    return " and ".join([", ".join(shown[:-1]), shown[-1]] if len(shown) > 1 else shown)


def count_doubt(zone: Optional[str], after: GroundScan, recorded: set[int]) -> Optional[str]:
    """Why the photos of the ground may have missed a log, although somebody said that all are in them.

    Only logs recorded in the zone are compared with the count. Another one in the photos may lie in the background,
    and must not stand in for one that was missed.
    """
    if after.counted is None:
        return f"Nobody counted the logs left in {zone}."
    shown, others = len(after.seen & recorded) + after.unread, len(after.seen - recorded)
    if after.counted == shown or (after.unread and after.counted < shown):  # both ends of an unread log may be seen
        return None
    return f"Somebody counted {_many(after.counted, 'log', 'logs')} left in {zone}, but the photos show {shown}{f', and {others} not recorded there' if others else ''}."


def _ground_doubts(e: Evidence, recorded: set[int]) -> list[Problem]:
    """Why a log that is missing on the ground need not have left at all."""
    if e.after is None:
        return []
    found: list[Problem] = []
    count = count_doubt(e.zone, e.after, recorded)
    if not e.after.complete:
        found.append(Problem(code="ground_scan_incomplete", text=f"The scan of {e.zone} after loading is not marked as complete."))
    elif count:
        found.append(Problem(code="ground_count", text=count))
    if e.after.old_photos:
        found.append(Problem(code="ground_photo_old", text=f"{_many(e.after.old_photos, 'photo', 'photos')} of {e.zone} {'was' if e.after.old_photos == 1 else 'were'} taken before loading began, and cannot show what it left."))
    if e.after.unread:
        found.append(Problem(code="ground_unread", text=f"{_many(e.after.unread, 'log end', 'log ends')} left in {e.zone} could not be recognised, and may be any log that is missing."))
    return found


def reconcile(e: Evidence) -> Result:
    """Weigh the evidence of one truck."""
    seen: dict[int, list[int]] = {}
    by_wood: set[int] = set()  # recognised in at least one photo without anybody's help
    said: dict[int, list[str]] = {}
    for face in e.faces:
        if face.state == "accepted" and face.log_id is not None:
            seen.setdefault(face.log_id, []).append(face.face_id)
            if face.said_by is None:
                by_wood.add(face.log_id)
            else:
                said.setdefault(face.log_id, []).append(f"{face.said_by} named it in a photo{f': {face.said_why}' if face.said_why else ''}")
    claimed = {log_id: claim for log_id, claim in e.claims.items() if claim.claim == "on_truck"}
    denied = {log_id for log_id, claim in e.claims.items() if claim.claim == "not_on_truck"}
    watched = {log_id for log_id, claim in e.claims.items() if claim.claim == "loading_seen"}
    expected = {log_id for log_id, claim in e.claims.items() if claim.claim != "not_on_truck"}
    on_ground = e.after.seen if e.after else set()
    in_zone = (e.before | e.arrived) - e.taken_away
    lines: list[Line] = []

    def add(log_id: int, standing: Standing, kind: Kind, *why: str) -> None:
        facts = e.logs[log_id]
        lines.append(Line(log_id=log_id, code=facts.code, cft=facts.cft, standing=standing, kind=kind, name=KIND_NAMES[kind], why=list(why), faces=seen.get(log_id, [])))

    # 1. Logs somebody or something puts on the truck.
    for log_id in sorted(set(seen) | set(claimed)):
        photos = _many(len(seen.get(log_id, [])), "sighting on the truck", "sightings on the truck")
        against = []
        if e.logs[log_id].cft is None:
            against.append("It has no volume: its registration was never finished, or was cancelled.")
        if log_id in e.elsewhere:
            against.append(f"It is also on {e.elsewhere[log_id]}.")
        if log_id in on_ground:
            against.append("It was also seen on the ground after loading.")
        elif log_id in e.seen_later:
            against.append(f"It was seen lying in {e.seen_later[log_id]}, later than on this truck.")
        if log_id in denied:
            against.append(f"{e.claims[log_id].by or 'Somebody'} said it is not on this truck: {e.claims[log_id].reason}")
        if against:
            add(log_id, "unresolved", "conflict", *([photos] if log_id in seen else []), *against)
        else:
            stranger = bool(e.zone) and log_id not in in_zone
            standing: Standing = "verified" if log_id in by_wood else "confirmed"
            why = [f"Recognised by its wood, {photos}."] if log_id in by_wood else said.get(log_id, [])
            if log_id in claimed:
                why = [*why, f"{claimed[log_id].by or 'Somebody'} confirmed it: {claimed[log_id].reason}"]
            add(log_id, standing, "unexpected" if stranger else standing, *why, *([f"It was not recorded in {e.zone}."] if stranger else []))

    # 2. Logs that are gone from the zone, though nobody saw them on the truck.
    settled = {line.log_id for line in lines} | denied
    gone = in_zone - on_ground - set(e.seen_later) - set(e.elsewhere) - settled if e.zone and e.after else set()
    ground = _ground_doubts(e, in_zone)
    for log_id in sorted(gone):
        watched_text = ["Somebody saw it being loaded."] if log_id in watched else []
        doubts = [problem.text for problem in ground]
        if rivals := e.rivals.get(log_id, []):
            doubts.append(f"{_trucks(rivals)} {'was' if len(rivals) == 1 else 'were'} loaded after it was last known to lie in {e.zone}, so it may be there.")
        if e.logs[log_id].cft is None:
            add(log_id, "unresolved", "insufficient", f"It is gone from {e.zone}, but it is not a registered log.")
        elif doubts:
            add(log_id, "unresolved", "insufficient", f"It was not seen again in {e.zone}.", *watched_text, *doubts)
        else:
            known = f"on {e.last_known[log_id]}" if log_id in e.last_known else "before"
            add(log_id, "inferred", "inferred", f"It was known to lie in {e.zone} {known} and is gone from it. No other truck was loaded there since.", *watched_text)

    # 3. Logs that were meant for this truck and have not turned up.
    settled |= {line.log_id for line in lines}
    for log_id in sorted(expected - settled):
        if log_id in e.elsewhere:
            add(log_id, "unresolved", "missing", f"It is on {e.elsewhere[log_id]}.")
        elif log_id in on_ground or log_id in e.seen_later:
            add(log_id, "unresolved", "missing", "It is still on the ground.")
        elif log_id in watched:
            add(log_id, "unresolved", "insufficient", "Somebody saw it being loaded, but it was not recognised on the truck.")
        else:
            add(log_id, "unresolved", "missing", "It was set aside for this truck but not seen on it.")

    # 4. Cut faces on the truck that belong to no log. The same one on several photos counts once.
    groups: dict[int, list[FaceSeen]] = {}
    for face in e.faces:
        if face.state != "accepted" or face.log_id is None:
            groups.setdefault(face.same_as or face.face_id, []).append(face)
    order = ["ambiguous", "review", "unknown", "insufficient", "low_quality"]
    open_faces = []
    for group in groups.values():
        first = min(group, key=lambda face: order.index(face.state) if face.state in order else 9)
        open_faces.append(OpenFace(face_id=first.face_id, kind=first.state, name=FACE_NAMES.get(first.state, first.state), also=[f.face_id for f in group if f is not first]))

    verified, confirmed, inferred, unresolved = ([line for line in lines if line.standing == name] for name in ("verified", "confirmed", "inferred", "unresolved"))
    totals = Totals(
        verified_logs=len(verified), confirmed_logs=len(confirmed), inferred_logs=len(inferred), unresolved_logs=len(unresolved), open_faces=len(open_faces),
        confirmed_cft=sum(line.cft or 0.0 for line in verified + confirmed), provisional_cft=sum(line.cft or 0.0 for line in inferred),
        repeat_sightings=sum(len(line.faces) - 1 for line in lines if line.faces) + sum(len(face.also) for face in open_faces),
    )
    return Result(lines=lines, open_faces=open_faces, totals=totals, zone=e.zone, counts=e.counts, problems=_problems(e, lines, open_faces, totals, ground))


def _problems(e: Evidence, lines: list[Line], open_faces: list[OpenFace], totals: Totals, ground: list[Problem]) -> list[Problem]:
    found: list[Problem] = []

    def add(code: str, text: str) -> None:
        found.append(Problem(code=code, text=text))

    def of(kind: Kind) -> list[Line]:
        return [line for line in lines if line.kind == kind]

    if not e.faces:
        add("no_truck_photos", "No log was photographed on the truck, so nothing on it was verified.")
    if conflicts := of("conflict"):
        add("conflict", f"The evidence contradicts itself for {_codes(conflicts)}.")
    if unsure := of("insufficient"):
        add("insufficient", f"{_many(len(unsure), 'log', 'logs')} may be on the truck, but this cannot be shown: {_codes(unsure)}.")
    if missing := of("missing"):
        add("missing", f"Expected but not seen: {_codes(missing)}.")
    if strangers := of("unexpected"):
        add("unexpected", f"On the truck, but not recorded in {e.zone}: {_codes(strangers)}.")
    for kind, text in (("unknown", "not registered, or not recognised"), ("ambiguous", "like more than one log"), ("review", "waiting for a person to look"),
                       ("insufficient", "showing too little wood"), ("low_quality", "too small, dark or blurred")):
        if count := sum(face.kind == kind for face in open_faces):
            add(f"faces_{kind}", f"{_many(count, 'cut face', 'cut faces')} on the truck: {text}.")
    if e.zone is None:
        add("no_zone", "The truck did not load from one zone, so logs hidden inside the load cannot be known.")
    elif e.after is None:
        add("no_ground_scan", f"{e.zone} was not scanned after loading, so logs hidden inside the load cannot be known.")
    else:
        found += ground
        if rivals := sorted({truck for line in unsure for truck in e.rivals.get(line.log_id, [])}):
            add("zone_shared", f"{_trucks(rivals)} {'was' if len(rivals) == 1 else 'were'} loaded after some of the missing logs were last known to lie in {e.zone}.")
    accounted = totals.verified_logs + totals.confirmed_logs + totals.inferred_logs
    for source, count in e.counts.items():
        if count > accounted:
            add("count_higher", f"The {source} shows {count} logs, but only {accounted} are accounted for.")
        elif source != "rear photo" and count < accounted:
            add("count_lower", f"The {source} shows {count} logs, but {accounted} are accounted for.")
    if totals.inferred_logs:
        add("inferred", f"{_many(totals.inferred_logs, 'log', 'logs')} with {totals.provisional_cft:.2f} CFT {'was' if totals.inferred_logs == 1 else 'were'} not seen on the truck, only missed on the ground.")
    return found
