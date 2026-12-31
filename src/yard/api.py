"""The yard's web addresses, all under ``/yard``.

Requests that create something carry a ``client_key`` made by the phone, so sending one again after a lost connection
changes nothing. Photos are answered at once and worked on in the background; the screen asks again until their state
is no longer ``waiting``. Every refusal is ``{"detail": words for the person, "code": word for the screen}``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Literal, Optional

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field, StringConstraints, ValidationError

from src.export_xlsx import XLSX_MEDIA_TYPE
from src.photo_quality import PhotoCheck
from src.yard.app import Yard
from src.yard.commercial import BASIS_NAMES
from src.yard.errors import NotThere, YardError
from src.yard.inventory import IN_YARD, LENGTH_RANGE_M, SORTS
from src.yard.photos import Kept
from src.yard.reconcile import KIND_NAMES
from src.yard.reports import Activity, Task, manifest_report, manifest_tally, manifest_xlsx, to_csv, to_xlsx
from src.yard.study import Conditions, StudySummary, Truth
from src.yard.views import STATUS_NAMES, FaceReview, LogLine, LogPage, LogView, Manifest, Scan, SessionLine, SessionView, StatusCount, Zone

Key = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{8,64}$")]
End = Literal["A", "B"]
Text = Annotated[str, StringConstraints(max_length=500)]
Point = tuple[float, float]
Status = Literal["incomplete", "available", "allocated", "loading_observed", "loaded_inferred", "verified", "review", "dispatched", "delivered", "void"]
SessionStatus = Literal["open", "held", "approved", "delivered", "cancelled"]
PHOTO_ENDS = ("/photo", "/photos", "/identify", "/views", "/sides")  # addresses that take a photo; see the upload limit in src/api.py


class NewLog(BaseModel):
    client_key: Key
    zone_id: Optional[int] = None
    species: Optional[Text] = None
    length_m: Optional[float] = None


class Draft(BaseModel):
    """What is known of a log so far."""

    length_m: Optional[float] = None
    species: Optional[Text] = None
    zone_id: Optional[int] = None
    tag: Optional[Text] = None
    note: Optional[Text] = None


class Register(Draft):
    twin_reason: Optional[Text] = Field(default=None, description="Why this is not the log it looks like.")
    ends_reason: Optional[Text] = Field(default=None, description="Why two ends of very different size belong to one log.")


class ChangeLog(Draft):
    version: int = Field(description="The version of the log that was shown.")
    reason: Optional[Text] = None


class Outline(BaseModel):
    client_key: Key
    tap: Optional[Point] = Field(default=None, description="A point on the cut face, in photo pixels.")
    drawn: Optional[list[Point]] = Field(default=None, max_length=400, description="An outline made by hand, point by point.")
    same_log: bool = Field(default=False, description="It is this log although its wood looks different. Needs a reason.")
    reason: Optional[Text] = None


class Tape(BaseModel):
    client_key: Key
    girth_cm: float
    reason: Text


class Reason(BaseModel):
    reason: Optional[Text] = None
    same_as: Optional[Text] = Field(default=None, description="The log it is the same as.")


class TakeStock(BaseModel):
    zone_id: int


class Move(BaseModel):
    log_ids: list[int] = Field(min_length=1, max_length=500)
    zone_id: int


class NewZone(BaseModel):
    name: Text


class NewSession(BaseModel):
    client_key: Key
    truck: Text
    zone_id: Optional[int] = Field(default=None, description="The zone it loads from. Only with one can hidden logs be inferred.")
    party: Optional[Text] = None
    note: Optional[Text] = None


class ChangeSession(BaseModel):
    party: Optional[Text] = None
    note: Optional[Text] = None
    loaded: Optional[bool] = None
    video_count: Optional[int] = None
    hand_count: Optional[int] = None


class Claims(BaseModel):
    logs: list[Text] = Field(min_length=1, max_length=500, description="Log numbers or tags.")
    claim: Optional[Literal["expected", "loading_seen", "on_truck", "not_on_truck"]] = Field(description="null takes it back.")
    reason: Optional[Text] = None


class Finish(BaseModel):
    complete: bool = Field(description="True only when every log left in the zone is in the photos.")
    counted: Optional[int] = Field(default=None, description="How many logs a person counts there. Needed when complete.")


class Tap(BaseModel):
    x: float
    y: float


class Decide(BaseModel):
    decision: Literal["confirmed", "rejected", "left_open"]
    log: Optional[Text] = Field(default=None, description="The log's number or tag, when confirming.")
    reason: Optional[Text] = None


class Approve(BaseModel):
    version: str = Field(max_length=40, description="The version of the loading that was shown.")
    reason: Optional[Text] = None
    name: Optional[Text] = Field(default=None, description="Who approves, when nobody has to sign in.")


class Settings(BaseModel):
    rule: str
    rule_confirmed: bool
    rule_end: Literal["lower", "average"]
    basis: str
    marker_cm: Optional[float]
    lengths_m: tuple[float, float]
    usual_lengths_m: list[float]
    species: list[str]
    zones: list[Zone]
    statuses: dict[str, str] = STATUS_NAMES
    kinds: dict[str, str] = KIND_NAMES
    accept_points: int
    review_points: int
    office: bool


class Home(BaseModel):
    counts: list[StatusCount]
    yard_logs: int
    yard_cft: float
    today: dict[str, float]
    loadings: list[SessionLine]
    unfinished: list[LogLine]
    tasks: list[Task]
    activity: list[Activity]


class Known(BaseModel):
    """The answer to "which log is this?"."""

    state: str
    name: str
    reason: str
    log: Optional[LogLine] = None
    end: Optional[str] = None
    candidates: list[dict[str, Any]] = Field(default_factory=list)
    photo_size: Optional[tuple[int, int]] = None
    outline: list[Point] = Field(default_factory=list)
    checks: list[PhotoCheck] = Field(default_factory=list)


def _yard(request: Request) -> Yard:
    return request.app.state.yard.ready()


def _by(request: Request) -> str:
    person = request.scope.get("person")
    return person.name if person else "Not signed in"


def _is_office(request: Request) -> bool:
    person = request.scope.get("person")
    return person is None or person.role == "office"


class _OfficeOnly(YardError):
    status = 403


def _office(request: Request) -> None:
    if not _is_office(request):
        raise _OfficeOnly("Only the office can do this.", "office_only")


TheYard = Annotated[Yard, Depends(_yard)]
By = Annotated[str, Depends(_by)]
OFFICE = [Depends(_office)]
Photo = Annotated[UploadFile, File(description="JPG, PNG or WEBP, as it came from the camera.")]
FormKey = Annotated[Key, Form()]

router = APIRouter(prefix="/yard", tags=["yard"])


async def explain(_request: Request, exc: YardError) -> JSONResponse:
    """The answer to anything the yard refuses."""
    return JSONResponse({"detail": exc.message, "code": exc.code}, status_code=exc.status)


async def _keep(yard: Yard, upload: UploadFile) -> Kept:
    """Receive a photo and put it in its place, unchanged."""
    part = yard.photos.incoming()
    try:
        with part.open("wb") as handle:
            while chunk := await upload.read(1 << 20):
                handle.write(chunk)
        return await run_in_threadpool(yard.photos.keep, part, Path(upload.filename or "photo.jpg").name)
    finally:
        part.unlink(missing_ok=True)


def _spot(x: Optional[float], y: Optional[float]) -> Optional[Point]:
    return (x, y) if x is not None and y is not None else None


# --- the home screen ---------------------------------------------------------------------------------------------


@router.get("/settings")
def settings(request: Request, yard: TheYard) -> Settings:
    """What the screens need to know once."""
    inventory, config = yard.inventory, yard.inventory.config
    with yard.db.read() as q:
        species = [row["species"] for row in q.rows("SELECT species, COUNT(*) AS n FROM logs WHERE species IS NOT NULL AND status <> 'void' GROUP BY species ORDER BY n DESC, species LIMIT 12")]
    marker = config.measurement.marker_cm or config.rear_audit.reference_marker_cm
    usual = sorted({*config.loads.log_lengths_m, *([config.rear_audit.log_length_m] if config.rear_audit.log_length_m else [])})
    return Settings(rule=inventory.rule.words(), rule_confirmed=inventory.rule.confirmed, rule_end=inventory.rule.end, basis=BASIS_NAMES[inventory.rule.basis], marker_cm=marker, lengths_m=LENGTH_RANGE_M, usual_lengths_m=usual, species=species,
                    zones=inventory.zones(), accept_points=config.timberid.accept_points, review_points=config.timberid.review_points, office=_is_office(request))


@router.get("/home")
def home(yard: TheYard) -> Home:
    counts = yard.inventory.counts()
    here = [count for count in counts if count.status in IN_YARD]
    return Home(counts=counts, yard_logs=sum(c.logs for c in here), yard_cft=sum(c.cft for c in here), today=yard.reports.left_today(), loadings=yard.dispatch.find(), tasks=yard.reports.tasks(),
                unfinished=yard.inventory.find(statuses=["incomplete"], limit=10).items, activity=yard.reports.activity())


@router.get("/zones")
def zones(yard: TheYard) -> list[Zone]:
    return yard.inventory.zones()


@router.post("/zones", status_code=201)
def add_zone(new: NewZone, yard: TheYard, by: By) -> list[Zone]:
    yard.inventory.add_zone(new.name, by)
    return yard.inventory.zones()


@router.delete("/zones/{zone_id}", dependencies=OFFICE)
def close_zone(zone_id: int, yard: TheYard, by: By) -> list[Zone]:
    """Close an empty zone. Its past stays."""
    yard.inventory.close_zone(zone_id, by)
    return yard.inventory.zones()


# --- logs --------------------------------------------------------------------------------------------------------


@router.post("/logs", status_code=201)
def start_log(new: NewLog, yard: TheYard, by: By) -> LogView:
    """Begin to register a log. It gets its number now and is stock once both ends and the length are in."""
    return yard.inventory.view(yard.inventory.start(new.client_key, by, zone_id=new.zone_id, species=new.species, length_m=new.length_m))


@router.put("/drafts/{client_key}")
def save_draft(client_key: Key, known: Draft, yard: TheYard, by: By) -> LogView:
    """Begin a log under the phone's own key, or fill in more of it. Sending it twice changes nothing."""
    return yard.inventory.view(yard.inventory.draft(client_key, by, known.model_dump(exclude_unset=True)))


@router.get("/logs")
def find_logs(yard: TheYard, status: Annotated[list[Status], Query()] = list(IN_YARD), zone_id: Optional[int] = None, text: Annotated[Optional[str], Query(max_length=60)] = None,  # type: ignore[assignment]
              species: Annotated[Optional[str], Query(max_length=60)] = None, min_cm: Optional[float] = None, max_cm: Optional[float] = None, sort: Literal["newest", "oldest", "diameter", "length", "cft"] = "newest",
              limit: Annotated[int, Query(ge=1, le=200)] = 50, offset: Annotated[int, Query(ge=0)] = 0) -> LogPage:
    """A page of logs, with the number and volume of all that fit."""
    assert sort in SORTS
    return yard.inventory.find(statuses=status, zone_id=zone_id, text=text, species=species, min_cm=min_cm, max_cm=max_cm, sort=sort, limit=limit, offset=offset)


@router.get("/logs/{log_id}")
def one_log(log_id: int, yard: TheYard) -> LogView:
    return yard.inventory.view(log_id)


@router.patch("/logs/{log_id}")
def change_log(log_id: int, change: ChangeLog, yard: TheYard, by: By) -> LogView:
    """Change a log. The length of a registered one needs a reason; the old figures stay in its history."""
    sent = change.model_dump(exclude_unset=True, exclude={"version", "reason"})
    yard.inventory.change(log_id, by, change.version, sent, change.reason)
    return yard.inventory.view(log_id)


@router.post("/logs/{log_id}/ends/{end}/photo", status_code=202)
async def end_photo(log_id: int, end: End, file: Photo, client_key: FormKey, yard: TheYard, by: By, tap_x: Annotated[Optional[float], Form()] = None, tap_y: Annotated[Optional[float], Form()] = None,
                    reason: Annotated[Optional[str], Form(max_length=500)] = None) -> LogView:
    """A photo of one cut face with the marker beside it. It is measured in the background."""
    kept = await _keep(yard, file)
    await run_in_threadpool(yard.inventory.add_photo, log_id, end, kept, client_key, by, tap=_spot(tap_x, tap_y), reason=reason)
    return await run_in_threadpool(yard.inventory.view, log_id)


@router.post("/logs/{log_id}/ends/{end}/outline", status_code=202)
def end_outline(log_id: int, end: End, outline: Outline, yard: TheYard, by: By) -> LogView:
    """Outline the last photo of an end again, from a tap or from a line drawn by hand."""
    yard.inventory.outline_again(log_id, end, outline.client_key, by, tap=outline.tap, drawn=outline.drawn, same_log=outline.same_log, reason=outline.reason)
    return yard.inventory.view(log_id)


@router.post("/logs/{log_id}/ends/{end}/tape")
def end_tape(log_id: int, end: End, tape: Tape, yard: TheYard, by: By) -> LogView:
    """The girth from a tape, when a photo cannot be measured."""
    yard.inventory.add_tape(log_id, end, tape.girth_cm, tape.reason, tape.client_key, by)
    return yard.inventory.view(log_id)


@router.post("/logs/{log_id}/register")
def register_log(log_id: int, last: Register, yard: TheYard, by: By) -> LogView:
    """Finish a registration. 409 with code ``twin`` when the log looks like one that is there already, and with
    ``ends_differ`` when its two ends hardly belong to one log. Both can be answered with a reason."""
    yard.inventory.register(log_id, by, **last.model_dump())
    return yard.inventory.view(log_id)


@router.post("/logs/{log_id}/void")
def void_log(log_id: int, why: Reason, request: Request, yard: TheYard, by: By) -> LogView:
    """Cancel a log. The yard may cancel what is not finished, the office also what is stock."""
    if yard.inventory.view(log_id).status != "incomplete":
        _office(request)
    yard.inventory.void(log_id, by, why.reason, why.same_as)
    return yard.inventory.view(log_id)


@router.post("/logs/{log_id}/views", status_code=201)
async def more_view(log_id: int, file: Photo, end: Annotated[End, Form()], yard: TheYard, by: By, tap_x: Annotated[Optional[float], Form()] = None, tap_y: Annotated[Optional[float], Form()] = None) -> LogView:
    """One more picture of an end to recognise the log by, in other light or from further away."""
    kept = await _keep(yard, file)
    await run_in_threadpool(yard.inventory.add_view, log_id, end, kept, by, _spot(tap_x, tap_y))
    return await run_in_threadpool(yard.inventory.view, log_id)


@router.post("/logs/{log_id}/sides", status_code=201)
async def side_view(log_id: int, file: Photo, yard: TheYard, by: By) -> LogView:
    """A picture of the bark. On trial: it is kept apart and never decides which log it is."""
    kept = await _keep(yard, file)
    await run_in_threadpool(yard.inventory.add_side, log_id, kept, by)
    return await run_in_threadpool(yard.inventory.view, log_id)


@router.post("/identify")
async def identify(file: Photo, yard: TheYard, tap_x: Annotated[Optional[float], Form()] = None, tap_y: Annotated[Optional[float], Form()] = None) -> Known:
    """Which log is this? Nothing is saved but the photo."""
    kept = await _keep(yard, file)

    def look() -> Known:
        reading, face = yard.inventory.look(kept.file, _spot(tap_x, tap_y))
        seen = {"photo_size": reading.photo_size, "outline": reading.outline}
        if face is None:
            return Known(state="low_quality", name="No cut face found", reason="No cut face was found. Fill the photo with one cut face, or tap on it.", **seen)
        answer, _ = yard.inventory.recognise(face)
        with yard.db.read() as q:
            ids = {row["code"]: row["id"] for row in q.rows(f"SELECT id, code FROM logs WHERE code IN ({', '.join('?' * len(answer.candidates))})", *[c.log_id for c in answer.candidates])} if answer.candidates else {}
            lines = yard.inventory.lines(q, ids.values())
        beside = [{"log": lines[ids[c.log_id]], "end": c.end, "points": c.points} for c in answer.candidates if c.log_id in ids]
        return Known(state=answer.state, name=answer.name, reason=answer.reason, log=lines.get(ids.get(answer.log_id or "", 0)), end=answer.end, candidates=beside, checks=face.checks(yard.inventory.config.timberid.min_face_px), **seen)

    return await run_in_threadpool(look)


@router.post("/movements")
def move_logs(move: Move, yard: TheYard, by: By) -> dict[str, int]:
    """Record that logs were moved to another zone."""
    return {"moved": yard.inventory.move(move.log_ids, move.zone_id, by)}


# --- trucks ------------------------------------------------------------------------------------------------------


@router.post("/loadings", status_code=201)
def start_loading(new: NewSession, yard: TheYard, by: By) -> SessionView:
    """Begin loading a truck. No order and no list of logs is needed."""
    return yard.dispatch.view(yard.dispatch.start(new.client_key, new.truck, by, zone_id=new.zone_id, party=new.party, note=new.note))


@router.get("/loadings")
def find_loadings(yard: TheYard, status: Annotated[list[SessionStatus], Query()] = ["open", "held"], limit: Annotated[int, Query(ge=1, le=200)] = 50, offset: Annotated[int, Query(ge=0)] = 0) -> list[SessionLine]:
    return yard.dispatch.find(statuses=status, limit=limit, offset=offset)


@router.get("/loadings/{session_id}")
def one_loading(session_id: int, yard: TheYard) -> SessionView:
    """A loading with its photos and what follows from them: verified, confirmed, inferred, unresolved."""
    return yard.dispatch.view(session_id)


@router.patch("/loadings/{session_id}")
def change_loading(session_id: int, change: ChangeSession, yard: TheYard, by: By) -> SessionView:
    counts = {name: getattr(change, f"{name}_count") for name in ("video", "hand") if f"{name}_count" in change.model_fields_set}
    yard.dispatch.edit(session_id, by, party=change.party, note=change.note, loaded=change.loaded, counts=counts)
    return yard.dispatch.view(session_id)


@router.post("/loadings/{session_id}/claims")
def claim_logs(session_id: int, claims: Claims, yard: TheYard, by: By) -> SessionView:
    """What a person says about logs: set aside, seen loading, on this truck, or not on it. The last two need a reason."""
    yard.dispatch.claim(session_id, claims.logs, claims.claim, by, claims.reason)
    return yard.dispatch.view(session_id)


@router.post("/loadings/{session_id}/ground-scan", status_code=201)
def start_ground_scan(session_id: int, yard: TheYard, by: By) -> Scan:
    """Begin to photograph what is left in the zone after loading."""
    return yard.dispatch.scan(yard.dispatch.start_ground_scan(by, session_id=session_id))


@router.post("/loadings/{session_id}/hold")
def hold_loading(session_id: int, why: Reason, yard: TheYard, by: By) -> SessionView:
    yard.dispatch.hold(session_id, by, why.reason)
    return yard.dispatch.view(session_id)


@router.post("/loadings/{session_id}/resume")
def resume_loading(session_id: int, yard: TheYard, by: By) -> SessionView:
    yard.dispatch.resume(session_id, by)
    return yard.dispatch.view(session_id)


@router.post("/loadings/{session_id}/cancel")
def cancel_loading(session_id: int, why: Reason, yard: TheYard, by: By) -> SessionView:
    yard.dispatch.cancel(session_id, by, why.reason)
    return yard.dispatch.view(session_id)


@router.post("/loadings/{session_id}/approve", dependencies=OFFICE)
def approve_loading(session_id: int, last: Approve, request: Request, yard: TheYard, by: By) -> SessionView:
    """Release the truck and freeze its manifest. Anything still open needs a reason."""
    if request.scope.get("person") is None:
        by = " ".join((last.name or "").split())
        if not by:
            raise YardError("Type your name to approve.", "name_needed")
    yard.dispatch.approve(session_id, by, last.version, last.reason)
    return yard.dispatch.view(session_id)


@router.post("/loadings/{session_id}/reopen", dependencies=OFFICE)
def reopen_loading(session_id: int, why: Reason, yard: TheYard, by: By) -> SessionView:
    """Take an approval back. The manifest is kept, marked as void."""
    yard.dispatch.reopen(session_id, by, why.reason)
    return yard.dispatch.view(session_id)


@router.post("/loadings/{session_id}/deliver", dependencies=OFFICE)
def deliver_loading(session_id: int, why: Reason, yard: TheYard, by: By) -> SessionView:
    yard.dispatch.deliver(session_id, by, why.reason)
    return yard.dispatch.view(session_id)


@router.get("/loadings/{session_id}/manifest")
def manifest(session_id: int, yard: TheYard, number: Optional[str] = None) -> Manifest:
    return yard.dispatch.manifest(session_id, number)


def _download(content: bytes, name: str, kind: str) -> Response:
    media = XLSX_MEDIA_TYPE if kind == "xlsx" else "text/csv; charset=utf-8"
    return Response(content, media_type=media, headers={"Content-Disposition": f'attachment; filename="{name}.{kind}"', "Cache-Control": "no-store"})


@router.get("/loadings/{session_id}/manifest.{kind}")
def manifest_file(session_id: int, kind: Literal["xlsx", "csv"], yard: TheYard, number: Optional[str] = None) -> Response:
    """The manifest with its evidence, for the file."""
    found = yard.dispatch.manifest(session_id, number)
    return _download(manifest_xlsx(found) if kind == "xlsx" else to_csv(manifest_report(found)), f"{found.number}_{found.truck}", kind)


@router.get("/loadings/{session_id}/tally.xlsx")
def tally_file(session_id: int, yard: TheYard) -> Response:
    """The same logs on the team's own tally sheet."""
    found = yard.dispatch.manifest(session_id)
    return _download(manifest_tally(found), f"{found.truck}_{found.approved_at[:10]}", "xlsx")


# --- photos of trucks and of the ground --------------------------------------------------------------------------


@router.post("/scans", status_code=201)
def take_stock(where: TakeStock, yard: TheYard, by: By) -> Scan:
    """Begin to photograph what lies in a zone, to take stock."""
    return yard.dispatch.scan(yard.dispatch.start_ground_scan(by, zone_id=where.zone_id))


@router.get("/scans/{scan_id}")
def one_scan(scan_id: int, yard: TheYard) -> Scan:
    return yard.dispatch.scan(scan_id)


@router.post("/scans/{scan_id}/photos", status_code=202)
async def scan_photo(scan_id: int, file: Photo, client_key: FormKey, yard: TheYard, by: By, view: Annotated[Literal["rear", "front", "side", "close", "ground"], Form()] = "rear") -> Scan:
    """A photo of the truck, or of the ground. Its log ends are looked up in the background."""
    kept = await _keep(yard, file)
    await run_in_threadpool(yard.dispatch.add_photo, scan_id, kept, client_key, view, by)
    return await run_in_threadpool(yard.dispatch.scan, scan_id)


@router.post("/scans/{scan_id}/finish")
def finish_scan(scan_id: int, how: Finish, yard: TheYard, by: By) -> Scan:
    yard.dispatch.finish_ground_scan(scan_id, how.complete, by, how.counted)
    return yard.dispatch.scan(scan_id)


@router.post("/scan-photos/{scan_photo_id}/remove")
def leave_photo_out(scan_photo_id: int, why: Reason, yard: TheYard, by: By) -> dict[str, bool]:
    """Leave a photo out of the evidence, with a reason. It is kept."""
    yard.dispatch.remove_photo(scan_photo_id, by, why.reason)
    return {"done": True}


@router.post("/scan-photos/{scan_photo_id}/read-again", status_code=202)
def read_photo_again(scan_photo_id: int, yard: TheYard) -> dict[str, bool]:
    yard.dispatch.read_again(scan_photo_id)
    return {"done": True}


@router.post("/scan-photos/{scan_photo_id}/faces", status_code=201)
def mark_face(scan_photo_id: int, tap: Tap, yard: TheYard, by: By) -> FaceReview:
    """Add a log end that was missed, from a tap on it."""
    return yard.dispatch.review(yard.dispatch.tap_face(scan_photo_id, tap.x, tap.y, by))


@router.get("/faces/{face_id}")
def one_face(face_id: int, yard: TheYard) -> FaceReview:
    """A log end beside the logs it could be, with the points that match."""
    return yard.dispatch.review(face_id)


@router.post("/faces/{face_id}/decision")
def decide_face(face_id: int, what: Decide, yard: TheYard, by: By) -> FaceReview:
    """Say which log it is, that it is not the one proposed, or leave it open."""
    yard.dispatch.decide(face_id, what.decision, by, code=what.log, reason=what.reason)
    return yard.dispatch.review(face_id)


# --- the field study ---------------------------------------------------------------------------------------------


@router.get("/study")
def study(yard: TheYard, log_id: Optional[int] = None) -> StudySummary:
    """Logs measured with a tape, and photos taken of them later, to find out how good the app is."""
    return yard.study.view(log_id)


@router.put("/study/logs/{log_id}")
def tape_truth(log_id: int, truth: Truth, yard: TheYard, by: By) -> StudySummary:
    """What a tape says about a log. The log itself does not change."""
    yard.study.save_truth(log_id, truth, by)
    return yard.study.view(log_id)


@router.post("/study/photos", status_code=201)
async def study_photo(file: Photo, client_key: FormKey, end: Annotated[Literal["A", "B", "side"], Form()], yard: TheYard, by: By, log_id: Annotated[Optional[int], Form()] = None,
                      conditions: Annotated[str, Form(max_length=2000, description="JSON: place, light, state, distance_m, slant_deg, group, stranger, note, tap.")] = "{}") -> StudySummary:
    """One more photo of a log whose identity is certain, or of one that is not registered on purpose."""
    try:
        how = Conditions.model_validate_json(conditions)
    except ValidationError as exc:
        first = exc.errors()[0]
        raise YardError(f"{'.'.join(map(str, first['loc'])) or 'conditions'}: {first['msg']}.", "bad_conditions") from None
    kept = await _keep(yard, file)
    await run_in_threadpool(yard.study.add_photo, kept, client_key, by, end=end, conditions=how, log_id=log_id)
    return await run_in_threadpool(yard.study.view, log_id)


@router.post("/study/photos/{study_photo_id}/remove")
def leave_study_photo_out(study_photo_id: int, why: Reason, yard: TheYard, by: By) -> StudySummary:
    yard.study.remove_photo(study_photo_id, by, why.reason)
    return yard.study.view()


# --- files and reports -------------------------------------------------------------------------------------------

_FOREVER = {"Cache-Control": "private, max-age=31536000, immutable"}  # a file's name is its content


@router.get("/photos/{photo_id}")
def photo(photo_id: int, yard: TheYard, width: Annotated[int, Query(ge=100, le=4000)] = 1280) -> FileResponse:
    """A photo, upright and made smaller for the screen."""
    with yard.db.read() as q:
        file = q.value("SELECT file FROM photos WHERE id = ?", photo_id)
    if file is None or not yard.photos.path(file).is_file():
        raise NotThere("The photo")
    return FileResponse(yard.photos.preview(file, width), headers=_FOREVER)


@router.get("/photos/{photo_id}/original")
def original(photo_id: int, yard: TheYard) -> FileResponse:
    """The photo exactly as it was received."""
    with yard.db.read() as q:
        row = q.one("SELECT file, name FROM photos WHERE id = ?", photo_id)
    if row is None or not yard.photos.path(row["file"]).is_file():
        raise NotThere("The photo")
    return FileResponse(yard.photos.path(row["file"]), filename=f"photo-{photo_id}{Path(row['file']).suffix}", headers=_FOREVER)


@router.get("/files/pictures/{shard}/{name}", include_in_schema=False)
def picture(shard: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{2}$")], name: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}\.jpg$")], yard: TheYard) -> FileResponse:
    place = yard.photos.path(f"pictures/{shard}/{name}")
    if not place.is_file():
        raise NotThere("The picture")
    return FileResponse(place, headers=_FOREVER)


@router.get("/tasks")
def tasks(yard: TheYard) -> list[Task]:
    """Everything that waits for a person."""
    return yard.reports.tasks()


@router.get("/reports", dependencies=OFFICE)
def report_names(yard: TheYard) -> dict[str, str]:
    return yard.reports.names()


@router.get("/reports/{name}.{kind}", dependencies=OFFICE)
def report(name: str, kind: Literal["xlsx", "csv", "json"], yard: TheYard, since: Annotated[Optional[str], Query(pattern=r"^\d{4}-\d{2}-\d{2}$")] = None) -> Response:
    """A report as Excel or CSV. ``since`` is a day, for the ones that grow."""
    made = yard.reports.make(name, since)
    if kind == "json":
        return Response(json.dumps({"title": made.title, "columns": [c.name for c in made.columns], "rows": made.rows}, ensure_ascii=False), media_type="application/json")
    return _download(to_xlsx([made]) if kind == "xlsx" else to_csv(made), f"timber-{name}", kind)
