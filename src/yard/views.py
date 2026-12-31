"""What the yard's API returns. The screens and the exports use the same shapes."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from src.photo_quality import PhotoCheck
from src.yard.commercial import EndSize
from src.yard.reconcile import Problem, Result, Totals

Biometric = Literal["good", "weak", "none"]

STATUS_NAMES: dict[str, str] = {
    "incomplete": "Not finished",
    "available": "In the yard",
    "allocated": "Set aside",
    "loading_observed": "Seen loading",
    "loaded_inferred": "Probably loaded",
    "verified": "Seen on truck",
    "review": "Needs review",
    "dispatched": "Dispatched",
    "delivered": "Delivered",
    "void": "Cancelled",
}


class Zone(BaseModel):
    id: int
    name: str
    logs: int = 0
    cft: float = 0.0


class Twin(BaseModel):
    """Another log this face looks like."""

    log_id: int
    code: str
    status: str
    points: int
    state: str
    reason: str


class Measured(BaseModel):
    """One attempt to measure one end."""

    id: int
    revision: int
    state: Literal["waiting", "refused", "accepted", "replaced", "failed"]
    source: Literal["photo", "tape"]
    photo_id: Optional[int] = None
    size: Optional[EndSize] = None
    diameter_cm: Optional[float] = None  # by the commercial rule
    error_cm: Optional[float] = None
    checks: list[PhotoCheck] = Field(default_factory=list)
    photo_size: Optional[tuple[int, int]] = None
    outline: list[tuple[float, float]] = Field(default_factory=list)
    outlined_by: Optional[str] = None
    markers: list[dict[str, Any]] = Field(default_factory=list)
    choices: list[dict[str, Any]] = Field(default_factory=list)
    twin: Optional[Twin] = None
    reason: Optional[str] = None
    at: str
    by: str


class FaceSaved(BaseModel):
    """The fingerprint kept for an end or a side."""

    id: int
    surface: Literal["end", "side"]
    end: Optional[str] = None
    picture: str
    spots: int
    good: bool
    origin: str


class End(BaseModel):
    accepted: Optional[Measured] = None
    latest: Optional[Measured] = None  # the last attempt, when it is not the accepted one
    face: Optional[FaceSaved] = None


class LogLine(BaseModel):
    """A log in a list."""

    id: int
    code: str
    status: str
    status_name: str
    diameter_cm: Optional[float] = None
    girth_cm: Optional[int] = None
    length_m: Optional[float] = None
    cft: Optional[float] = None
    species: Optional[str] = None
    tag: Optional[str] = None
    zone_id: Optional[int] = None
    zone: Optional[str] = None
    picture: Optional[str] = None
    biometric: Biometric = "none"
    created_at: str
    created_by: str
    registered_at: Optional[str] = None


class Happening(BaseModel):
    """One line of a log's history."""

    at: str
    by: str
    what: str
    basis: Optional[str] = None
    reason: Optional[str] = None
    before: Optional[dict[str, Any]] = None
    after: Optional[dict[str, Any]] = None


class LogView(LogLine):
    """A log with everything known about it."""

    note: Optional[str] = None
    version: int
    ends: dict[Literal["A", "B"], End]
    chosen_end: Optional[str] = None
    icbm: Optional[float] = None
    formula: Optional[str] = None
    factor: Optional[float] = None
    rule: str = ""
    rule_confirmed: bool = False
    provisional: bool = True  # the figures are a preview, or the commercial rule is not confirmed yet
    missing: list[str] = Field(default_factory=list)  # what a registration still needs
    more_faces: list[FaceSaved] = Field(default_factory=list)
    truck: Optional[str] = None
    session_id: Optional[int] = None
    history: list[Happening] = Field(default_factory=list)


class LogPage(BaseModel):
    items: list[LogLine]
    total: int
    total_cft: float
    offset: int


class StatusCount(BaseModel):
    status: str
    name: str
    logs: int
    cft: float


class FaceView(BaseModel):
    """A cut face found in a photo of a truck or of the ground."""

    id: int
    x: float
    y: float
    d: float
    outline: list[tuple[float, float]] = Field(default_factory=list)  # only when it was tapped
    picture: str
    state: str  # what TimberID said
    name: str
    reason: str
    log_id: Optional[int] = None
    code: Optional[str] = None
    same_as: Optional[int] = None
    decision: str = "none"
    by_person: bool = False  # a person named this log; the wood alone had not
    decided_by: Optional[str] = None
    note: Optional[str] = None


class ScanPhoto(BaseModel):
    id: int
    photo_id: int
    view: str
    state: Literal["waiting", "read", "failed", "removed"]
    counted: Optional[int] = None
    problem: Optional[str] = None
    checks: list[PhotoCheck] = Field(default_factory=list)
    width: int
    height: int
    at: str
    by: str
    faces: list[FaceView] = Field(default_factory=list)


class Scan(BaseModel):
    """The photos of a truck, or of what lies in a zone."""

    id: int
    kind: Literal["truck", "ground"]
    complete: bool
    counted: Optional[int] = None  # logs a person counted on the ground
    doubt: Optional[str] = None  # why the photos may not show all of them after all
    started_at: str
    finished_at: Optional[str] = None
    session_id: Optional[int] = None
    zone: Optional[str] = None
    photos: list[ScanPhoto] = Field(default_factory=list)
    not_seen: list[LogLine] = Field(default_factory=list)  # recorded in the zone, but in no photo
    not_recorded: list[LogLine] = Field(default_factory=list)  # in a photo, but recorded elsewhere
    gone: list[LogLine] = Field(default_factory=list)  # in a photo, though a manifest says that it left the yard


class CandidateView(BaseModel):
    """An enrolled log beside a face, for the person who decides."""

    log: LogLine
    end: Optional[str]
    points: int
    spread: float
    picture: str
    pairs: list[tuple[float, float, float, float]]  # where the matching points lie: on the face, on the enrolled picture


class FaceReview(BaseModel):
    face: FaceView
    photo: ScanPhoto
    also: int = 0  # other photos that show the same cut end; an answer holds for them too
    session_id: Optional[int]
    ground_scan: Optional[int] = None  # the scan it belongs to, when the photo shows the ground and not a truck
    candidates: list[CandidateView]
    accept_points: int
    review_points: int


class SessionLine(BaseModel):
    """A loading in a list."""

    id: int
    code: str
    truck: str
    status: str
    party: Optional[str] = None
    zone_id: Optional[int] = None
    zone: Optional[str] = None
    started_at: str
    started_by: str
    ended_at: Optional[str] = None
    logs: int = 0
    cft: float = 0.0


class SessionView(SessionLine):
    """A loading with its evidence, weighed."""

    note: Optional[str] = None
    reason: Optional[str] = None
    loaded_at: Optional[str] = None
    ended_by: Optional[str] = None
    version: str  # changes with the list, the volumes and the open questions; to be sent back when approving
    before: int = 0  # logs recorded in the zone when loading began
    reading: int = 0  # photos still being read
    truck_scan: Scan
    ground_scan: Optional[Scan] = None
    result: Result
    counts: dict[str, int] = Field(default_factory=dict)  # typed in by a person
    manifest: Optional[str] = None
    history: list[Happening] = Field(default_factory=list)


class ManifestLine(BaseModel):
    """A log on a manifest, with the figures as they were when it was approved."""

    log_id: int
    code: str
    species: Optional[str] = None
    tag: Optional[str] = None
    end_a_cm: Optional[float] = None
    end_b_cm: Optional[float] = None
    diameter_cm: float
    girth_cm: int
    length_m: float
    icbm: float
    cft: float
    formula: str
    factor: float
    standing: Literal["verified", "confirmed", "inferred"]
    evidence: str
    photo_ids: list[int] = Field(default_factory=list)


class Manifest(BaseModel):
    """What left on a truck. It is frozen when it is approved; a change makes a new one."""

    number: str
    revision: int
    session: str
    truck: str
    party: Optional[str] = None
    zone: Optional[str] = None
    started_at: str
    approved_at: str
    operator: str
    supervisor: str
    reason: Optional[str] = None
    rule: str
    rule_confirmed: bool
    lines: list[ManifestLine]
    totals: Totals
    problems: list[Problem]
    open_faces: int
    weighed: Result  # everything that was known at the approval, also about the logs that are not on the manifest
