"""TimberID: recognising a log by the wood of its cut face.

Rings, cracks, knots and saw marks give each cut face hundreds of small spots that can be found again (SIFT).
Two pictures show the same face when many spots match and, together, lie the same way on both: turned, larger or
smaller, but in one piece. The number of such spots is the evidence. It is not a probability and is never shown
as one.

The best match is not taken because it is the best. ``decide`` can also answer that the log is not enrolled, that
two logs are too alike, or that the picture shows too little.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import math
import threading
from typing import Literal, Optional, Sequence

import cv2
import numpy as np
from pydantic import BaseModel

from src.schemas import TimberIdConfig
from src.yard.closeup import SIDE, Closeup

EXTRACTOR = "sift-360/1"  # changes whenever stored fingerprints could no longer be compared with new ones

_FEATURES = 700
_RATIO = 0.80  # a spot counts when its best partner is clearly nearer than the second best
_SHIFT_PX = 7.0  # how far a spot may lie from where the others say it should, in the standard picture
_SCALE = (0.5, 2.0)  # an outline may be drawn too wide or too narrow, but not by more than this
_MIN_MATCHES = 6
WEAK_FEATURES = 120  # a face with fewer spots shows too little to say that a log is unknown

State = Literal["accepted", "ambiguous", "review", "unknown", "insufficient", "low_quality"]
STATE_NAMES: dict[str, str] = {
    "accepted": "Accepted match",
    "ambiguous": "Ambiguous match",
    "review": "Manual review required",
    "unknown": "Unknown log",
    "insufficient": "Not enough evidence",
    "low_quality": "Photo not good enough",
}


@dataclass(frozen=True)
class Fingerprint:
    """The spots of one cut face, strongest first."""

    points: np.ndarray  # (N, 2) float32, in the standard picture
    spots: np.ndarray  # (N, 128) uint8, RootSIFT times 512
    extractor: str = EXTRACTOR

    def __len__(self) -> int:
        return len(self.points)

    def pack(self) -> bytes:
        out = io.BytesIO()
        np.savez(out, points=np.round(self.points * 16).astype(np.uint16), spots=self.spots, extractor=np.array(self.extractor))
        return out.getvalue()

    @classmethod
    def unpack(cls, data: bytes) -> "Fingerprint":
        with np.load(io.BytesIO(data), allow_pickle=False) as saved:
            return cls(saved["points"].astype(np.float32) / 16.0, saved["spots"], str(saved["extractor"]))

    def strongest(self, count: int) -> np.ndarray:
        return self.spots[:count]


_local = threading.local()


def _tools():
    """SIFT and the contrast filter keep state, so every thread has its own."""
    if not hasattr(_local, "sift"):
        _local.sift = cv2.SIFT_create(nfeatures=_FEATURES, contrastThreshold=0.02, edgeThreshold=12)
        _local.even = cv2.createCLAHE(3.0, (6, 6))
    return _local.sift, _local.even


def printed_label(picture: np.ndarray, wood: np.ndarray) -> np.ndarray:
    """Where a printed yellow tag covers the wood. A tag can be moved to another log, so it must not count."""
    hsv = cv2.cvtColor(picture, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (18, 140, 140), (36, 255, 255)) & wood
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(yellow)
    label = np.zeros_like(wood)
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if area > 0.006 * SIDE * SIDE and area > 0.5 * w * h:
            label[max(0, y - 8) : y + h + 8, max(0, x - 8) : x + w + 8] = 255
    return label


def fingerprint(face: Closeup) -> Fingerprint:
    """The fingerprint of a cut face."""
    sift, even = _tools()
    mask = face.mask & ~printed_label(face.picture, face.mask)
    keypoints, spots = sift.detectAndCompute(even.apply(cv2.cvtColor(face.picture, cv2.COLOR_BGR2GRAY)), mask)
    if spots is None or not len(spots):
        return Fingerprint(np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8))
    order = np.argsort([-k.response for k in keypoints], kind="stable")[:_FEATURES]
    root = np.sqrt(spots / np.maximum(spots.sum(axis=1, keepdims=True), 1e-6))
    points = np.array([k.pt for k in keypoints], dtype=np.float32)
    return Fingerprint(points[order], np.clip(np.round(root[order] * 512.0), 0, 255).astype(np.uint8))


def unit(spots: np.ndarray) -> np.ndarray:
    """Descriptors as vectors of length one, so a dot product compares them."""
    values = spots.astype(np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-6)


@dataclass(frozen=True)
class Comparison:
    """How well two faces agree."""

    points: int = 0  # spots that match and lie the same way on both faces
    matched: int = 0  # spots that match, wherever they lie
    spread: float = 0.0  # share of the standard picture's face that the agreeing spots reach over
    pairs: tuple[tuple[float, float, float, float], ...] = ()  # x, y on the first face; x, y on the second
    turn_deg: float = 0.0
    scale: float = 1.0


def compare(first: Fingerprint, second: Fingerprint) -> Comparison:
    """Count the spots on which two faces agree."""
    if len(first) < _MIN_MATCHES or len(second) < _MIN_MATCHES or first.extractor != second.extractor:
        return Comparison()
    likeness = unit(first.spots) @ unit(second.spots).T
    rows = np.arange(len(first))
    top = np.argpartition(-likeness, 1, axis=1)[:, :2]
    a, b = likeness[rows, top[:, 0]], likeness[rows, top[:, 1]]
    best = np.where(a >= b, top[:, 0], top[:, 1])
    near, next_near = (np.sqrt(np.maximum(0.0, 2.0 - 2.0 * s)) for s in (np.maximum(a, b), np.minimum(a, b)))
    good = (near < _RATIO * next_near) & (likeness.argmax(axis=0)[best] == rows)
    matched = int(good.sum())
    if matched < _MIN_MATCHES:
        return Comparison(matched=matched)
    p, q = first.points[good], second.points[best[good]]
    move, inside = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=_SHIFT_PX, maxIters=1500, confidence=0.995)
    if move is None:
        return Comparison(matched=matched)
    scale = math.hypot(move[0, 0], move[1, 0])
    if not _SCALE[0] < scale < _SCALE[1]:
        return Comparison(matched=matched)
    kept = inside.reshape(-1) > 0
    p, q = p[kept], q[kept]
    # A few spots of the wood can sit under many keypoints. Count places, not keypoints.
    places = len({(int(x), int(y)) for x, y in np.round(q / 4.0)})
    reach = cv2.contourArea(cv2.convexHull(p.reshape(-1, 1, 2))) if len(p) >= 3 else 0.0
    return Comparison(
        points=places,
        matched=matched,
        spread=round(float(reach) / (math.pi * (0.5 * SIDE) ** 2 * 0.78), 3),
        pairs=tuple(tuple(round(float(v), 1) for v in (*a, *b)) for a, b in zip(p, q)),
        turn_deg=round(math.degrees(math.atan2(move[1, 0], move[0, 0])), 1),
        scale=round(scale, 3),
    )


class Candidate(BaseModel):
    """One enrolled log compared with a face."""

    log_id: str
    end: Optional[str] = None
    fingerprint_id: Optional[int] = None
    points: int = 0
    spread: float = 0.0


class Decision(BaseModel):
    """What TimberID says about a face, and why."""

    state: State
    log_id: Optional[str] = None  # set only when accepted
    end: Optional[str] = None
    reason: str
    candidates: list[Candidate] = []

    @property
    def name(self) -> str:
        return STATE_NAMES[self.state]


def best_of_each_log(candidates: Sequence[Candidate]) -> list[Candidate]:
    """The strongest end or view of every log, best log first."""
    best: dict[str, Candidate] = {}
    for candidate in candidates:
        known = best.get(candidate.log_id)
        if known is None or candidate.points > known.points:
            best[candidate.log_id] = candidate
    return sorted(best.values(), key=lambda c: (-c.points, c.log_id))


def decide(candidates: Sequence[Candidate], limits: TimberIdConfig, *, readable: bool = True, spots: int = _FEATURES) -> Decision:
    """Accept a log, or say why not. ``readable``: the photo passed its checks. ``spots``: how many the face shows."""
    ranked = best_of_each_log(candidates)
    shown = [c for c in ranked if c.points > 0][:5]
    first = ranked[0] if ranked else None
    second = ranked[1].points if len(ranked) > 1 else 0

    def answer(state: State, reason: str) -> Decision:
        accepted = state == "accepted"
        return Decision(state=state, reason=reason, candidates=shown,
                        log_id=first.log_id if accepted and first else None, end=first.end if accepted and first else None)

    if first is None or first.points < limits.review_points:
        found = f"The nearest log shares {first.points} points; {limits.review_points} are needed even for a closer look." if first else "No logs are enrolled to compare with."
        if not readable:
            return answer("low_quality", "The photo of this face is too small, dark or blurred to compare.")
        if spots < WEAK_FEATURES:
            return answer("insufficient", f"This face shows only {spots} clear spots of wood. {found}")
        return answer("unknown", found)
    evidence = f"{first.points} points agree with {first.log_id}"
    if first.points < limits.lead * second:
        return answer("ambiguous", f"{evidence}, but {second} agree with {ranked[1].log_id}.")
    if first.points < limits.accept_points:
        return answer("review", f"{evidence}; {limits.accept_points} are needed without a person looking.")
    if first.spread < limits.min_spread:
        return answer("review", f"{evidence}, but all in one small part of the face.")
    rest = f"; the next log has {second}" if second else ""
    return answer("accepted", f"{evidence}, spread over the face{rest}.")
