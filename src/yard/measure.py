"""One photo of a cut face with a marker beside it: the outline, the size in centimetres, and what is wrong with it.

Nothing is guessed. Without a marker there is no size. A photo with a check marked ``retake`` gives a size to
look at but is not accepted as a measurement; the photo is taken again, the outline is corrected by hand, or the
girth is taken with a tape.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from src.photo_quality import PhotoCheck
from src.reference_board import MarkerReading, detect_markers
from src.yard.calibration import MAX_DISAGREEMENT_PCT, NOT_LEVEL, Lens, MarkerPlane, check_plane, disagreement_pct, lens_name
from src.yard.closeup import Closeup, closeup
from src.yard.commercial import EndSize
from src.yard.face import MAX_CHOICES, MIN_SOLIDITY, Outline, Point, ask_sam, distinct, outline_by_hand, redraw_close, size_of

VERSION = "end/1"  # changes whenever the same photo would give another size
SIZE_RANGE_CM = (8.0, 160.0)  # outside this the outline is not one cut face
MAX_WOBBLE = 0.03  # the diameter may change by this share between a strict and a loose edge
# Real cut faces differ from an ellipse by up to 0.12 of their area; an outline that ran into the shadow below by 0.18.
MAX_MISFIT = 0.15

_RINGS = (1.0, 1.6, 2.4, 3.4)  # where to look for the face, in marker sides from the marker's centre
_DIRECTIONS = 12


class MarkerUsed(BaseModel):
    """A marker found in the photo, and the size it gives."""

    marker_id: int
    corners: list[tuple[float, float]]
    side_px: float
    tilt_deg: float
    diameter_cm: float


class Choice(BaseModel):
    """Another outline in the same photo, offered when the first one is wrong."""

    outline: list[tuple[float, float]]
    diameter_cm: Optional[float] = None


class EndReading(BaseModel):
    """Everything read from one photo of a cut face. The photo itself is kept beside it."""

    version: str = VERSION
    photo_size: tuple[int, int]  # width and height, upright
    source: Literal["found", "tapped", "drawn", "none"]
    outline: list[tuple[float, float]] = Field(default_factory=list)  # photo pixels
    size: Optional[EndSize] = None
    # One standard deviation of the diameter, from the marker's corners, its slant and the edge of the wood. A marker
    # held nearer or further than the wood is not in it: nothing in one photo shows that.
    error_cm: Optional[float] = None
    marker_cm: Optional[float] = None
    markers: list[MarkerUsed] = Field(default_factory=list)
    checks: list[PhotoCheck] = Field(default_factory=list)
    choices: list[Choice] = Field(default_factory=list)
    face_px: Optional[float] = None
    distance_cm: Optional[float] = None
    lens: Optional[str] = None

    @property
    def accepted(self) -> bool:
        return self.size is not None and not any(check.severity == "retake" for check in self.checks)


@dataclass(frozen=True)
class Camera:
    """What the photo file says about the phone."""

    make: str = ""
    model: str = ""
    focal_35mm: Optional[float] = None
    taken_at: Optional[str] = None  # the phone's own clock, no time zone
    zoom: float = 1.0  # made by enlarging, not by another lens

    @property
    def lens(self) -> str:
        return lens_name(self.make, self.model, self.focal_35mm, self.zoom)

    def focal_px(self, size: tuple[int, int]) -> Optional[float]:
        return self.focal_35mm / 36.0 * max(size) if self.focal_35mm else None


def camera_of(path: Path) -> Camera:
    """Read the camera data of a photo. Many photos carry none, and that is no error."""
    try:
        with Image.open(path) as photo:
            data = photo.getexif()
            more = data.get_ifd(0x8769)
    except (OSError, ValueError, SyntaxError):
        return Camera()

    def text(value: Any) -> str:
        return str(value or "").replace("\x00", "").strip()[:60]

    def number(tag: int) -> float:
        try:
            value = float(more.get(tag) or 0)
        except (TypeError, ValueError, ZeroDivisionError):
            return 0.0
        return value if math.isfinite(value) else 0.0

    focal, zoom = number(0xA405), number(0xA404)
    taken = text(more.get(0x9003) or data.get(0x0132))
    if len(taken) >= 19 and taken[4] == ":":
        taken = taken[:10].replace(":", "-") + "T" + taken[11:19]
    return Camera(text(data.get(0x010F)), text(data.get(0x0110)), focal if 8 <= focal <= 400 else None, taken or None, zoom if 1.0 <= zoom <= 100 else 1.0)


def _places_to_look(size: tuple[int, int], markers: Sequence[MarkerReading]) -> list[Point]:
    """Points where the cut face may be: the middle of the photo, and round each marker."""
    width, height = size
    short = min(width, height)
    places: list[Point] = [(width / 2 + dx * short, height / 2 + dy * short) for dy in (-0.15, 0, 0.15) for dx in (-0.15, 0, 0.15)]
    if not markers:
        places += [(width * x, height * y) for y in (0.2, 0.35, 0.5, 0.65, 0.8) for x in (0.2, 0.35, 0.5, 0.65, 0.8)]
    for marker in list(markers)[:2]:
        for ring in _RINGS:
            for step in range(_DIRECTIONS):
                angle = 2 * math.pi * step / _DIRECTIONS
                places.append((marker.center_xy[0] + ring * marker.side_px * math.cos(angle), marker.center_xy[1] + ring * marker.side_px * math.sin(angle)))
    return [(x, y) for x, y in places if 0 <= x < width and 0 <= y < height]


def _suits(outline: Outline, votes: int, size: tuple[int, int], planes: Sequence[MarkerPlane]) -> float:
    """How much an outline looks like the face that was meant."""
    width, height = size
    if any(cv2.pointPolygonTest(outline.points.astype(np.float32).reshape(-1, 1, 2), tuple(map(float, plane.center)), False) >= 0 for plane in planes):
        return -1.0  # it holds the marker, so it is not one cut face
    worth = outline.worth + 0.05 * min(votes, 6) / 6
    worth -= 0.8 * float(np.linalg.norm(outline.center - (width / 2, height / 2))) / max(width, height)
    if outline.touches_edge(width, height):
        worth -= 0.3
    if planes:
        flat = [plane.map(outline.points) for plane in planes]
        worth -= 0.15 * min(plane.gap_to(points) for plane, points in zip(planes, flat))
        if not SIZE_RANGE_CM[0] <= size_of(flat[0]).area_cm <= SIZE_RANGE_CM[1]:
            return -1.0
    elif not 0.08 <= outline.diameter / min(width, height) <= 1.0:
        return -1.0
    return worth


def _whole_face(best: Outline, others: Sequence[Outline]) -> Outline:
    """The outer edge, when the best outline is only the dark heart of the same face."""
    for other in sorted(others, key=lambda o: -o.diameter):
        ratio = other.diameter / best.diameter
        inside = np.linalg.norm(other.center - best.center) < 0.5 * (other.diameter - best.diameter) + 0.08 * other.diameter
        if 1.1 < ratio < 2.2 and inside and other.solidity > 0.93 and other.score > best.score - 0.12 and other.wobble < MAX_WOBBLE:
            return other
    return best


def find_face(detector: Any, image_bgr: np.ndarray, markers: Sequence[MarkerReading], planes: Sequence[MarkerPlane], tap: Optional[Point]) -> list[Outline]:
    """The outline of the face that was meant, then the other outlines. Empty when none was found."""
    height, width = image_bgr.shape[:2]
    size = (width, height)
    seeds = [tap] if tap else _places_to_look(size, markers)
    ranked = sorted(((_suits(o, votes, size, planes), o) for o, votes in distinct(ask_sam(detector, image_bgr, seeds))), key=lambda item: -item[0])
    outlines = [outline for worth, outline in ranked if worth > 0]
    if not outlines:
        return []
    best = redraw_close(detector, image_bgr, _whole_face(outlines[0], outlines))
    rest = [o for o in outlines if abs(o.diameter / best.diameter - 1.0) > 0.04 or np.linalg.norm(o.center - best.center) > 0.1 * best.diameter]
    return [best, *rest[: MAX_CHOICES - 1]]


def _points(outline: Outline) -> list[tuple[float, float]]:
    return [(round(float(x), 1), round(float(y), 1)) for x, y in outline.points]


@dataclass(frozen=True)
class EndResult:
    """The reading to store, and the standard picture TimberID works on (None when no face was found)."""

    reading: EndReading
    closeup: Optional[Closeup] = None


def read_end(
    image_bgr: np.ndarray,
    detector: Any,
    *,
    marker_cm: float,
    dictionary: str = "DICT_4X4_50",
    marker_ids: Optional[Sequence[int]] = None,
    camera: Camera = Camera(),
    lens: Optional[Lens] = None,
    tap: Optional[Point] = None,
    drawn: Optional[Sequence[Sequence[float]]] = None,
    min_face_px: int = 90,
) -> EndResult:
    """Measure the cut face of one photo. ``tap`` is a point on the face, ``drawn`` an outline made by hand."""
    height, width = image_bgr.shape[:2]
    size = (width, height)
    checks: list[PhotoCheck] = []

    def add(code: str, severity: Literal["retake", "note"], message: str, value: float = 0.0) -> None:
        checks.append(PhotoCheck(code=code, severity=severity, message=message, value=round(value, 3)))

    straight = (lambda points: lens.straighten(points, size)) if lens else (lambda points: np.asarray(points, dtype=np.float64))
    markers = detect_markers(image_bgr, dictionary, marker_ids)
    planes = [plane for plane in (MarkerPlane.of(marker, marker_cm) for marker in markers) if plane]
    if not planes:
        add("marker_missing", "retake", "No marker was found. Hold the printed marker flat beside the cut face, all of it in the photo.")

    if drawn is not None:
        outlines, source = [outline_by_hand(drawn)], "drawn"
    else:
        outlines, source = find_face(detector, image_bgr, markers, planes, tap), "tapped" if tap else "found"
    reading = EndReading(photo_size=size, source=source, marker_cm=marker_cm, lens=lens.name if lens else None)
    reading.checks = checks  # set, not passed: a model copies the lists it is made from, and more checks follow
    if not outlines:
        reading.source = "none"
        add("no_face", "retake", "No cut face was found. Fill the photo with one cut face, or tap on it.")
        return EndResult(reading)

    face, others = outlines[0], outlines[1:]
    reading.outline, reading.face_px = _points(face), round(face.diameter, 1)
    if face.touches_edge(width, height):
        add("face_cut_off", "retake", "Part of the cut face is outside the photo. Step back so all of it shows.")
    if face.solidity < MIN_SOLIDITY:
        add("face_hidden", "retake", "Something covers part of the cut face, or the outline is wrong. Clear it and take the photo again.", face.solidity)
    elif source != "drawn" and face.misfit > MAX_MISFIT:
        add("outline_odd", "retake", "The outline runs past the wood, or part of the face is hidden. Tap on the cut face to outline it again, or draw it.", face.misfit)
    if source != "drawn" and face.wobble > MAX_WOBBLE:
        add("outline_unsure", "note", "The edge of the wood is hard to see. Check the outline closely.", face.wobble)

    true_planes: list[tuple[MarkerPlane, EndSize]] = []  # with the bend of the lens taken out, when it is known
    outline_true = straight(face.points)
    for marker in markers:
        plane = MarkerPlane.of(marker.model_copy(update={"corners": [tuple(p) for p in straight(np.array(marker.corners))]}), marker_cm)
        if plane:
            true_planes.append((plane, size_of(plane.map(outline_true))))
    picture_plane = None
    if true_planes:
        errors = [plane.size_error(outline_true) for plane, _ in true_planes]
        best = int(np.argmin(errors))
        plane, reading.size = true_planes[best]
        focal = camera.focal_px(size)
        distance = plane.distance_cm(focal)
        reading.distance_cm = round(distance, 0) if distance else None
        checks.extend(check_plane(plane, outline_true, focal))
        apart = disagreement_pct([given.area_cm for _, given in true_planes])
        if apart > MAX_DISAGREEMENT_PCT:
            add("markers_disagree", "retake", "The two markers give different sizes. Hold both flat, level with the wood.", apart)
        # Markers on both sides of the face even out a photo taken from the side, so their mean is compared.
        slant = disagreement_pct([reading.size.area_cm, float(np.mean([p.diameter_if_marker_slants(outline_true) for p, _ in true_planes]))])
        if plane.photo_was_slanted(outline_true):
            slant = 0.0
        elif slant > MAX_DISAGREEMENT_PCT and not any(check.code == "marker_not_level" for check in checks):
            add("marker_not_level", "retake", NOT_LEVEL, slant)
        if not SIZE_RANGE_CM[0] <= reading.size.area_cm <= SIZE_RANGE_CM[1]:
            add("size_unlikely", "retake", f"{reading.size.area_cm:.0f} cm is not a likely size for a log. Tap on the cut face to outline it again.", reading.size.area_cm)
        share = math.sqrt(errors[best] ** 2 + face.wobble**2 + (apart / 200.0) ** 2 + (slant / 200.0) ** 2)
        reading.error_cm = round(share * reading.size.area_cm, 2)
        reading.markers = [
            MarkerUsed(marker_id=p.marker_id, corners=[(round(float(x), 2), round(float(y), 2)) for x, y in p.corners], side_px=round(p.side_px, 1), tilt_deg=round(p.tilt_deg, 1), diameter_cm=round(given.area_cm, 2))
            for p, given in true_planes
        ]
        if not any(check.code in ("marker_tilted", "marker_not_level", "marker_small") for check in checks):
            picture_plane = next(p for p in planes if p.marker_id == plane.marker_id)
        reading.choices = [Choice(outline=_points(o), diameter_cm=round(size_of(plane.map(straight(o.points))).area_cm, 1)) for o in others]
    else:
        reading.choices = [Choice(outline=_points(o)) for o in others]
    close = closeup(image_bgr, face, picture_plane)
    checks.extend(close.checks(min_face_px))
    return EndResult(reading, close)
