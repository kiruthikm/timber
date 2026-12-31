"""From photo pixels to centimetres, by a printed marker held level with a cut face.

A square of known size gives more than one scale: its four corners give the plane it lies in, so a face in the
same plane is measured right even when the phone was not held square to it (``map``). That holds only when the
marker is flat against the wood's plane. A marker turned 30 degrees away from the face gives 47 cm for a log of
40 cm, and nothing in the marker itself shows it. So the size is also worked out as if only the marker were
slanted and the photo square to the face (``diameter_if_marker_slants``). Where the two agree, it does not matter
which was slanted. Where they do not, the face decides: cut faces are nearly round, so if it is clearly rounder in
the marker's plane than in the photo, the photo was slanted and the plane is right. Otherwise the photo is
taken again.

Neither shows a marker that is parallel to the face but some centimetres nearer: ``error_per_cm`` says what
that costs.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Optional, Sequence

import cv2
import numpy as np

from src.photo_quality import PhotoCheck
from src.reference_board import MarkerReading

MIN_MARKER_PX = 45.0  # narrower, one pixel of error in a corner is over 2% of the size
MAX_TILT_DEG = 40.0
NOTE_TILT_DEG = 25.0
MAX_GAP = 1.5  # between marker and face, in marker sides: further off, small errors in the corners grow
MAX_DISAGREEMENT_PCT = 5.0  # between the markers of one photo, and between the two ways to use a marker
MIN_ASPECT = 0.6  # a face flatter than this in the marker's plane does not lie in that plane
NOT_LEVEL = ("The marker is not in line with the cut face, or the photo was taken from the side, so the size would be wrong. "
             "Stand square to the face and hold the marker flat beside it, at the height of its middle.")
CORNER_ERROR_PX = 0.5  # how far a marker corner may be off, one standard deviation
CLOSE_CM = 130.0  # nearer, a marker a little out of level already costs much
_DRAWS = 80


def _map(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(points, dtype=np.float64).reshape(-1, 1, 2), matrix).reshape(-1, 2)


def _square(marker_cm: float) -> np.ndarray:
    return np.float32([[0, 0], [marker_cm, 0], [marker_cm, marker_cm], [0, marker_cm]])


@dataclass(frozen=True)
class MarkerPlane:
    """The plane of one marker: photo pixels in, centimetres out."""

    marker_id: int
    marker_cm: float
    corners: np.ndarray  # (4, 2) photo pixels
    to_cm: np.ndarray  # 3 x 3

    @classmethod
    def of(cls, reading: MarkerReading, marker_cm: float) -> Optional["MarkerPlane"]:
        corners = np.asarray(reading.corners, dtype=np.float32).reshape(-1, 2)
        if len(corners) != 4 or cv2.contourArea(corners) < 16.0:
            return None
        matrix = cv2.getPerspectiveTransform(corners, _square(marker_cm))
        return cls(reading.marker_id, marker_cm, corners.astype(np.float64), matrix)

    def map(self, points: np.ndarray) -> np.ndarray:
        return _map(self.to_cm, points)

    @property
    def center(self) -> np.ndarray:
        return self.corners.mean(axis=0)

    @property
    def side_px(self) -> float:
        return float(np.mean([np.linalg.norm(self.corners[i] - self.corners[(i + 1) % 4]) for i in range(4)]))

    @property
    def cm_per_px(self) -> tuple[float, float]:
        """Scale at the marker, across the slant (the true one) and along it (where the marker looks shorter)."""
        x, y = self.center
        here, right, down = self.map(np.array([[x, y], [x + 1.0, y], [x, y + 1.0]]))
        along, across = np.linalg.svd(np.column_stack([right - here, down - here]), compute_uv=False)
        return float(across), float(along)

    @property
    def tilt_deg(self) -> float:
        """How far the marker is turned away from the camera, from how much shorter it looks one way."""
        across, along = self.cm_per_px
        return math.degrees(math.acos(min(1.0, across / along))) if along > 0 else 90.0

    def gap_to(self, outline_cm: np.ndarray) -> float:
        """Smallest distance from the marker to an outline in its plane, in marker sides; 0 when they touch."""
        shape = outline_cm.astype(np.float32).reshape(-1, 1, 2)
        middles = [(self.marker_cm / 2, 0), (self.marker_cm, self.marker_cm / 2), (self.marker_cm / 2, self.marker_cm), (0, self.marker_cm / 2)]
        near = [-cv2.pointPolygonTest(shape, (float(x), float(y)), True) for x, y in [*_square(self.marker_cm), *middles]]
        return max(0.0, min(near)) / self.marker_cm

    def covers(self, outline_cm: np.ndarray) -> bool:
        """The marker lies on the face, so the outline cannot be trusted there."""
        middle = (self.marker_cm / 2, self.marker_cm / 2)
        return cv2.pointPolygonTest(outline_cm.astype(np.float32).reshape(-1, 1, 2), middle, False) >= 0

    def diameter_if_marker_slants(self, outline_px: np.ndarray) -> float:
        """The diameter of an outline if the photo was square to it and only the marker was slanted."""
        return 2.0 * math.sqrt(cv2.contourArea(np.asarray(outline_px, dtype=np.float32)) / math.pi) * self.cm_per_px[0]

    def photo_was_slanted(self, outline_px: np.ndarray) -> bool:
        """The face speaks for a slanted photo: it is rounder in the marker's plane, by at least half of what is possible."""
        across, along = self.cm_per_px
        gain = _roundness(self.map(outline_px)) - _roundness(outline_px)
        return gain > max(0.03, 0.5 * (1.0 - across / along))

    def distance_cm(self, focal_px: Optional[float]) -> Optional[float]:
        """How far away the marker was, when the lens is known. Rough: it assumes the marker faces the camera."""
        return None if not focal_px else focal_px * self.marker_cm / self.side_px

    def size_error(self, outline_px: np.ndarray) -> float:
        """One standard deviation of the diameter, as a share, from corners that may be half a pixel off."""
        rng = np.random.default_rng(0)
        areas = []
        for shift in rng.normal(0.0, CORNER_ERROR_PX, (_DRAWS, 4, 2)):
            matrix = cv2.getPerspectiveTransform((self.corners + shift).astype(np.float32), _square(self.marker_cm))
            areas.append(cv2.contourArea(_map(matrix, outline_px).astype(np.float32)))
        diameters = np.sqrt(np.asarray(areas))
        return float(diameters.std() / diameters.mean())


def error_per_cm(distance_cm: Optional[float]) -> Optional[float]:
    """Percent the size is off for each centimetre the marker is nearer or further than the face."""
    return None if not distance_cm else 100.0 / distance_cm


def _roundness(points: np.ndarray) -> float:
    _, axes, _ = cv2.fitEllipse(points.astype(np.float32).reshape(-1, 1, 2))
    return float(min(axes) / max(axes)) if max(axes) > 0 else 0.0


def check_plane(plane: MarkerPlane, outline_px: np.ndarray, focal_px: Optional[float] = None) -> list[PhotoCheck]:
    """What speaks against measuring this face in this marker's plane."""
    checks: list[PhotoCheck] = []

    def add(code: str, severity: str, message: str, value: float) -> None:
        checks.append(PhotoCheck(code=code, severity=severity, message=message, value=round(value, 3)))

    outline_cm = plane.map(outline_px)
    if plane.side_px < MIN_MARKER_PX:
        add("marker_small", "retake", "The marker is too small in the photo to measure by. Step closer, or zoom in.", plane.side_px)
    tilt = plane.tilt_deg
    if tilt > MAX_TILT_DEG:
        add("marker_tilted", "retake", "The marker is turned away from the camera. Stand square to the cut face and hold "
            "the marker flat against its edge, not on the ground.", tilt)
    elif tilt > NOTE_TILT_DEG:
        add("marker_slanted", "note", "The photo was taken at a slant. Standing square to the cut face measures better.", tilt)
    if plane.covers(outline_cm):
        add("marker_on_face", "retake", "The marker covers part of the cut face. Hold it right beside the face.", 0.0)
    else:
        gap = plane.gap_to(outline_cm)
        if gap > MAX_GAP:
            add("marker_far", "retake", "The marker is too far from the cut face. Hold it right beside the face.", gap)
    aspect = _roundness(outline_cm)
    if aspect < MIN_ASPECT:
        add("marker_not_level", "retake", NOT_LEVEL, aspect)
    distance = plane.distance_cm(focal_px)
    if distance is not None and distance < CLOSE_CM:
        add("too_close", "note", f"The phone was about {distance:.0f} cm away. From there each centimetre the marker is out of level "
            f"changes the size by {error_per_cm(distance):.1f}%. Stand about 3 metres away, and zoom in if you like.", distance)
    return checks


@dataclass(frozen=True)
class Lens:
    """The bend of one phone's lens, measured by ``scripts/calibrate_camera.py``."""

    name: str
    matrix: np.ndarray
    bend: np.ndarray
    size: tuple[int, int]  # width and height of the photos it was measured on

    def straighten(self, points: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """Points of a photo as they would lie without the bend. The phone may be held upright or on its side."""
        matrix = self.matrix.astype(float)
        if (size[0] > size[1]) != (self.size[0] > self.size[1]):
            matrix[[0, 1], 2] = matrix[[1, 0], 2]
        matrix[:2] *= max(size) / max(self.size)
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.undistortPoints(pts, matrix, self.bend, P=matrix).reshape(-1, 2)

    def fits(self, size: tuple[int, int]) -> bool:
        return abs(max(size) / min(size) - max(self.size) / min(self.size)) < 0.01


def lens_name(make: str, model: str, focal_35mm: Optional[float], zoom: float = 1.0) -> str:
    """Name of the file for a phone and one of its lenses; a phone has several, and zooming uses less of one."""
    words = re.sub(r"[^a-z0-9]+", "-", f"{make} {model}".lower()).strip("-") or "unknown"
    return words + (f"-{round(focal_35mm)}mm" if focal_35mm else "") + (f"-zoom{zoom:.1f}" if zoom > 1.05 else "")


def load_lens(folder: Path, name: str, size: tuple[int, int]) -> Optional[Lens]:
    """The lens of this phone for photos of this shape. None when it was never measured, which is usual."""
    try:
        saved = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
        lens = Lens(name, np.array(saved["matrix"], dtype=float), np.array(saved["bend"], dtype=float), tuple(saved["size"]))
    except (OSError, ValueError, KeyError):
        return None
    return lens if lens.fits(size) else None


def disagreement_pct(sizes: Sequence[float]) -> float:
    """Largest difference between the sizes the markers of one photo give, in percent of their middle."""
    return 0.0 if len(sizes) < 2 else 100.0 * (max(sizes) - min(sizes)) / float(np.median(sizes))
