"""A cut face as a standard picture: upright, centred, always the same size, with everything else masked out.

TimberID compares these pictures, and the checks on focus and light are made on them, so a face photographed
from two metres and one from twenty are judged alike.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import cv2
import numpy as np

from src.photo_quality import PhotoCheck
from src.yard.calibration import MarkerPlane
from src.yard.face import Outline

SIDE = 360  # pixels
_FILL = 0.92  # share of the picture the face fills
_INNER = 0.96  # the very rim is left out: bark, shadow and the log behind it change
_FOCUS_SIDE = 200

# Set on 138 log ends of three real trucks (29 December 2026). As taken, every one of them reads 0.46 or more.
# The same ends blurred by 2 pixels read about 0.35 (0.22 to 0.47), so most of those are refused and none of the good.
MIN_FOCUS = 0.40
MIN_LIGHT = 28.0  # mean grey level
MAX_GLARE = 0.12  # share of the face that is burnt out


@dataclass(frozen=True)
class Closeup:
    """The standard picture of one cut face."""

    picture: np.ndarray  # SIDE x SIDE, BGR
    mask: np.ndarray  # 255 on the wood that is compared
    face_px: float  # how wide the face was in the photo
    focus: float
    light: float
    glare: float

    def checks(self, min_px: int) -> list[PhotoCheck]:
        """What makes this face hard to compare or to measure."""
        found: list[PhotoCheck] = []

        def add(code: str, severity: str, message: str, value: float) -> None:
            found.append(PhotoCheck(code=code, severity=severity, message=message, value=round(value, 3)))

        if self.face_px < min_px:
            add("face_small", "retake", "The cut face is too small in the photo. Step closer, or zoom in.", self.face_px)
        if self.light < MIN_LIGHT:
            add("too_dark", "retake", "The cut face is too dark. Use the flash, or move so your shadow is off it.", self.light)
        elif self.focus < MIN_FOCUS:
            add("blurry", "retake", "The photo is blurry. Hold the phone still, tap the cut face to focus, and take it again.", self.focus)
        if self.glare > MAX_GLARE:
            add("glare", "note", "Part of the cut face is washed out by the sun. Shade it if you can.", self.glare)
        return found


def _focus(gray: np.ndarray, mask: np.ndarray, face_px: float) -> float:
    """How crisp the wood is: fine detail beside the contrast of the whole face, so a dull photo is not called blurry.

    Looked at no larger than the face was in the photo: enlarging adds no detail.
    """
    side = int(min(_FOCUS_SIDE, max(48.0, face_px / _FILL)))
    small = cv2.resize(gray, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32)
    inside = cv2.erode(cv2.resize(mask, (side, side), interpolation=cv2.INTER_NEAREST), np.ones((5, 5), np.uint8)) > 0
    if inside.sum() < 100:
        return 0.0
    detail = cv2.Laplacian(small, cv2.CV_32F, ksize=1)[inside]
    contrast = (small - cv2.GaussianBlur(small, (0, 0), 6.0))[inside]
    return float(detail.std() / max(contrast.std(), 2.0))


def closeup(image_bgr: np.ndarray, outline: Outline, plane: Optional[MarkerPlane] = None) -> Closeup:
    """Cut one face out of a photo. With a marker's plane, a face seen at a slant is turned to face the camera."""
    center, diameter = outline.center, outline.diameter
    if plane is None:
        scale = _FILL * SIDE / diameter
        warp = np.array([[scale, 0, SIDE / 2 - scale * center[0]], [0, scale, SIDE / 2 - scale * center[1]], [0, 0, 1.0]])
    else:
        flat = Outline(plane.map(outline.points))
        middle, right = plane.map(np.array([center, center + (1.0, 0.0)]))
        turn = math.atan2(right[1] - middle[1], right[0] - middle[0])  # keep what was up in the photo up
        scale, (cx, cy) = _FILL * SIDE / flat.diameter, flat.center
        c, s = scale * math.cos(turn), scale * math.sin(turn)
        warp = np.array([[c, s, SIDE / 2 - c * cx - s * cy], [-s, c, SIDE / 2 + s * cx - c * cy], [0, 0, 1.0]]) @ plane.to_cm
    source, shrink = image_bgr, 0.7 * diameter / (_FILL * SIDE)
    if shrink > 1.0:  # a large photo is averaged down first; the warp alone would skip pixels
        x0, y0 = np.maximum(0, outline.points.min(axis=0) - 0.1 * diameter).astype(int)
        x1, y1 = (outline.points.max(axis=0) + 0.1 * diameter).astype(int) + 1
        part = image_bgr[y0:y1, x0:x1]
        source = cv2.resize(part, None, fx=1 / shrink, fy=1 / shrink, interpolation=cv2.INTER_AREA)
        fx, fy = part.shape[1] / source.shape[1], part.shape[0] / source.shape[0]
        warp = warp @ np.array([[fx, 0, x0 + 0.5 * fx - 0.5], [0, fy, y0 + 0.5 * fy - 0.5], [0, 0, 1.0]])
        edge = cv2.perspectiveTransform((outline.points - (x0, y0) + 0.5).reshape(-1, 1, 2) / (fx, fy) - 0.5, warp)
    else:
        edge = cv2.perspectiveTransform(outline.points.reshape(-1, 1, 2).astype(np.float64), warp)
    picture = cv2.warpPerspective(source, warp, (SIDE, SIDE), flags=cv2.INTER_LINEAR if shrink > 0.7 else cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_REPLICATE)
    inner = (edge.reshape(-1, 2) - SIDE / 2) * _INNER + SIDE / 2
    mask = np.zeros((SIDE, SIDE), dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(inner).astype(np.int32)], 255)
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    wood = gray[mask > 0]
    return Closeup(
        picture=picture,
        mask=mask,
        face_px=diameter,
        focus=_focus(gray, mask, diameter),
        light=float(wood.mean()) if wood.size else 0.0,
        glare=float((wood >= 250).mean()) if wood.size else 1.0,
    )


def disc(x: float, y: float, diameter: float) -> Outline:
    """The outline of a log end that is only known as a ring, as the rear photo count gives it."""
    angles = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    return Outline(np.column_stack([x + 0.5 * diameter * np.cos(angles), y + 0.5 * diameter * np.sin(angles)]))


def side_picture(image_bgr: np.ndarray) -> Closeup:
    """The middle of a photo of the bark as a standard picture. The log should fill the photo from edge to edge."""
    height, width = image_bgr.shape[:2]
    side = int(0.8 * min(height, width))
    y, x = (height - side) // 2, (width - side) // 2
    picture = cv2.resize(image_bgr[y : y + side, x : x + side], (SIDE, SIDE), interpolation=cv2.INTER_AREA if side > SIDE else cv2.INTER_CUBIC)
    mask, gray = np.full((SIDE, SIDE), 255, np.uint8), cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    return Closeup(picture, mask, float(side), _focus(gray, mask, side), float(gray.mean()), float((gray >= 250).mean()))
