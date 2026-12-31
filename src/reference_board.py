"""Scale from a printed ArUco marker of known size placed flat against the log ends.

Pixel sizes mean nothing without a known length in the same plane as the log ends. A marker
square printed at a known size and held flush against the stack gives that length. Its four
corners are found by OpenCV, so no one has to draw a line on the photo.

The scale is only right for logs at the same depth as the marker. Several markers also show
whether the board lies flat: when their scales disagree, the board is tilted or sits in front
of or behind the log ends, and the result carries a warning.
"""

from __future__ import annotations

import io
import math
import statistics
from typing import Optional, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field

# Markers whose scale differs from the median by more than this are not on the same plane.
_OUTLIER_SHARE = 0.25
# Markers that disagree by more than this make the scale doubtful (the volume doubles the error).
_SPREAD_WARNING_PCT = 8.0


class MarkerReading(BaseModel):
    """One marker found in a photo."""

    marker_id: int
    center_xy: tuple[float, float]
    side_px: float
    corners: list[tuple[float, float]] = Field(default_factory=list)


class BoardScale(BaseModel):
    """Centimetres per pixel from the markers found, and how well they agree."""

    cm_per_px: float
    marker_cm: float
    marker_count: int
    # (largest - smallest) / mean of the marker scales, in percent; 0 with a single marker.
    spread_pct: float
    ignored_count: int = 0
    warning: Optional[str] = None
    markers: list[MarkerReading] = Field(default_factory=list)


def _dictionary(name: str):
    value = getattr(cv2.aruco, name, None)
    if not isinstance(value, int):
        raise ValueError(f"Unknown ArUco dictionary {name!r}; use a name like DICT_4X4_50.")
    return cv2.aruco.getPredefinedDictionary(value)


def _side_px(corners: np.ndarray) -> float:
    """Mean length of the four sides of a marker, in pixels."""
    pts = corners.reshape(4, 2).astype(float)
    return float(np.mean([np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4)]))


def detect_markers(
    image_bgr: np.ndarray,
    dictionary_name: str = "DICT_4X4_50",
    allowed_ids: Optional[Sequence[int]] = None,
) -> list[MarkerReading]:
    """Find every ArUco marker of ``dictionary_name`` in a photo (optionally only some ids)."""
    if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
        raise ValueError("Invalid input image: expected non-empty BGR numpy array.")
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(_dictionary(dictionary_name), params)
    gray = image_bgr if image_bgr.ndim == 2 else cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    corner_sets, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return []
    keep = None if allowed_ids is None else {int(i) for i in allowed_ids}
    readings: list[MarkerReading] = []
    for quad, marker_id in zip(corner_sets, ids.reshape(-1)):
        if keep is not None and int(marker_id) not in keep:
            continue
        pts = quad.reshape(4, 2).astype(float)
        side = _side_px(pts)
        if not math.isfinite(side) or side <= 0.0:
            continue
        readings.append(
            MarkerReading(
                marker_id=int(marker_id),
                center_xy=(round(float(pts[:, 0].mean()), 2), round(float(pts[:, 1].mean()), 2)),
                side_px=round(side, 3),
                corners=[(round(float(x), 2), round(float(y), 2)) for x, y in pts],
            )
        )
    return sorted(readings, key=lambda m: m.marker_id)


def scale_from_markers(markers: Sequence[MarkerReading], marker_cm: float) -> Optional[BoardScale]:
    """Centimetres per pixel from markers of real side ``marker_cm``; ``None`` if there are none."""
    if not (math.isfinite(marker_cm) and marker_cm > 0.0):
        raise ValueError(f"marker_cm must be finite and positive, got {marker_cm}")
    if not markers:
        return None
    scales = [marker_cm / m.side_px for m in markers]
    median = statistics.median(scales)
    kept = list(markers)
    kept_scales = list(scales)
    if len(markers) >= 3:
        # With three or more, a marker that is far from the others is off the plane; drop it.
        pairs = [(m, s) for m, s in zip(markers, scales) if abs(s - median) <= _OUTLIER_SHARE * median]
        kept = [m for m, _ in pairs]
        kept_scales = [s for _, s in pairs]
    cm_per_px = statistics.median(kept_scales)
    spread = 0.0
    if len(kept_scales) > 1:
        spread = 100.0 * (max(kept_scales) - min(kept_scales)) / statistics.fmean(kept_scales)
    warning = None
    if spread > _SPREAD_WARNING_PCT:
        warning = (
            f"The markers disagree by {spread:.0f}%: the board is probably tilted or not level "
            "with the log ends, so the scale is doubtful."
        )
    return BoardScale(
        cm_per_px=round(cm_per_px, 6),
        marker_cm=marker_cm,
        marker_count=len(kept),
        spread_pct=round(spread, 2),
        ignored_count=len(markers) - len(kept),
        warning=warning,
        markers=kept,
    )


def find_board_scale(
    image_bgr: np.ndarray,
    marker_cm: float,
    dictionary_name: str = "DICT_4X4_50",
    allowed_ids: Optional[Sequence[int]] = None,
) -> Optional[BoardScale]:
    """Detect the reference markers in a photo and turn them into one scale, or ``None``."""
    return scale_from_markers(detect_markers(image_bgr, dictionary_name, allowed_ids), marker_cm)


def marker_image(marker_id: int, side_px: int, dictionary_name: str = "DICT_4X4_50") -> np.ndarray:
    """A grayscale picture of one marker (black square with its white cells), ``side_px`` wide."""
    if side_px < 16:
        raise ValueError("side_px must be at least 16.")
    return cv2.aruco.generateImageMarker(_dictionary(dictionary_name), int(marker_id), int(side_px))


def marker_cells(dictionary_name: str = "DICT_4X4_50") -> int:
    """Cells across a printed marker, border included (a 4x4 marker is 6 cells wide)."""
    return int(_dictionary(dictionary_name).markerSize) + 2


_A4_CM = (21.0, 29.7)
_DPI = 300


def board_pdf(marker_cm: float, marker_ids: Sequence[int], dictionary_name: str = "DICT_4X4_50") -> bytes:
    """An A4 page per marker, at its real size, with a line to check that the printer did not resize it."""
    cells = marker_cells(dictionary_name)
    margin_cm = (_A4_CM[0] - marker_cm) / 2
    if margin_cm < marker_cm / cells:  # detection needs a white border of one cell
        raise ValueError(f"A {marker_cm:g} cm marker does not fit on A4 with a white border. Use the script instead.")

    def px(cm: float) -> int:
        return round(cm / 2.54 * _DPI)

    big, small = ImageFont.load_default(px(0.7)), ImageFont.load_default(px(0.45))
    pages = []
    for position, marker_id in enumerate(marker_ids, start=1):
        page = Image.new("L", (px(_A4_CM[0]), px(_A4_CM[1])), 255)
        page.paste(Image.fromarray(marker_image(marker_id, px(marker_cm), dictionary_name)), (px(margin_cm), px(margin_cm)))
        draw = ImageDraw.Draw(page)
        top = 2 * margin_cm + marker_cm
        draw.text((px(margin_cm), px(top)), f"Size board, sheet {position} of {len(marker_ids)}", fill=0, font=big)
        lines = (
            "Print on A4 at 100% (actual size), not 'fit to page'.",
            f"Check with a ruler: the black square is {marker_cm:g} cm, the line below is 10 cm.",
            "Glue every sheet flat on one stiff, matt board. Keep the white border.",
            "Hold it level with the log ends, facing the camera.",
        )
        for number, line in enumerate(lines):
            draw.text((px(margin_cm), px(top + 1.1 + 0.65 * number)), line, fill=0, font=small)
        y = px(top + 4.2)
        draw.line((px(margin_cm), y, px(margin_cm + 10), y), fill=0, width=4)
        for end in (margin_cm, margin_cm + 10):
            draw.line((px(end), y - px(0.25), px(end), y + px(0.25)), fill=0, width=4)
        pages.append(page)
    output = io.BytesIO()
    pages[0].save(output, "PDF", resolution=_DPI, save_all=True, append_images=pages[1:])
    return output.getvalue()
