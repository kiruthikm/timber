"""Quick checks on a rear photo, so a bad one is retaken while the truck is still at the bay.

The audit can count a photo that is blurry, dark, cut off or taken without the reference board,
but the count and the cft from such a photo are not worth much. These checks run on the photo
and the logs found in it and say, in plain words, what to fix. A check is either:

* ``retake`` - the photo should be taken again, or
* ``note`` - worth knowing, but the photo is usable.

The limits were set from the three sample photos (12 megapixel phone shots), blurred, darkened
and brightened copies of them. They are a starting point: check them against the pilot photos.
"""

from __future__ import annotations

from typing import Literal, Optional, Sequence

import cv2
import numpy as np
from pydantic import BaseModel

from src.reference_board import BoardScale

Circle = tuple[float, float, float]  # centre x, centre y, diameter, in photo pixels

# Variance of the Laplacian over the stack, with the stack scaled to 1000 px wide and the
# brightness taken out (see ``sharpness``). The sample photos give 197-298; copies blurred by
# 2 px give 32-51 (mild, still counted), by 4 px 5-9, and by a 41 px motion blur 18-30. The
# limit sits between the mild and the clear blur, close to the motion-blur values.
MIN_SHARPNESS = 30.0
MIN_STACK_BRIGHTNESS = 45.0  # mean grey level (0-255) over the stack; samples 69-100, a copy at 35% light 24-35
MAX_DARK_SHARE = 0.25  # share of stack pixels at or below grey level 15
MAX_GLARE_SHARE = 0.05  # share of stack pixels at or above grey level 250; samples 0, a copy at 190% light 9-16%
EDGE_MARGIN = 0.25  # a log end this close to the photo edge (in diameters) means the stack is cut off
MIN_LOG_PX = 60.0  # logs narrower than this are too small to size well
MIN_SIDE_PX = 1200  # shortest side of the photo
MIN_BOARD_SIDE_RATIO = 0.85  # shortest / longest side of a marker; below this the board is turned away


class PhotoCheck(BaseModel):
    """One thing to know about a photo."""

    code: str
    severity: Literal["retake", "note"]
    message: str
    value: Optional[float] = None


def _stack_box(circles: np.ndarray) -> tuple[float, float, float, float]:
    half = circles[:, 2] / 2.0
    return (
        float((circles[:, 0] - half).min()),
        float((circles[:, 1] - half).min()),
        float((circles[:, 0] + half).max()),
        float((circles[:, 1] + half).max()),
    )


def sharpness(gray_crop: np.ndarray) -> float:
    """Variance of the Laplacian with the crop scaled to 1000 px wide, so photos can be compared.

    A dark photo has a smaller Laplacian simply because everything is darker, so the result is
    divided by the squared brightness (relative to a mid-dark grey of 80) to leave only focus.
    """
    scale = 1000.0 / max(1, gray_crop.shape[1])
    resized = cv2.resize(gray_crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    brightness = max(float(resized.mean()), 1.0)
    return float(cv2.Laplacian(resized, cv2.CV_64F).var()) / (brightness / 80.0) ** 2


def _board_side_ratio(board: BoardScale) -> Optional[float]:
    """The most turned-away marker: shortest side over longest side (1.0 = facing the camera)."""
    ratios = []
    for marker in board.markers:
        if len(marker.corners) != 4:
            continue
        pts = np.asarray(marker.corners, dtype=float)
        sides = [float(np.linalg.norm(pts[i] - pts[(i + 1) % 4])) for i in range(4)]
        if max(sides) > 0:
            ratios.append(min(sides) / max(sides))
    return min(ratios) if ratios else None


def check_photo(
    image_bgr: np.ndarray,
    circles: Sequence[Circle],
    board: Optional[BoardScale] = None,
    board_expected: bool = False,
    has_other_scale: bool = False,
) -> list[PhotoCheck]:
    """The checks for one photo, ``retake`` ones first.

    Args:
        image_bgr: The upright photo.
        circles: ``(x, y, diameter)`` of the stack logs found in it (may be empty).
        board: The reference board found in the photo, if any.
        board_expected: The system is set up for a reference board, so a photo without one is poor.
        has_other_scale: A fixed-camera scale is set, so a missing board is only worth a note.
    """
    height, width = image_bgr.shape[:2]
    checks: list[PhotoCheck] = []

    if min(height, width) < MIN_SIDE_PX:
        checks.append(
            PhotoCheck(
                code="low_resolution", severity="note", value=float(min(height, width)),
                message=f"The photo is only {width} x {height} pixels. Small or distant logs may be missed; "
                "use the phone's full resolution.",
            )
        )

    if board_expected:
        if board is None:
            checks.append(
                PhotoCheck(
                    code="board_missing", severity="note" if has_other_scale else "retake",
                    message="The reference board was not found. Hold it flat against the log ends, facing the camera, "
                    "with all of it in the photo."
                    + (" The camera setup scale is used instead." if has_other_scale else " Without it the cft has no real scale."),
                )
            )
        else:
            ratio = _board_side_ratio(board)
            if ratio is not None and ratio < MIN_BOARD_SIDE_RATIO:
                checks.append(
                    PhotoCheck(
                        code="board_tilted", severity="retake", value=round(ratio, 3),
                        message="The reference board is turned away from the camera, so the scale is off. "
                        "Hold it square to the camera, flat against the log ends.",
                    )
                )

    if len(circles) > 0:
        arr = np.asarray(circles, dtype=float).reshape(-1, 3)
        x0, y0, x1, y1 = _stack_box(arr)
        median = float(np.median(arr[:, 2]))

        margin = EDGE_MARGIN * median
        cut = [name for name, gap in (("left", x0), ("top", y0), ("right", width - x1), ("bottom", height - y1)) if gap < margin]
        if cut:
            checks.append(
                PhotoCheck(
                    code="stack_cut_off", severity="retake",
                    message=f"The stack runs off the {' and '.join(cut)} edge of the photo, so logs are missing. "
                    "Step back until the whole stack fits with some space around it.",
                )
            )

        left, top = max(0, int(round(x0))), max(0, int(round(y0)))
        right, bottom = min(width, int(round(x1))), min(height, int(round(y1)))
        if right - left >= 20 and bottom - top >= 20:
            gray = cv2.cvtColor(image_bgr[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
            focus = sharpness(gray)
            if focus < MIN_SHARPNESS:
                checks.append(
                    PhotoCheck(
                        code="blurry", severity="retake", value=round(focus, 1),
                        message="The photo is blurry. Hold the phone still, let it focus on the log ends, and take it again.",
                    )
                )
            brightness = float(gray.mean())
            dark_share = float((gray <= 15).mean())
            glare_share = float((gray >= 250).mean())
            if brightness < MIN_STACK_BRIGHTNESS or dark_share > MAX_DARK_SHARE:
                checks.append(
                    PhotoCheck(
                        code="too_dark", severity="retake", value=round(brightness, 1),
                        message="The stack is too dark to see the log ends. Use more light or the phone's flash, "
                        "or photograph it from the lit side.",
                    )
                )
            if glare_share > MAX_GLARE_SHARE:
                checks.append(
                    PhotoCheck(
                        code="glare", severity="note", value=round(glare_share, 3),
                        message=f"{100 * glare_share:.0f}% of the stack is washed out by glare or sun. "
                        "Logs there may be missed; shade the stack or change the angle.",
                    )
                )

        if median < MIN_LOG_PX:
            checks.append(
                PhotoCheck(
                    code="logs_small", severity="note", value=round(median, 1),
                    message=f"The logs are only about {median:.0f} pixels wide. Stand closer so the diameters can be measured well.",
                )
            )

    order = {"retake": 0, "note": 1}
    return sorted(checks, key=lambda check: order[check.severity])


def verdict(checks: Sequence[PhotoCheck]) -> Literal["retake", "ok"]:
    """``retake`` if any check says so, else ``ok``."""
    return "retake" if any(c.severity == "retake" for c in checks) else "ok"


__all__ = ["PhotoCheck", "check_photo", "sharpness", "verdict", "MIN_SHARPNESS"]
