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
# The truck-bed region of a large photo, as (left, top, right, bottom) shares of the photo: away
# from the sky above and the floor glare below. The log finders search it, and the scene
# brightness is read from it, so both look at the same pixels.
SCENE_ROI = (0.18, 0.20, 0.90, 0.84)
# Median grey level of that region below which a photo with no stack found is called too dark.
# The sample photos read 69-107 and their copies at 40% light 27-42 (still counted once the
# exposure is lifted), at 30% 20-32 and at 25% 17-26.
MIN_SCENE_BRIGHTNESS = 30.0
# A side view of a load shows the logs' long sides: bark and grain lines that nearly all run the same
# way. A view from behind shows round end faces, whose rings and cracks run every way. Inside the
# circles the edge directions are measured with the structure tensor (see ``edge_alignment``):
# 0 = no preferred direction, 1 = every edge parallel. The three sample photos and their mirrored,
# blurred, shrunk and darkened copies read 0.02-0.09, a hazy handheld rear photo 0.19 (with five circles
# on the yard behind the truck), and a side view of a truck with its crops and mirror image 0.56-0.65.
# One side view is all the data there is for the far end, so check the limit on pilot photos.
MAX_EDGE_ALIGNMENT = 0.40
MIN_CIRCLES_FOR_VIEW = 5  # fewer circles say too little about which way the logs face


class PhotoCheck(BaseModel):
    """One thing to know about a photo."""

    code: str
    severity: Literal["retake", "note"]
    message: str
    value: Optional[float] = None


def scene_roi(height: int, width: int) -> tuple[int, int, int, int]:
    """The region ``(x1, y1, x2, y2)`` the log finders search when nothing tells them where the stack is.

    A small photo is searched whole; a large one (a phone photo) only in ``SCENE_ROI``.
    """
    if max(height, width) >= 1500:
        left, top, right, bottom = SCENE_ROI
        return (
            int(round(left * width)),
            int(round(top * height)),
            int(round(right * width)),
            int(round(bottom * height)),
        )
    return 0, 0, width, height


def scene_brightness(image_bgr: np.ndarray) -> float:
    """Median grey level (0-255) over the truck-bed region, found without knowing where any log is.

    The median, not the mean, so a patch of bright sky or glare does not hide a dark stack.
    The region is sampled on a coarse grid, which is plenty for a median and fast on 12 MP photos.
    """
    height, width = image_bgr.shape[:2]
    x1, y1, x2, y2 = scene_roi(height, width)
    step = max(1, int(round(max(x2 - x1, y2 - y1) / 600.0)))
    patch = image_bgr[y1:y2:step, x1:x2:step]
    if patch.size == 0:
        return 0.0
    return float(np.median(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)))


def edge_alignment(image_bgr: np.ndarray, circles: Sequence[Circle]) -> Optional[float]:
    """How parallel the edges are inside the circles: 0 (every direction alike) to 1 (all parallel).

    The structure tensor of the image gradient, summed over the inner 90% of every circle:
    ``sqrt((Jxx - Jyy)^2 + 4 Jxy^2) / (Jxx + Jyy)``. The photo is shrunk to 1200 px first so the
    answer does not depend on its resolution. ``None`` when there are too few circles to judge.
    """
    if len(circles) < MIN_CIRCLES_FOR_VIEW:
        return None
    height, width = image_bgr.shape[:2]
    scale = min(1.0, 1200.0 / max(height, width))
    gray = cv2.cvtColor(
        cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else image_bgr,
        cv2.COLOR_BGR2GRAY,
    )
    inside = np.zeros(gray.shape, dtype=np.uint8)
    for x, y, diameter in circles:
        cv2.circle(inside, (int(round(x * scale)), int(round(y * scale))), max(2, int(round(0.45 * diameter * scale))), 255, -1)
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.5).astype(np.float32)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)[inside > 0]
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)[inside > 0]
    jxx, jyy, jxy = float((gx * gx).sum()), float((gy * gy).sum()), float((gx * gy).sum())
    energy = jxx + jyy
    if energy <= 0.0:
        return None
    return float(np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy**2) / energy)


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
    view_alignment: Optional[float] = None,
) -> list[PhotoCheck]:
    """The checks for one photo, ``retake`` ones first.

    Args:
        image_bgr: The upright photo.
        circles: ``(x, y, diameter)`` of the stack logs found in it (may be empty).
        board: The reference board found in the photo, if any.
        board_expected: The system is set up for a reference board, so a photo without one is poor.
        has_other_scale: A fixed-camera scale is set, so a missing board is only worth a note.
        view_alignment: ``edge_alignment`` of the photo's circles when it has been measured; at or
            over ``MAX_EDGE_ALIGNMENT`` the photo is a side view and needs retaking.
    """
    height, width = image_bgr.shape[:2]
    checks: list[PhotoCheck] = []

    if view_alignment is not None and view_alignment >= MAX_EDGE_ALIGNMENT:
        checks.append(
            PhotoCheck(
                code="wrong_view", severity="retake", value=round(view_alignment, 3),
                message="This looks like a side view of the load: the logs show their long sides, not their ends. "
                "Photograph the truck from directly behind, so the round log ends face the camera.",
            )
        )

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

    if len(circles) == 0:
        # With no stack found there is no stack to measure, but a photo that is dark all over
        # is the likely reason, and the person should hear that and not only "no stack".
        scene = scene_brightness(image_bgr)
        if scene < MIN_SCENE_BRIGHTNESS:
            checks.append(
                PhotoCheck(
                    code="too_dark", severity="retake", value=round(scene, 1),
                    message="The photo is too dark to see the log ends. Use more light or the phone's flash, "
                    "or photograph it from the lit side.",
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


__all__ = [
    "PhotoCheck",
    "check_photo",
    "edge_alignment",
    "scene_brightness",
    "scene_roi",
    "sharpness",
    "verdict",
    "MIN_SHARPNESS",
]
