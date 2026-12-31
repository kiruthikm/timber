"""Rear-view timber truck cross-section audit pipeline."""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
import math
import re
from pathlib import Path
from typing import Any, Literal, Optional
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.detector import DetectionOutput, TimberDetector, is_out_of_memory
from src.log_outlines import (
    MAX_GROWTHS,
    MIN_NEARER_ENDS,
    OUTLINE_REACH,
    LogOutline,
    bitten_logs,
    drop_dark_gaps,
    drop_loose_oddities,
    grid_points,
    grown_region,
    merge_outlines,
    moved,
    nearer_ends,
    outline_from_mask,
    select_log_ends,
    stack_region,
    with_local_contrast,
)
from src.geometry import classify_batch_sizes, estimate_circle_diameter_px
from src.schemas import AppConfig, RearAuditReport, RearLogRecord, SizeFlag
from src.photo_quality import (
    MAX_EDGE_ALIGNMENT,
    PhotoCheck,
    check_photo,
    edge_alignment,
    scene_brightness,
    scene_roi,
)
from src.reference_board import BoardScale, find_board_scale
from src.volume import LoadVolume, estimate_load_volume

DetectionMethod = Literal["primary", "hough", "contour", "rescue", "outline", "floor_pole"]

logger = logging.getLogger(__name__)


@dataclass
class _LogCandidate:
    """Internal geometric representation for a candidate log end-face or floor pole."""

    center_xy: tuple[float, float]
    diameter_px: float
    circularity: float
    area_px: float
    confidence: float
    method: DetectionMethod
    mask: Optional[np.ndarray] = None
    ring_support: float = 1.0
    rect_box: Optional[np.ndarray] = None
    # How much of the drawn circle's rim lies on a clear edge; measured once, on the final circles.
    rim_edge_cover: Optional[float] = None


# A small file can unpack into a picture that fills the memory. Phones save 12 to 50 megapixels.
MAX_PHOTO_MEGAPIXELS = 64
_TOO_MANY_PIXELS = (
    f"This photo has too many pixels (the limit is {MAX_PHOTO_MEGAPIXELS} megapixels). "
    "Use the phone's normal photo mode."
)


def load_image_bgr(image_path: str | Path) -> np.ndarray:
    """Load an image file as an upright OpenCV BGR array respecting EXIF orientation.

    Args:
        image_path: Path to the source image file.

    Returns:
        Contiguous ``(H, W, 3)`` ``uint8`` BGR numpy array.

    Raises:
        FileNotFoundError: If ``image_path`` does not exist.
        ValueError: If the image is too large or cannot be decoded into a valid 3-channel array.
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")

    try:
        with Image.open(path) as img:
            if img.width * img.height > MAX_PHOTO_MEGAPIXELS * 1_000_000:
                raise ValueError(_TOO_MANY_PIXELS)
            upright = ImageOps.exif_transpose(img)
            rgb = np.asarray(upright.convert("RGB"), dtype=np.uint8)
    except Image.DecompressionBombError as exc:  # Pillow refuses the largest ones by itself
        raise ValueError(_TOO_MANY_PIXELS) from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"{path.name} could not be read as a photo. Use a JPG or PNG file.") from exc

    if rgb.size == 0 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"{path.name} holds no usable picture.")

    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _circle_iou(
    center_a: tuple[float, float],
    radius_a: float,
    center_b: tuple[float, float],
    radius_b: float,
) -> float:
    """Compute exact intersection-over-union between two 2D circles."""
    if radius_a <= 0.0 or radius_b <= 0.0:
        return 0.0

    dist = math.hypot(center_a[0] - center_b[0], center_a[1] - center_b[1])
    if dist >= radius_a + radius_b:
        return 0.0

    area_a = math.pi * radius_a * radius_a
    area_b = math.pi * radius_b * radius_b
    if dist <= abs(radius_a - radius_b):
        inter = min(area_a, area_b)
        union = max(area_a, area_b)
        return float(inter / union) if union > 0.0 else 0.0

    d2 = dist * dist
    r1_2 = radius_a * radius_a
    r2_2 = radius_b * radius_b
    cos1 = max(-1.0, min(1.0, (d2 + r1_2 - r2_2) / (2.0 * dist * radius_a)))
    cos2 = max(-1.0, min(1.0, (d2 + r2_2 - r1_2) / (2.0 * dist * radius_b)))
    term = max(
        0.0,
        (-dist + radius_a + radius_b)
        * (dist + radius_a - radius_b)
        * (dist - radius_a + radius_b)
        * (dist + radius_a + radius_b),
    )
    inter = r1_2 * math.acos(cos1) + r2_2 * math.acos(cos2) - 0.5 * math.sqrt(term)
    union = area_a + area_b - inter
    return float(max(0.0, min(1.0, inter / union))) if union > 0.0 else 0.0


def _is_overlapping_candidate(
    cand: _LogCandidate,
    existing: list[_LogCandidate],
    iou_threshold: float = 0.35,
    concentric_ratio: float = 0.85,
) -> bool:
    """Return True if ``cand`` duplicates or sits concentric inside an existing log."""
    r_cand = 0.5 * cand.diameter_px
    for kept in existing:
        r_kept = 0.5 * kept.diameter_px
        dist = math.hypot(
            cand.center_xy[0] - kept.center_xy[0],
            cand.center_xy[1] - kept.center_xy[1],
        )
        # Reject concentric inner growth-ring detections as well as overlapping duplicates.
        if dist < concentric_ratio * max(r_cand, r_kept) or dist < 0.80 * (r_cand + r_kept):
            return True
        if _circle_iou(cand.center_xy, r_cand, kept.center_xy, r_kept) >= iou_threshold:
            return True
    return False


# With fewer circles than this their sizes and gaps cannot tell a log stack from other round shapes.
MIN_LOGS_TO_JUDGE_STACK = 5


def _looks_like_log_stack(candidates: list[_LogCandidate]) -> bool:
    """False when circles vary widely in size and overlap, which real log ends do not.

    A rule of thumb that does not catch every non-stack photo. On the sample truck
    the size spread is 0.15-0.18 and on rejected non-stack photos 0.29-0.71.
    """
    if len(candidates) < MIN_LOGS_TO_JUDGE_STACK:
        return True
    diameters = np.array([c.diameter_px for c in candidates])
    centers = np.array([c.center_xy for c in candidates])
    gaps = np.hypot(*(centers[:, None, :] - centers[None, :, :]).transpose(2, 0, 1))
    gaps -= 0.5 * (diameters[:, None] + diameters[None, :])
    np.fill_diagonal(gaps, np.inf)
    overlapping = float(np.median(gaps.min(axis=1))) < -0.08 * float(np.median(diameters))
    uneven = float(diameters.std() / diameters.mean()) > 0.23
    return not (uneven and overlapping)


# --- Rescue pass: logs the circle finders miss because their outline is faint -----------------
# A missed log leaves a hole in the stack where a log-sized disc fits and no accepted log
# lies. An empty gap between logs looks the same to the geometry, so a hole is only kept when
# the image shows a log there: an outline all the way round, with the inside brighter than
# the outside (a log end lit against dark gaps; the walls of an empty gap are the reverse).
_RESCUE_MIN_EXISTING = 8  # needs a stack of accepted logs to reason about
_RESCUE_SIZE_BAND = (0.65, 1.35)  # accepted radius as a share of the median radius
_RESCUE_EDGE_CONTRAST = 12.0  # edge strength in grey levels x pixels (see _snap_outline)
# Set from the three hand-checked photos. Evidence is the mean of edge cover (share of the
# outline with a strong edge) and lit face (share of it with the inside brighter than the
# outside). The logs checked by hand scored 0.72-0.86; the strongest other leftover outline
# that fits between logs scored 0.41. The cut-off sits between the two, with floors so one
# very strong measure cannot carry a weak one. A small sample, so worth rechecking on new
# photos (scripts/eval_rear_corrections.py). The cut-offs were lowered from 0.62 / 0.50 for a dark
# log half behind the floor logs (it scores 0.58 / 0.50). Every other outline that passes the
# remaining checks without being a log scored 0.38 or less on the three photos, and the one
# non-log that reached 0.55 fails the lit-face check.
_RESCUE_MIN_EVIDENCE = 0.55
_RESCUE_MIN_EDGE_COVER = 0.45
_RESCUE_MIN_LIT_FACE = 0.45
_RESCUE_MAX_FIT_RMS = 0.10  # outline deviation from the fitted circle, as a share of the radius
# A missing log is surrounded by logs, so no direction around it may be open for more than this.
# A log lying on the truck floor has stack logs only above it (about 250 degrees open); the
# misses checked by hand had 58-90 degrees.
_RESCUE_MAX_OPEN_SECTOR_DEG = 200.0
# A log half behind the floor logs leaves a hole open towards the floor (about 240 degrees) whose
# centre sits below the log, and its rim only attracts a snap that starts within a quarter of a
# radius of its centre. So a seed is dropped only past this angle, and a seed more open than
# _RESCUE_MAX_OPEN_SECTOR_DEG is tried from a grid of starts around it; the outline found from any
# start still has to be closed in by neighbours.
_RESCUE_MAX_SEED_OPEN_SECTOR_DEG = 260.0
_RESCUE_EDGE_STARTS = tuple(
    (0.25 * i, 0.25 * j) for i in range(-3, 4) for j in range(-3, 4) if math.hypot(i, j) * 0.25 <= 0.8
)
# An accepted outline is then polished: a snap can settle on a ring a little off the log's centre
# (one rescued log came out 30 px off, a few percent small), so a few starts around it are tried
# and the best-scoring outline replaces it when it scores clearly higher.
_RESCUE_POLISH_OFFSETS = tuple((0.2 * a, 0.2 * b) for a in (-1, 0, 1) for b in (-1, 0, 1))
_RESCUE_POLISH_RADII = (0.9, 1.0, 1.1)
_RESCUE_POLISH_MARGIN = 0.02  # evidence the polished outline must gain
_RESCUE_POLISH_MAX_SHIFT = 0.4  # of the radius
_RESCUE_MAX_SHARE = 0.15  # never add more than this share of the logs already accepted
_RESCUE_MAX_SEEDS = 60  # bounds the work on a busy photo (holes come first, then rejected circles)
_RESCUE_STARTS = ((0.0, 0.0), (-0.45, 0.0), (0.45, 0.0), (0.0, -0.45), (0.0, 0.45))

# A log on the outer edge of the stack has no logs on its open side, so it fails the checks above
# (open sector over 200 degrees), and no hole peak ever forms next to it (free space only grows
# outward). It is looked for separately: seeds touching the outside of the accepted logs, and a
# stricter outline test in place of the open-sector limit. Everything else must be clearer: a good
# rim all the way round, a round outline, a log-sized circle that touches an accepted log. Set from
# 4 photos (3 of one scene, 1 hazy rear photo) scored through 19 variants: tuned on the three sample
# photos alone, the rule found 7-9 logs the audit missed on the hazy photo and added no circle that
# was not a log on either scene; tuned on the hazy photo alone it added false circles on the others.
_EDGE_SIZE_BAND = (0.80, 1.20)  # radius as a share of the median radius
_EDGE_MIN_EVIDENCE = 0.55
_EDGE_MIN_COVER = 0.60
_EDGE_MIN_LIT_FACE = 0.40
_EDGE_MAX_FIT_RMS = 0.08
_EDGE_MAX_TOUCH_GAP = 0.25  # an accepted log's edge must lie within this many median diameters
_EDGE_SEED_DIRECTIONS = 12  # seeds are placed around each accepted log
_EDGE_MAX_SEEDS = 120  # bounds the work on a busy photo

# --- SAM check: a second opinion on the circles and on logs that are missing -------------------
# The shape finders judge a log by its rim. SAM judges it by what it looks like as a whole, which fails
# differently, so the two together catch what either alone misses. Once the count is settled SAM is
# asked for the mask at each circle's centre and at the spots a log could be missing (holes in the
# stack, and just outside its edge). Only a *clean* mask is used: its area, taken as a disc, must overlap
# the mask itself by at least _SAM_MIN_ROUNDNESS (masks that bleed into a log's long side or are cut by
# something in front score 0.66-0.73 on the sample photos, sound ones 0.86-0.93).
#  * A circle whose clean mask is centred more than _SAM_MOVE_SHIFT diameters away covers a different
#    patch than its log (one edge log read 60 px, 24 px off its 88 px mask) and is moved onto the mask,
#    but only when the image backs the new place clearly (see _SAM_MOVE_MIN_COVER).
#    Sizes are NOT taken from the mask otherwise: it runs 2% larger on average, includes bark, and
#    where it disagrees with a circle by 10-25% it is as often wrong as right.
#  * A clean mask of a log's size that touches the stack and overlaps no circle is added. On the three
#    sample photos and the hazy rear photo (411 prompts) this added exactly the two logs that were
#    missing and no other circle, with the same two found for any roundness cut-off from 0.80 to 0.90.
_SAM_MIN_EXISTING = 8
_SAM_MIN_ROUNDNESS = 0.85
_SAM_ADD_SIZE_BAND = (0.80, 1.25)  # of the median diameter
_SAM_MOVE_SIZE_BAND = (0.65, 1.35)  # a mask this far from the median is not this load's log
_SAM_MOVE_SHIFT = 0.20  # of the circle's diameter
# A move says the old circle sits on the wrong patch, so the image must back the new place clearly: its
# rim edge cover (see _rim_edge_cover) at least this high and this much above the old circle's. The mask
# alone is not enough: on a flipped copy of the hazy photo a 62 px circle was "moved" onto a 95 px mask
# that had spilled into the log behind (rim 0.42 -> 0.67), where the log is about 75 px. The one move that
# was right (an edge log, 0.50 -> 0.86) clears both limits; the borderline ones (0.75 -> 0.51, 0.65 -> 0.57)
# do not. One real case, so recheck on pilot photos.
_SAM_MOVE_MIN_COVER = 0.75
_SAM_MOVE_COVER_GAIN = 0.15
#  * A circle that spills into the dark gap beside its log is shrunk onto the mask. What marks a spill is
#    that the part of the circle outside the mask is clearly darker than the log face (the dark gap, or the
#    truck wall); where the circle is right and SAM has only found the log's heart, that part is wood and
#    about as bright as the face. Measured as the mean grey of the crescent over the mean grey of the
#    face: 0.67-0.73 on the five spills known (the sample photos have two such logs, 240/239/228 px in the
#    three photos and 267 px in one; the hazy photo one, 104 px on an 87 px log), against a median of 0.96
#    and 4.4% under 0.80 for 1584 artificial heart-only masks laid on correct circles. The mask must also
#    be round enough (rim cover does not help: 0.49-0.79 after shrinking, 0.57-0.72 before, a dark log has a
#    weak rim), at least _SAM_SHRINK_MAX_RATIO of the circle's size, and lie inside the circle. By eye the
#    mask is right in all five, and nothing else on the four photos qualified (about 150 circles). Five
#    cases are all there is, so recheck on pilot photos.
_SAM_SHRINK_MIN_ROUNDNESS = 0.80  # looser than for a move: a dark log's mask is a little ragged
_SAM_SHRINK_MAX_RATIO = 0.90  # mask diameter over circle diameter
_SAM_SHRINK_MAX_OFFSET = 0.20  # centre offset, in circle diameters
_SAM_SHRINK_MIN_INSIDE = 0.85  # share of the mask's disc that lies inside the circle
_SAM_SHRINK_MAX_CRESCENT = 0.76  # grey of the crescent over grey of the face
_SAM_MAX_TOUCH_GAP = 0.25  # of the median diameter, from an added log's edge to an accepted log's
_SAM_MAX_ADDED_SHARE = 0.15  # never add more than this share of the circles already accepted
# Circles that SAM sees nothing round under are not log ends: on a side view of a truck the finders drew
# 44 circles on bark, wheels and soil and SAM agreed with 3 (0.07); on rear photos it agreed with
# 0.47-1.00 of them, even where a third of the circles were wrong. Later, ten photos of loaded trucks gave
# 0.415-0.94 (the lowest with 25 of 56 circles wrong), and a picture from a game 0.30, which 0.25 let through.
# One such picture is all there is, so the limit stays nearer to it than to the trucks' photos: refusing a
# real stack costs more than a wrong count that a person looks at.
_SAM_MIN_CONFIRMED_SHARE = 0.35
_SAM_CONFIRM_SIZE_BAND = (0.7, 1.4)  # mask diameter over circle diameter
_SAM_CONFIRM_SHIFT = 0.25  # centre offset, in circle diameters
_SAM_MAX_PROMPTS = 300  # bounds the time and memory of one SAM call (about 0.8 MB of masks each)


@dataclass(frozen=True)
class _MaskDisc:
    """The disc with the area and centre of a mask, and how well the mask fills it (0-1)."""

    center_xy: tuple[float, float]
    diameter_px: float
    roundness: float


def _mask_disc(mask: np.ndarray, x: float, y: float) -> Optional[_MaskDisc]:
    """The piece of ``mask`` that holds the point (x, y), as a disc and its roundness; None if there is none.

    Roundness is the overlap of the piece with the disc of its own area centred on it (intersection over
    union): 1.0 for a perfect disc, lower for a mask with a tail, a flat cut or a ragged edge.
    """
    height, width = mask.shape[:2]
    px, py = int(round(x)), int(round(y))
    if not (0 <= px < width and 0 <= py < height) or not mask[py, px]:
        return None
    _, labels = cv2.connectedComponents(mask.astype(np.uint8))
    piece = labels == labels[py, px]
    area = float(piece.sum())
    if area < 30.0:
        return None
    ys, xs = np.nonzero(piece)
    cx, cy = float(xs.mean()), float(ys.mean())
    diameter = 2.0 * math.sqrt(area / math.pi)
    # Compare inside the piece's bounding box padded by the disc, not the whole photo.
    x0, x1 = int(max(0, min(xs.min(), cx - diameter / 2) - 1)), int(min(width, max(xs.max(), cx + diameter / 2) + 2))
    y0, y1 = int(max(0, min(ys.min(), cy - diameter / 2) - 1)), int(min(height, max(ys.max(), cy + diameter / 2) + 2))
    gy, gx = np.ogrid[y0:y1, x0:x1]
    disc = (gx - cx) ** 2 + (gy - cy) ** 2 <= (diameter / 2.0) ** 2
    window = piece[y0:y1, x0:x1]
    union = float((window | disc).sum())
    return _MaskDisc((cx, cy), diameter, float((window & disc).sum()) / union if union else 0.0)


def _crescent_ratio(
    gray: np.ndarray,
    circle_xy: tuple[float, float],
    circle_diameter: float,
    disc_xy: tuple[float, float],
    disc_diameter: float,
) -> Optional[float]:
    """Mean grey of the part of a circle outside a smaller disc, over that of the part inside both; None if too small."""
    height, width = gray.shape[:2]
    half = 0.5 * circle_diameter
    x0, x1 = int(max(0, circle_xy[0] - half - 2)), int(min(width, circle_xy[0] + half + 3))
    y0, y1 = int(max(0, circle_xy[1] - half - 2)), int(min(height, circle_xy[1] + half + 3))
    if x1 <= x0 or y1 <= y0:
        return None
    gy, gx = np.ogrid[y0:y1, x0:x1]
    in_circle = (gx - circle_xy[0]) ** 2 + (gy - circle_xy[1]) ** 2 <= half**2
    in_disc = (gx - disc_xy[0]) ** 2 + (gy - disc_xy[1]) ** 2 <= (0.5 * disc_diameter) ** 2
    crescent, face = in_circle & ~in_disc, in_circle & in_disc
    if crescent.sum() < 30 or face.sum() < 30:
        return None
    window = gray[y0:y1, x0:x1].astype(np.float32)
    return float(window[crescent].mean() / max(1.0, float(window[face].mean())))


def _share_inside(inner_xy: tuple[float, float], inner_diameter: float, outer_xy: tuple[float, float], outer_diameter: float) -> float:
    """Share (0-1) of the inner disc's area that lies inside the outer disc."""
    r_in, r_out = 0.5 * inner_diameter, 0.5 * outer_diameter
    if r_in <= 0.0:
        return 0.0
    iou = _circle_iou(inner_xy, r_in, outer_xy, r_out)
    area_in, area_out = math.pi * r_in * r_in, math.pi * r_out * r_out
    return iou * (area_in + area_out) / (1.0 + iou) / area_in


# --- Refinement pass: the size of each circle the finders accept ------------------------------
# Hough circles are found on a photo shrunk to 1024 px and can lock onto a neighbour's rim or a
# ring inside the log, so one log measured on three near-identical photos came out up to 25%
# apart (volume goes with the diameter squared). The refinement snaps each circle onto the
# outline it started on, in the full-size photo, and keeps the snapped circle only when that
# outline is clear and close to the circle the finder drew; otherwise the finder's circle stays.
# Limits chosen by eye on the three sample photos: they keep the snaps that fit the visible rim
# and leave the finder's circle where the snapped one grew past it (a dark log, and a log half
# behind a cloth).
_REFINE_METHODS = ("hough", "contour")  # model masks and floor poles are left as they are
_RIM_METHODS = ("hough", "contour", "rescue", "outline")  # circles found by shape: no model confidence
_REFINE_MIN_EXISTING = 5
_REFINE_MIN_EDGE_COVER = 0.50
_REFINE_MAX_FIT_RMS = 0.08  # a clear rim is round; a rim that is not leaves the finder's circle
_REFINE_RADIUS_BAND = (0.75, 1.30)  # snapped radius as a share of the finder's radius
_REFINE_MAX_SHIFT = 0.25  # how far the centre may move, as a share of the diameter

# --- Settling pass: finish what one snap could not ---------------------------------------------
# One snap looks only between 0.7 and 1.3 times the circle's radius, so a finder circle drawn on a
# ring well inside the log (or on a neighbour's rim) stops on the first ring it meets, part of the
# way to the log's own rim. On the three sample photos that left 3 of 144 readings 13-23% off
# the same log in the other photos. Snapping again from where the circle landed, until it stops
# moving, reaches the rim. It runs after the rescue, so it moves circles but can never change
# which logs are counted: the rescue judges holes by the neighbours' sizes, and changing them
# earlier lost the dark log behind the floor logs in one photo and added a false one in another.
# Starting the snap from several sizes and keeping the most complete ring was tried and was
# worse (it sometimes kept a neighbour's rim), so each circle is only followed from where it is.
_SETTLE_RADIUS_BAND = (0.7, 1.6)  # settled radius as a share of the radius the pass started with
_SETTLE_MAX_ROUNDS = 4  # snaps in a row for one circle
_SETTLE_STILL = 0.02  # a snap that moves the radius less than this share has settled
_SETTLE_MAX_SHIFT = 0.35  # how far the centre may move in one sweep, as a share of the new diameter
_SETTLE_SWEEPS = 2  # a second sweep lets a circle grow once a neighbour has shrunk out of its way

# --- Regrow pass: a thin reading that is really a ring inside the log ---------------------------
# A snap only follows the outline it starts on, and it moves the centre a little at a time. A circle
# drawn on a ring well inside a log (the bright heart of the end face) is a clean round edge, so every
# check passes it, yet the log's own rim is outside the snap's reach and its centre is off to one side.
# Such a circle reads far under its neighbours and is flagged THIN. This pass takes only the circles
# below the THIN limit and searches wider: starts from the typical log size, with the centre moved
# off in eight directions. A bigger outline replaces the thin circle only when it passes the rescue's
# checks for a log, has a clearer rim than the circle it replaces, encloses that circle (the thin one
# really is a ring inside it) and runs into no neighbour. Only a circle's centre and size can change,
# so the same logs stay in the list (the reading order is worked out afterwards, from the new centres).
_REGROW_METHODS = _RIM_METHODS
_REGROW_MIN_GROWTH = 1.12  # the new radius as a share of the thin circle's: a real step, not a nudge
_REGROW_MAX_SIZE = 1.30  # the new radius as a share of the typical radius
_REGROW_COVER_MARGIN = 0.05  # the new rim must be this much clearer than the thin circle's ...
_REGROW_CLEAR_COVER = 0.90  # ... or at least this clear (a rim cannot be much clearer than a ring that is already near 1.0)
_REGROW_ENCLOSE = 1.10  # the thin circle must fit inside the new one, within this share of its radius
_REGROW_START_RADII = (0.85, 1.0, 1.15)  # snap starts, as a share of the typical radius
_REGROW_OFFSETS = ((0.0, 0.0),) + tuple(
    (share * math.cos(math.radians(angle)), share * math.sin(math.radians(angle)))
    for share in (0.2, 0.4)
    for angle in range(0, 360, 45)
)  # snap starts for the centre, as a share of the typical radius


@dataclass
class _Outline:
    """A circle snapped onto the strongest consistent outline around a seed point."""

    center_xy: tuple[float, float]
    radius: float
    edge_cover: float
    lit_face: float
    fit_rms: float

    @property
    def evidence(self) -> float:
        return 0.5 * self.edge_cover + 0.5 * self.lit_face


def _free_space_seeds(existing: list[_LogCandidate]) -> list[tuple[float, float]]:
    """Centres of holes in the stack where a log-sized disc fits without touching a log.

    The free radius at a point is the distance to the nearest accepted log's edge. Its local
    maxima (with a few logs around them) are where a log could be missing.
    """
    centres = np.array([c.center_xy for c in existing], dtype=np.float64)
    radii = np.array([0.5 * c.diameter_px for c in existing], dtype=np.float64)
    med_r = float(np.median(radii))
    lo = (centres - radii[:, None]).min(axis=0)
    hi = (centres + radii[:, None]).max(axis=0)
    # Cap the grid so a wide spread of circles cannot exhaust memory.
    stride = max(4.0, 0.1 * med_r, math.sqrt(float(np.prod(hi - lo)) / 40000.0))
    xs = np.arange(lo[0], hi[0] + stride, stride)
    ys = np.arange(lo[1], hi[1] + stride, stride)
    gx, gy = np.meshgrid(xs, ys)
    points = np.stack([gx.ravel(), gy.ravel()], axis=1)
    gap = np.hypot(points[:, None, 0] - centres[None, :, 0], points[:, None, 1] - centres[None, :, 1])
    gap -= radii[None, :]
    free = gap.min(axis=1).astype(np.float32).reshape(gx.shape)
    neighbours = (gap < 1.8 * med_r).sum(axis=1).reshape(gx.shape)

    is_peak = (free == cv2.dilate(free, np.ones((3, 3), np.uint8))) & (free >= 0.5 * med_r) & (neighbours >= 2)
    iy, ix = np.nonzero(is_peak)
    order = np.argsort(-free[iy, ix])
    seeds: list[tuple[float, float]] = []
    for k in order:
        x, y = float(gx[iy[k], ix[k]]), float(gy[iy[k], ix[k]])
        if all(math.hypot(x - sx, y - sy) > med_r for sx, sy in seeds):
            seeds.append((x, y))
    return seeds


def _open_sector_deg(
    cx: float, cy: float, radius: float, existing: list[_LogCandidate], med_d: float
) -> float:
    """Largest angle (degrees) around a circle in which no accepted log lies close by.

    Only logs whose edge is within 0.6 median diameters of the circle count. A circle inside
    the stack is closed in by logs on most sides; one on the floor or beyond the stack edge is
    open to one side. With fewer than two logs close by the answer is 360.
    """
    directions = []
    for other in existing:
        dx, dy = other.center_xy[0] - cx, other.center_xy[1] - cy
        if math.hypot(dx, dy) - radius - 0.5 * other.diameter_px <= 0.6 * med_d:
            directions.append(math.atan2(dy, dx))
    if len(directions) < 2:
        return 360.0
    directions.sort()
    gaps = [b - a for a, b in zip(directions, directions[1:])]
    gaps.append(directions[0] + 2.0 * math.pi - directions[-1])
    return math.degrees(max(gaps))


def _closed_radius_path(strength: np.ndarray, max_jump: int = 2, penalty: float = 0.15) -> np.ndarray:
    """One radius index per angle that follows strong edges smoothly all the way round.

    Dynamic programming over angles; the angles are tiled three times and the middle turn is
    kept so the path closes on itself.
    """
    n_ang, n_rad = strength.shape
    tiled = np.vstack([strength, strength, strength])
    best = np.zeros_like(tiled)
    prev = np.zeros(tiled.shape, dtype=np.int64)
    best[0] = tiled[0]
    columns = np.arange(n_rad)
    jumps = np.arange(-max_jump, max_jump + 1)
    costs = (penalty * np.abs(jumps))[:, None]
    padded = np.full(n_rad + 2 * max_jump, -1e9)
    for i in range(1, tiled.shape[0]):
        padded[max_jump : max_jump + n_rad] = best[i - 1]
        # options[k, c] = best score at the previous angle when the radius moved by jumps[k]
        options = np.stack([padded[max_jump - j : max_jump - j + n_rad] for j in jumps]) - costs
        choice = options.argmax(axis=0)
        best[i] = tiled[i] + options[choice, columns]
        prev[i] = columns - jumps[choice]
    j = int(best[-1].argmax())
    path = np.zeros(tiled.shape[0], dtype=np.int64)
    for i in range(tiled.shape[0] - 1, -1, -1):
        path[i] = j
        j = int(prev[i, j])
    return path[n_ang : 2 * n_ang]


def _fit_circle(px: np.ndarray, py: np.ndarray) -> tuple[float, float, float]:
    """Least-squares circle through points (Kasa fit)."""
    design = np.c_[2.0 * px, 2.0 * py, np.ones_like(px)]
    sol, *_ = np.linalg.lstsq(design, px**2 + py**2, rcond=None)
    cx, cy = float(sol[0]), float(sol[1])
    return cx, cy, math.sqrt(max(float(sol[2]) + cx * cx + cy * cy, 1e-9))


def _snap_outline(
    gray: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    sigma: float,
    iterations: int = 2,
) -> Optional[_Outline]:
    """Snap a circle onto the strongest consistent outline around ``(cx, cy)``.

    ``gray`` is a smoothed ``float32`` image. The outline is searched for between 0.7 and 1.3
    times ``radius``. Edge strength is the brightness change across the outline in grey levels
    times ``sigma`` (so it does not depend on the photo's resolution).
    """
    angles = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    cos_a, sin_a = np.cos(angles), np.sin(angles)

    def sample(centre_x: float, centre_y: float, radii: np.ndarray) -> np.ndarray:
        map_x = (centre_x + radii[None, :] * cos_a[:, None]).astype(np.float32)
        map_y = (centre_y + radii[None, :] * sin_a[:, None]).astype(np.float32)
        return cv2.remap(gray, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def edge_strength(centre_x: float, centre_y: float, lo: float, hi: float, step: float):
        radii = np.linspace(lo, hi, max(8, int((hi - lo) / step)))
        return radii, np.abs(np.gradient(sample(centre_x, centre_y, radii), step, axis=1)) * sigma

    step_coarse = max(1.0, 0.0125 * radius)
    for _ in range(iterations):
        radii, strength = edge_strength(cx, cy, 0.7 * radius, 1.3 * radius, step_coarse)
        found = radii[_closed_radius_path(strength)]
        new_cx, new_cy, new_r = _fit_circle(cx + found * np.cos(angles), cy + found * np.sin(angles))
        if not (0.5 * radius < new_r < 1.6 * radius):
            return None
        cx, cy, radius = new_cx, new_cy, new_r

    radii, strength = edge_strength(cx, cy, 0.8 * radius, 1.2 * radius, max(0.75, 0.008 * radius))
    path = _closed_radius_path(strength)
    found = radii[path]
    along = strength[np.arange(len(angles)), path]
    deviation = found - radius

    def brightness_at(offset: float) -> np.ndarray:
        """Brightness at each angle, ``offset`` pixels in from (negative) or out from the outline."""
        map_x = (cx + (found + offset) * cos_a).astype(np.float32).reshape(-1, 1)
        map_y = (cy + (found + offset) * sin_a).astype(np.float32).reshape(-1, 1)
        return cv2.remap(gray, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]

    inside = brightness_at(-0.08 * radius)
    outside = brightness_at(0.08 * radius)
    return _Outline(
        center_xy=(cx, cy),
        radius=radius,
        edge_cover=float(np.mean(along >= _RESCUE_EDGE_CONTRAST)),
        lit_face=float(np.mean(inside - outside > 2.0)),
        fit_rms=float(math.sqrt(float(np.mean(deviation**2))) / radius),
    )


def _rim_edge_cover(smooth: np.ndarray, sigma: float, cx: float, cy: float, radius: float) -> float:
    """Share (0-1) of a drawn circle's rim that lies on a clear edge.

    Unlike ``_snap_outline`` this does not move the circle: it follows the best closed outline
    within 8% of the circle's own radius and counts the angles where that outline is a clear edge
    (the same test as ``_Outline.edge_cover``, so 0.5 is the refinement's "clear" limit).
    """
    angles = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    lo, hi = 0.92 * radius, 1.08 * radius
    step = max(0.75, 0.008 * radius)
    radii = np.linspace(lo, hi, max(8, int((hi - lo) / step)))
    map_x = (cx + radii[None, :] * np.cos(angles)[:, None]).astype(np.float32)
    map_y = (cy + radii[None, :] * np.sin(angles)[:, None]).astype(np.float32)
    profile = cv2.remap(smooth, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    strength = np.abs(np.gradient(profile, step, axis=1)) * sigma
    path = _closed_radius_path(strength)
    along = strength[np.arange(len(angles)), path]
    return float(np.mean(along >= _RESCUE_EDGE_CONTRAST))


def _prepare_snap_image(
    image_bgr: np.ndarray, existing: list[_LogCandidate], med_r: float
) -> Optional[tuple[np.ndarray, float, int, int]]:
    """The stack as a smoothed, contrast-evened grey image for ``_snap_outline``.

    Returns ``(image, sigma, x_offset, y_offset)``; the offsets place the crop in the photo.
    Local contrast is evened out so dark logs show an outline. Tiles are about two log
    diameters wide: local enough for shadow, wide enough that a log and the gap around it are
    equalised together (so the result does not depend on the photo's resolution or on how
    tightly the stack was cropped).
    """
    height, width = image_bgr.shape[:2]
    med_d = 2.0 * med_r
    pad = int(round(1.2 * med_r))
    x1 = max(0, int(min(c.center_xy[0] - 0.5 * c.diameter_px for c in existing)) - pad)
    x2 = min(width, int(max(c.center_xy[0] + 0.5 * c.diameter_px for c in existing)) + pad)
    y1 = max(0, int(min(c.center_xy[1] - 0.5 * c.diameter_px for c in existing)) - pad)
    y2 = min(height, int(max(c.center_xy[1] + 0.5 * c.diameter_px for c in existing)) + pad)
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None
    gray = cv2.cvtColor(image_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    tiles = (
        max(2, int(round(gray.shape[1] / (2.2 * med_d)))),
        max(2, int(round(gray.shape[0] / (2.2 * med_d)))),
    )
    gray = cv2.createCLAHE(clipLimit=2.2, tileGridSize=tiles).apply(gray)
    sigma = max(1.5, 0.025 * med_r)
    return cv2.GaussianBlur(gray, (0, 0), sigma).astype(np.float32), sigma, x1, y1


def _outline_is_a_log(
    outline: _Outline,
    existing: list[_LogCandidate],
    med_r: float,
    offset: tuple[int, int],
) -> bool:
    """Whether a snapped outline passes the rescue checks: size, clarity, roundness, enclosed by logs."""
    low, high = _RESCUE_SIZE_BAND
    return (
        low * med_r <= outline.radius <= high * med_r
        and outline.evidence >= _RESCUE_MIN_EVIDENCE
        and outline.edge_cover >= _RESCUE_MIN_EDGE_COVER
        and outline.lit_face >= _RESCUE_MIN_LIT_FACE
        and outline.fit_rms <= _RESCUE_MAX_FIT_RMS
        and _open_sector_deg(
            outline.center_xy[0] + offset[0], outline.center_xy[1] + offset[1], outline.radius, existing, 2.0 * med_r
        )
        <= _RESCUE_MAX_OPEN_SECTOR_DEG
    )


def _outline_is_an_edge_log(
    outline: _Outline,
    existing: list[_LogCandidate],
    med_r: float,
    offset: tuple[int, int],
) -> bool:
    """Whether an outline found next to the stack is a log on its outer edge.

    Stricter than ``_outline_is_a_log`` on the rim (it may be open to the outside, so the open
    sector is not limited): clear evidence and a round outline, and it must touch an accepted log.
    """
    low, high = _EDGE_SIZE_BAND
    if not (
        low * med_r <= outline.radius <= high * med_r
        and outline.evidence >= _EDGE_MIN_EVIDENCE
        and outline.edge_cover >= _EDGE_MIN_COVER
        and outline.lit_face >= _EDGE_MIN_LIT_FACE
        and outline.fit_rms <= _EDGE_MAX_FIT_RMS
    ):
        return False
    cx, cy = outline.center_xy[0] + offset[0], outline.center_xy[1] + offset[1]
    reach = _EDGE_MAX_TOUCH_GAP * 2.0 * med_r
    return any(
        math.hypot(c.center_xy[0] - cx, c.center_xy[1] - cy) - 0.5 * c.diameter_px - outline.radius <= reach
        for c in existing
    )


def _edge_seeds(
    existing: list[_LogCandidate], med_r: float, image_shape: tuple[int, int]
) -> list[tuple[float, float]]:
    """Spots just outside the accepted logs where another log of the same size could sit.

    One ring of points around each accepted log, a log radius away from its edge, kept when no
    accepted log is nearer than half a radius to it (so the space is free) and the point lies in
    the photo. Nearby points are merged.
    """
    height, width = image_shape
    centres = np.array([c.center_xy for c in existing], dtype=np.float64)
    radii = np.array([0.5 * c.diameter_px for c in existing], dtype=np.float64)
    angles = np.linspace(0.0, 2.0 * math.pi, _EDGE_SEED_DIRECTIONS, endpoint=False)
    seeds: list[tuple[float, float]] = []
    for centre, radius in zip(centres, radii):
        for angle in angles:
            x = centre[0] + (radius + 0.95 * med_r) * math.cos(angle)
            y = centre[1] + (radius + 0.95 * med_r) * math.sin(angle)
            if not (0.0 <= x < width and 0.0 <= y < height):
                continue
            if float((np.hypot(centres[:, 0] - x, centres[:, 1] - y) - radii).min()) < 0.5 * med_r:
                continue
            if all(math.hypot(x - sx, y - sy) > 0.5 * med_r for sx, sy in seeds):
                seeds.append((x, y))
                if len(seeds) >= _EDGE_MAX_SEEDS:
                    return seeds
    return seeds


def _polish_outline(
    smooth: np.ndarray,
    sigma: float,
    outline: _Outline,
    existing: list[_LogCandidate],
    med_r: float,
    offset: tuple[int, int],
) -> _Outline:
    """The best-scoring outline from a few starts around ``outline``, or ``outline`` itself.

    A start only counts when it settles near the original (centre within
    ``_RESCUE_POLISH_MAX_SHIFT`` radii, radius within 0.8-1.25x) and passes the rescue checks.
    """
    radius = outline.radius
    best = outline
    for dx, dy in _RESCUE_POLISH_OFFSETS:
        for factor in _RESCUE_POLISH_RADII:
            found = _snap_outline(
                smooth, outline.center_xy[0] + dx * radius, outline.center_xy[1] + dy * radius, factor * radius, sigma
            )
            if found is None or not (0.8 * radius <= found.radius <= 1.25 * radius):
                continue
            shift = math.hypot(found.center_xy[0] - outline.center_xy[0], found.center_xy[1] - outline.center_xy[1])
            if shift > _RESCUE_POLISH_MAX_SHIFT * radius or not _outline_is_a_log(found, existing, med_r, offset):
                continue
            if found.evidence > best.evidence:
                best = found
    return best if best.evidence >= outline.evidence + _RESCUE_POLISH_MARGIN else outline


# --- Circles that are not on the stack ---------------------------------------------------------
# With no model detections the finders search a fixed box of the photo, so a hand-held photo that shows
# the yard around the truck gets circles on yard logs, a tree or the bumper board: on a hazy 1600 px rear
# photo, 5 of the 53 circles were outside the truck bed. Three things take such circles out, and they
# leave every circle that sits in the stack alone (checked on the three sample photos with mirrored,
# blurred, shrunk and darkened copies, and on that photo with a mirrored, blurred and enlarged copy):
#  * a bed region set for a fixed camera (rear_audit.bed_region): the finders search only there, and a
#    circle centred outside it is dropped;
#  * a circle cut off from the stack: circles are linked when the gap between them is at most half
#    their mean diameter, and a group of up to 3 that does not touch the main body is dropped (the main
#    body must hold 60% of the circles, so two loads side by side are both kept);
#  * a circle that is clearly not wood: its inside is far greener (Lab a*) than the photo's median circle,
#    as trees and some yard ground are.
# Not caught: a cluster of false circles that touches the stack and is not green, such as the yard logs
# behind a truck's corner. Only a bed region (or a person removing the marks) deals with those.
_OFF_STACK_MIN_CIRCLES = 12  # fewer say too little about where the stack is
_OFF_STACK_LINK = 0.5  # circles are linked when the gap is at most this share of their mean diameter
_OFF_STACK_MAX_GROUP = 3  # a cut-off group of at most this many circles is dropped
_OFF_STACK_MAIN_SHARE = 0.6  # the main body must hold this share of the circles for any to count as cut off
_OFF_STACK_GREEN = 11.0  # Lab a* under the photo's median circle that is called not wood (real logs: 8 or less)


def _cut_off_circles(candidates: list[_LogCandidate]) -> set[int]:
    """Indexes of circles in a small group that does not touch the main body of the stack."""
    count = len(candidates)
    if count < _OFF_STACK_MIN_CIRCLES:
        return set()
    xy = np.array([c.center_xy for c in candidates], dtype=float)
    diameter = np.array([c.diameter_px for c in candidates], dtype=float)
    mean_d = 0.5 * (diameter[:, None] + diameter[None, :])
    gap = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1]) - mean_d
    linked = (gap <= _OFF_STACK_LINK * mean_d) & ~np.eye(count, dtype=bool)
    group = [-1] * count
    sizes: list[int] = []
    for start in range(count):
        if group[start] >= 0:
            continue
        group[start] = len(sizes)
        pending, size = [start], 0
        while pending:
            node = pending.pop()
            size += 1
            for other in np.nonzero(linked[node])[0]:
                if group[other] < 0:
                    group[other] = group[start]
                    pending.append(int(other))
        sizes.append(size)
    main = int(np.argmax(sizes))
    if sizes[main] < _OFF_STACK_MAIN_SHARE * count:
        return set()
    return {i for i in range(count) if group[i] != main and sizes[group[i]] <= _OFF_STACK_MAX_GROUP}


def _interior_green(image_bgr: np.ndarray, candidates: list[_LogCandidate]) -> list[float]:
    """Lab a* (red positive, green negative) of the inner 80% of each circle, on a photo shrunk to 1000 px."""
    scale = min(1.0, 1000.0 / float(max(image_bgr.shape[:2])))
    small = (
        cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else image_bgr
    )
    a_star = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[:, :, 1].astype(np.float32) - 128.0
    values: list[float] = []
    for cand in candidates:
        inside = np.zeros(a_star.shape, dtype=np.uint8)
        cv2.circle(
            inside,
            (int(round(cand.center_xy[0] * scale)), int(round(cand.center_xy[1] * scale))),
            max(2, int(round(0.4 * cand.diameter_px * scale))),
            255,
            -1,
        )
        picked = a_star[inside > 0]
        values.append(float(picked.mean()) if picked.size else 0.0)
    return values


# --- Dim photos --------------------------------------------------------------------------------
# The finders' edge limits (Canny 45/120, Hough 95-100) are fixed grey levels, so a photo taken in
# poor light loses its edges and the count collapses without any warning: on copies of the sample
# photos at 60/50/40% light the count fell from 48 to 44/26/6. Gradients scale with the light, so a
# straight gain brings them back. The gain is only applied when the truck-bed region's median grey
# is under this floor, the dimmest of the three sample photos (69; the others read 89 and 107), so
# a photo that is bright enough reaches the finders exactly as it was.
_EXPOSURE_FLOOR_GREY = 66.0
_EXPOSURE_MAX_GAIN = 4.0  # a gain beyond this amplifies noise and 8-bit banding more than it helps


def _lift_exposure(image_bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """The photo as the log finders should see it, and the gain applied (1.0 = untouched).

    A dim photo is multiplied by ``floor / median`` (at most ``_EXPOSURE_MAX_GAIN``) so the
    truck-bed region reaches the median the finders are known to work from. The input is never
    changed; a photo that is bright enough (or black) is returned as the same array.
    """
    median = scene_brightness(image_bgr)
    if median >= _EXPOSURE_FLOOR_GREY or median < 1.0:
        return image_bgr, 1.0
    gain = min(_EXPOSURE_MAX_GAIN, _EXPOSURE_FLOOR_GREY / median)
    table = np.clip(np.arange(256, dtype=np.float32) * gain, 0.0, 255.0).astype(np.uint8)
    return cv2.LUT(image_bgr, table), float(gain)


# --- Voting over variants of the same photo ----------------------------------------------------
# The finders count a few logs more or fewer on a mirrored, re-saved or resized copy of the same
# photo (on the three sample photos: 48/48/48 became 49/49/50 on a re-save and 52/46/47 mirrored).
# A circle that two of three runs (the photo, its mirror image, a half-size copy) agree on is kept;
# a circle only one run drew is dropped. On those photos this found all 144 hand-checked logs and
# cut the extra marks from 5 to 2 (3-of-3 lost 13 logs, so two votes are enough).
_VOTE_MIN_SHORT_SIDE = 2400  # the half-size copy must still be about 1200 px; below that it finds too little
_VOTE_MATCH = 0.4  # two circles are the same log when their centres are within this share of a diameter
_VOTE_NEEDED = 2
_VOTE_MIN_KEPT_SHARE = 0.8  # a vote that drops more than 20% of the photo's own circles is not trusted: the copies find too little to outvote it
_CHECKS_KEPT_WHEN_REJECTED = ("too_dark", "low_resolution", "wrong_view")  # photo checks that still show when no stack was found


def _vote_circles(
    variants: list[list[_LogCandidate]], needed: int = _VOTE_NEEDED
) -> tuple[list[_LogCandidate], dict[str, int]]:
    """Keep the circles that ``needed`` of the variants agree on.

    ``variants[0]`` is the photo itself and the rest are runs on altered copies, with their circles
    already mapped back into the photo's pixels. A circle the photo's own run drew is kept as it is
    (so agreed circles keep the size they always had); a circle only the other runs agree on is
    added at their median position and size, unless it would overlap a kept one.

    Returns the kept circles and counts: ``kept``, ``dropped`` (drawn by one run only, the
    photo's or another's) and ``added`` (kept without the photo's own run).
    """
    clusters: list[dict[int, _LogCandidate]] = []
    for index, circles in enumerate(variants):
        for cand in circles:
            best: Optional[dict[int, _LogCandidate]] = None
            best_dist = 0.0
            for cluster in clusters:
                if index in cluster:
                    continue
                members = list(cluster.values())
                mean_d = float(np.mean([m.diameter_px for m in members]))
                dist = math.hypot(
                    cand.center_xy[0] - float(np.mean([m.center_xy[0] for m in members])),
                    cand.center_xy[1] - float(np.mean([m.center_xy[1] for m in members])),
                )
                if dist <= _VOTE_MATCH * mean_d and (best is None or dist < best_dist):
                    best, best_dist = cluster, dist
            if best is None:
                clusters.append({index: cand})
            else:
                best[index] = cand

    kept: list[_LogCandidate] = []
    pending: list[_LogCandidate] = []
    dropped = 0
    for cluster in clusters:
        if len(cluster) < needed:
            dropped += 1
        elif 0 in cluster:
            kept.append(cluster[0])
        else:
            members = list(cluster.values())
            diameter = float(np.median([m.diameter_px for m in members]))
            pending.append(
                replace(
                    members[0],
                    center_xy=(
                        float(np.median([m.center_xy[0] for m in members])),
                        float(np.median([m.center_xy[1] for m in members])),
                    ),
                    diameter_px=diameter,
                    area_px=math.pi * (0.5 * diameter) ** 2,
                    mask=None,
                    rim_edge_cover=None,
                )
            )
    added = 0
    for cand in pending:
        if _is_overlapping_candidate(cand, kept):
            dropped += 1
        else:
            kept.append(cand)
            added += 1
    return kept, {"kept": len(kept), "dropped": dropped, "added": added}


def _grid_line(origin: float, low: float, high: float, step: float) -> list[float]:
    """Points ``step`` apart in ``low``..``high`` that continue the grid whose first cell starts at ``origin``."""
    first = origin + (math.ceil((low - origin) / step - 0.5) + 0.5) * step
    return [float(v) for v in np.arange(first, high, step)]


def _sanitize_session_id(raw_id: str) -> str:
    """Normalize session identifier to safe filename characters."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_id).strip("_")
    return cleaned or f"rear_{uuid4().hex[:8]}"


class RearAuditPipeline:
    """Audit rear-view truck timber stacks by detecting and sizing circular log ends."""

    def __init__(
        self,
        config: AppConfig,
        detector: Optional[TimberDetector] = None,
        enable_hybrid_fallback: bool = True,
        min_primary_detections: int = 25,
        enable_floor_pole_detection: bool = True,
    ) -> None:
        """Initialize the rear audit pipeline.

        Args:
            config: Validated application configuration.
            detector: Optional pre-initialized ``TimberDetector``. If omitted, a
                detector is lazily created on first inference.
            enable_hybrid_fallback: Whether to augment sparse primary detections
                with OpenCV Hough/contour circle candidates.
            min_primary_detections: Minimum filtered primary detections required
                to skip geometric fallback augmentation in ``zero_shot`` mode.
            enable_floor_pole_detection: Whether the pipeline may detect oblique thin
                poles on the lower truck-bed floor below the stacked logs. They are
                only detected and counted when ``rear_audit.count_floor_logs`` is on.
        """
        self.config = config
        self._detector = detector
        self.enable_hybrid_fallback = enable_hybrid_fallback
        self.min_primary_detections = max(1, int(min_primary_detections))
        self.enable_floor_pole_detection = enable_floor_pole_detection
        self.model_skipped = False  # set when the model could not run on the last image
        self.circles_refined = 0  # circles whose size was refined on the last image
        self.circles_settled = 0  # circles the settling pass moved on the last image
        self.circles_regrown = 0  # thin circles the regrow pass replaced on the last image
        self.circles_off_stack = 0  # circles dropped for not being on the stack on the last image
        self.circles_sam_moved = 0  # circles the SAM check moved onto their log's mask on the last image
        self.circles_sam_added = 0  # logs the SAM check added on the last image
        self.circles_sam_shrunk = 0  # circles the SAM check shrank onto their log on the last image
        self.sam_check_ran = False  # whether SAM was asked on the last image
        # Share of the last image's circles that SAM sees a round thing under; None when not asked.
        self.sam_confirmed_share: Optional[float] = None
        # Log ends of a stack in front of the counted one, seen in the last image and not counted.
        self.nearer_ends_left_out = 0
        self.exposure_gain = 1.0  # gain applied to a dim last image before the finders (1.0 = none)
        # What the vote over variants did on the last image; None when it did not run.
        self.consensus: Optional[dict[str, Any]] = None

    @property
    def detector(self) -> TimberDetector:
        """Return the active detector instance, initializing lazily if needed."""
        if self._detector is None:
            self._detector = TimberDetector(self.config)
        return self._detector

    @detector.setter
    def detector(self, value: Optional[TimberDetector]) -> None:
        self._detector = value

    def _passes_geometry_filter(
        self,
        area_px: float,
        circularity: float,
        image_area_px: float,
    ) -> bool:
        """Validate area bounds and minimum circularity against rear_audit config."""
        cfg = self.config.rear_audit
        max_area_px = float(cfg.max_area_ratio) * float(image_area_px)
        return (
            area_px >= float(cfg.min_area_px)
            and area_px <= max_area_px
            and circularity >= float(cfg.min_circularity)
        )

    def _extract_primary_candidates(
        self,
        detections: DetectionOutput,
        image_shape: tuple[int, int],
    ) -> tuple[list[_LogCandidate], int]:
        """Extract and filter circular log candidates from primary detector output."""
        height, width = image_shape
        image_area_px = float(height * width)
        raw_count = len(detections.boxes_xyxy)
        candidates: list[_LogCandidate] = []

        has_masks = detections.masks is not None and detections.masks.ndim == 3
        for idx in range(raw_count):
            conf = float(detections.confidences[idx]) if idx < len(detections.confidences) else 0.0
            mask = detections.masks[idx] if has_masks and idx < len(detections.masks) else None

            if mask is not None and np.any(mask):
                area_px = float(np.count_nonzero(mask))
                geom = estimate_circle_diameter_px(mask)
                if geom is None:
                    continue
                center_xy, diameter_px, circularity = geom
            else:
                x1, y1, x2, y2 = [float(v) for v in detections.boxes_xyxy[idx][:4]]
                bw = max(0.0, x2 - x1)
                bh = max(0.0, y2 - y1)
                area_px = bw * bh
                if bw <= 0.0 or bh <= 0.0:
                    continue
                center_xy = (x1 + 0.5 * bw, y1 + 0.5 * bh)
                diameter_px = 0.5 * (bw + bh)
                perimeter = 2.0 * (bw + bh)
                circularity = min(1.0, (4.0 * math.pi * area_px) / (perimeter * perimeter))

            if diameter_px <= 0.0:
                continue
            if not self._passes_geometry_filter(area_px, circularity, image_area_px):
                continue

            candidates.append(
                _LogCandidate(
                    center_xy=center_xy,
                    diameter_px=float(diameter_px),
                    circularity=float(circularity),
                    area_px=area_px,
                    confidence=conf,
                    method="primary",
                    mask=mask.astype(bool, copy=False) if mask is not None and np.any(mask) else None,
                )
            )

        candidates.sort(key=lambda c: c.confidence, reverse=True)
        deduped: list[_LogCandidate] = []
        for cand in candidates:
            if not _is_overlapping_candidate(cand, deduped):
                deduped.append(cand)
        return deduped, raw_count

    def _estimate_truck_region(
        self,
        image_shape: tuple[int, int],
        primary_candidates: list[_LogCandidate],
    ) -> tuple[int, int, int, int]:
        """Estimate the stacked truck-bed ROI ``(x1, y1, x2, y2)`` in pixel coordinates."""
        height, width = image_shape
        configured = self._bed_region_px(height, width)
        if configured is not None:
            return configured
        if len(primary_candidates) >= 3:
            xs = [c.center_xy[0] for c in primary_candidates]
            ys = [c.center_xy[1] for c in primary_candidates]
            d_med = float(np.median([c.diameter_px for c in primary_candidates]))
            pad_x = 1.2 * d_med
            pad_y = 1.2 * d_med
            x1 = max(0, int(round(min(xs) - pad_x)))
            x2 = min(width, int(round(max(xs) + pad_x)))
            y1 = max(int(0.10 * height), int(round(min(ys) - pad_y)))
            y2 = min(int(0.93 * height), int(round(max(ys) + pad_y)))
            if x2 > x1 and y2 > y1:
                return x1, y1, x2, y2

        # Real camera yard photos place the stacked truck bed away from top sky & floor glare.
        return scene_roi(height, width)

    @staticmethod
    def _is_sky_like_patch(image_bgr: np.ndarray, cx: float, cy: float, radius: float) -> bool:
        """Reject candidates where a notable fraction of the interior disk is blue sky."""
        h, w = image_bgr.shape[:2]
        x1 = max(0, int(math.floor(cx - radius)))
        x2 = min(w, int(math.ceil(cx + radius)) + 1)
        y1 = max(0, int(math.floor(cy - radius)))
        y2 = min(h, int(math.ceil(cy + radius)) + 1)
        if x2 <= x1 or y2 <= y1:
            return True

        patch = image_bgr[y1:y2, x1:x2]
        yy, xx = np.ogrid[y1:y2, x1:x2]
        inside = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (radius * radius)
        if not np.any(inside):
            return True

        pixels = patch[inside]
        sky_mask = (
            (pixels[:, 0] > 175)
            & (pixels[:, 0].astype(np.int16) - pixels[:, 2].astype(np.int16) > 25)
        )
        return float(sky_mask.mean()) > 0.15

    @staticmethod
    def _ring_edge_support(
        dilated_edges: np.ndarray,
        cx_work: float,
        cy_work: float,
        r_work: float,
    ) -> float:
        """Measure circular boundary gradient support along 36 perimeter sample points."""
        roi_h, roi_w = dilated_edges.shape[:2]
        angles = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
        xs = np.clip(np.round(cx_work + r_work * np.cos(angles)).astype(int), 0, roi_w - 1)
        ys = np.clip(np.round(cy_work + r_work * np.sin(angles)).astype(int), 0, roi_h - 1)
        return float(dilated_edges[ys, xs].mean() / 255.0)

    def _compute_radius_bounds(
        self,
        image_shape: tuple[int, int],
        primary_candidates: list[_LogCandidate],
    ) -> tuple[float, float]:
        """Compute sensible min/max pixel radius bounds for fallback circular detection."""
        height, width = image_shape
        image_area = float(height * width)
        min_area = max(100.0, float(self.config.rear_audit.min_area_px))
        max_area = float(self.config.rear_audit.max_area_ratio) * image_area

        min_r_cfg = math.sqrt(min_area / math.pi)
        max_r_cfg = math.sqrt(max_area / math.pi)
        max_scene_ratio = 0.058 if max(height, width) >= 1500 else 0.16

        if len(primary_candidates) >= 3:
            med_r = 0.5 * float(np.median([c.diameter_px for c in primary_candidates]))
            min_r = max(min_r_cfg, 0.35 * med_r)
            max_r = min(max_r_cfg, 1.75 * med_r, max_scene_ratio * min(height, width))
        else:
            min_r = max(min_r_cfg, 0.014 * min(height, width))
            max_r = min(max_r_cfg, max_scene_ratio * min(height, width))

        if max_r <= min_r:
            max_r = min_r * 1.5
        return min_r, max_r

    def _detect_hough_candidates(
        self,
        image_bgr: np.ndarray,
        roi_blurred: np.ndarray,
        dilated_edges: np.ndarray,
        roi_offset: tuple[int, int],
        scale: float,
        min_r_orig: float,
        max_r_orig: float,
        raw_circles_out: Optional[list[tuple[float, float, float]]] = None,
    ) -> list[_LogCandidate]:
        """Detect circular log end-faces inside the ROI via OpenCV HoughCircles.

        ``raw_circles_out``, when given, receives every circle the finder proposed as
        ``(cx, cy, radius)`` in photo pixels, before any filter, as seeds for the rescue pass.
        """
        min_r_work = max(6, int(round(min_r_orig * scale)))
        max_r_work = max(min_r_work + 4, int(round(max_r_orig * scale)))
        min_dist = max(10, int(round(min_r_work * 1.6)))

        circles = cv2.HoughCircles(
            roi_blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=min_dist,
            param1=100,
            param2=30,
            minRadius=min_r_work,
            maxRadius=max_r_work,
        )
        if circles is None:
            return []

        ox, oy = roi_offset
        image_area_px = float(image_bgr.shape[0] * image_bgr.shape[1])
        results: list[_LogCandidate] = []
        for cx_w, cy_w, r_w in circles[0]:
            if raw_circles_out is not None:
                raw_circles_out.append(
                    (ox + float(cx_w) / scale, oy + float(cy_w) / scale, float(r_w) / scale)
                )
            support = self._ring_edge_support(dilated_edges, float(cx_w), float(cy_w), float(r_w))
            if support < 0.48:
                continue
            cx = ox + float(cx_w) / scale
            cy = oy + float(cy_w) / scale
            radius = float(r_w) / scale
            diameter_px = 2.0 * radius
            area_px = math.pi * radius * radius

            if not self._passes_geometry_filter(area_px, 1.0, image_area_px):
                continue
            if self._is_sky_like_patch(image_bgr, cx, cy, radius):
                continue

            results.append(
                _LogCandidate(
                    center_xy=(cx, cy),
                    diameter_px=diameter_px,
                    circularity=0.90,
                    area_px=area_px,
                    confidence=0.45,
                    method="hough",
                    ring_support=support,
                )
            )
        return results

    def _detect_contour_candidates(
        self,
        image_bgr: np.ndarray,
        roi_blurred: np.ndarray,
        dilated_edges: np.ndarray,
        roi_offset: tuple[int, int],
        scale: float,
        min_r_orig: float,
        max_r_orig: float,
    ) -> list[_LogCandidate]:
        """Detect circular contours inside the ROI as a secondary geometric fallback."""
        ox, oy = roi_offset
        image_area_px = float(image_bgr.shape[0] * image_bgr.shape[1])
        min_circ = max(0.65, float(self.config.rear_audit.min_circularity))

        adaptive = cv2.adaptiveThreshold(
            roi_blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            25,
            3,
        )
        _, otsu = cv2.threshold(roi_blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        candidates: list[_LogCandidate] = []

        for binary in (adaptive, cv2.bitwise_not(adaptive), otsu):
            cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
            contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                if len(contour) < 5:
                    continue
                area_work = float(cv2.contourArea(contour))
                if area_work <= 0.0:
                    continue
                perim_work = float(cv2.arcLength(contour, closed=True))
                if perim_work <= 0.0:
                    continue

                circularity = min(1.0, (4.0 * math.pi * area_work) / (perim_work * perim_work))
                if circularity < min_circ:
                    continue

                area_orig = area_work / (scale * scale)
                diameter_px = 2.0 * math.sqrt(area_orig / math.pi)
                radius = 0.5 * diameter_px
                if radius < min_r_orig or radius > max_r_orig:
                    continue
                if not self._passes_geometry_filter(area_orig, circularity, image_area_px):
                    continue

                moments = cv2.moments(contour)
                if moments["m00"] <= 0.0:
                    continue
                cx_w = float(moments["m10"] / moments["m00"])
                cy_w = float(moments["m01"] / moments["m00"])
                support = self._ring_edge_support(dilated_edges, cx_w, cy_w, radius * scale)
                if support < 0.48:
                    continue

                cx = ox + cx_w / scale
                cy = oy + cy_w / scale
                if self._is_sky_like_patch(image_bgr, cx, cy, radius):
                    continue

                candidates.append(
                    _LogCandidate(
                        center_xy=(cx, cy),
                        diameter_px=diameter_px,
                        circularity=circularity,
                        area_px=area_orig,
                        confidence=round(0.35 + 0.10 * circularity, 4),
                        method="contour",
                        ring_support=support,
                    )
                )

        candidates.sort(key=lambda c: c.circularity, reverse=True)
        return candidates

    def _augment_with_fallback(
        self,
        image_bgr: np.ndarray,
        primary_candidates: list[_LogCandidate],
        region: Optional[tuple[int, int, int, int]] = None,
    ) -> tuple[list[_LogCandidate], bool]:
        """Augment primary detections with non-overlapping Hough & contour candidates.

        ``region`` is the box to search, ``(x1, y1, x2, y2)``; by default it is worked out from the photo.
        A mirrored or shrunk copy of a photo is given the original's box, mirrored or shrunk with it, so
        that it looks at the same part of the scene and not at a part that merely sits at the same place.
        """
        height, width = image_bgr.shape[:2]
        roi_x1, roi_y1, roi_x2, roi_y2 = (
            region
            if region is not None
            else self._estimate_truck_region((height, width), primary_candidates)
        )
        roi_bgr = image_bgr[roi_y1:roi_y2, roi_x1:roi_x2]
        if roi_bgr.size == 0:
            return list(primary_candidates), False

        scale = min(1.0, 1024.0 / float(max(height, width)))
        work_w = max(1, int(round(roi_bgr.shape[1] * scale)))
        work_h = max(1, int(round(roi_bgr.shape[0] * scale)))
        roi_work = (
            cv2.resize(roi_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else roi_bgr
        )
        roi_gray = cv2.cvtColor(roi_work, cv2.COLOR_BGR2GRAY)
        roi_blurred = cv2.medianBlur(roi_gray, 5)
        edges = cv2.Canny(roi_blurred, 45, 120)
        dilated_edges = cv2.dilate(edges, np.ones((5, 5), np.uint8))

        min_r_orig, max_r_orig = self._compute_radius_bounds(
            (height, width), primary_candidates
        )
        raw_circles: list[tuple[float, float, float]] = []
        hough_cands = self._detect_hough_candidates(
            image_bgr=image_bgr,
            roi_blurred=roi_blurred,
            dilated_edges=dilated_edges,
            roi_offset=(roi_x1, roi_y1),
            scale=scale,
            min_r_orig=min_r_orig,
            max_r_orig=max_r_orig,
            raw_circles_out=raw_circles,
        )
        contour_cands = self._detect_contour_candidates(
            image_bgr=image_bgr,
            roi_blurred=roi_blurred,
            dilated_edges=dilated_edges,
            roi_offset=(roi_x1, roi_y1),
            scale=scale,
            min_r_orig=min_r_orig,
            max_r_orig=max_r_orig,
        )

        combined = list(primary_candidates)
        for cand in hough_cands + contour_cands:
            if not _is_overlapping_candidate(cand, combined):
                combined.append(cand)

        combined = self._augment_with_clahe_stack_pass(image_bgr, combined, scale)
        combined = self._filter_oversized_edge_outliers(combined)
        combined = self._refine_circle_sizes(image_bgr, combined)
        combined = self._rescue_missed_logs(image_bgr, combined, raw_circles)
        combined = self._settle_circle_sizes(image_bgr, combined)
        combined = self._regrow_thin_circles(image_bgr, combined)
        # Last, on the refined circles: the raw Hough circles are undersized and leave gaps that would make
        # real logs at the edge of the stack look cut off.
        return self._drop_off_stack_circles(image_bgr, combined), True

    def _regrow_thin_circles(
        self,
        image_bgr: np.ndarray,
        candidates: list[_LogCandidate],
    ) -> list[_LogCandidate]:
        """Replace a circle under the THIN limit by the bigger outline it sits inside, when there is one.

        See the notes at ``_REGROW_METHODS``. The list keeps its logs and its order.
        """
        self.circles_regrown = 0
        if not self.config.rear_audit.regrow_thin_circles or len(candidates) < _REFINE_MIN_EXISTING:
            return candidates
        med_d = float(np.median([c.diameter_px for c in candidates]))
        med_r = 0.5 * med_d
        if med_r <= 2.0:
            return candidates
        limit = float(self.config.rear_audit.thin_diameter_ratio) * med_d
        thin = [i for i, c in enumerate(candidates) if c.method in _REGROW_METHODS and c.diameter_px < limit]
        if not thin:
            return candidates
        prepared = _prepare_snap_image(image_bgr, candidates, med_r)
        if prepared is None:
            return candidates
        smooth, sigma, x1, y1 = prepared

        regrown = list(candidates)
        for index in thin:
            cand = regrown[index]
            others = [o for k, o in enumerate(regrown) if k != index]
            old_r = 0.5 * cand.diameter_px
            old_cx, old_cy = cand.center_xy[0] - x1, cand.center_xy[1] - y1
            old_cover = _rim_edge_cover(smooth, sigma, old_cx, old_cy, old_r)
            best: Optional[_Outline] = None
            for off_x, off_y in _REGROW_OFFSETS:
                for share in _REGROW_START_RADII:
                    found = _snap_outline(
                        smooth, old_cx + off_x * med_r, old_cy + off_y * med_r, share * med_r, sigma
                    )
                    if (
                        found is None
                        or not (_REGROW_MIN_GROWTH * old_r <= found.radius <= _REGROW_MAX_SIZE * med_r)
                        or found.edge_cover < min(old_cover + _REGROW_COVER_MARGIN, _REGROW_CLEAR_COVER)
                        or math.hypot(found.center_xy[0] - old_cx, found.center_xy[1] - old_cy) + old_r
                        > _REGROW_ENCLOSE * found.radius
                        or not _outline_is_a_log(found, others, med_r, (x1, y1))
                    ):
                        continue
                    if best is None or found.evidence > best.evidence:
                        best = found
            if best is None:
                continue
            moved = replace(
                cand,
                center_xy=(best.center_xy[0] + x1, best.center_xy[1] + y1),
                diameter_px=2.0 * best.radius,
                area_px=math.pi * best.radius**2,
            )
            if _is_overlapping_candidate(moved, others):
                continue
            regrown[index] = moved
            self.circles_regrown += 1
        return regrown

    def _bed_region_px(self, height: int, width: int) -> Optional[tuple[int, int, int, int]]:
        """The configured bed region ``(x1, y1, x2, y2)`` in pixels, or ``None`` when none is set."""
        region = self.config.rear_audit.bed_region
        if region is None:
            return None
        left, top, right, bottom = region
        return (
            int(round(left * width)),
            int(round(top * height)),
            int(round(right * width)),
            int(round(bottom * height)),
        )

    def _drop_off_stack_circles(
        self,
        image_bgr: np.ndarray,
        candidates: list[_LogCandidate],
    ) -> list[_LogCandidate]:
        """Take out shape-found circles that are not on the stack; see the notes at ``_OFF_STACK_MIN_CIRCLES``.

        Only circles from the shape finders are judged, and only ever removed: nothing is moved or resized.
        """
        self.circles_off_stack = 0
        height, width = image_bgr.shape[:2]
        drop: set[int] = set()
        region = self._bed_region_px(height, width)
        if region is not None:
            x1, y1, x2, y2 = region
            drop |= {
                i
                for i, c in enumerate(candidates)
                if c.method in _RIM_METHODS
                and not (x1 <= c.center_xy[0] <= x2 and y1 <= c.center_xy[1] <= y2)
            }
        kept = [i for i in range(len(candidates)) if i not in drop]
        if len(kept) >= _OFF_STACK_MIN_CIRCLES:
            alive = [candidates[i] for i in kept]
            drop |= {kept[j] for j in _cut_off_circles(alive) if alive[j].method in _RIM_METHODS}
            kept = [i for i in range(len(candidates)) if i not in drop]
        if len(kept) >= _OFF_STACK_MIN_CIRCLES:
            alive = [candidates[i] for i in kept]
            green = _interior_green(image_bgr, alive)
            typical = float(np.median(green))
            drop |= {
                kept[j]
                for j, value in enumerate(green)
                if alive[j].method in _RIM_METHODS and value < typical - _OFF_STACK_GREEN
            }
        self.circles_off_stack = len(drop)
        return [c for i, c in enumerate(candidates) if i not in drop] if drop else candidates

    def _settle_circle_sizes(
        self,
        image_bgr: np.ndarray,
        candidates: list[_LogCandidate],
    ) -> list[_LogCandidate]:
        """Snap each finder circle again and again until it stops moving, so it reaches the log's rim.

        Only the centre and diameter of a circle can change, and the list keeps its logs and
        its order, so the count is never affected. A new circle is kept only under the rules of
        the refinement (a clear, round outline) and when it stays within 0.7-1.6 times the size
        the pass started with, close to where the circle was, and clear of its neighbours.
        """
        self.circles_settled = 0
        if len(candidates) < _REFINE_MIN_EXISTING:
            return candidates
        med_r = 0.5 * float(np.median([c.diameter_px for c in candidates]))
        if med_r <= 2.0:
            return candidates
        prepared = _prepare_snap_image(image_bgr, candidates, med_r)
        if prepared is None:
            return candidates
        smooth, sigma, x1, y1 = prepared

        settled = list(candidates)
        start_radius = [0.5 * c.diameter_px for c in candidates]
        low, high = _SETTLE_RADIUS_BAND
        moved_any: set[int] = set()
        for _ in range(_SETTLE_SWEEPS):
            changed = False
            for index, cand in enumerate(settled):
                if cand.method not in _REFINE_METHODS:
                    continue
                cx, cy, radius = cand.center_xy[0] - x1, cand.center_xy[1] - y1, 0.5 * cand.diameter_px
                outline: Optional[_Outline] = None
                for _round in range(_SETTLE_MAX_ROUNDS):
                    found = _snap_outline(smooth, cx, cy, radius, sigma)
                    if found is None:
                        break
                    outline = found
                    still = abs(found.radius - radius) < _SETTLE_STILL * radius
                    (cx, cy), radius = found.center_xy, found.radius
                    if still:
                        break
                if (
                    outline is None
                    or not (low * start_radius[index] <= outline.radius <= high * start_radius[index])
                    or outline.edge_cover < _REFINE_MIN_EDGE_COVER
                    or outline.fit_rms > _REFINE_MAX_FIT_RMS
                ):
                    continue
                new_centre = (outline.center_xy[0] + x1, outline.center_xy[1] + y1)
                shift = math.hypot(new_centre[0] - cand.center_xy[0], new_centre[1] - cand.center_xy[1])
                if shift > _SETTLE_MAX_SHIFT * 2.0 * outline.radius:
                    continue
                if (
                    abs(outline.radius - 0.5 * cand.diameter_px) < _SETTLE_STILL * outline.radius
                    and shift < 0.01 * cand.diameter_px
                ):
                    continue  # already on this rim
                moved = replace(
                    cand,
                    center_xy=new_centre,
                    diameter_px=2.0 * outline.radius,
                    area_px=math.pi * outline.radius**2,
                )
                if _is_overlapping_candidate(moved, [o for k, o in enumerate(settled) if k != index]):
                    continue
                settled[index] = moved
                moved_any.add(index)
                changed = True
            if not changed:
                break
        self.circles_settled = len(moved_any)
        return settled

    @staticmethod
    def _measure_rim_edge_cover(
        image_bgr: np.ndarray,
        candidates: list[_LogCandidate],
    ) -> list[_LogCandidate]:
        """Record, for each shape-found circle, how much of its rim lies on a clear edge.

        Measured on the final circles, after the refinement, rescue and settling, so it describes
        the circle that is reported. Only the field ``rim_edge_cover`` is set; centres, sizes and
        the list itself are untouched, so the count cannot change. Model detections keep their own
        confidence and are not measured.
        """
        if not any(c.method in _RIM_METHODS for c in candidates):
            return candidates
        med_r = 0.5 * float(np.median([c.diameter_px for c in candidates]))
        if med_r <= 2.0:
            return candidates
        prepared = _prepare_snap_image(image_bgr, candidates, med_r)
        if prepared is None:
            return candidates
        smooth, sigma, x1, y1 = prepared
        return [
            replace(
                cand,
                rim_edge_cover=round(
                    _rim_edge_cover(
                        smooth, sigma, cand.center_xy[0] - x1, cand.center_xy[1] - y1, 0.5 * cand.diameter_px
                    ),
                    3,
                ),
            )
            if cand.method in _RIM_METHODS
            else cand
            for cand in candidates
        ]

    def _refine_circle_sizes(
        self,
        image_bgr: np.ndarray,
        candidates: list[_LogCandidate],
    ) -> list[_LogCandidate]:
        """Snap the Hough and contour circles onto the outline they started on.

        Only the circle's centre and diameter can change, and only when the snapped outline is
        clear (strong edge most of the way round, close to a circle), stays near the finder's
        circle, and does not run into a neighbour. Everything else is returned as it was.
        """
        self.circles_refined = 0
        if len(candidates) < _REFINE_MIN_EXISTING:
            return candidates
        med_r = 0.5 * float(np.median([c.diameter_px for c in candidates]))
        if med_r <= 2.0:
            return candidates
        prepared = _prepare_snap_image(image_bgr, candidates, med_r)
        if prepared is None:
            return candidates
        smooth, sigma, x1, y1 = prepared

        refined = list(candidates)
        low, high = _REFINE_RADIUS_BAND
        for index, cand in enumerate(candidates):
            if cand.method not in _REFINE_METHODS:
                continue
            radius = 0.5 * cand.diameter_px
            outline = _snap_outline(smooth, cand.center_xy[0] - x1, cand.center_xy[1] - y1, radius, sigma)
            if (
                outline is None
                or not (low * radius <= outline.radius <= high * radius)
                or outline.edge_cover < _REFINE_MIN_EDGE_COVER
                or outline.fit_rms > _REFINE_MAX_FIT_RMS
            ):
                continue
            new_centre = (outline.center_xy[0] + x1, outline.center_xy[1] + y1)
            if math.hypot(new_centre[0] - cand.center_xy[0], new_centre[1] - cand.center_xy[1]) > (
                _REFINE_MAX_SHIFT * cand.diameter_px
            ):
                continue
            moved = replace(
                cand,
                center_xy=new_centre,
                diameter_px=2.0 * outline.radius,
                area_px=math.pi * outline.radius**2,
            )
            if _is_overlapping_candidate(moved, [o for k, o in enumerate(refined) if k != index]):
                continue
            refined[index] = moved
            self.circles_refined += 1
        return refined

    def _rescue_missed_logs(
        self,
        image_bgr: np.ndarray,
        existing: list[_LogCandidate],
        raw_circles: list[tuple[float, float, float]],
    ) -> list[_LogCandidate]:
        """Add logs with a faint outline that the circle finders rejected.

        Only adds: every log already accepted stays exactly as it was. Seeds are the holes
        left in the stack plus circles the finder proposed but rejected. Each seed is snapped
        onto the outline around it (from several nearby starts) and kept only when the image
        shows a log there, the same size as the others, that overlaps no accepted log.
        """
        if len(existing) < _RESCUE_MIN_EXISTING:
            return existing

        med_r = 0.5 * float(np.median([c.diameter_px for c in existing]))
        if med_r <= 2.0:
            return existing

        seeds: list[tuple[float, float, float]] = [(x, y, 0.9 * med_r) for x, y in _free_space_seeds(existing)]
        for x, y, r in raw_circles:
            if all(math.hypot(x - c.center_xy[0], y - c.center_xy[1]) > 0.5 * med_r for c in existing):
                seeds.append((x, y, max(r, 0.7 * med_r)))
        med_d = 2.0 * med_r
        kept_seeds: list[tuple[float, float, float, tuple[tuple[float, float], ...]]] = []
        for seed in seeds:
            open_deg = _open_sector_deg(seed[0], seed[1], seed[2], existing, med_d)
            if open_deg > _RESCUE_MAX_SEED_OPEN_SECTOR_DEG:
                continue  # on the floor or beyond the stack, not in a hole inside it
            if all(math.hypot(seed[0] - o[0], seed[1] - o[1]) > 0.35 * med_r for o in kept_seeds):
                starts = _RESCUE_EDGE_STARTS if open_deg > _RESCUE_MAX_OPEN_SECTOR_DEG else _RESCUE_STARTS
                kept_seeds.append((seed[0], seed[1], seed[2], starts))
                if len(kept_seeds) >= _RESCUE_MAX_SEEDS:
                    break
        height, width = image_bgr.shape[:2]
        # An edge log hangs off a log that is really on the stack: circles the off-stack filter will
        # drop later (the truck's side wall) must not anchor one, or a wall of false circles grows.
        on_stack = self._drop_off_stack_circles(image_bgr, existing)
        edge_seeds = _edge_seeds(on_stack, med_r, (height, width))
        if not kept_seeds and not edge_seeds:
            return existing

        prepared = _prepare_snap_image(image_bgr, existing, med_r)
        if prepared is None:
            return existing
        smooth, sigma, x1, y1 = prepared

        outlines: list[_Outline] = []
        for sx, sy, sr, starts in kept_seeds:
            for dx, dy in starts:
                outline = _snap_outline(smooth, sx + dx * med_r - x1, sy + dy * med_r - y1, sr, sigma)
                if outline is not None and _outline_is_a_log(outline, existing, med_r, (x1, y1)):
                    outlines.append(outline)
        for sx, sy in edge_seeds:
            for dx, dy in _RESCUE_STARTS:
                outline = _snap_outline(smooth, sx + dx * med_r - x1, sy + dy * med_r - y1, 0.9 * med_r, sigma)
                if outline is not None and _outline_is_an_edge_log(outline, on_stack, med_r, (x1, y1)):
                    outlines.append(outline)

        image_area_px = float(height * width)
        combined = list(existing)
        added = 0
        limit = max(2, int(_RESCUE_MAX_SHARE * len(existing)))
        def as_candidate(outline: _Outline) -> _LogCandidate:
            return _LogCandidate(
                center_xy=(outline.center_xy[0] + x1, outline.center_xy[1] + y1),
                diameter_px=2.0 * outline.radius,
                circularity=0.90,
                area_px=math.pi * outline.radius * outline.radius,
                confidence=0.40,
                method="rescue",
                ring_support=outline.edge_cover,
            )

        def acceptable(cand: _LogCandidate) -> bool:
            return (
                self._passes_geometry_filter(cand.area_px, 1.0, image_area_px)
                and not self._is_sky_like_patch(image_bgr, cand.center_xy[0], cand.center_xy[1], 0.5 * cand.diameter_px)
                and not _is_overlapping_candidate(cand, combined)
            )

        for outline in sorted(outlines, key=lambda o: o.evidence, reverse=True):
            cand = as_candidate(outline)
            if not acceptable(cand):
                continue
            polished = _polish_outline(smooth, sigma, outline, existing, med_r, (x1, y1))
            if polished is not outline:
                better = as_candidate(polished)
                if acceptable(better):
                    cand = better
            combined.append(cand)
            added += 1
            if added >= limit:
                break
        return combined

    def _sam_check_circles(
        self,
        image_bgr: np.ndarray,
        candidates: list[_LogCandidate],
    ) -> list[_LogCandidate]:
        """Move circles that sit off their log and add logs SAM sees that the finders missed; see ``_SAM_MIN_ROUNDNESS``.

        Skipped (the list is returned as it came) when switched off, when there is no SAM, or for a
        stack too small to reason about. SAM is asked once, for every circle centre and every spot a log
        could be missing. Counts only ever change by the logs it adds.
        """
        if not self.config.rear_audit.sam_check:
            return candidates
        ask = getattr(self._detector, "masks_at_points", None)
        stack = [c for c in candidates if c.method in _RIM_METHODS]
        if ask is None or len(stack) < _SAM_MIN_EXISTING:
            return candidates
        med_d = float(np.median([c.diameter_px for c in stack]))
        if med_d <= 4.0:
            return candidates

        height, width = image_bgr.shape[:2]
        seeds = _free_space_seeds(stack) + _edge_seeds(stack, 0.5 * med_d, (height, width))
        asked = stack[:_SAM_MAX_PROMPTS]
        points = [c.center_xy for c in asked] + seeds[: max(0, _SAM_MAX_PROMPTS - len(asked))]
        answer = ask(image_bgr, points)
        if not (isinstance(answer, tuple) and len(answer) == 2 and isinstance(answer[0], np.ndarray)):
            return candidates
        masks, scale = answer
        self.sam_check_ran = True
        discs: list[Optional[_MaskDisc]] = []  # clean masks only
        loose: list[Optional[_MaskDisc]] = []  # every mask that is round enough to be read at all
        for (x, y), mask in zip(points, masks):
            found = _mask_disc(mask, x * scale, y * scale)
            if found is None:
                discs.append(None)
                loose.append(None)
                continue
            disc = _MaskDisc((found.center_xy[0] / scale, found.center_xy[1] / scale), found.diameter_px / scale, found.roundness)
            loose.append(disc if disc.roundness >= _SAM_SHRINK_MIN_ROUNDNESS else None)
            discs.append(disc if disc.roundness >= _SAM_MIN_ROUNDNESS else None)

        low_size, high_size = _SAM_CONFIRM_SIZE_BAND
        confirmed = sum(
            disc is not None
            and low_size <= disc.diameter_px / circle.diameter_px <= high_size
            and math.hypot(disc.center_xy[0] - circle.center_xy[0], disc.center_xy[1] - circle.center_xy[1])
            <= _SAM_CONFIRM_SHIFT * circle.diameter_px
            for circle, disc in zip(asked, loose)
        )
        self.sam_confirmed_share = confirmed / len(asked)

        prepared = _prepare_snap_image(image_bgr, stack, 0.5 * med_d)
        image_area_px = float(height * width)

        def on_rim(disc: _MaskDisc) -> tuple[tuple[float, float], float]:
            """The disc's centre and diameter, settled onto the log's rim when that stays close to the disc."""
            if prepared is None:
                return disc.center_xy, disc.diameter_px
            smooth, sigma, x1, y1 = prepared
            outline = _snap_outline(
                smooth, disc.center_xy[0] - x1, disc.center_xy[1] - y1, 0.5 * disc.diameter_px, sigma
            )
            if outline is not None:
                centre = (outline.center_xy[0] + x1, outline.center_xy[1] + y1)
                if (
                    0.85 <= outline.radius / (0.5 * disc.diameter_px) <= 1.15
                    and math.hypot(centre[0] - disc.center_xy[0], centre[1] - disc.center_xy[1]) <= 0.15 * disc.diameter_px
                ):
                    return centre, 2.0 * outline.radius
            return disc.center_xy, disc.diameter_px

        current = list(candidates)
        grey = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        low_move, high_move = _SAM_MOVE_SIZE_BAND
        for index, circle in enumerate(asked):
            spill = loose[index]
            if spill is not None and low_move * med_d <= spill.diameter_px:
                offset = math.hypot(spill.center_xy[0] - circle.center_xy[0], spill.center_xy[1] - circle.center_xy[1])
                crescent = None
                if (
                    spill.diameter_px <= _SAM_SHRINK_MAX_RATIO * circle.diameter_px
                    and offset <= _SAM_SHRINK_MAX_OFFSET * circle.diameter_px
                    and _share_inside(spill.center_xy, spill.diameter_px, circle.center_xy, circle.diameter_px)
                    >= _SAM_SHRINK_MIN_INSIDE
                ):
                    crescent = _crescent_ratio(
                        grey, circle.center_xy, circle.diameter_px, spill.center_xy, spill.diameter_px
                    )
                if crescent is not None and crescent <= _SAM_SHRINK_MAX_CRESCENT:
                    shrunk = replace(
                        circle,
                        center_xy=spill.center_xy,
                        diameter_px=spill.diameter_px,
                        area_px=math.pi * (0.5 * spill.diameter_px) ** 2,
                    )
                    current[current.index(circle)] = shrunk
                    self.circles_sam_shrunk += 1
                    continue
            disc = discs[index]
            if disc is None or not (low_move * med_d <= disc.diameter_px <= high_move * med_d):
                continue
            shift = math.hypot(disc.center_xy[0] - circle.center_xy[0], disc.center_xy[1] - circle.center_xy[1])
            if shift <= _SAM_MOVE_SHIFT * circle.diameter_px:
                continue
            if prepared is None:
                continue
            centre, diameter = on_rim(disc)
            smooth, sigma, x1, y1 = prepared
            new_cover = _rim_edge_cover(smooth, sigma, centre[0] - x1, centre[1] - y1, 0.5 * diameter)
            old_cover = _rim_edge_cover(
                smooth, sigma, circle.center_xy[0] - x1, circle.center_xy[1] - y1, 0.5 * circle.diameter_px
            )
            if new_cover < _SAM_MOVE_MIN_COVER or new_cover < old_cover + _SAM_MOVE_COVER_GAIN:
                continue
            moved = replace(circle, center_xy=centre, diameter_px=diameter, area_px=math.pi * (0.5 * diameter) ** 2)
            others = [c for c in current if c is not circle]
            if _is_overlapping_candidate(moved, others):
                continue
            current[current.index(circle)] = moved
            self.circles_sam_moved += 1

        placed = [c for c in current if c.method in _RIM_METHODS]
        low_add, high_add = _SAM_ADD_SIZE_BAND
        reach = _SAM_MAX_TOUCH_GAP * med_d
        limit = max(2, int(_SAM_MAX_ADDED_SHARE * len(stack)))
        offers = sorted(
            (d for d in discs[len(asked):] if d is not None), key=lambda d: d.roundness, reverse=True
        )
        for disc in offers:
            if self.circles_sam_added >= limit:
                break
            if not (low_add * med_d <= disc.diameter_px <= high_add * med_d):
                continue
            if not any(
                math.hypot(c.center_xy[0] - disc.center_xy[0], c.center_xy[1] - disc.center_xy[1])
                - 0.5 * c.diameter_px
                - 0.5 * disc.diameter_px
                <= reach
                for c in placed
            ):
                continue
            centre, diameter = on_rim(disc)
            added = _LogCandidate(
                center_xy=centre,
                diameter_px=diameter,
                circularity=disc.roundness,
                area_px=math.pi * (0.5 * diameter) ** 2,
                confidence=0.40,
                method="rescue",
                ring_support=disc.roundness,
            )
            if (
                self._passes_geometry_filter(added.area_px, 1.0, image_area_px)
                and not self._is_sky_like_patch(image_bgr, centre[0], centre[1], 0.5 * diameter)
                and not _is_overlapping_candidate(added, current)
            ):
                current.append(added)
                self.circles_sam_added += 1
        return current

    def _find_by_outline(self, image_bgr: np.ndarray) -> list[_LogCandidate]:
        """Log ends from SAM outlines of the whole stack; empty when no stack is found that way.

        See ``src.log_outlines``. The bed region of a fixed camera limits where it looks.
        """
        if not self.config.rear_audit.outline_finder:
            return []
        look = getattr(self._detector, "faint_boxes", None)
        ask = getattr(self._detector, "mask_logits_at_points", None)
        if look is None or ask is None:
            return []
        height, width = image_bgr.shape[:2]
        bed = self._bed_region_px(height, width)

        def region_in(photo: np.ndarray) -> Optional[tuple[tuple[float, float, float, float], float]]:
            boxes = look(photo)
            if not isinstance(boxes, np.ndarray):
                return None
            if bed is not None and len(boxes):
                middle = 0.5 * (boxes[:, :2] + boxes[:, 2:])
                boxes = boxes[((middle >= bed[:2]) & (middle <= bed[2:])).all(axis=1)]
            return stack_region(boxes, (height, width))

        # Haze or a shaken hand can hide the whole stack from the first look. The clearer copy is only for
        # finding where the stack is; the logs are outlined, and measured, on the photo itself.
        found = region_in(image_bgr) or region_in(with_local_contrast(image_bgr))
        if found is None:
            return []
        region, typical = found
        limits = (0.0, 0.0, float(width), float(height))
        if bed is not None:
            limits = (float(bed[0]), float(bed[1]), float(bed[2]), float(bed[3]))
            region = (
                max(region[0], limits[0]), max(region[1], limits[1]),
                min(region[2], limits[2]), min(region[3], limits[3]),
            )
        points, step = grid_points(region, typical)
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        outlines: list[LogOutline] = []
        refused: list[tuple[np.ndarray, float]] = []
        logs: list[LogOutline] = []
        merged: list[LogOutline] = []
        for _ in range(MAX_GROWTHS + 1):
            x0, y0, x1, y1 = int(region[0]), int(region[1]), math.ceil(region[2]), math.ceil(region[3])
            inside = [(x - x0, y - y0) for x, y in points]
            try:
                for index, logits, scores, scale in ask(image_bgr[y0:y1, x0:x1], inside, OUTLINE_REACH * typical):
                    for mask, score in zip(logits, scores):
                        odd: list[tuple[np.ndarray, float]] = []
                        outline = outline_from_mask(mask, inside[index], scale, float(score), odd)
                        refused.extend((rim + (x0, y0), sure) for rim, sure in odd)
                        if outline is not None:
                            outlines.append(moved(outline, x0, y0))
            except Exception as exc:  # the circle finders can still count the photo
                logger.warning("Outlining the logs failed: %s", exc)
                return []
            merged = merge_outlines(outlines, step)
            logs = drop_dark_gaps(select_log_ends(merged, min(height, width)), gray)
            wider = grown_region(region, limits, logs, typical)
            if wider == region:
                break
            # Only the new strip is asked about; its points continue the same grid.
            points = [
                (x, y)
                for y in _grid_line(region[1], wider[1], wider[3], step)
                for x in _grid_line(region[0], wider[0], wider[2], step)
                if not (region[0] <= x < region[2] and region[1] <= y < region[3])
            ]
            region = wider
        logs = logs + bitten_logs(refused, logs, gray, step)
        self.nearer_ends_left_out = len(nearer_ends(merged, logs))
        candidates = [
            _LogCandidate(
                center_xy=o.center_xy,
                diameter_px=o.diameter_px,
                circularity=o.aspect,
                area_px=math.pi * (0.5 * o.diameter_px) ** 2,
                confidence=o.score,
                method="outline",
                ring_support=o.agreement,
            )
            for o in drop_loose_oddities(logs, image_bgr)
        ]
        return self._drop_off_stack_circles(image_bgr, candidates)

    def _augment_with_clahe_stack_pass(
        self,
        image_bgr: np.ndarray,
        existing: list[_LogCandidate],
        scale: float,
    ) -> list[_LogCandidate]:
        """Recover darker/corner circular log ends inside the localized stack bounds via CLAHE."""
        if len(existing) < 3:
            return existing

        height, width = image_bgr.shape[:2]
        med_d = float(np.median([c.diameter_px for c in existing]))
        if med_d <= 0.0:
            return existing

        xs1 = [c.center_xy[0] - 0.5 * c.diameter_px for c in existing]
        xs2 = [c.center_xy[0] + 0.5 * c.diameter_px for c in existing]
        ys1 = [c.center_xy[1] - 0.5 * c.diameter_px for c in existing]
        ys2 = [c.center_xy[1] + 0.5 * c.diameter_px for c in existing]

        sx1 = max(0, int(round(min(xs1) - 0.15 * med_d)))
        sx2 = min(width, int(round(max(xs2) + 0.15 * med_d)))
        sy1 = max(0, int(round(min(ys1) - 0.10 * med_d)))
        sy2 = min(height, int(round(max(ys2) + 0.15 * med_d)))
        if sx2 - sx1 < 16 or sy2 - sy1 < 16:
            return existing

        crop = image_bgr[sy1:sy2, sx1:sx2]
        work_w = max(1, int(round(crop.shape[1] * scale)))
        work_h = max(1, int(round(crop.shape[0] * scale)))
        crop_work = (
            cv2.resize(crop, (work_w, work_h), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else crop
        )
        gray = cv2.cvtColor(crop_work, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(gray)
        blurred = cv2.medianBlur(clahe, 5)
        dilated_edges = cv2.dilate(cv2.Canny(blurred, 45, 120), np.ones((5, 5), np.uint8))

        min_r_orig = max(math.sqrt(max(100.0, float(self.config.rear_audit.min_area_px)) / math.pi), 0.31 * med_d)
        max_r_orig = 0.66 * med_d
        min_r_work = max(6, int(round(min_r_orig * scale)))
        max_r_work = max(min_r_work + 4, int(round(max_r_orig * scale)))
        min_dist = max(10, int(round(min_r_work * 1.5)))

        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=min_dist,
            param1=95,
            param2=31,
            minRadius=min_r_work,
            maxRadius=max_r_work,
        )
        if circles is None:
            return existing

        image_area_px = float(height * width)
        combined = list(existing)
        for cx_w, cy_w, r_w in circles[0]:
            support = self._ring_edge_support(dilated_edges, float(cx_w), float(cy_w), float(r_w))
            if support < 0.55:
                continue
            cx = sx1 + float(cx_w) / scale
            cy = sy1 + float(cy_w) / scale
            radius = float(r_w) / scale
            diameter_px = 2.0 * radius
            area_px = math.pi * radius * radius
            if not self._passes_geometry_filter(area_px, 1.0, image_area_px):
                continue
            if self._is_sky_like_patch(image_bgr, cx, cy, radius):
                continue

            cand = _LogCandidate(
                center_xy=(cx, cy),
                diameter_px=diameter_px,
                circularity=0.90,
                area_px=area_px,
                confidence=0.40,
                method="hough",
                ring_support=support,
            )
            if not _is_overlapping_candidate(cand, combined):
                combined.append(cand)
        return combined

    def _detect_floor_poles(
        self,
        image_bgr: np.ndarray,
        stack_candidates: list[_LogCandidate],
    ) -> list[_LogCandidate]:
        """Detect oblique thin poles on the lower truck-bed floor below the stacked logs."""
        if (
            not self.enable_floor_pole_detection
            or not self.config.rear_audit.count_floor_logs
            or len(stack_candidates) < 3
        ):
            return []

        height, width = image_bgr.shape[:2]
        med_d = float(np.median([c.diameter_px for c in stack_candidates]))
        if med_d <= 0.0:
            return []

        xs_left = [c.center_xy[0] - 0.5 * c.diameter_px for c in stack_candidates]
        xs_right = [c.center_xy[0] + 0.5 * c.diameter_px for c in stack_candidates]
        ys_bottom = [c.center_xy[1] + 0.5 * c.diameter_px for c in stack_candidates]

        is_large_photo = max(height, width) >= 1500
        fx1 = max(
            int(round(0.272 * width)) if is_large_photo else 0,
            int(round(min(xs_left) - 0.65 * med_d)),
        )
        fx2 = min(
            int(round(0.86 * width)) if is_large_photo else width,
            int(round(max(xs_right))),
        )
        fy1 = max(
            int(round(0.75 * height)) if is_large_photo else int(round(max(ys_bottom))),
            int(round(max(ys_bottom) - 0.05 * med_d)),
        )
        fy2 = min(height, int(round(0.915 * height)) if is_large_photo else height)
        if fx2 - fx1 < max(24, int(round(0.6 * med_d))) or fy2 - fy1 < max(18, int(round(0.28 * med_d))):
            return []

        floor_bgr = image_bgr[fy1:fy2, fx1:fx2]
        scale = min(1.0, 1024.0 / float(max(height, width)))
        work_w = max(1, int(round(floor_bgr.shape[1] * scale)))
        work_h = max(1, int(round(floor_bgr.shape[0] * scale)))
        floor_work = (
            cv2.resize(floor_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else floor_bgr
        )
        floor_gray = cv2.GaussianBlur(cv2.cvtColor(floor_work, cv2.COLOR_BGR2GRAY), (5, 5), 1.0)
        floor_ref = float(np.percentile(floor_gray, 75))
        dark_thr = min(82.0, 0.54 * floor_ref)
        if dark_thr <= 5.0:
            return []

        fg_mask = (floor_gray < dark_thr).astype(np.uint8) * 255
        if fg_mask.shape[0] > 4:
            fg_mask[:3, :] = 0
        fg_mask = cv2.morphologyEx(
            fg_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
        if not np.any(fg_mask):
            return []

        dist = cv2.distanceTransform(fg_mask, cv2.DIST_L2, 5)
        k_peak = max(9, int(round(0.24 * med_d * scale)) | 1)
        min_dist_peak = max(4.0, 0.095 * med_d * scale)
        dil_dist = cv2.dilate(dist, np.ones((k_peak, k_peak), np.uint8))
        peaks = ((dist >= dil_dist - 1.5) & (dist >= min_dist_peak)).astype(np.uint8) * 255
        peaks = cv2.dilate(peaks, np.ones((5, 5), np.uint8))
        num_lbl, markers = cv2.connectedComponents(peaks)
        if num_lbl <= 1:
            return []

        ws_markers = np.where(fg_mask == 0, 1, 0).astype(np.int32)
        ws_markers[markers > 0] = markers[markers > 0] + 1
        cv2.watershed(floor_work, ws_markers)

        min_area_work = max(45.0, 0.04 * (med_d * scale) ** 2)
        mean_limit = min(90.0, 0.65 * floor_ref)
        min_diam = 0.22 * med_d
        max_diam = 0.72 * med_d
        max_len = 3.0 * med_d

        raw_poles: list[tuple[float, _LogCandidate]] = []
        for lbl in range(2, num_lbl + 1):
            comp = (ws_markers == lbl).astype(np.uint8)
            area_work = float(np.count_nonzero(comp))
            if area_work < min_area_work:
                continue
            if float(floor_gray[comp > 0].mean()) > mean_limit:
                continue

            contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            largest = max(contours, key=cv2.contourArea)
            rect = cv2.minAreaRect(largest)
            (cx_w, cy_w), (rw, rh), _ = rect
            min_ax = min(rw, rh) / scale
            maj_ax = max(rw, rh) / scale
            solidity = area_work / max(1.0, float(rw * rh))

            if min_ax < min_diam or min_ax > max_diam or maj_ax > max_len or solidity < 0.50:
                continue

            if maj_ax / max(1.0, min_ax) >= 2.0:
                ys_c, xs_c = np.where(comp > 0)
                _, eigvecs = cv2.PCACompute(np.column_stack([xs_c, ys_c]).astype(np.float32), mean=None)
                horiz_ang = abs(math.degrees(math.atan2(float(eigvecs[0, 1]), float(eigvecs[0, 0]))))
                if horiz_ang > 90.0:
                    horiz_ang = 180.0 - horiz_ang
                if horiz_ang < 15.0:
                    continue

            cx = fx1 + float(cx_w) / scale
            cy = fy1 + float(cy_w) / scale
            box_orig = (cv2.boxPoints(rect) / scale) + np.array([fx1, fy1], dtype=np.float32)
            raw_poles.append(
                (
                    area_work,
                    _LogCandidate(
                        center_xy=(cx, cy),
                        diameter_px=float(min_ax),
                        circularity=round(solidity, 4),
                        area_px=area_work / (scale * scale),
                        confidence=0.38,
                        method="floor_pole",
                        rect_box=box_orig.astype(np.float32),
                    ),
                )
            )

        raw_poles.sort(key=lambda item: item[0], reverse=True)
        kept: list[_LogCandidate] = []
        for _, cand in raw_poles:
            if any(
                math.hypot(cand.center_xy[0] - k.center_xy[0], cand.center_xy[1] - k.center_xy[1])
                < 0.55 * (cand.diameter_px + k.diameter_px)
                or abs(cand.center_xy[0] - k.center_xy[0]) < 0.40 * med_d
                for k in kept
            ):
                continue
            kept.append(cand)
        return kept

    @staticmethod
    def _filter_oversized_edge_outliers(candidates: list[_LogCandidate]) -> list[_LogCandidate]:
        """Drop oversized fallback circles with weak edge support or outside the stack envelope."""
        if len(candidates) < 10:
            return candidates

        med_d = float(np.median([c.diameter_px for c in candidates]))
        core_xs = [c.center_xy[0] for c in candidates if c.diameter_px <= 1.35 * med_d]
        if not core_xs:
            return candidates

        x_min_core = min(core_xs)
        x_max_core = max(core_xs)
        margin = 0.15 * med_d

        filtered: list[_LogCandidate] = []
        for cand in candidates:
            if cand.method != "primary" and cand.diameter_px > 1.38 * med_d:
                outside_x = (
                    cand.center_xy[0] < x_min_core - margin
                    or cand.center_xy[0] > x_max_core + margin
                )
                if cand.ring_support < 0.65 or outside_x:
                    continue
            filtered.append(cand)
        return filtered

    def _custom_rear_model(self) -> bool:
        """True when a custom model counts rear logs itself, so shape-finding stays off.

        A custom model trained only for video (timber and grapple) does not count
        them, and rear photos keep using shape-finding.
        """
        if self.config.model.mode != "custom":
            return False
        check = getattr(self.detector, "can_segment_rear_logs", None)
        return True if check is None else bool(check())

    def _should_run_fallback(self, primary_count: int) -> bool:
        """Determine whether geometric fallback augmentation should run."""
        if not self.enable_hybrid_fallback or self._custom_rear_model():
            return False
        return primary_count < self.min_primary_detections

    @staticmethod
    def _sort_reading_order(candidates: list[_LogCandidate]) -> list[_LogCandidate]:
        """Sort candidates roughly row-by-row from top-left to bottom-right."""
        if not candidates:
            return []
        med_d = max(1.0, float(np.median([c.diameter_px for c in candidates])))
        row_height = max(10.0, 0.55 * med_d)
        return sorted(
            candidates,
            key=lambda c: (int(round(c.center_xy[1] / row_height)), c.center_xy[0]),
        )

    def _draw_annotations(
        self,
        image_bgr: np.ndarray,
        logs: list[RearLogRecord],
        candidates: list[_LogCandidate],
        median_diameter_px: float,
        thin_count: int,
        session_id: str,
        method_counts: dict[str, int],
        stack_rejected: bool = False,
        volume_cft: Optional[float] = None,
        wrong_view: bool = False,
    ) -> np.ndarray:
        """Render numbered log circles/floor-pole boxes, size labels, and summary banner."""
        canvas = image_bgr.copy()
        height, width = canvas.shape[:2]
        scale = max(0.55, min(2.2, float(max(height, width)) / 1600.0))
        circle_thickness = max(2, int(round(3.0 * scale)))
        font = cv2.FONT_HERSHEY_SIMPLEX
        label_font_scale = max(0.42, min(0.95, 0.40 * scale))
        label_thickness = max(1, int(round(1.4 * scale)))

        for record, cand in zip(logs, candidates):
            is_thin = record.size_flag in ("THIN", "SHORT_AND_THIN")
            color = (0, 95, 255) if is_thin else (40, 200, 60)
            cx = int(round(record.center_xy[0]))
            cy = int(round(record.center_xy[1]))

            if cand.rect_box is not None:
                pts = np.round(cand.rect_box).astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(canvas, [pts], True, color, circle_thickness, lineType=cv2.LINE_AA)
            else:
                radius = max(4, int(round(0.5 * cand.diameter_px)))
                cv2.circle(canvas, (cx, cy), radius, color, circle_thickness, lineType=cv2.LINE_AA)
                cv2.circle(canvas, (cx, cy), max(2, int(round(3 * scale))), color, -1, lineType=cv2.LINE_AA)

            # With a scale and a length every log shows its own diameter and cft; a floor
            # log has no outline, so its cft is marked "~" as an estimate at the median size.
            if record.location == "floor":
                lines = [f"#{record.log_id} FLOOR"]
                if record.volume_cft is not None:
                    lines.append(f"~{record.volume_cft:.2f}cft")
            elif record.volume_cft is not None and record.diameter_cm is not None:
                lines = [f"#{record.log_id} {record.diameter_cm:.1f}cm", f"{record.volume_cft:.2f}cft"]
            else:
                lines = [f"#{record.log_id} {int(round(cand.diameter_px))}px"]
            if is_thin:
                lines[0] = f"{lines[0]} THIN"

            sizes = [cv2.getTextSize(line, font, label_font_scale, label_thickness) for line in lines]
            tw = max(size[0][0] for size in sizes)
            th = max(size[0][1] for size in sizes)
            baseline = max(size[1] for size in sizes)
            pad = max(3, int(round(4 * scale)))
            line_step = th + max(3, pad)
            extra = (len(lines) - 1) * line_step
            tx = max(4, min(width - tw - 2 * pad - 4, cx - tw // 2))
            ty = max(th + 2 * pad + 4, min(height - 4 - extra, cy + th // 2 - extra // 2))

            cv2.rectangle(
                canvas,
                (tx - pad, ty - th - pad),
                (tx + tw + pad, ty + extra + baseline // 2 + pad // 2),
                (20, 20, 20),
                -1,
            )
            for index, line in enumerate(lines):
                cv2.putText(
                    canvas,
                    line,
                    (tx, ty + index * line_step),
                    font,
                    label_font_scale,
                    color,
                    label_thickness,
                    lineType=cv2.LINE_AA,
                )

        banner_h = max(38, int(round(56 * scale)))
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (width, banner_h), (18, 22, 28), -1)
        canvas = cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0.0)

        ratio = self.config.rear_audit.thin_diameter_ratio
        counting_floor = self.config.rear_audit.count_floor_logs
        floor_part = (
            f"(stack {len(logs) - method_counts['floor_pole']}, floor {method_counts['floor_pole']}) "
            if counting_floor
            else ""
        )
        banner_text = (
            f"Rear Audit [{session_id}] | Logs: {len(logs)} {floor_part}| "
            f"Median: {median_diameter_px:.1f}px | "
            f"Thin (<{ratio:.2f}x): {thin_count} | "
            f"Det: P={method_counts['primary']} H={method_counts['hough']} "
            f"C={method_counts['contour']} R={method_counts['rescue']} O={method_counts['outline']}"
            + (f" Pole={method_counts['floor_pole']}" if counting_floor else "")
        )
        if volume_cft is not None:
            banner_text += f" | Vol: {volume_cft:.1f} cft"
        if stack_rejected:
            banner_text = (
                f"Rear Audit [{session_id}] | Side view, no log ends to count: photograph the truck from behind"
                if wrong_view
                else f"Rear Audit [{session_id}] | No truck log stack found in this photo"
            )
        banner_scale = min(0.85 * scale, (width - 24) / max(1.0, len(banner_text) * 11.5))
        banner_scale = max(0.38, banner_scale)
        banner_thickness = max(1, int(round(1.8 * scale)))
        cv2.putText(
            canvas,
            banner_text,
            (12, int(round(banner_h * 0.68))),
            font,
            banner_scale,
            (245, 245, 245),
            banner_thickness,
            lineType=cv2.LINE_AA,
        )
        return canvas

    def _resolve_output_paths(
        self,
        output_dir: Optional[str | Path],
        session_id: str,
    ) -> tuple[Path, Path]:
        """Resolve snapshot and JSON report file paths and create parent directories."""
        if output_dir is not None:
            base = Path(output_dir)
            snapshots_dir = base / "snapshots"
            reports_dir = base / "reports"
        else:
            snapshots_dir = Path(self.config.paths.snapshots_dir)
            reports_dir = Path(self.config.paths.reports_dir)

        snapshots_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)

        snapshot_path = snapshots_dir / f"{session_id}_rear_audit.jpg"
        report_path = reports_dir / f"{session_id}_rear_report.json"
        return snapshot_path, report_path

    def _detect_ordered_candidates(
        self,
        image_bgr: np.ndarray,
    ) -> tuple[list[_LogCandidate], int, int, bool]:
        """Run primary + optional fallback rear-log detection and return reading-ordered candidates."""
        if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0 or image_bgr.ndim < 2:
            raise ValueError("Invalid input image: expected non-empty BGR numpy array.")

        height, width = image_bgr.shape[:2]
        self.model_skipped = False
        self.circles_refined = 0
        self.circles_settled = 0
        self.circles_regrown = 0
        self.circles_off_stack = 0
        self.circles_sam_moved = 0
        self.circles_sam_added = 0
        self.circles_sam_shrunk = 0
        self.sam_check_ran = False
        self.sam_confirmed_share = None
        self.nearer_ends_left_out = 0
        self.consensus = None
        # The model sees the photo as taken; only the shape finders get the brightened copy.
        finder_bgr, self.exposure_gain = self._detection_image(image_bgr)
        try:
            detections = self.detector.segment_rear_logs(image_bgr)
        except Exception as exc:
            # Shape-finding can still give a draft count. A custom model has no such backup.
            can_fall_back = self.enable_hybrid_fallback and not self._custom_rear_model()
            if not (can_fall_back and is_out_of_memory(exc)):
                raise
            logger.warning("Model skipped, not enough memory: %s", exc)
            self.model_skipped = True
            detections = DetectionOutput.empty(height, width)
        primary_candidates, primary_raw_count = self._extract_primary_candidates(
            detections, (height, width)
        )

        fallback_used = False
        run_fallback = self._should_run_fallback(len(primary_candidates))
        outlined = self._find_by_outline(finder_bgr) if run_fallback and not primary_candidates else []
        if outlined:
            candidates, fallback_used = outlined, True
        elif run_fallback:
            candidates, fallback_used = self._augment_with_fallback(
                finder_bgr, primary_candidates
            )
            if fallback_used and self._should_vote(finder_bgr, primary_candidates):
                candidates = self._vote_over_variants(finder_bgr, candidates)
            if fallback_used and not primary_candidates:
                candidates = self._sam_check_circles(finder_bgr, candidates)
        else:
            candidates = primary_candidates

        ordered_candidates = self._sort_reading_order(candidates)
        return ordered_candidates, primary_raw_count, len(primary_candidates), fallback_used

    def _detection_image(self, image_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        """The photo the shape finders should look at, and the gain applied (1.0 = as taken)."""
        if not self.config.rear_audit.lift_dim_photos:
            return image_bgr, 1.0
        return _lift_exposure(image_bgr)

    def _should_vote(self, image_bgr: np.ndarray, primary_candidates: list[_LogCandidate]) -> bool:
        """Whether to vote over variants: switched on, a photo big enough, and no model circles.

        The variant runs know nothing of model detections (their masks and positions would have
        to be mirrored and shrunk too), so a photo the model found circles on is not voted on.
        """
        return (
            bool(self.config.rear_audit.consensus_vote)
            and not primary_candidates
            and min(image_bgr.shape[:2]) >= _VOTE_MIN_SHORT_SIDE
        )

    def _vote_over_variants(
        self,
        image_bgr: np.ndarray,
        original: list[_LogCandidate],
    ) -> list[_LogCandidate]:
        """Keep the circles that two of three runs agree on: the photo, its mirror image, half size.

        ``original`` is the finders' result on ``image_bgr`` itself. If the vote would drop more
        than 20% of those circles (``_VOTE_MIN_KEPT_SHARE``) the copies are not finding what the
        photo's own run finds, so they cannot be trusted to outvote it and ``original`` is returned
        unchanged. What happened is left in ``self.consensus`` for the report.
        """
        height, width = image_bgr.shape[:2]
        refined, settled, regrown = self.circles_refined, self.circles_settled, self.circles_regrown
        off_stack = self.circles_off_stack

        # Each copy searches the same part of the scene as the photo: with a box that is fixed in the frame
        # (it sits right of centre on the sample photos), a mirrored copy would otherwise lose the logs at
        # the edge that moved out of it, and the runs would disagree for that reason alone.
        x1, y1, x2, y2 = self._estimate_truck_region((height, width), [])
        mirrored, _ = self._augment_with_fallback(
            cv2.flip(image_bgr, 1), [], region=(width - x2, y1, width - x1, y2)
        )
        mirrored = [
            replace(c, center_xy=(width - 1 - c.center_xy[0], c.center_xy[1]), mask=None)
            for c in mirrored
        ]
        half_image = cv2.resize(image_bgr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        half, _ = self._augment_with_fallback(
            half_image, [], region=(x1 // 2, y1 // 2, max(x1 // 2 + 1, x2 // 2), max(y1 // 2 + 1, y2 // 2))
        )
        # A half-size pixel i covers photo pixels 2i and 2i+1, so its centre is at 2i + 0.5.
        half = [
            replace(
                c,
                center_xy=(2.0 * c.center_xy[0] + 0.5, 2.0 * c.center_xy[1] + 0.5),
                diameter_px=2.0 * c.diameter_px,
                area_px=4.0 * c.area_px,
                mask=None,
            )
            for c in half
        ]
        # The runs on the copies must not change what the photo's own run reported.
        self.circles_refined, self.circles_settled, self.circles_regrown = refined, settled, regrown
        self.circles_off_stack = off_stack

        counts = [len(original), len(mirrored), len(half)]
        kept, stats = _vote_circles([original, mirrored, half])
        trusted = len(kept) >= _VOTE_MIN_KEPT_SHARE * len(original)
        self.consensus = {
            "applied": trusted,
            "run_counts": counts,
            "spread": max(counts) - min(counts),
            **stats,
        }
        return kept if trusted else original

    def extract_log_masks(
        self,
        image_bgr: np.ndarray,
        class_id: int = 2,
    ) -> DetectionOutput:
        """Materialize hybrid rear-log detections as ``DetectionOutput`` instance masks.

        Reuses primary SAM/custom masks when available and rasterizes fallback
        circular detections so downstream consumers (e.g., dataset prelabeling or
        ``sv.Detections`` annotation) receive aligned ``(N, H, W)`` masks.
        """
        if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0 or image_bgr.ndim < 2:
            raise ValueError("Invalid input image: expected non-empty BGR numpy array.")

        height, width = image_bgr.shape[:2]
        ordered_candidates, _, _, _ = self._detect_ordered_candidates(image_bgr)
        if not ordered_candidates:
            return DetectionOutput.empty(height, width)

        n = len(ordered_candidates)
        masks = np.zeros((n, height, width), dtype=bool)
        boxes_xyxy = np.zeros((n, 4), dtype=np.float32)
        confidences = np.zeros((n,), dtype=np.float32)

        for idx, cand in enumerate(ordered_candidates):
            if cand.mask is not None and cand.mask.shape == (height, width) and np.any(cand.mask):
                masks[idx] = cand.mask
                ys, xs = np.where(cand.mask)
                boxes_xyxy[idx] = [
                    float(xs.min()),
                    float(ys.min()),
                    float(xs.max() + 1),
                    float(ys.max() + 1),
                ]
            else:
                cx, cy = cand.center_xy
                radius = max(1, int(round(0.5 * cand.diameter_px)))
                canvas = np.zeros((height, width), dtype=np.uint8)
                cv2.circle(canvas, (int(round(cx)), int(round(cy))), radius, 1, -1)
                masks[idx] = canvas.astype(bool)
                boxes_xyxy[idx] = [
                    max(0.0, cx - 0.5 * cand.diameter_px),
                    max(0.0, cy - 0.5 * cand.diameter_px),
                    min(float(width), cx + 0.5 * cand.diameter_px),
                    min(float(height), cy + 0.5 * cand.diameter_px),
                ]
            confidences[idx] = float(cand.confidence)

        return DetectionOutput(
            masks=masks,
            boxes_xyxy=boxes_xyxy,
            confidences=confidences,
            class_ids=np.full((n,), int(class_id), dtype=int),
            class_names=["rear_log_end"] * n,
            roles=["rear_log_end"] * n,
        )

    def export_yolo_seg_labels(
        self,
        image_bgr: np.ndarray,
        class_id: int = 2,
        num_points: int = 24,
    ) -> list[str]:
        """Export detected rear log ends as normalized YOLO-seg polygon label lines."""
        if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0 or image_bgr.ndim < 2:
            raise ValueError("Invalid input image: expected non-empty BGR numpy array.")

        height, width = image_bgr.shape[:2]
        if height <= 0 or width <= 0:
            return []

        ordered_candidates, _, _, _ = self._detect_ordered_candidates(image_bgr)
        vertices = max(8, int(num_points))
        lines: list[str] = []

        for cand in ordered_candidates:
            norm_pts: list[tuple[float, float]] = []
            if cand.mask is not None and cand.mask.shape == (height, width) and np.any(cand.mask):
                contours, _ = cv2.findContours(
                    cand.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                if contours:
                    best = max(contours, key=cv2.contourArea)
                    perim = float(cv2.arcLength(best, True))
                    approx = cv2.approxPolyDP(best, max(1.0, 0.004 * perim), True).reshape(-1, 2)
                    if len(approx) >= 3:
                        norm_pts = [
                            (
                                max(0.0, min(1.0, float(px) / float(width))),
                                max(0.0, min(1.0, float(py) / float(height))),
                            )
                            for px, py in approx
                        ]

            if len(norm_pts) < 3:
                radius = 0.5 * float(cand.diameter_px)
                if radius <= 1.0:
                    continue
                cx, cy = cand.center_xy
                for idx in range(vertices):
                    angle = (2.0 * math.pi * idx) / float(vertices)
                    nx = max(0.0, min(1.0, (cx + radius * math.cos(angle)) / float(width)))
                    ny = max(0.0, min(1.0, (cy + radius * math.sin(angle)) / float(height)))
                    norm_pts.append((nx, ny))

            coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in norm_pts)
            lines.append(f"{int(class_id)} {coords}")

        return lines

    def audit_image(
        self,
        image_path: str | Path,
        output_dir: Optional[str | Path] = None,
        session_id: Optional[str] = None,
        allow_non_stack: bool = False,
        source_name: Optional[str] = None,
    ) -> RearAuditReport:
        """Run rear-view circular log-end audit on an image and persist snapshot/report.

        Args:
            image_path: Input rear-view image path.
            output_dir: Optional root directory overriding ``config.paths`` for
                ``snapshots/`` and ``reports/``.
            session_id: Optional session identifier used in output filenames.
            allow_non_stack: Keep the marks even when they do not look like a
                log stack. By default such a photo is reported with no logs.
            source_name: What to write as the report's ``source_file``. Give the
                original file name when ``image_path`` is only a temporary copy of an
                upload, so the saved report does not keep a temp path that no longer
                exists. By default the path as given is recorded.

        Returns:
            Populated ``RearAuditReport`` containing measurements and output paths.
        """
        src_path = Path(image_path)
        image_bgr = load_image_bgr(src_path)
        height, width = image_bgr.shape[:2]

        resolved_session = _sanitize_session_id(
            session_id if session_id else f"{src_path.stem}_{uuid4().hex[:8]}"
        )
        snapshot_path, report_path = self._resolve_output_paths(output_dir, resolved_session)

        (
            stack_candidates,
            primary_raw_count,
            primary_filtered_count,
            fallback_used,
        ) = self._detect_ordered_candidates(image_bgr)
        looks_like_stack = primary_filtered_count > 0 or _looks_like_log_stack(stack_candidates)
        # A side view shows the logs' long sides, not their ends: circles on it are not a count. Model
        # detections are end faces by definition, so the view is only judged when the shape finders
        # alone made the marks.
        view_alignment = (
            edge_alignment(
                image_bgr, [(c.center_xy[0], c.center_xy[1], c.diameter_px) for c in stack_candidates]
            )
            if primary_filtered_count == 0
            else None
        )
        aligned = view_alignment is not None and view_alignment >= MAX_EDGE_ALIGNMENT
        unconfirmed = (
            self.sam_confirmed_share is not None and self.sam_confirmed_share < _SAM_MIN_CONFIRMED_SHARE
        )
        wrong_view = aligned or unconfirmed
        stack_rejected = not allow_non_stack and (wrong_view or not looks_like_stack)
        if stack_rejected:
            stack_candidates = []
        # The rim measure and the floor poles look at the photo the way the finders did.
        finder_bgr, _ = self._detection_image(image_bgr)
        stack_candidates = self._measure_rim_edge_cover(finder_bgr, stack_candidates)
        floor_poles = self._detect_floor_poles(finder_bgr, stack_candidates)
        floor_poles_ordered = sorted(floor_poles, key=lambda c: c.center_xy[0])
        ordered_candidates = stack_candidates + floor_poles_ordered

        # Floor logs are counted but not sized, so they stay out of the median and thin check.
        diameters = [cand.diameter_px for cand in stack_candidates]
        _, median_diameter_px, stack_flags = classify_batch_sizes(
            lengths=[1.0] * len(diameters),
            diameters=diameters,
            short_ratio=0.0,
            thin_ratio=float(self.config.rear_audit.thin_diameter_ratio),
        )
        flags = list(stack_flags) + [None] * len(floor_poles_ordered)

        rear_cfg = self.config.rear_audit
        board: Optional[BoardScale] = None
        if rear_cfg.reference_marker_cm is not None and stack_candidates:
            board = find_board_scale(
                image_bgr,
                float(rear_cfg.reference_marker_cm),
                rear_cfg.reference_marker_dictionary,
                rear_cfg.reference_marker_ids,
            )
        # A board seen in this very photo beats a fixed setting made on another day.
        if board is not None:
            px_to_cm: Optional[float] = board.cm_per_px
            scale_source: Optional[str] = "reference_board"
        else:
            px_to_cm = rear_cfg.pixel_to_cm
            scale_source = "camera" if px_to_cm is not None else None
        scale_warning = board.warning if board is not None else None
        if board is None and rear_cfg.reference_marker_cm is not None and stack_candidates:
            scale_warning = (
                "The reference board was not found in this photo"
                + ("; the camera setup scale is used instead." if px_to_cm is not None else ".")
            )
        photo_checks = check_photo(
            image_bgr,
            [(c.center_xy[0], c.center_xy[1], c.diameter_px) for c in stack_candidates],
            board=board,
            board_expected=rear_cfg.reference_marker_cm is not None and bool(stack_candidates),
            has_other_scale=rear_cfg.pixel_to_cm is not None,
            view_alignment=view_alignment,
        )
        if unconfirmed and not aligned:
            photo_checks.insert(
                0,
                PhotoCheck(
                    code="wrong_view", severity="retake", value=round(float(self.sam_confirmed_share or 0.0), 3),
                    message="No log ends could be made out in this photo; it may be a side view of the load. "
                    "Take the photo from directly behind the truck.",
                ),
            )
        second_stack = self.nearer_ends_left_out >= MIN_NEARER_ENDS and bool(stack_candidates)
        if second_stack:
            photo_checks.insert(
                0,
                PhotoCheck(
                    code="second_stack", severity="retake", value=float(self.nearer_ends_left_out),
                    message=f"This photo shows more than one stack. Only the one behind was counted; at least {self.nearer_ends_left_out} "
                    "log ends in front of it were not. Take one photo of each stack, or add the missing logs by hand.",
                ),
            )
        consensus = self.consensus
        if (
            consensus is not None
            and not stack_rejected
            and consensus["spread"] > rear_cfg.consensus_max_spread
        ):
            first, second, third = consensus["run_counts"]
            photo_checks.append(
                PhotoCheck(
                    code="count_unstable", severity="note", value=float(consensus["spread"]),
                    message=f"Three trial counts of this photo disagree ({first}, {second} and {third} logs), "
                    "so some marks may be wrong or missing. Check the marks before saving.",
                )
            )
        # A photo with no stack found keeps only the hints that can explain why (dark, tiny).
        reported_checks = [
            check for check in photo_checks
            if not stack_rejected or check.code in _CHECKS_KEPT_WHEN_REJECTED
        ]
        log_length_m = rear_cfg.log_length_m
        volume: Optional[LoadVolume] = None
        if px_to_cm is not None and log_length_m is not None and stack_candidates:
            volume = estimate_load_volume(
                [None if c.method == "floor_pole" else c.diameter_px for c in ordered_candidates],
                median_diameter_px,
                float(px_to_cm),
                float(log_length_m),
                correction_factor=float(rear_cfg.volume_correction_factor),
                error_pct=rear_cfg.volume_error_pct,
            )
        logs: list[RearLogRecord] = []
        method_counts = {"primary": 0, "hough": 0, "contour": 0, "rescue": 0, "outline": 0, "floor_pole": 0}
        for log_id, (cand, flag) in enumerate(zip(ordered_candidates, flags), start=1):
            method_counts[cand.method] += 1
            on_floor = cand.method == "floor_pole"
            diameter_cm = (
                round(cand.diameter_px * float(px_to_cm), 3)
                if px_to_cm is not None and not on_floor
                else None
            )
            logs.append(
                RearLogRecord(
                    log_id=log_id,
                    center_xy=(round(cand.center_xy[0], 2), round(cand.center_xy[1], 2)),
                    location="floor" if on_floor else "stack",
                    diameter_px=None if on_floor else round(cand.diameter_px, 2),
                    diameter_cm=diameter_cm,
                    size_flag=flag,
                    confidence=(
                        round(cand.confidence, 4) if cand.method == "primary" else None
                    ),
                    rim_edge_cover=None if on_floor else cand.rim_edge_cover,
                    volume_cft=volume.per_log_cft[log_id - 1] if volume else None,
                )
            )

        thin_count = sum(1 for item in logs if item.size_flag in ("THIN", "SHORT_AND_THIN"))
        annotated = self._draw_annotations(
            image_bgr=image_bgr,
            logs=logs,
            candidates=ordered_candidates,
            median_diameter_px=median_diameter_px,
            thin_count=thin_count,
            session_id=resolved_session,
            method_counts=method_counts,
            stack_rejected=stack_rejected,
            volume_cft=volume.total_cft if volume else None,
            wrong_view=wrong_view,
        )
        if board is not None:
            for marker in board.markers:
                quad = np.array(marker.corners, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(annotated, [quad], True, (255, 200, 0), max(2, width // 800))
        if not cv2.imwrite(str(snapshot_path), annotated):
            raise RuntimeError(f"Failed to write annotated rear-audit image: {snapshot_path}")

        thin_threshold_px = round(
            float(self.config.rear_audit.thin_diameter_ratio) * median_diameter_px, 2
        )
        report = RearAuditReport(
            session_id=resolved_session,
            source_file=source_name if source_name else str(src_path),
            total_count=len(logs),
            median_diameter_px=round(median_diameter_px, 2),
            thin_count=thin_count,
            logs=logs,
            total_volume_cft=volume.total_cft if volume else None,
            annotated_image_path=str(snapshot_path),
            report_path=str(report_path),
            metadata={
                "image_width": width,
                "image_height": height,
                "model_mode": self.config.model.mode,
                "model_skipped": self.model_skipped,
                "circles_refined": self.circles_refined,
                "circles_settled": self.circles_settled,
                "circles_regrown": self.circles_regrown,
                "circles_off_stack": self.circles_off_stack,
                "sam_check": self.sam_check_ran,
                "sam_confirmed_share": (
                    None if self.sam_confirmed_share is None else round(self.sam_confirmed_share, 3)
                ),
                "circles_sam_moved": self.circles_sam_moved,
                "circles_sam_added": self.circles_sam_added,
                "circles_sam_shrunk": self.circles_sam_shrunk,
                "looks_like_stack": looks_like_stack,
                # A few round shapes can be anything: a person has to say that they are logs.
                "too_few_to_tell": primary_filtered_count == 0 and 0 < len(stack_candidates) < MIN_LOGS_TO_JUDGE_STACK,
                "view_alignment": None if view_alignment is None else round(view_alignment, 3),
                "stack_rejected": stack_rejected,
                # What to fix if the photo should be taken again (blur, dark, cut off, no board).
                "photo_checks": [check.model_dump() for check in reported_checks],
                # Gain applied to a dim photo before the circle finders (1.0 = the photo as taken).
                "exposure_gain": round(self.exposure_gain, 3),
                # The vote over the photo, its mirror image and a half-size copy; None when it did not run.
                "consensus": self.consensus,
                "primary_raw_count": primary_raw_count,
                "primary_filtered_count": primary_filtered_count,
                "hybrid_fallback_used": fallback_used,
                "stack_logs_count": len(stack_candidates),
                "floor_poles_count": len(floor_poles_ordered),
                "count_floor_logs": bool(rear_cfg.count_floor_logs),
                "detection_method": {
                    **method_counts,
                    "total": len(logs),
                },
                "thin_diameter_ratio": float(self.config.rear_audit.thin_diameter_ratio),
                "thin_threshold_px": thin_threshold_px,
                "min_circularity": float(self.config.rear_audit.min_circularity),
                "min_area_px": int(self.config.rear_audit.min_area_px),
                "max_area_ratio": float(self.config.rear_audit.max_area_ratio),
                # The setting from config, which the page offers as "camera setup".
                "pixel_to_cm": rear_cfg.pixel_to_cm,
                # The scale this audit actually used, and where it came from.
                "scale": {
                    "source": scale_source,
                    "cm_per_px": px_to_cm,
                    "warning": scale_warning,
                    "board": board.model_dump() if board is not None else None,
                },
                "volume_correction_factor": float(rear_cfg.volume_correction_factor),
                "volume_error_pct": rear_cfg.volume_error_pct,
                "log_length_m": log_length_m,
                "volume": (
                    volume.model_dump(exclude={"per_log_cft", "per_log_diameter_cm"})
                    if volume
                    else None
                ),
            },
        )
        report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return report
