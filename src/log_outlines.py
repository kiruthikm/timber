"""Find log ends in a rear photo from SAM outlines instead of perfect circles.

The circle finders in ``src.rear_audit`` need a clean round rim, which a weathered, oval or half
hidden log end does not have. SAM outlines whatever is under a point, so the stack is covered with a
grid of points and the outlines are sorted out here: a log end is a filled-in, roughly oval outline of
about the same size as its neighbours, that several points agree on, and brighter than the gap round it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Optional, Sequence

import cv2
import numpy as np

Box = tuple[float, float, float, float]

# Shape of one outline. Moving any of these by about a tenth changed the count of the three
# hand-checked photos of one truck by 0-3 logs, so none is finely tuned.
_MIN_SOLIDITY = 0.90  # outline area over the area of its convex hull
_MIN_ASPECT = 0.60  # short over long axis: an end face seen at an angle is an oval
_MAX_ELLIPSE_MISFIT = 0.12  # outline area against the area of the fitted ellipse
_SIZE_OF_PHOTO = (0.02, 0.25)  # diameter as a share of the photo's short side
# Which outlines are the same log, and how many points must have found it.
_SAME_SHIFT = 0.12  # of the diameter
_SAME_SIZE = 0.12
_MIN_AGREEMENT = 0.40  # points that found the outline, over the grid points that fall inside it
# The outlines kept together must look like one load.
_SIZE_BAND = (0.55, 1.80)  # diameter as a share of the load's typical diameter
# How far from a point inside it a log end that fits the band can reach: the long axis of the flattest oval.
OUTLINE_REACH = _SIZE_BAND[1] / math.sqrt(_MIN_ASPECT)  # of the typical diameter
_MAX_OVERLAP = 0.30  # share of the smaller disc that may lie inside another
_LINK_GAP = 0.25  # of the typical diameter: outlines this close belong to the same stack
# A gap between logs can be round too, but it is darker than the logs round it. It is compared with them
# and not with the whole load, because half a load can lie in shade. On four end-on photos and seven spoiled
# copies of each, real logs had at least 0.72 of the brightness of their darkest neighbour. Limits from 0.58
# to 0.67 found the same logs; a weathered log alone among light ones can reach 0.65, so keep it under that.
_GAP_TO_DARKEST = 0.62  # of the darkest neighbour's brightness
_GAP_TO_MEDIAN = 0.58  # of the neighbours' median brightness
_GAP_BELOW_ALL = 0.80  # then also of the darkest one's: a log at the edge of shade is as dark as its shaded neighbour
_GAP_NEIGHBOURS = 0.5  # of the typical diameter: how near the logs to compare with are
# Background beside the stack, or the side of a log, can be outlined too. Such a mark hangs off the stack
# by one or two neighbours and is an odd colour for the load; either sign alone also fits real logs. The
# colour is judged by the largest of its three Lab differences from the load's median, in units of the
# load's own spread. On four end-on photos of two trucks and four altered copies of each, loosely held real
# logs reached 1.4 (one neighbour) and 1.6 (two), and false marks started at 1.8 and 2.9. Few cases, so
# recheck on new trucks.
_LOOSE_OPEN_DEG = 290.0  # no neighbour within this wide an angle
_ODD_COLOUR_ONE_NEIGHBOUR = 1.6
_ODD_COLOUR_TWO_NEIGHBOURS = 2.2

# Where to look: the detector's faint boxes. Each is weak evidence, a crowd of same-sized ones is not.
# (On three rear photos the crowd held every log; a side view and a drawn stack had no crowd at all.)
_REGION_MIN_BOXES = 8
_REGION_LINK = 1.0  # of the typical box size, between box edges
_REGION_PAD = 1.5  # of the typical box size, added round the crowd
_EDGE_NEAR = 0.5  # of the typical size: a log this close to the edge of the search area may have neighbours beyond
_EDGE_GROW = 2.0  # of the typical size: how far the search area then moves outwards
MAX_GROWTHS = 3
_POINTS_PER_LOG = 2.5  # grid points across one typical log
_MAX_POINTS = 700  # bounds the time: about 70 points a second on a laptop CPU. 450 lost a log on an original photo.

# A log with something in front of it is a disc with a bite out of it, too ragged for the shape limits above.
# It counts when most of its rim lies on one circle, nearly nothing sticks out of that circle, and it touches
# the stack. On five end-on photos and one shaded copy the three such logs had 0.69-0.78 of the rim and 0.04 or less
# outside; nothing false that touched the stack had more than 0.64 of the rim.
# Few cases, so recheck on new trucks.
_BITTEN_MIN_RIM = 0.66  # share of the directions from the centre in which the rim lies on the circle
_BITTEN_MAX_OUTSIDE = 0.07  # share of the outline's area outside the circle
_BITTEN_MIN_FILLED = 0.65  # share of the circle the outline covers
_BITTEN_MIN_SCORE = 0.90  # SAM must be sure of it
_ON_CIRCLE = 0.06  # of the radius

MIN_OUTLINES = 8  # fewer say too little about what a log of this load looks like

# One stack is counted. The ends of a stack standing nearer to the camera are larger, so they are left out as
# "not this load", and nobody would know. On four photos with a second stack in front 9 or more such ends were
# left out; on eleven photos of one stack it was 2 at most (bark, or a log lying in front). All four were taken
# of one truck, so recheck on new trucks.
_NEARER_SIZE = (1.40, 3.50)  # of the counted logs' median diameter
_NEARER_MIN_AGREEMENT = 0.60
_NEARER_MIN_SCORE = 0.94
MIN_NEARER_ENDS = 5  # fewer are not called a stack


@dataclass(frozen=True)
class LogOutline:
    """One outline as the disc with its centre and area, in photo pixels."""

    center_xy: tuple[float, float]
    diameter_px: float
    solidity: float
    aspect: float
    score: float = 1.0  # SAM's own estimate of how good the mask is
    agreement: float = 1.0


def _typical(sizes: np.ndarray, weights: np.ndarray) -> float:
    """The size most of the (weighted) sizes crowd around; unlike a median, stray sizes do not move it."""
    logs = np.log(sizes)
    crowd = [(weights * np.exp(-(((logs - value) / 0.18) ** 2))).sum() for value in logs]
    return float(sizes[int(np.argmax(crowd))])


def _largest_group(xy: np.ndarray, sizes: np.ndarray, reach: float) -> np.ndarray:
    """Mask of the biggest set of discs that are linked by gaps of at most ``reach``."""
    count = len(xy)
    gaps = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    linked = gaps - 0.5 * (sizes[:, None] + sizes[None, :]) <= reach
    best = np.zeros(count, dtype=bool)
    left = np.ones(count, dtype=bool)
    while left.any():
        group = np.zeros(count, dtype=bool)
        group[int(np.argmax(left))] = True
        while True:
            grown = group | linked[group].any(axis=0)
            if (grown == group).all():
                break
            group = grown
        left &= ~group
        if group.sum() > best.sum():
            best = group
    return best


def _inner_mean(image: np.ndarray, outline: LogOutline) -> np.ndarray:
    """Mean of each channel over the inner 80% of the outline's disc."""
    height, width = image.shape[:2]
    (cx, cy), reach = outline.center_xy, 0.4 * outline.diameter_px
    x0, x1 = max(0, int(cx - reach)), min(width, int(cx + reach) + 2)
    y0, y1 = max(0, int(cy - reach)), min(height, int(cy + reach) + 2)
    gy, gx = np.ogrid[y0:y1, x0:x1]
    inner = image[y0:y1, x0:x1][(gx - cx) ** 2 + (gy - cy) ** 2 <= reach * reach]
    channels = 1 if image.ndim == 2 else image.shape[2]
    return inner.reshape(-1, channels).mean(axis=0) if inner.size else np.zeros(channels)


def _neighbours_and_open_angle(index: int, outlines: Sequence[LogOutline], reach: float) -> tuple[int, float]:
    """How many outlines lie within ``reach`` of one, and the widest angle (degrees) without any."""
    (cx, cy), radius = outlines[index].center_xy, 0.5 * outlines[index].diameter_px
    directions = sorted(
        math.atan2(o.center_xy[1] - cy, o.center_xy[0] - cx)
        for i, o in enumerate(outlines)
        if i != index
        and math.hypot(o.center_xy[0] - cx, o.center_xy[1] - cy) - radius - 0.5 * o.diameter_px <= reach
    )
    if len(directions) < 2:
        return len(directions), 360.0
    gaps = [b - a for a, b in zip(directions, directions[1:])]
    gaps.append(directions[0] + 2.0 * math.pi - directions[-1])
    return len(directions), math.degrees(max(gaps))


def drop_loose_oddities(outlines: Sequence[LogOutline], image_bgr: np.ndarray) -> list[LogOutline]:
    """Take out marks that barely hang on to the stack and do not have its colour: background, log sides."""
    if len(outlines) < MIN_OUTLINES:
        return list(outlines)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    colours = np.array([_inner_mean(lab, outline) for outline in outlines])
    typical = np.median(colours, axis=0)
    # 1.48 x the median deviation is a standard deviation; one grey level more keeps an even load from being strict.
    spread = 1.48 * np.median(np.abs(colours - typical), axis=0) + 1.0
    oddness = (np.abs(colours - typical) / spread).max(axis=1)
    reach = _LINK_GAP * float(np.median([o.diameter_px for o in outlines]))
    kept = []
    for index, outline in enumerate(outlines):
        count, open_deg = _neighbours_and_open_angle(index, outlines, reach)
        limit = _ODD_COLOUR_ONE_NEIGHBOUR if count < 2 else _ODD_COLOUR_TWO_NEIGHBOURS
        if open_deg < _LOOSE_OPEN_DEG or oddness[index] < limit:
            kept.append(outline)
    return kept


def drop_dark_gaps(outlines: Sequence[LogOutline], gray: np.ndarray) -> list[LogOutline]:
    """Take out the outlines far darker than the ones beside them: holes between logs, not log ends.

    The clearest gap goes first and the rest are judged again without it, so a gap does not excuse the one
    beside it. Two about equally dark ones side by side stay: they look just like two logs in shade.
    """
    if not outlines:
        return []
    levels = np.array([float(_inner_mean(gray, outline)[0]) for outline in outlines])
    xy, sizes = np.array([o.center_xy for o in outlines]), np.array([o.diameter_px for o in outlines])
    apart = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    near = apart - 0.5 * (sizes[:, None] + sizes[None, :]) <= _GAP_NEIGHBOURS * float(np.median(sizes))
    np.fill_diagonal(near, False)
    kept = np.ones(len(outlines), dtype=bool)
    while True:
        # Under 1.0: darker than the neighbours allow.
        light = np.full(len(outlines), np.inf)
        for index in np.flatnonzero(kept):
            beside = levels[near[index] & kept]
            if len(beside):
                least, middle = float(beside.min()), float(np.median(beside))
                floor = max(_GAP_TO_DARKEST * least, min(_GAP_TO_MEDIAN * middle, _GAP_BELOW_ALL * least))
                light[index] = levels[index] / max(floor, 1e-6)
        darkest = int(np.argmin(light))
        if light[darkest] >= 1.0:
            return [outline for outline, keep in zip(outlines, kept) if keep]
        kept[darkest] = False


def with_local_contrast(image_bgr: np.ndarray) -> np.ndarray:
    """A copy with the light and dark of each part of the photo pulled apart, which cuts through haze."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def stack_region(boxes_xyxy: np.ndarray, image_shape: tuple[int, int]) -> Optional[tuple[Box, float]]:
    """The part of the photo that holds the stack and the typical log size there, from faint boxes."""
    height, width = image_shape
    boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    wide, high = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    size = np.sqrt(np.maximum(wide * high, 1e-6))
    short = min(height, width)
    usable = (
        (np.minimum(wide, high) >= _MIN_ASPECT * np.maximum(wide, high))
        & (size >= _SIZE_OF_PHOTO[0] * short)
        & (size <= _SIZE_OF_PHOTO[1] * short)
    )
    boxes, size = boxes[usable], size[usable]
    if len(boxes) < _REGION_MIN_BOXES:
        return None
    typical = _typical(size, np.ones(len(size)))
    alike = (size >= _SIZE_BAND[0] * typical) & (size <= _SIZE_BAND[1] * typical)
    boxes, size = boxes[alike], size[alike]
    centres = 0.5 * (boxes[:, :2] + boxes[:, 2:])
    group = _largest_group(centres, size, _REGION_LINK * typical)
    if group.sum() < _REGION_MIN_BOXES:
        return None
    pad = _REGION_PAD * typical
    left, top = boxes[group, :2].min(axis=0) - pad
    right, bottom = boxes[group, 2:].max(axis=0) + pad
    return (max(0.0, left), max(0.0, top), min(float(width), right), min(float(height), bottom)), typical


def grid_points(region: Box, typical: float) -> tuple[list[tuple[float, float]], float]:
    """Evenly spaced points over ``region`` and their spacing, a few to each log."""
    left, top, right, bottom = region
    area = max(1.0, (right - left) * (bottom - top))
    step = max(typical / _POINTS_PER_LOG, math.sqrt(area / _MAX_POINTS))
    xs = np.arange(left + 0.5 * step, right, step)
    ys = np.arange(top + 0.5 * step, bottom, step)
    return [(float(x), float(y)) for y in ys for x in xs], float(step)


def grown_region(region: Box, limits: Box, logs: Sequence[LogOutline], typical: float) -> Box:
    """``region`` moved outwards on each side where a log lies right at it, within ``limits``.

    The faint boxes can miss whole rows of a stack (the lower two of a shrunken photo), so a stack that
    runs up to the edge of the search area probably goes on beyond it.
    """
    near, by = _EDGE_NEAR * typical, _EDGE_GROW * typical
    left, top, right, bottom = region
    if any(o.center_xy[0] - 0.5 * o.diameter_px < left + near for o in logs):
        left = max(limits[0], left - by)
    if any(o.center_xy[1] - 0.5 * o.diameter_px < top + near for o in logs):
        top = max(limits[1], top - by)
    if any(o.center_xy[0] + 0.5 * o.diameter_px > right - near for o in logs):
        right = min(limits[2], right + by)
    if any(o.center_xy[1] + 0.5 * o.diameter_px > bottom - near for o in logs):
        bottom = min(limits[3], bottom + by)
    return left, top, right, bottom


def moved(outline: LogOutline, dx: float, dy: float) -> LogOutline:
    """The same outline shifted, e.g. from a crop to its place in the photo."""
    return replace(outline, center_xy=(outline.center_xy[0] + dx, outline.center_xy[1] + dy))


def outline_from_mask(
    logits: np.ndarray,
    point_xy: tuple[float, float],
    scale: float,
    score: float = 1.0,
    refused: Optional[list[tuple[np.ndarray, float]]] = None,
) -> Optional[LogOutline]:
    """The piece of a small mask that holds ``point_xy`` (photo pixels), when it is shaped like a log end.

    ``logits`` is SAM's coarse mask, positive inside. It is enlarged only round the piece, which keeps
    the rim smooth without building a photo-sized mask for every point. ``scale`` is mask size / photo size.
    The rim (photo pixels) and score of a piece with the wrong shape are added to ``refused``, for ``bitten_logs``.
    """
    inside = (logits > 0).astype(np.uint8)
    height, width = inside.shape
    px, py = int(point_xy[0] * scale), int(point_xy[1] * scale)
    if not (0 <= px < width and 0 <= py < height) or not inside[py, px]:
        return None
    _, labels, stats, _ = cv2.connectedComponentsWithStats(inside, connectivity=4)
    x, y, w, h, area = stats[labels[py, px]]
    if area < 12 or area > 0.2 * inside.size:
        return None
    x0, y0, x1, y1 = max(0, x - 2), max(0, y - 2), min(width, x + w + 2), min(height, y + h + 2)
    zoom = 4
    big = cv2.resize(logits[y0:y1, x0:x1].astype(np.float32), None, fx=zoom, fy=zoom, interpolation=cv2.INTER_LINEAR)
    contours, _ = cv2.findContours((big > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea, default=None)
    if contour is None or len(contour) < 8:
        return None
    filled, hull = cv2.contourArea(contour), cv2.contourArea(cv2.convexHull(contour))
    _, axes, _ = cv2.fitEllipse(contour)
    if min(axes) <= 1.0 or hull <= 0.0:
        return None
    solidity, aspect = filled / hull, min(axes) / max(axes)
    misfit = abs(filled / (0.25 * math.pi * axes[0] * axes[1]) - 1.0)
    if solidity < _MIN_SOLIDITY or aspect < _MIN_ASPECT or misfit > _MAX_ELLIPSE_MISFIT:
        if refused is not None:
            refused.append((((contour.reshape(-1, 2) + 0.5) / zoom + (x0, y0)) / scale, float(score)))
        return None
    moments = cv2.moments(contour)
    # Pixel i of the enlarged piece covers mask position (i + 0.5) / zoom.
    cx = x0 + (moments["m10"] / moments["m00"] + 0.5) / zoom
    cy = y0 + (moments["m01"] / moments["m00"] + 0.5) / zoom
    diameter = 2.0 * math.sqrt(filled / math.pi) / zoom
    return LogOutline((cx / scale, cy / scale), diameter / scale, float(solidity), float(aspect), float(score))


def _share_of_smaller(a: LogOutline, b: LogOutline) -> float:
    """Share (0-1) of the smaller disc's area that lies inside the other."""
    r, big = sorted((0.5 * a.diameter_px, 0.5 * b.diameter_px))
    d = math.hypot(a.center_xy[0] - b.center_xy[0], a.center_xy[1] - b.center_xy[1])
    if d >= r + big:
        return 0.0
    if d <= big - r:
        return 1.0
    part = r * r * math.acos((d * d + r * r - big * big) / (2 * d * r))
    part += big * big * math.acos((d * d + big * big - r * r) / (2 * d * big))
    part -= 0.5 * math.sqrt(max(0.0, (-d + r + big) * (d + r - big) * (d - r + big) * (d + r + big)))
    return part / (math.pi * r * r)


def merge_outlines(outlines: Sequence[LogOutline], step: float) -> list[LogOutline]:
    """One outline for each thing found, with the share of the points inside it that agree on it."""
    if not outlines:
        return []
    table = np.array([[*o.center_xy, o.diameter_px, o.solidity, o.aspect, o.score] for o in outlines])
    left = np.ones(len(table), dtype=bool)
    merged: list[LogOutline] = []
    for index in np.argsort(-table[:, 3] * table[:, 5], kind="stable"):
        if not left[index]:
            continue
        x, y, size = table[index, :3]
        same = (
            left
            & (np.hypot(table[:, 0] - x, table[:, 1] - y) < _SAME_SHIFT * size)
            & (np.abs(table[:, 2] / size - 1.0) < _SAME_SIZE)
        )
        left &= ~same
        cx, cy, diameter, solidity, aspect, score = np.median(table[same], axis=0)
        expected = max(1.0, math.pi * (0.5 * size / step) ** 2)
        merged.append(
            LogOutline((cx, cy), diameter, solidity, aspect, score, min(1.0, float(same.sum()) / expected))
        )
    return merged


def select_log_ends(merged: Sequence[LogOutline], short_side: float) -> list[LogOutline]:
    """The outlines that together look like the ends of one stack of logs; empty when there is no such stack."""
    low, high = _SIZE_OF_PHOTO
    found = [
        o for o in merged
        if o.agreement >= _MIN_AGREEMENT and low * short_side <= o.diameter_px <= high * short_side
    ]
    if len(found) < MIN_OUTLINES:
        return []
    typical = _typical(np.array([o.diameter_px for o in found]), np.array([o.agreement for o in found]))

    def worth(o: LogOutline) -> float:
        off_size = math.log(o.diameter_px / typical) / 0.6
        return o.agreement * o.solidity * o.aspect**0.3 * o.score * math.exp(-off_size * off_size)

    kept: list[LogOutline] = []
    for outline in sorted(found, key=worth, reverse=True):
        if not _SIZE_BAND[0] * typical <= outline.diameter_px <= _SIZE_BAND[1] * typical:
            continue
        if all(_share_of_smaller(outline, other) < _MAX_OVERLAP for other in kept):
            kept.append(outline)
    group = _largest_group(
        np.array([o.center_xy for o in kept]), np.array([o.diameter_px for o in kept]), _LINK_GAP * typical
    )
    kept = [o for o, together in zip(kept, group) if together]
    return kept if len(kept) >= MIN_OUTLINES else []


def nearer_ends(merged: Sequence[LogOutline], logs: Sequence[LogOutline]) -> list[LogOutline]:
    """Clear log ends beside the counted ``logs`` that are too large for them: a stack nearer to the camera."""
    if not logs:
        return []
    typical = float(np.median([o.diameter_px for o in logs]))
    clear = [
        o for o in merged
        if _NEARER_SIZE[0] * typical <= o.diameter_px <= _NEARER_SIZE[1] * typical
        and o.agreement >= _NEARER_MIN_AGREEMENT
        and o.score >= _NEARER_MIN_SCORE
    ]
    found: list[LogOutline] = []
    for outline in sorted(clear, key=lambda o: o.agreement * o.solidity * o.score, reverse=True):
        if all(_share_of_smaller(outline, other) < _MAX_OVERLAP for other in [*logs, *found]):
            found.append(outline)
    return found


def _circle_through_most(rim: np.ndarray) -> Optional[tuple[np.ndarray, float, float]]:
    """Centre, radius and rim share of the circle that explains the most of a rim, bites and all."""
    count, best = len(rim), None
    for start in range(0, count, max(1, count // 24)):
        for apart in (0.2, 0.3):  # three points this share of the rim apart, all on the unbitten part for some start
            on = np.array([start, start + int(apart * count), start + int(2 * apart * count)]) % count
            for _ in range(5):
                points = rim[on]
                # (x - a)^2 + (y - b)^2 = r^2 is linear in a, b and r^2 - a^2 - b^2.
                (a, b, c), _, rank, _ = np.linalg.lstsq(
                    np.column_stack([2.0 * points, np.ones(len(points))]), (points**2).sum(axis=1), rcond=None
                )
                square = c + a * a + b * b
                if rank < 3 or square <= 0.0:
                    break
                away = rim - (a, b)
                radius = math.sqrt(square)
                on = np.flatnonzero(np.abs(np.hypot(away[:, 0], away[:, 1]) - radius) < _ON_CIRCLE * radius)
                if len(on) < 8:
                    break
            else:
                angles = np.degrees(np.arctan2(away[on, 1], away[on, 0])) % 360.0
                share = len(np.unique((angles // 10.0).astype(int))) / 36.0
                if best is None or share > best[2]:
                    best = np.array([a, b]), radius, share
    return best


def _bitten_disc(rim: np.ndarray, score: float) -> Optional[LogOutline]:
    """The whole log end behind a rim with a bite out of it, sized by its circle and not by what is left of it."""
    circle = _circle_through_most(rim)
    if circle is None or circle[2] < _BITTEN_MIN_RIM:
        return None
    centre, radius, share = circle
    zoom = 40.0 / radius
    shape = np.round((rim - centre) * zoom + 100.0).astype(np.int32)
    piece, disc = np.zeros((200, 200), np.uint8), np.zeros((200, 200), np.uint8)
    cv2.drawContours(piece, [shape.reshape(-1, 1, 2)], -1, 1, -1)
    cv2.circle(disc, (100, 100), int(round(40 * (1.0 + _ON_CIRCLE))), 1, -1)
    area, within = float(piece.sum()), float((piece & disc).sum())
    if area <= 0.0 or 1.0 - within / area > _BITTEN_MAX_OUTSIDE or within / (math.pi * 1600.0) < _BITTEN_MIN_FILLED:
        return None
    return LogOutline((float(centre[0]), float(centre[1])), 2.0 * radius, share, 1.0, score)


def bitten_logs(
    refused: Sequence[tuple[np.ndarray, float]], logs: Sequence[LogOutline], gray: np.ndarray, step: float
) -> list[LogOutline]:
    """Logs of the stack partly hidden by something in front, from the rims refused for their shape.

    They only come on top of ``logs``: each must touch one of them, be of the load's size, and lie on none.
    """
    if len(logs) < MIN_OUTLINES:
        return []
    typical = float(np.median([o.diameter_px for o in logs]))

    def fits(disc: LogOutline, slack: float = 0.0) -> bool:
        touches = any(
            math.dist(disc.center_xy, o.center_xy) - 0.5 * (disc.diameter_px + o.diameter_px)
            <= (_LINK_GAP + slack) * typical
            for o in logs
        )
        return (
            _SIZE_BAND[0] * typical <= disc.diameter_px * (1.0 + slack)
            and disc.diameter_px <= _SIZE_BAND[1] * typical * (1.0 + slack)
            and touches
            and all(_share_of_smaller(disc, o) < _MAX_OVERLAP + slack for o in logs)
        )

    discs = []
    for rim, score in refused:
        if score < _BITTEN_MIN_SCORE:
            continue
        # The circle round it all is quick to find and close enough to skip what cannot fit.
        centre, radius = cv2.minEnclosingCircle(rim.astype(np.float32))
        if fits(LogOutline(centre, 2.0 * radius, 1.0, 1.0), slack=0.25):
            disc = _bitten_disc(rim, score)
            if disc is not None and fits(disc):
                discs.append(disc)
    found: list[LogOutline] = []
    for disc in sorted(merge_outlines(discs, step), key=lambda o: o.solidity * o.score, reverse=True):
        if disc.agreement >= _MIN_AGREEMENT and all(_share_of_smaller(disc, o) < _MAX_OVERLAP for o in found):
            found.append(disc)
    lit = {id(o) for o in drop_dark_gaps([*logs, *found], gray)}
    return [o for o in found if id(o) in lit]
