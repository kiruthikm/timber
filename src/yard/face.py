"""The outline of one cut face in a photo, and the shape inside it.

The outline comes from SAM, asked at a point on the face. It follows the wood as it is: oval, split or with a
flat side. No circle is fitted. ``size_of`` then measures the outline once it is in centimetres.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence

import cv2
import numpy as np

from src.yard.commercial import EndSize

Point = tuple[float, float]

MIN_SOLIDITY = 0.88  # outline area over the area of its convex hull; less: something hides part of the face
_MIN_CANDIDATE_SOLIDITY, _MIN_CANDIDATE_ASPECT = 0.80, 0.45
_SAME_CENTRE, _SAME_SIZE = 0.12, 0.10  # shares of the diameter
_ZOOM = 4  # enlargement of SAM's coarse mask round the piece looked at
_LEVEL = 1.0  # SAM answers how sure it is; the outline is also drawn a little stricter and looser
_POINTS_KEPT = 180
MAX_CHOICES = 6


@dataclass(frozen=True)
class Outline:
    """One closed outline, in photo pixels."""

    points: np.ndarray  # (N, 2)
    score: float = 1.0  # SAM's own estimate of how good its mask is
    wobble: float = 0.0  # how much the diameter changes between a strict and a loose edge, as a share

    @property
    def area(self) -> float:
        return float(cv2.contourArea(self.points.astype(np.float32)))

    @property
    def diameter(self) -> float:
        return 2.0 * math.sqrt(self.area / math.pi)

    @property
    def center(self) -> np.ndarray:
        m = cv2.moments(self.points.astype(np.float32))
        return np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]]) if m["m00"] else self.points.mean(axis=0)

    @property
    def solidity(self) -> float:
        hull = float(cv2.contourArea(cv2.convexHull(self.points.astype(np.float32))))
        return self.area / hull if hull > 0 else 0.0

    @property
    def aspect(self) -> float:
        _, axes, _ = cv2.fitEllipse(self.points.astype(np.float32).reshape(-1, 1, 2))
        return float(min(axes) / max(axes)) if max(axes) > 0 else 0.0

    @property
    def misfit(self) -> float:
        """Share of the area by which the outline differs from the nearest ellipse. A tail or a corner raises it."""
        points = self.points.astype(np.float32).reshape(-1, 1, 2)
        (x, y), axes, turn = cv2.fitEllipse(points)
        zoom = 160.0 / max(np.ptp(self.points[:, 0]), np.ptp(self.points[:, 1]), 1.0)
        origin = self.points.min(axis=0) - 40.0 / zoom
        own, ellipse = np.zeros((240, 240), np.uint8), np.zeros((240, 240), np.uint8)
        cv2.fillPoly(own, [np.round((self.points - origin) * zoom).astype(np.int32)], 1)
        middle = ((x - origin[0]) * zoom, (y - origin[1]) * zoom)
        if not all(math.isfinite(v) for v in (*middle, *axes)) or max(axes) * zoom > 1000:
            return 1.0
        cv2.ellipse(ellipse, (middle, (axes[0] * zoom, axes[1] * zoom), turn), 1, -1)
        return float((own != ellipse).sum()) / max(1, int(own.sum()))

    @property
    def worth(self) -> float:
        """How good the outline is by itself: SAM's own score, less for a soft edge and an odd shape."""
        return self.score - 2.0 * self.wobble - self.misfit

    def touches_edge(self, width: int, height: int) -> bool:
        margin = max(2.0, 0.004 * max(width, height))
        x, y = self.points[:, 0], self.points[:, 1]
        return bool(x.min() < margin or y.min() < margin or x.max() > width - margin or y.max() > height - margin)

    def moved(self, dx: float, dy: float) -> "Outline":
        return Outline(self.points + (dx, dy), self.score, self.wobble)


def outline_by_hand(points: Sequence[Sequence[float]]) -> Outline:
    """An outline a person drew by tapping round the edge, in order. The taps are joined by a smooth curve."""
    taps = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(taps) < 8:
        raise ValueError("Tap at least 8 points round the edge of the cut face.")
    ahead, behind = np.roll(taps, -1, axis=0), np.roll(taps, 1, axis=0)
    further = np.roll(taps, -2, axis=0)
    t = np.linspace(0.0, 1.0, 8, endpoint=False)[None, :, None]
    p0, p1, p2, p3 = (part[:, None, :] for part in (behind, taps, ahead, further))
    curve = 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2 + (3 * p1 - p0 - 3 * p2 + p3) * t**3)
    outline = Outline(curve.reshape(-1, 2))
    if outline.area < 100.0 or outline.solidity < 0.7:
        raise ValueError("The points do not go round a cut face. Tap them in order along its edge.")
    return outline


def _piece(logits: np.ndarray, cell: tuple[int, int], level: float) -> Optional[tuple[np.ndarray, float]]:
    """The edge of the piece of a coarse mask that holds ``cell``, and its area, in mask units."""
    inside = (logits > level).astype(np.uint8)
    height, width = inside.shape
    x, y = cell
    if not (0 <= x < width and 0 <= y < height) or not inside[y, x]:
        return None
    _, labels, stats, _ = cv2.connectedComponentsWithStats(inside, connectivity=4)
    left, top, w, h, area = stats[labels[y, x]]
    if area < 12 or area > 0.8 * inside.size:
        return None
    x0, y0, x1, y1 = max(0, left - 2), max(0, top - 2), min(width, left + w + 2), min(height, top + h + 2)
    own = np.where((labels[y0:y1, x0:x1] == labels[y, x]) | (inside[y0:y1, x0:x1] == 0), logits[y0:y1, x0:x1], level - 1.0)
    big = cv2.resize(own.astype(np.float32), None, fx=_ZOOM, fy=_ZOOM, interpolation=cv2.INTER_LINEAR)
    # A border of "outside" closes a piece that runs out of the mask.
    big = cv2.copyMakeBorder(big, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=float(level - 1.0))
    contours, _ = cv2.findContours((big > level).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea, default=None)
    if contour is None or len(contour) < 8:
        return None
    # Pixel i of the enlarged piece covers mask position (i + 0.5) / zoom; the border moved it by one.
    edge = (contour.reshape(-1, 2) - 1 + 0.5) / _ZOOM + (x0, y0)
    return edge, float(cv2.contourArea(contour)) / _ZOOM**2


def _thinned(points: np.ndarray) -> np.ndarray:
    """The outline with its steps smoothed out, in evenly spaced points."""
    count = len(points)
    if count > 3 * _POINTS_KEPT:
        window = max(3, count // _POINTS_KEPT) | 1
        kernel = np.ones(window) / window
        wrapped = np.concatenate([points[-window:], points, points[:window]])
        points = np.column_stack([np.convolve(wrapped[:, i], kernel, mode="same") for i in (0, 1)])[window:-window]
    return points[np.linspace(0, len(points), min(_POINTS_KEPT, len(points)), endpoint=False).astype(int)]


def ask_sam(detector: Any, image_bgr: np.ndarray, seeds: Sequence[Point]) -> list[Outline]:
    """Every outline SAM draws round the given points that could be a cut face. Empty without SAM."""
    ask = getattr(detector, "mask_logits_at_points", None)
    if ask is None or not len(seeds):
        return []
    found: list[Outline] = []
    for index, readings, scores, scale in ask(image_bgr, [(float(x), float(y)) for x, y in seeds], None):
        cell = (int(seeds[index][0] * scale), int(seeds[index][1] * scale))
        for logits, score in zip(readings, scores):
            middle = _piece(logits, cell, 0.0)
            if middle is None:
                continue
            edge, area = middle
            strict, loose = _piece(logits, cell, _LEVEL), _piece(logits, cell, -_LEVEL)
            wobble = 1.0
            if strict is not None and loose is not None:
                wobble = 0.5 * (math.sqrt(loose[1]) - math.sqrt(strict[1])) / math.sqrt(area)
            outline = Outline(_thinned(edge) / scale, float(score), abs(wobble))
            if len(outline.points) >= 8 and outline.solidity >= _MIN_CANDIDATE_SOLIDITY and outline.aspect >= _MIN_CANDIDATE_ASPECT:
                found.append(outline)
    return found


def _same(a: Outline, b: Outline) -> bool:
    size = max(a.diameter, b.diameter)
    return bool(np.linalg.norm(a.center - b.center) < _SAME_CENTRE * size and abs(a.diameter - b.diameter) < _SAME_SIZE * size)


def distinct(outlines: Sequence[Outline]) -> list[tuple[Outline, int]]:
    """The different outlines, each with how many points drew it, best first."""
    kept: list[tuple[Outline, int]] = []
    for outline in sorted(outlines, key=lambda o: o.worth, reverse=True):
        for position, (known, votes) in enumerate(kept):
            if _same(known, outline):
                kept[position] = (known, votes + 1)
                break
        else:
            kept.append((outline, 1))
    return kept


def redraw_close(detector: Any, image_bgr: np.ndarray, rough: Outline) -> Outline:
    """The same outline drawn again on a close crop, where SAM sees four times as much of the edge."""
    height, width = image_bgr.shape[:2]
    (cx, cy), reach = rough.center, 0.5 * max(np.ptp(rough.points[:, 0]), np.ptp(rough.points[:, 1])) * 1.3
    x0, y0 = max(0, int(cx - reach)), max(0, int(cy - reach))
    x1, y1 = min(width, int(cx + reach) + 1), min(height, int(cy + reach) + 1)
    if x1 - x0 < 32 or y1 - y0 < 32:
        return rough
    step = 0.2 * rough.diameter
    seeds = [(cx - x0 + dx * step, cy - y0 + dy * step) for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))]
    close = [o.moved(x0, y0) for o in ask_sam(detector, image_bgr[y0:y1, x0:x1], seeds)]
    alike = [o for o in close if _same(rough, o)]
    return max(alike, key=lambda o: o.worth, default=rough)


def size_of(points_cm: np.ndarray) -> EndSize:
    """The diameters of an outline given in centimetres."""
    shape = np.asarray(points_cm, dtype=np.float32).reshape(-1, 1, 2)
    hull = cv2.convexHull(shape).reshape(-1, 2).astype(np.float64)
    if len(hull) < 3:
        raise ValueError("The outline has no area.")
    edges = np.roll(hull, -1, axis=0) - hull
    lengths = np.linalg.norm(edges, axis=1)
    normals = np.column_stack([-edges[:, 1], edges[:, 0]])[lengths > 1e-9] / lengths[lengths > 1e-9][:, None]
    across = normals @ hull.T
    apart = hull[:, None, :] - hull[None, :, :]
    area = float(cv2.contourArea(shape))
    return EndSize(
        area_cm=2.0 * math.sqrt(area / math.pi),
        tape_cm=float(lengths.sum()) / math.pi,
        narrowest_cm=float((across.max(axis=1) - across.min(axis=1)).min()),
        widest_cm=float(np.sqrt((apart**2).sum(axis=2)).max()),
        face_cm2=area,
    )
