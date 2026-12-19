"""Find which logs of a rear photo were already in the previous photo of the same stack.

After each set of loading a phone photo is taken, and each photo after the first also shows the
logs of the sets before it. Subtracting the counts says how many logs are new, but not which, so
a log missed in one photo and a log added in the next cancel out. Matching the logs of two photos
one by one fixes that: a log of the first photo that is found in the second is *matched*, a log of
the second photo with no partner is *new*, and a log of the first photo with no partner is *lost*
(missed or hidden in the second photo, or removed).

The two photos are taken from slightly different places, so the second is first lined up with the
first. Several ways of lining them up are tried and the one that explains the most logs wins:

* ``identity`` - the camera did not move,
* ``board`` - the printed reference board is in both photos, so its corners give the shift,
* ``features`` - SIFT keypoints on the log faces, with a robust homography,
* ``pattern`` - the arrangement of the log centres alone (no image needed), as a similarity.

Logs are then paired by position and size, nearest first, one to one.
"""

from __future__ import annotations

import math
from typing import Literal, Optional, Sequence

import cv2
import numpy as np
from pydantic import BaseModel, Field

from src.reference_board import MarkerReading, detect_markers

Circle = tuple[float, float, float]  # centre x, centre y, diameter, in photo pixels

# A log of one photo matches a log of the other when, after lining the photos up, their centres
# are within this share of the larger diameter and their sizes are alike. Neighbouring logs are
# about one diameter apart, so a gate this tight cannot pair a log with its neighbour.
MATCH_RADIUS = 0.5
SIZE_RATIO = (0.55, 1.8)
# The match is trusted when this share of the first photo's logs are found again and they sit
# this close (share of a diameter) once the photos are lined up.
CONFIDENT_FOUND_SHARE = 0.6
CONFIDENT_MAX_OFFSET = 0.2
MIN_CONFIDENT_FOUND = 3

_FEATURE_SIDE = 1600  # longest side the photos are shrunk to before looking for keypoints
_MIN_FEATURE_INLIERS = 15

Method = Literal["none", "identity", "board", "features", "pattern"]


class PhotoMatch(BaseModel):
    """Which logs of photo B were already in photo A."""

    method: Method
    confident: bool
    matched: int
    new: int
    lost: int
    pairs: list[tuple[int, int]] = Field(default_factory=list)  # (index in A, index in B)
    new_indices: list[int] = Field(default_factory=list)  # logs of B with no partner in A
    lost_indices: list[int] = Field(default_factory=list)  # logs of A with no partner in B
    median_offset: Optional[float] = None  # centre distance of the pairs, as a share of a diameter
    # Where the lost logs of A would sit in photo B, so a person can look there (x, y, diameter).
    lost_positions: list[Circle] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def _as_array(circles: Sequence[Circle]) -> np.ndarray:
    return np.asarray(circles, dtype=np.float64).reshape(-1, 3)


def _map_circles(circles: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Circles of photo A as they would sit in photo B under ``matrix`` (centre and diameter)."""
    if len(circles) == 0:
        return circles.copy()
    centres = circles[:, :2]
    radius = circles[:, 2] / 2.0
    offsets = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    pts = np.concatenate([centres[:, None, :] + radius[:, None, None] * offsets[None], centres[:, None, :]], axis=1)
    mapped = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), matrix).reshape(len(circles), 5, 2)
    horizontal = np.linalg.norm(mapped[:, 0] - mapped[:, 1], axis=1)
    vertical = np.linalg.norm(mapped[:, 2] - mapped[:, 3], axis=1)
    return np.column_stack([mapped[:, 4], 0.5 * (horizontal + vertical)])


def _pair_up(mapped_a: np.ndarray, b: np.ndarray) -> list[tuple[int, int, float]]:
    """One-to-one pairs ``(index in A, index in B, offset)``, nearest first, within the gates.

    ``offset`` is the centre distance as a share of the larger diameter.
    """
    if len(mapped_a) == 0 or len(b) == 0:
        return []
    delta = mapped_a[:, None, :2] - b[None, :, :2]
    distance = np.hypot(delta[..., 0], delta[..., 1])
    larger = np.maximum(mapped_a[:, None, 2], b[None, :, 2])
    offset = distance / np.maximum(larger, 1e-6)
    ratio = b[None, :, 2] / np.maximum(mapped_a[:, None, 2], 1e-6)
    ok = (offset <= MATCH_RADIUS) & (ratio >= SIZE_RATIO[0]) & (ratio <= SIZE_RATIO[1])
    candidates = sorted(zip(*np.nonzero(ok)), key=lambda ij: offset[ij])
    used_a: set[int] = set()
    used_b: set[int] = set()
    pairs: list[tuple[int, int, float]] = []
    for i, j in candidates:
        if i in used_a or j in used_b:
            continue
        used_a.add(int(i))
        used_b.add(int(j))
        pairs.append((int(i), int(j), float(offset[i, j])))
    return pairs


def _pattern_candidates(a: np.ndarray, b: np.ndarray, neighbours: int = 3) -> list[np.ndarray]:
    """Similarity transforms A -> B suggested by pairs of neighbouring log centres.

    Each pair of nearby logs in A is tried against each pair of nearby logs in B; a pair that is
    the same two logs in both photos gives the shift, turn and scale between them.
    """

    def near_pairs(points: np.ndarray, both_ways: bool) -> list[tuple[int, int]]:
        pairs: list[tuple[int, int]] = []
        for i in range(len(points)):
            d = np.hypot(*(points[:, :2] - points[i, :2]).T)
            d[i] = np.inf
            for j in np.argsort(d)[:neighbours]:
                pairs.append((i, int(j)))
                if both_ways:
                    pairs.append((int(j), i))
        return pairs

    pairs_a = near_pairs(a, False)
    pairs_b = near_pairs(b, True)
    matrices: list[tuple[int, np.ndarray]] = []
    for i, j in pairs_a:
        va = a[j, :2] - a[i, :2]
        la = float(np.hypot(*va))
        if la < 1e-6:
            continue
        for k, l in pairs_b:
            vb = b[l, :2] - b[k, :2]
            lb = float(np.hypot(*vb))
            scale = lb / la
            if not 0.5 <= scale <= 2.0:
                continue
            # The two logs must also be about the size the scale says they should be.
            size_scale = (b[k, 2] + b[l, 2]) / max(a[i, 2] + a[j, 2], 1e-6)
            if abs(size_scale / scale - 1.0) > 0.3:
                continue
            angle = math.atan2(vb[1], vb[0]) - math.atan2(va[1], va[0])
            if abs((angle + math.pi) % (2 * math.pi) - math.pi) > math.radians(35):
                continue  # phone photos are taken upright
            c, s = math.cos(angle) * scale, math.sin(angle) * scale
            rotation = np.array([[c, -s], [s, c]])
            shift = b[k, :2] - rotation @ a[i, :2]
            matrix = np.eye(3)
            matrix[:2, :2] = rotation
            matrix[:2, 2] = shift
            mapped = a[:, :2] @ rotation.T + shift
            near = np.min(np.hypot(mapped[:, None, 0] - b[None, :, 0], mapped[:, None, 1] - b[None, :, 1]), axis=1)
            score = int(np.sum(near < 0.3 * float(np.median(b[:, 2]))))
            matrices.append((score, matrix))
    matrices.sort(key=lambda item: item[0], reverse=True)
    return [matrix for _, matrix in matrices[:5]]


def _refine(a: np.ndarray, b: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Re-fit the shift from the logs that already pair up, to follow tilt and perspective."""
    for _ in range(2):
        pairs = _pair_up(_map_circles(a, matrix), b)
        if len(pairs) < 8:
            break
        src = np.float32([a[i, :2] for i, _, _ in pairs]).reshape(-1, 1, 2)
        dst = np.float32([b[j, :2] for _, j, _ in pairs]).reshape(-1, 1, 2)
        fitted, _ = cv2.findHomography(src, dst, cv2.RANSAC, 0.15 * float(np.median(b[:, 2])))
        if fitted is None or not np.all(np.isfinite(fitted)):
            break
        if len(_pair_up(_map_circles(a, fitted), b)) < len(pairs):
            break  # the re-fit explained fewer logs: keep what worked
        matrix = fitted
    return matrix


def _stack_mask(shape: tuple[int, int], circles: np.ndarray, scale: float) -> np.ndarray:
    """A mask that keeps only the log faces, so keypoints on walls and sky are ignored."""
    mask = np.zeros(shape, dtype=np.uint8)
    for x, y, d in circles:
        cv2.circle(mask, (int(round(x * scale)), int(round(y * scale))), int(round(0.6 * d * scale)), 255, -1)
    return mask


def _feature_homography(
    image_a: np.ndarray, a: np.ndarray, image_b: np.ndarray, b: np.ndarray
) -> Optional[np.ndarray]:
    """Homography A -> B (full-resolution pixels) from SIFT keypoints on the log faces."""

    def prepare(image: np.ndarray, circles: np.ndarray):
        scale = min(1.0, _FEATURE_SIDE / max(image.shape[:2]))
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if scale < 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        sift = cv2.SIFT_create(nfeatures=4000)
        keypoints, descriptors = sift.detectAndCompute(gray, _stack_mask(gray.shape[:2], circles, scale))
        return scale, keypoints, descriptors

    scale_a, kp_a, des_a = prepare(image_a, a)
    scale_b, kp_b, des_b = prepare(image_b, b)
    if des_a is None or des_b is None or len(kp_a) < _MIN_FEATURE_INLIERS or len(kp_b) < _MIN_FEATURE_INLIERS:
        return None
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des_a, des_b, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    if len(good) < _MIN_FEATURE_INLIERS:
        return None
    src = np.float32([kp_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_b[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    fitted, inliers = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 3.0, maxIters=5000, confidence=0.999)
    if fitted is None or inliers is None or int(inliers.sum()) < _MIN_FEATURE_INLIERS:
        return None
    down_a = np.diag([scale_a, scale_a, 1.0])
    up_b = np.diag([1.0 / scale_b, 1.0 / scale_b, 1.0])
    return up_b @ fitted @ down_a


def _board_homography(markers_a: Sequence[MarkerReading], markers_b: Sequence[MarkerReading]) -> Optional[np.ndarray]:
    """Homography A -> B from the corners of the reference markers seen in both photos."""
    by_id = {m.marker_id: m for m in markers_b}
    src: list[tuple[float, float]] = []
    dst: list[tuple[float, float]] = []
    for marker in markers_a:
        other = by_id.get(marker.marker_id)
        if other is not None and len(marker.corners) == 4 and len(other.corners) == 4:
            src += marker.corners
            dst += other.corners
    if len(src) < 4:
        return None
    fitted, _ = cv2.findHomography(np.float32(src), np.float32(dst), 0)
    return fitted


def _plausible(matrix: Optional[np.ndarray]) -> bool:
    """A usable shift: finite, not flipping the photo, and not a wild squeeze."""
    if matrix is None or not np.all(np.isfinite(matrix)):
        return False
    m = matrix / matrix[2, 2] if abs(matrix[2, 2]) > 1e-9 else matrix
    det = float(np.linalg.det(m[:2, :2]))
    return 0.15 < det < 7.0


def match_logs(
    circles_a: Sequence[Circle],
    circles_b: Sequence[Circle],
    image_a: Optional[np.ndarray] = None,
    image_b: Optional[np.ndarray] = None,
    markers_a: Optional[Sequence[MarkerReading]] = None,
    markers_b: Optional[Sequence[MarkerReading]] = None,
) -> PhotoMatch:
    """Match the logs of photo A (earlier) with the logs of photo B (later) of the same stack.

    Args:
        circles_a: ``(x, y, diameter)`` of every stack log of the earlier photo.
        circles_b: The same for the later photo.
        image_a, image_b: The photos, to find keypoints on; without them only the log
            arrangement is used.
        markers_a, markers_b: Reference markers found in each photo, when there are any.
    """
    a, b = _as_array(circles_a), _as_array(circles_b)
    if len(a) == 0:
        return PhotoMatch(
            method="none", confident=True, matched=0, new=len(b), lost=0,
            new_indices=list(range(len(b))), notes=["There is no earlier photo to match against."],
        )
    if len(b) == 0:
        return PhotoMatch(
            method="none", confident=False, matched=0, new=0, lost=len(a),
            lost_indices=list(range(len(a))), notes=["No logs were found in the later photo."],
        )

    candidates: list[tuple[Method, np.ndarray]] = [("identity", np.eye(3))]
    notes: list[str] = []
    if markers_a and markers_b:
        board = _board_homography(markers_a, markers_b)
        if _plausible(board):
            candidates.append(("board", board))
    if image_a is not None and image_b is not None:
        try:
            features = _feature_homography(image_a, a, image_b, b)
        except cv2.error:
            features = None
        if _plausible(features):
            candidates.append(("features", features))
        else:
            notes.append("No reliable keypoints were shared by the two photos.")
    if len(a) >= 3 and len(b) >= 3:
        for matrix in _pattern_candidates(a, b):
            candidates.append(("pattern", matrix))

    best: Optional[tuple[Method, np.ndarray, list[tuple[int, int, float]]]] = None
    best_score = -1.0
    for method, matrix in candidates:
        if method != "identity":
            matrix = _refine(a, b, matrix)
        pairs = _pair_up(_map_circles(a, matrix), b)
        # A pair counts for more the closer it sits. A stack is nearly periodic, so a shift by one
        # log can explain almost as many logs as the right one, but only loosely.
        score = sum(1.0 - offset / MATCH_RADIUS for _, _, offset in pairs)
        # The earlier (simpler) candidate stays unless a later one clearly does better.
        if score > best_score + 1e-9:
            best, best_score = (method, matrix, pairs), score
    assert best is not None
    method, matrix, pairs = best

    matched_a = {i for i, _, _ in pairs}
    matched_b = {j for _, j, _ in pairs}
    median_offset = float(np.median([o for _, _, o in pairs])) if pairs else None
    needed = max(MIN_CONFIDENT_FOUND, int(math.ceil(CONFIDENT_FOUND_SHARE * len(a))))
    confident = len(pairs) >= needed and median_offset is not None and median_offset <= CONFIDENT_MAX_OFFSET
    if not confident:
        notes.append(
            f"Only {len(pairs)} of the {len(a)} logs of the earlier photo were found again, "
            "so which logs are new cannot be told reliably."
        )
    lost_indices = [i for i in range(len(a)) if i not in matched_a]
    lost_positions = [
        (round(float(x), 1), round(float(y), 1), round(float(d), 1))
        for x, y, d in _map_circles(a[lost_indices], matrix)
    ]
    return PhotoMatch(
        method=method,
        confident=confident,
        matched=len(pairs),
        new=len(b) - len(matched_b),
        lost=len(lost_indices),
        pairs=[(i, j) for i, j, _ in sorted(pairs)],
        new_indices=[j for j in range(len(b)) if j not in matched_b],
        lost_indices=lost_indices,
        median_offset=None if median_offset is None else round(median_offset, 4),
        lost_positions=lost_positions,
        notes=notes,
    )


def find_markers(image_bgr: np.ndarray, dictionary_name: str = "DICT_4X4_50", allowed_ids=None) -> list[MarkerReading]:
    """The reference markers in a photo (an empty list when there are none)."""
    return detect_markers(image_bgr, dictionary_name, allowed_ids)
