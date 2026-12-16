"""Geometric calibration, contour measurement, IoU, and batch sizing utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from src.schemas import SizeFlag


@dataclass
class TimberMeasurement:
    """Geometric measurement summary for a single segmented timber mask."""

    length_px: float
    diameter_px: float
    length_m: float
    diameter_cm: float
    center_xy: tuple[float, float]
    rect_box: np.ndarray  # 4x2 box points from cv2.boxPoints


def _validate_quad_points(points: Optional[list[list[float]]]) -> Optional[np.ndarray]:
    """Validate and convert 4 non-collinear 2D points into a (4, 2) float32 array."""
    if points is None or len(points) != 4:
        return None
    try:
        arr = np.asarray(points, dtype=np.float32)
    except (TypeError, ValueError):
        return None

    if arr.shape != (4, 2) or not np.isfinite(arr).all():
        return None

    span = float(np.ptp(arr, axis=0).max())
    if span <= 1e-9:
        return None

    norm = (arr - arr.min(axis=0)) / span
    triples = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    for i, j, k in triples:
        v1 = norm[j] - norm[i]
        v2 = norm[k] - norm[i]
        cross = abs(float(v1[0] * v2[1] - v1[1] * v2[0]))
        if cross <= 1e-6:
            return None

    return arr


def build_homography(
    src_points: Optional[list[list[float]]],
    dst_points: Optional[list[list[float]]],
) -> Optional[np.ndarray]:
    """Compute a 3x3 perspective transform from 4 valid point pairs.

    Returns ``None`` if either point set is missing, does not contain 4 finite
    2D points, has collinear triples, or produces a singular transform.
    """
    src = _validate_quad_points(src_points)
    dst = _validate_quad_points(dst_points)
    if src is None or dst is None:
        return None

    try:
        homography = cv2.getPerspectiveTransform(src, dst)
    except cv2.error:
        return None

    if homography.shape != (3, 3) or not np.isfinite(homography).all():
        return None
    if abs(float(np.linalg.det(homography))) <= 0.0:
        return None

    return homography.astype(np.float64)


def calibrate_homography_from_bed_dimensions(
    src_points: list[list[float]],
    bed_length_m: float,
    bed_width_m: float,
    pixels_per_meter: float = 200.0,
) -> tuple[np.ndarray, float]:
    """Build a rectified bed-plane homography from known physical truck-bed dimensions.

    Args:
        src_points: Four image coordinates ordered sequentially around the bed
            perimeter (``[origin, length_end, opposite_corner, width_end]``,
            typically top-left, top-right, bottom-right, bottom-left) so edge
            ``0 -> 1`` corresponds to ``bed_length_m`` and ``1 -> 2`` to ``bed_width_m``.
        bed_length_m: Physical bed length in meters (must be positive and finite).
        bed_width_m: Physical bed width in meters (must be positive and finite).
        pixels_per_meter: Scale of the rectified destination coordinate grid in
            pixels per meter (must be positive and finite).

    Returns:
        Tuple ``(homography_3x3, rectified_pixel_to_meter)`` where
        ``homography_3x3`` is a ``(3, 3)`` float64 matrix mapping image points into
        rectified pixel coordinates and ``rectified_pixel_to_meter = 1.0 / pixels_per_meter``.

    Raises:
        ValueError: If dimensions/scale are non-positive or non-finite, or if
            ``src_points`` does not form a valid non-degenerate quadrilateral.
    """
    length_m = float(bed_length_m)
    width_m = float(bed_width_m)
    ppm = float(pixels_per_meter)

    if not math.isfinite(length_m) or length_m <= 0.0:
        raise ValueError(f"bed_length_m must be finite and positive, got {bed_length_m}")
    if not math.isfinite(width_m) or width_m <= 0.0:
        raise ValueError(f"bed_width_m must be finite and positive, got {bed_width_m}")
    if not math.isfinite(ppm) or ppm <= 0.0:
        raise ValueError(f"pixels_per_meter must be finite and positive, got {pixels_per_meter}")

    dst_length_px = length_m * ppm
    dst_width_px = width_m * ppm
    dst_points = [
        [0.0, 0.0],
        [dst_length_px, 0.0],
        [dst_length_px, dst_width_px],
        [0.0, dst_width_px],
    ]

    homography = build_homography(src_points, dst_points)
    if homography is None:
        raise ValueError(
            "src_points must contain 4 finite non-collinear 2D points forming a valid quadrilateral"
        )

    return homography, 1.0 / ppm


def apply_homography_points(
    points: np.ndarray,
    homography: Optional[np.ndarray],
) -> np.ndarray:
    """Transform (K, 2) points with ``cv2.perspectiveTransform`` when provided."""
    pts = np.asarray(points)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Expected points of shape (K, 2), got {pts.shape}")

    out_dtype = np.float64 if pts.dtype == np.float64 else np.float32
    if pts.shape[0] == 0:
        return np.empty((0, 2), dtype=out_dtype)

    if homography is None:
        return pts.astype(out_dtype, copy=True)

    h_mat = np.asarray(homography, dtype=np.float64)
    if h_mat.shape != (3, 3):
        raise ValueError(f"Expected homography of shape (3, 3), got {h_mat.shape}")

    pts_f64 = pts.astype(np.float64).reshape(-1, 1, 2)
    transformed = cv2.perspectiveTransform(pts_f64, h_mat).reshape(-1, 2)
    return transformed.astype(out_dtype, copy=False)


def _extract_largest_contour(mask: np.ndarray) -> Optional[tuple[np.ndarray, float]]:
    """Return the largest valid contour and its area, or ``None`` if degenerate."""
    mask_arr = np.asarray(mask)
    if mask_arr.ndim != 2:
        raise ValueError(f"Expected 2D binary mask, got shape {mask_arr.shape}")
    if mask_arr.size == 0:
        return None

    binary = (mask_arr > 0).astype(np.uint8) * 255
    # CHAIN_APPROX_NONE keeps axis-aligned rectangles above the 5-point minimum.
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    if len(largest) < 5 or area <= 0.0:
        return None

    return largest, area


def _rect_axis_endpoints(rect_box: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(major_a, major_b, minor_a, minor_b)`` edge midpoints of a 4x2 box."""
    p0, p1, p2, p3 = rect_box[0], rect_box[1], rect_box[2], rect_box[3]
    mid_01 = 0.5 * (p0 + p1)
    mid_23 = 0.5 * (p2 + p3)
    mid_12 = 0.5 * (p1 + p2)
    mid_30 = 0.5 * (p3 + p0)

    span_01_23 = float(np.linalg.norm(mid_23 - mid_01))
    span_12_30 = float(np.linalg.norm(mid_30 - mid_12))
    if span_01_23 >= span_12_30:
        return mid_01, mid_23, mid_12, mid_30
    return mid_12, mid_30, mid_01, mid_23


def measure_timber_mask(
    mask: np.ndarray,
    pixel_to_meter: float,
    homography: Optional[np.ndarray] = None,
) -> Optional[TimberMeasurement]:
    """Measure length, diameter, center, and rotated bounding box from a mask.

    Picks the largest external contour, fits ``cv2.minAreaRect``, and optionally
    projects the rect center and axis midpoints through ``homography`` before
    scaling by ``pixel_to_meter``.
    """
    if pixel_to_meter < 0.0:
        raise ValueError(f"pixel_to_meter must be non-negative, got {pixel_to_meter}")

    extracted = _extract_largest_contour(mask)
    if extracted is None:
        return None
    largest, _ = extracted

    rect = cv2.minAreaRect(largest)
    (cx, cy), (w, h), _ = rect
    length_px = float(max(w, h))
    diameter_px = float(min(w, h))
    if length_px <= 0.0 or diameter_px <= 0.0:
        return None

    rect_box = np.asarray(cv2.boxPoints(rect), dtype=np.float32)

    if homography is not None:
        major_a, major_b, minor_a, minor_b = _rect_axis_endpoints(rect_box)
        pts = np.vstack(
            [
                np.array([[cx, cy]], dtype=np.float32),
                major_a.reshape(1, 2),
                major_b.reshape(1, 2),
                minor_a.reshape(1, 2),
                minor_b.reshape(1, 2),
            ]
        )
        projected = apply_homography_points(pts, homography)
        if not np.isfinite(projected).all():
            return None
        rectified_length = float(np.linalg.norm(projected[2] - projected[1]))
        rectified_diameter = float(np.linalg.norm(projected[4] - projected[3]))
    else:
        rectified_length = length_px
        rectified_diameter = diameter_px

    length_m = rectified_length * float(pixel_to_meter)
    diameter_cm = rectified_diameter * float(pixel_to_meter) * 100.0

    return TimberMeasurement(
        length_px=length_px,
        diameter_px=diameter_px,
        length_m=length_m,
        diameter_cm=diameter_cm,
        center_xy=(float(cx), float(cy)),
        rect_box=rect_box,
    )


def compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Compute intersection-over-union between two 2D boolean masks."""
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(f"Expected 2D masks, got {a.shape} and {b.shape}")
    if a.shape != b.shape:
        raise ValueError(f"Mask shapes must match, got {a.shape} and {b.shape}")

    intersection = int(np.count_nonzero(a & b))
    if intersection == 0:
        return 0.0
    union = int(np.count_nonzero(a | b))
    return float(intersection / union) if union > 0 else 0.0


def compute_mask_iou_matrix(masks_a: np.ndarray, masks_b: np.ndarray) -> np.ndarray:
    """Compute vectorized pairwise IoU matrix of shape (N, M) float32.

    Accepts boolean or binary arrays of shape ``(N, H, W)`` and ``(M, H, W)``
    and handles empty mask batches cleanly.
    """
    a = np.asarray(masks_a, dtype=bool)
    b = np.asarray(masks_b, dtype=bool)
    if a.ndim != 3 or b.ndim != 3:
        raise ValueError(f"Expected 3D mask batches (N, H, W), got {a.shape} and {b.shape}")

    n_a, n_b = a.shape[0], b.shape[0]
    if n_a == 0 or n_b == 0:
        return np.zeros((n_a, n_b), dtype=np.float32)

    if a.shape[1:] != b.shape[1:]:
        raise ValueError(f"Spatial shapes must match, got {a.shape[1:]} and {b.shape[1:]}")

    num_pixels = a.shape[1] * a.shape[2]
    if num_pixels == 0:
        return np.zeros((n_a, n_b), dtype=np.float32)

    # float32 holds exact integers up to 2^24; promote for >4K spatial grids.
    calc_dtype = np.float32 if num_pixels <= 16_000_000 else np.float64
    a_flat = a.reshape(n_a, num_pixels).astype(calc_dtype)
    b_flat = b.reshape(n_b, num_pixels).astype(calc_dtype)

    intersection = a_flat @ b_flat.T
    area_a = a_flat.sum(axis=1, keepdims=True)
    area_b = b_flat.sum(axis=1, keepdims=True).T
    union = area_a + area_b - intersection

    iou = np.zeros((n_a, n_b), dtype=calc_dtype)
    np.divide(intersection, union, out=iou, where=union > 0)
    return iou.astype(np.float32, copy=False)


def classify_batch_sizes(
    lengths: list[float],
    diameters: list[float],
    short_ratio: float = 0.80,
    thin_ratio: float = 0.75,
) -> tuple[float, float, list[SizeFlag]]:
    """Compute batch medians and classify each item against ratio thresholds."""
    if len(lengths) != len(diameters):
        raise ValueError(
            f"lengths and diameters must have the same length, got {len(lengths)} and {len(diameters)}"
        )
    if not lengths:
        return 0.0, 0.0, []

    median_length = float(np.median(np.asarray(lengths, dtype=np.float64)))
    median_diameter = float(np.median(np.asarray(diameters, dtype=np.float64)))

    length_cutoff = float(short_ratio) * median_length
    diameter_cutoff = float(thin_ratio) * median_diameter

    flags: list[SizeFlag] = []
    for length, diameter in zip(lengths, diameters):
        is_short = float(length) < length_cutoff
        is_thin = float(diameter) < diameter_cutoff
        if is_short and is_thin:
            flags.append("SHORT_AND_THIN")
        elif is_short:
            flags.append("SHORT")
        elif is_thin:
            flags.append("THIN")
        else:
            flags.append("NORMAL")

    return median_length, median_diameter, flags


def estimate_circle_diameter_px(
    mask: np.ndarray,
) -> Optional[tuple[tuple[float, float], float, float]]:
    """Estimate centroid, area-equivalent diameter, and circularity for a mask.

    Returns ``((cx, cy), equiv_diameter_px, circularity)`` or ``None`` for
    empty or degenerate masks.
    """
    extracted = _extract_largest_contour(mask)
    if extracted is None:
        return None
    largest, area = extracted

    moments = cv2.moments(largest)
    if moments["m00"] > 0.0:
        cx = float(moments["m10"] / moments["m00"])
        cy = float(moments["m01"] / moments["m00"])
    else:
        cx = float(largest[:, 0, 0].mean())
        cy = float(largest[:, 0, 1].mean())

    equiv_diameter_px = float(2.0 * math.sqrt(area / math.pi))
    perimeter = float(cv2.arcLength(largest, closed=True))
    if perimeter > 0.0:
        raw_circularity = (4.0 * math.pi * area) / (perimeter * perimeter)
        circularity = float(min(1.0, max(0.0, raw_circularity)))
    else:
        circularity = 0.0

    return (cx, cy), equiv_diameter_px, circularity
