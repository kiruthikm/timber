"""Verification tests for src.geometry."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.geometry import (
    TimberMeasurement,
    apply_homography_points,
    build_homography,
    calibrate_homography_from_bed_dimensions,
    classify_batch_sizes,
    compute_mask_iou,
    compute_mask_iou_matrix,
    estimate_circle_diameter_px,
    measure_timber_mask,
)


def test_measure_timber_mask_rotated_rectangle() -> None:
    """minAreaRect major/minor axis estimation works accurately on rotated logs."""
    mask = np.zeros((400, 400), dtype=np.uint8)
    center = (200, 200)
    size = (200, 40)  # length=200px, diameter=40px
    angle = 35.0
    box = cv2.boxPoints((center, size, angle)).astype(np.int32)
    cv2.fillPoly(mask, [box], 1)

    m = measure_timber_mask(mask.astype(bool), pixel_to_meter=0.01)
    assert isinstance(m, TimberMeasurement)
    assert m.length_px == pytest.approx(200.0, abs=4.0)
    assert m.diameter_px == pytest.approx(40.0, abs=4.0)
    assert m.length_m == pytest.approx(m.length_px * 0.01, rel=1e-4)
    assert m.diameter_cm == pytest.approx(m.diameter_px * 0.01 * 100.0, rel=1e-4)
    assert m.rect_box.shape == (4, 2)
    assert m.center_xy[0] == pytest.approx(200.0, abs=2.0)
    assert m.center_xy[1] == pytest.approx(200.0, abs=2.0)


def test_measure_timber_mask_rejects_degenerate() -> None:
    """Empty or tiny (<5 contour points / zero area) masks return None."""
    empty = np.zeros((100, 100), dtype=bool)
    assert measure_timber_mask(empty, pixel_to_meter=0.005) is None

    tiny = np.zeros((100, 100), dtype=bool)
    tiny[10, 10:12] = True
    assert measure_timber_mask(tiny, pixel_to_meter=0.005) is None


def test_homography_build_and_apply() -> None:
    """Homography transforms points and scales timber measurements."""
    assert build_homography(None, None) is None
    assert build_homography([[0, 0], [1, 0]], [[0, 0], [1, 0]]) is None

    src = [[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]]
    dst = [[0.0, 0.0], [200.0, 0.0], [200.0, 200.0], [0.0, 200.0]]
    h = build_homography(src, dst)
    assert h is not None and h.shape == (3, 3)

    pts = np.array([[50.0, 50.0], [100.0, 0.0]], dtype=np.float32)
    transformed = apply_homography_points(pts, h)
    assert transformed.shape == (2, 2)
    assert transformed[0] == pytest.approx([100.0, 100.0], abs=1e-3)
    assert transformed[1] == pytest.approx([200.0, 0.0], abs=1e-3)

    # Unchanged when homography is None
    unchanged = apply_homography_points(pts, None)
    assert np.allclose(unchanged, pts)

    # Verify measure_timber_mask applies 2x scale homography
    mask = np.zeros((120, 120), dtype=bool)
    mask[40:60, 20:80] = True  # 60x20 box
    m_plain = measure_timber_mask(mask, pixel_to_meter=0.01, homography=None)
    m_homo = measure_timber_mask(mask, pixel_to_meter=0.01, homography=h)
    assert m_plain is not None and m_homo is not None
    assert m_homo.length_m == pytest.approx(m_plain.length_m * 2.0, rel=0.05)
    assert m_homo.diameter_cm == pytest.approx(m_plain.diameter_cm * 2.0, rel=0.05)


def test_mask_iou_and_matrix() -> None:
    """Single and matrix IoU handle overlaps, disjoint masks, and empty arrays."""
    a = np.zeros((10, 10), dtype=bool)
    b = np.zeros((10, 10), dtype=bool)
    a[0:4, 0:4] = True  # area 16
    b[2:6, 2:6] = True  # area 16, overlap 2x2=4, union=28
    assert compute_mask_iou(a, b) == pytest.approx(4.0 / 28.0, rel=1e-5)
    assert compute_mask_iou(a, a) == pytest.approx(1.0)
    assert compute_mask_iou(np.zeros((10, 10), dtype=bool), np.zeros((10, 10), dtype=bool)) == 0.0

    masks_a = np.stack([a, b], axis=0)
    masks_b = np.stack([b], axis=0)
    mat = compute_mask_iou_matrix(masks_a, masks_b)
    assert mat.shape == (2, 1)
    assert mat.dtype == np.float32
    assert mat[0, 0] == pytest.approx(4.0 / 28.0, rel=1e-5)
    assert mat[1, 0] == pytest.approx(1.0, rel=1e-5)

    empty = np.zeros((0, 10, 10), dtype=bool)
    mat_empty = compute_mask_iou_matrix(empty, masks_b)
    assert mat_empty.shape == (0, 1)
    assert mat_empty.dtype == np.float32
    mat_empty_2 = compute_mask_iou_matrix(masks_a, empty)
    assert mat_empty_2.shape == (2, 0)


def test_classify_batch_sizes() -> None:
    """Batch median classification correctly assigns all four SizeFlag labels."""
    med_l, med_d, flags = classify_batch_sizes([], [])
    assert med_l == 0.0
    assert med_d == 0.0
    assert flags == []

    # Medians: length=4.0, diameter=30.0
    # Thresholds: short < 0.80 * 4.0 = 3.2, thin < 0.75 * 30.0 = 22.5
    lengths = [4.0, 4.2, 3.8, 3.0, 4.1, 2.5]
    diameters = [30.0, 32.0, 20.0, 31.0, 29.0, 18.0]
    med_l, med_d, flags = classify_batch_sizes(lengths, diameters, short_ratio=0.80, thin_ratio=0.75)
    assert med_l == pytest.approx(3.9, abs=0.15)
    assert med_d == pytest.approx(29.5, abs=1.0)
    assert flags == [
        "NORMAL",
        "NORMAL",
        "THIN",
        "SHORT",
        "NORMAL",
        "SHORT_AND_THIN",
    ]


def test_estimate_circle_diameter_px() -> None:
    """Circular mask produces accurate center, equiv diameter, and high circularity."""
    mask = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(mask, (100, 110), 40, 1, -1)
    res = estimate_circle_diameter_px(mask.astype(bool))
    assert res is not None
    (cx, cy), diam, circularity = res
    assert cx == pytest.approx(100.0, abs=1.5)
    assert cy == pytest.approx(110.0, abs=1.5)
    # 2 * sqrt(pi * r^2 / pi) = 2 * r = 80
    assert diam == pytest.approx(80.0, abs=2.5)
    assert 0.80 <= circularity <= 1.05

    assert estimate_circle_diameter_px(np.zeros((50, 50), dtype=bool)) is None


def test_calibrate_homography_from_bed_dimensions() -> None:
    """Bed-dimension calibration maps perspective quad to metric scale and rejects invalid inputs."""
    # Perspective-foreshortened 6m x 2.5m truck bed quad
    src = [[100.0, 120.0], [500.0, 120.0], [600.0, 320.0], [50.0, 320.0]]
    h_mat, p2m = calibrate_homography_from_bed_dimensions(
        src_points=src,
        bed_length_m=6.0,
        bed_width_m=2.5,
        pixels_per_meter=200.0,
    )
    assert h_mat.shape == (3, 3)
    assert p2m == pytest.approx(1.0 / 200.0)

    corners = apply_homography_points(np.asarray(src, dtype=np.float32), h_mat)
    assert corners[0] == pytest.approx([0.0, 0.0], abs=1e-2)
    assert corners[1] == pytest.approx([1200.0, 0.0], abs=1e-2)
    assert corners[2] == pytest.approx([1200.0, 500.0], abs=1e-2)
    assert corners[3] == pytest.approx([0.0, 500.0], abs=1e-2)

    # A log spanning half the top bed edge in image coords -> ~3.0m in rectified space
    mask = np.zeros((400, 700), dtype=np.uint8)
    cv2.rectangle(mask, (200, 125), (400, 145), 1, -1)
    meas = measure_timber_mask(mask.astype(bool), pixel_to_meter=p2m, homography=h_mat)
    assert meas is not None
    assert meas.length_m == pytest.approx(3.0, abs=0.25)

    with pytest.raises(ValueError):
        calibrate_homography_from_bed_dimensions(src, bed_length_m=0.0, bed_width_m=2.5)
    with pytest.raises(ValueError):
        calibrate_homography_from_bed_dimensions(src, bed_length_m=6.0, bed_width_m=-1.0)
    with pytest.raises(ValueError):
        calibrate_homography_from_bed_dimensions(
            [[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0]],
            bed_length_m=6.0,
            bed_width_m=2.5,
        )

