"""Verification tests for src.reference_board and its use in the rear audit."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from src.detector import DetectionOutput
from src.reference_board import (
    MarkerReading,
    detect_markers,
    find_board_scale,
    marker_image,
    scale_from_markers,
)
from src.rear_audit import RearAuditPipeline
from src.schemas import AppConfig
from src.volume import quarter_girth_cft


def _photo(height: int = 600, width: int = 800, shade: int = 90) -> np.ndarray:
    return np.full((height, width, 3), shade, dtype=np.uint8)


def _paste_marker(
    image: np.ndarray, marker_id: int, side: int, cx: int, cy: int, angle: float = 0.0
) -> None:
    """Paste a marker with a white quiet zone around it, optionally rotated, into a photo."""
    tile = cv2.copyMakeBorder(marker_image(marker_id, side), side // 4, side // 4, side // 4, side // 4,
                              cv2.BORDER_CONSTANT, value=255)
    size = tile.shape[0]
    rotation = cv2.getRotationMatrix2D((size / 2, size / 2), angle, 1.0)
    tile = cv2.warpAffine(tile, rotation, (size, size), borderValue=255)
    x0, y0 = int(cx - size / 2), int(cy - size / 2)
    image[y0 : y0 + size, x0 : x0 + size] = tile[:, :, None]


def _reading(marker_id: int, side_px: float) -> MarkerReading:
    return MarkerReading(marker_id=marker_id, center_xy=(0.0, 0.0), side_px=side_px)


def test_a_marker_of_known_size_gives_the_scale() -> None:
    """A 20 cm marker drawn 100 px wide means 0.2 cm per pixel."""
    image = _photo()
    _paste_marker(image, 3, 100, 300, 300)

    board = find_board_scale(image, 20.0)

    assert board is not None
    assert board.marker_count == 1 and board.markers[0].marker_id == 3
    assert board.cm_per_px == pytest.approx(0.2, rel=0.01)
    assert board.spread_pct == 0.0 and board.warning is None


def test_rotated_and_blurred_markers_still_give_the_scale_within_a_percent_or_two() -> None:
    image = _photo(900, 1200)
    for marker_id, cx, cy, angle in ((0, 250, 250, 0), (1, 900, 260, 14), (2, 280, 650, -9)):
        _paste_marker(image, marker_id, 120, cx, cy, angle)
    image = cv2.GaussianBlur(image, (0, 0), 1.5)

    board = find_board_scale(image, 30.0)

    assert board is not None and board.marker_count == 3
    assert board.cm_per_px == pytest.approx(0.25, rel=0.02)
    assert board.spread_pct < 3.0


def test_no_marker_gives_no_scale_and_a_wrong_dictionary_is_an_error() -> None:
    assert find_board_scale(_photo(), 20.0) is None
    with pytest.raises(ValueError, match="Unknown ArUco dictionary"):
        detect_markers(_photo(), "DICT_NOT_A_THING")
    with pytest.raises(ValueError, match="marker_cm"):
        scale_from_markers([_reading(0, 100.0)], 0.0)


def test_only_the_configured_marker_ids_count() -> None:
    image = _photo(800, 1000)
    _paste_marker(image, 4, 100, 250, 250)
    _paste_marker(image, 9, 100, 700, 250)

    assert [m.marker_id for m in detect_markers(image)] == [4, 9]
    assert [m.marker_id for m in detect_markers(image, allowed_ids=[9])] == [9]
    assert find_board_scale(image, 20.0, allowed_ids=[1, 2]) is None


def test_a_marker_far_from_the_others_is_ignored_when_there_are_three_or_more() -> None:
    markers = [_reading(0, 100.0), _reading(1, 101.0), _reading(2, 99.0), _reading(3, 150.0)]

    board = scale_from_markers(markers, 20.0)

    assert board is not None
    assert board.marker_count == 3 and board.ignored_count == 1
    assert board.cm_per_px == pytest.approx(0.2, rel=0.01)
    assert 3 not in [m.marker_id for m in board.markers]


def test_markers_that_disagree_give_a_warning() -> None:
    """Two markers 20% apart mean the board is tilted or not level with the log ends."""
    board = scale_from_markers([_reading(0, 100.0), _reading(1, 120.0)], 20.0)

    assert board is not None and board.marker_count == 2
    assert board.spread_pct > 8.0
    assert board.warning and "disagree" in board.warning


def _three_logs(h: int, w: int) -> DetectionOutput:
    specs = [(100, 120, 30), (200, 120, 30), (300, 120, 24)]
    masks = np.zeros((len(specs), h, w), dtype=bool)
    boxes = np.zeros((len(specs), 4), dtype=np.float32)
    for i, (cx, cy, r) in enumerate(specs):
        canvas = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(canvas, (cx, cy), r, 1, -1)
        masks[i] = canvas.astype(bool)
        boxes[i] = [cx - r, cy - r, cx + r, cy + r]
    return DetectionOutput(
        masks=masks,
        boxes_xyxy=boxes,
        confidences=np.full((len(specs),), 0.9, dtype=np.float32),
        class_ids=np.zeros((len(specs),), dtype=int),
        class_names=["round log end"] * len(specs),
        roles=["rear_log_end"] * len(specs),
    )


class _Detector:
    def __init__(self, h: int, w: int) -> None:
        self._out = _three_logs(h, w)

    def segment_rear_logs(self, image_bgr: np.ndarray, conf=None) -> DetectionOutput:
        return self._out


def _audit(tmp_path: Path, image: np.ndarray, cfg: AppConfig, name: str):
    path = tmp_path / f"{name}.jpg"
    assert cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 98])
    h, w = image.shape[:2]
    pipeline = RearAuditPipeline(config=cfg, detector=_Detector(h, w), enable_hybrid_fallback=False)  # type: ignore[arg-type]
    return pipeline.audit_image(path, output_dir=tmp_path / "out", session_id=name)


def test_audit_takes_its_scale_from_the_board_in_the_photo(tmp_path: Path) -> None:
    """A 12 cm marker drawn 60 px wide is 0.2 cm per pixel; the logs are sized from it."""
    image = _photo(300, 400, 40)
    _paste_marker(image, 5, 60, 340, 230)
    cfg = AppConfig()
    cfg.rear_audit.reference_marker_cm = 12.0
    cfg.rear_audit.log_length_m = 3.0
    cfg.rear_audit.pixel_to_cm = 0.9  # a stale fixed setting; the board in this photo wins

    report = _audit(tmp_path, image, cfg, "board")

    scale = report.metadata["scale"]
    assert scale["source"] == "reference_board"
    assert scale["cm_per_px"] == pytest.approx(0.2, rel=0.02)
    assert scale["board"]["marker_count"] == 1 and scale["warning"] is None
    assert report.metadata["pixel_to_cm"] == 0.9  # still the configured setting
    expected = [quarter_girth_cft(log.diameter_px * 0.2, 3.0) for log in report.logs]
    assert report.total_volume_cft == pytest.approx(sum(expected), rel=0.03)
    assert report.logs[0].diameter_cm == pytest.approx(report.logs[0].diameter_px * 0.2, rel=0.03)


def test_audit_falls_back_to_the_camera_setting_and_says_the_board_was_missing(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.rear_audit.reference_marker_cm = 12.0
    cfg.rear_audit.log_length_m = 3.0
    cfg.rear_audit.pixel_to_cm = 0.5

    report = _audit(tmp_path, _photo(300, 400, 40), cfg, "noboard")

    scale = report.metadata["scale"]
    assert scale["source"] == "camera" and scale["cm_per_px"] == 0.5
    assert scale["warning"] and "not found" in scale["warning"] and "camera setup" in scale["warning"]
    assert report.total_volume_cft is not None


def test_audit_without_a_board_setting_does_not_look_for_one(tmp_path: Path) -> None:
    image = _photo(300, 400, 40)
    _paste_marker(image, 5, 60, 340, 230)
    cfg = AppConfig()
    cfg.rear_audit.log_length_m = 3.0  # no scale of any kind

    report = _audit(tmp_path, image, cfg, "nosetting")

    assert report.metadata["scale"] == {"source": None, "cm_per_px": None, "warning": None, "board": None}
    assert report.total_volume_cft is None


def test_audit_applies_the_correction_factor_and_reports_the_range(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.rear_audit.pixel_to_cm = 0.5
    cfg.rear_audit.log_length_m = 3.0
    raw = _audit(tmp_path, _photo(300, 400, 40), cfg, "raw")

    cfg.rear_audit.volume_correction_factor = 1.1
    cfg.rear_audit.volume_error_pct = 6.0
    fitted = _audit(tmp_path, _photo(300, 400, 40), cfg, "fitted")

    assert fitted.total_volume_cft == pytest.approx(raw.total_volume_cft * 1.1, rel=1e-3)
    assert [l.volume_cft for l in fitted.logs] == pytest.approx([l.volume_cft * 1.1 for l in raw.logs], rel=1e-3)
    volume = json.loads(Path(fitted.report_path).read_text(encoding="utf-8"))["metadata"]["volume"]
    assert volume["correction_factor"] == 1.1 and volume["error_pct"] == 6.0
    assert volume["total_low_cft"] == pytest.approx(fitted.total_volume_cft * 0.94, rel=1e-3)
    assert volume["total_high_cft"] == pytest.approx(fitted.total_volume_cft * 1.06, rel=1e-3)
    assert fitted.metadata["volume_correction_factor"] == 1.1 and fitted.metadata["volume_error_pct"] == 6.0


def test_board_and_calibration_settings_are_validated() -> None:
    cfg = AppConfig()
    assert cfg.rear_audit.reference_marker_cm is None and cfg.rear_audit.volume_correction_factor == 1.0
    assert cfg.rear_audit.volume_error_pct is None
    for bad in (
        {"reference_marker_cm": 0},
        {"reference_marker_dictionary": "4x4"},
        {"volume_correction_factor": 0},
        {"volume_error_pct": -1},
        {"volume_error_pct": 101},
    ):
        with pytest.raises(ValidationError):
            AppConfig.model_validate({"rear_audit": bad})
