"""Tests for scripts/set_roi.py (the pure helpers; the click window is not tested)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.schemas import AppConfig

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "set_roi.py"
_spec = importlib.util.spec_from_file_location("set_roi", SCRIPT)
set_roi = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
_spec.loader.exec_module(set_roi)  # type: ignore[union-attr]


def test_normalize_points_scales_clamps_and_rounds() -> None:
    corners = [(0.0, 0.0), (960.0, 270.0), (2100.0, 1200.0), (480.0, 540.0)]
    assert set_roi.normalize_points(corners, 1920, 1080) == [
        [0.0, 0.0],
        [0.5, 0.25],
        [1.0, 1.0],  # clicked past the edge: clamped
        [0.25, 0.5],
    ]


def test_format_config_is_valid_settings_yaml() -> None:
    polygon = [[0.1, 0.4], [0.8, 0.4], [0.8, 0.85], [0.1, 0.85]]

    zone = yaml.safe_load(set_roi.format_config(polygon))
    assert zone == {"video": {"roi_polygon_norm": polygon}}
    assert AppConfig.model_validate(zone).video.roi_polygon_norm == polygon

    named = yaml.safe_load(set_roi.format_config(polygon, profile="my_bay"))
    assert named == {"video": {"roi_profiles": {"my_bay": polygon}}}
    assert AppConfig.model_validate(named).video.roi_profiles["my_bay"] == polygon


def test_grab_frame_from_picture_and_video(tmp_path: Path) -> None:
    picture = tmp_path / "frame.png"
    cv2.imwrite(str(picture), np.full((60, 80, 3), 200, dtype=np.uint8))
    assert set_roi.grab_frame(str(picture)).shape == (60, 80, 3)

    video = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (80, 60))
    for i in range(30):
        writer.write(np.full((60, 80, 3), i * 8, dtype=np.uint8))
    writer.release()
    first = set_roi.grab_frame(str(video))
    later = set_roi.grab_frame(str(video), at_sec=2.0)
    assert first.shape == later.shape == (60, 80, 3)
    assert later.mean() > first.mean()  # the frame came from later in the clip


def test_grab_frame_rejects_unreadable_source(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        set_roi.grab_frame(str(tmp_path / "missing.mp4"))
