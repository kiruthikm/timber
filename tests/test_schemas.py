"""Verification tests for src.schemas and config/settings.yaml loading."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from src.schemas import (
    AppConfig,
    RearAuditReport,
    RearLogRecord,
    TimberRecord,
    TruckSessionReport,
    load_settings,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_load_default_settings() -> None:
    """Default config/settings.yaml loads cleanly into AppConfig."""
    cfg_path = PROJECT_ROOT / "config" / "settings.yaml"
    cfg = load_settings(cfg_path)
    assert isinstance(cfg, AppConfig)
    assert cfg.hardware.device in ("auto", "cuda", "cpu")
    assert cfg.model.mode in ("zero_shot", "custom")
    assert 0.0 < cfg.model.conf_threshold <= 1.0
    assert 0.0 < cfg.model.iou_threshold <= 1.0
    assert "timber" in cfg.model.classes
    assert "grapple" in cfg.model.classes
    assert "grapple claw" in cfg.model.classes["grapple"]
    assert "jcb arm" not in cfg.model.classes["grapple"]
    assert "rear_log_end" in cfg.model.classes
    assert cfg.video.target_fps > 0
    assert cfg.video.clear_hold_seconds >= 0
    assert 0.0 < cfg.video.delta_iou_threshold <= 1.0
    # Videos run on the trained model and count when the grapple lets go; photos stay zero-shot.
    assert cfg.video.counting_mode == "grapple_drop"
    assert cfg.video.detector_mode == "custom"
    assert cfg.model.mode == "zero_shot"
    assert cfg.video_mode() == "custom"
    assert cfg.uses_separate_video_model()
    assert cfg.video.active_roi_profile is None
    assert {"landscape_side", "portrait_side", "overhead"}.issubset(cfg.video.roi_profiles.keys())
    assert cfg.video.roi_profiles["portrait_side"] == [
        [0.0, 0.65],
        [1.0, 0.65],
        [1.0, 1.0],
        [0.0, 1.0],
    ]
    for profile_pts in cfg.video.roi_profiles.values():
        assert len(profile_pts) >= 3
        for x, y in profile_pts:
            assert 0.0 <= x <= 1.0
            assert 0.0 <= y <= 1.0
    assert cfg.geometry.pixel_to_meter > 0
    assert 0.0 < cfg.geometry.short_length_ratio < 1.0
    assert 0.0 < cfg.geometry.thin_diameter_ratio < 1.0
    assert 0.0 < cfg.rear_audit.thin_diameter_ratio < 1.0


def test_for_video_swaps_only_the_model_mode() -> None:
    """for_video() returns a copy on the video model and never changes the original config."""
    cfg = AppConfig()
    assert cfg.video_mode() == cfg.model.mode and not cfg.uses_separate_video_model()
    assert cfg.for_video() is cfg  # same model for both: nothing to copy

    cfg.video.detector_mode = "custom"
    video_cfg = cfg.for_video()
    assert video_cfg is not cfg
    assert video_cfg.model.mode == "custom"
    assert cfg.model.mode == "zero_shot"  # photos keep their model
    assert video_cfg.video.counting_mode == cfg.video.counting_mode

    cfg.video.detector_mode = "zero_shot"  # explicitly the same as model.mode
    assert not cfg.uses_separate_video_model()


def test_load_settings_missing_file_raises(tmp_path: Path) -> None:
    """Loading a non-existent config file should raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_settings(tmp_path / "does_not_exist.yaml")


def test_size_flag_validation() -> None:
    """TimberRecord and RearLogRecord enforce valid SizeFlag literals."""
    rec = TimberRecord(
        log_id=1,
        drop_timestamp=2.5,
        length_m=3.2,
        diameter_cm=28.0,
        length_px=640.0,
        diameter_px=56.0,
        size_flag="NORMAL",
        confidence=0.88,
    )
    assert rec.size_flag == "NORMAL"

    for valid_flag in ("NORMAL", "SHORT", "THIN", "SHORT_AND_THIN"):
        rear_rec = RearLogRecord(
            log_id=1,
            center_xy=(100.0, 200.0),
            diameter_px=50.0,
            size_flag=valid_flag,
        )
        assert rear_rec.size_flag == valid_flag

    with pytest.raises(ValidationError):
        TimberRecord(
            log_id=2,
            drop_timestamp=1.0,
            length_m=2.0,
            diameter_cm=20.0,
            length_px=400.0,
            diameter_px=40.0,
            size_flag="OVERSIZE",  # type: ignore[arg-type]
        )


def test_report_models_roundtrip() -> None:
    """TruckSessionReport and RearAuditReport serialize cleanly."""
    log = TimberRecord(
        log_id=1,
        drop_timestamp=1.0,
        length_m=4.0,
        diameter_cm=30.0,
        length_px=800.0,
        diameter_px=60.0,
        size_flag="SHORT",
        confidence=0.9,
        snapshot_path="data/outputs/snapshots/s1_clear_1.jpg",
    )
    video_report = TruckSessionReport(
        session_id="s1",
        source_file="data/raw/sample.mp4",
        total_count=1,
        median_length_m=4.0,
        median_diameter_cm=30.0,
        smaller_than_batch_count=1,
        logs=[log],
        snapshot_paths=["data/outputs/snapshots/s1_clear_1.jpg"],
    )
    dumped = video_report.model_dump()
    assert dumped["total_count"] == 1
    assert dumped["logs"][0]["size_flag"] == "SHORT"

    rear_report = RearAuditReport(
        session_id="r1",
        source_file="data/raw/rear.jpg",
        total_count=1,
        median_diameter_px=60.0,
        thin_count=0,
        logs=[
            RearLogRecord(
                log_id=1,
                center_xy=(320.0, 240.0),
                diameter_px=60.0,
                diameter_cm=None,
                size_flag="NORMAL",
                confidence=0.85,
            )
        ],
    )
    assert RearAuditReport.model_validate(rear_report.model_dump()) == rear_report
