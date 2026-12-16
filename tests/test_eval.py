"""Verification tests for scripts.run_eval."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from scripts import run_eval
from src.detector import DetectionOutput
from src.schemas import AppConfig


def _write_video(path: Path, width: int, height: int, num_frames: int = 3, fps: float = 4.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    try:
        for _ in range(num_frames):
            writer.write(np.full((height, width, 3), 45, dtype=np.uint8))
    finally:
        writer.release()


def _write_image(path: Path, width: int, height: int, circles: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((height, width, 3), 35, dtype=np.uint8)
    if circles:
        for cx, cy, r in ((80, 120, 24), (160, 120, 24), (240, 120, 24)):
            cv2.circle(img, (cx, cy), r, (120, 165, 205), -1)
            cv2.circle(img, (cx, cy), r, (35, 50, 75), 2)
    assert cv2.imwrite(str(path), img)


def test_parse_args_and_roi_profile_selection() -> None:
    """CLI parsing and orientation-to-profile mapping behave as expected."""
    args = run_eval.parse_args([])
    assert args.output_dir == run_eval.DEFAULT_OUTPUT_DIR
    assert args.skip_videos is False
    assert args.skip_rear is False
    assert args.skip_sweep is False

    custom = run_eval.parse_args(
        ["--roi-profile", "overhead", "--videos", "clip_a", "--max-seconds", "5.5", "--sweep-confs", "0.2", "0.05"]
    )
    assert custom.roi_profile == "overhead"
    assert custom.videos == ["clip_a"]
    assert custom.max_seconds == pytest.approx(5.5)
    assert custom.sweep_confs == [0.2, 0.05]

    with pytest.raises(SystemExit):
        run_eval.parse_args(["--max-seconds", "0"])

    assert run_eval.select_roi_profile(1920, 1080) == "landscape_side"
    assert run_eval.select_roi_profile(1080, 1080) == "landscape_side"
    assert run_eval.select_roi_profile(1080, 1920) == "portrait_side"
    assert run_eval.select_roi_profile(1920, 1080, override="overhead") == "overhead"


def test_infer_video_metadata_and_discovery(tmp_path: Path) -> None:
    """infer_video_metadata detects dimensions/profile and discovery filters cleanly."""
    raw_dir = tmp_path / "raw"
    land = raw_dir / "20261212_131838.mp4"
    port = raw_dir / "20261212_132807.mp4"
    _write_video(land, 320, 180, num_frames=4, fps=4.0)
    _write_video(port, 180, 320, num_frames=4, fps=4.0)
    _write_image(raw_dir / "20261212_133119.jpg", 320, 240)
    _write_image(raw_dir / "20261212_133406.jpg", 320, 240)

    m_land = run_eval.infer_video_metadata(land)
    assert (m_land["width"], m_land["height"]) == (320, 180)
    assert m_land["roi_profile"] == "landscape_side"

    m_port = run_eval.infer_video_metadata(port)
    assert (m_port["width"], m_port["height"]) == (180, 320)
    assert m_port["roi_profile"] == "portrait_side"

    assert [p.name for p in run_eval.discover_rear_images(raw_dir)] == ["20261212_133119.jpg"]
    assert [p.name for p in run_eval.discover_videos(raw_dir, ["20261212_132807"])] == ["20261212_132807.mp4"]


def test_run_evaluation_mocked_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """run_evaluation runs rear, orientation-routed videos, and sweep into eval_summary.{json,md}."""
    raw_dir = tmp_path / "raw"
    kf_dir = tmp_path / "keyframes"
    out_dir = tmp_path / "eval_out"
    manifest_path = tmp_path / "dataset_manifest.json"
    cfg_path = tmp_path / "settings.yaml"

    _write_video(raw_dir / "20261212_131838.mp4", 320, 240, num_frames=3, fps=4.0)
    _write_video(raw_dir / "20261212_132807.mp4", 240, 320, num_frames=3, fps=4.0)
    _write_image(raw_dir / "20261212_133121.jpg", 320, 240, circles=True)
    _write_image(kf_dir / "20261212_131838" / "frame_000001.jpg", 320, 240)
    manifest_path.write_text(
        json.dumps({"grouping": "burst_and_session_grouped", "counts": {"train_images": 1}}),
        encoding="utf-8",
    )

    cfg = AppConfig()
    cfg.paths.raw_dir = str(raw_dir)
    cfg.paths.keyframes_dir = str(kf_dir)
    cfg.video.target_fps = 4.0
    cfg.video.clear_hold_seconds = 0.25
    cfg.video.min_timber_area_px = 200
    cfg_path.write_text(yaml.safe_dump(cfg.model_dump()), encoding="utf-8")

    class _StubEvalDetector:
        device = "cpu"
        is_fp16 = False

        def __init__(self, app_cfg: AppConfig) -> None:
            self.config = app_cfg
            self.video_idx = 0

        def segment_rear_logs(self, image_bgr: np.ndarray, conf=None) -> DetectionOutput:
            h, w = image_bgr.shape[:2]
            return DetectionOutput.empty(h, w)

        def detect_frame(
            self,
            frame_bgr: np.ndarray,
            target_roles: tuple[str, ...] = ("timber", "grapple"),
            conf=None,
        ) -> DetectionOutput:
            h, w = frame_bgr.shape[:2]
            # Sweep passes conf explicitly (0.20, 0.10, 0.05) and includes rear_log_end
            if "rear_log_end" in target_roles:
                thresh = 0.20 if conf is None else float(conf)
                items = [("grapple", (50, 50, 120, 120), 0.25)]
                if thresh <= 0.10:
                    items.append(("timber", (30, 140, 180, 175), 0.08))
                masks = np.zeros((len(items), h, w), dtype=bool)
                boxes = np.zeros((len(items), 4), dtype=np.float32)
                confs = np.zeros((len(items),), dtype=np.float32)
                cls_ids = np.zeros((len(items),), dtype=int)
                names, roles = [], []
                for i, (r, (x1, y1, x2, y2), c) in enumerate(items):
                    masks[i, y1:y2, x1:x2] = True
                    boxes[i] = [x1, y1, x2, y2]
                    confs[i] = c
                    cls_ids[i] = i
                    names.append(r)
                    roles.append(r)
                return DetectionOutput(masks, boxes, confs, cls_ids, names, roles)

            # Video sequence: frame 0 grapple in bottom-ish ROI, frames 1-2 grapple out + held/bed log
            step = self.video_idx % 3
            self.video_idx += 1
            masks = np.zeros((2, h, w), dtype=bool)
            if step == 0:
                gy1, gy2 = int(0.70 * h), int(0.90 * h)
                masks[0, gy1:gy2, 80:160] = True
                masks[1, gy1:gy2, 40:180] = True
                return DetectionOutput(
                    masks=masks,
                    boxes_xyxy=np.array([[80, gy1, 160, gy2], [40, gy1, 180, gy2]], dtype=np.float32),
                    confidences=np.array([0.85, 0.80], dtype=np.float32),
                    class_ids=np.array([1, 0], dtype=int),
                    class_names=["excavator grapple", "wooden log"],
                    roles=["grapple", "timber"],
                )
            masks[0, 5:25, 80:160] = True
            return DetectionOutput(
                masks=masks[:1],
                boxes_xyxy=np.array([[80, 5, 160, 25]], dtype=np.float32),
                confidences=np.array([0.85], dtype=np.float32),
                class_ids=np.array([1], dtype=int),
                class_names=["excavator grapple"],
                roles=["grapple"],
            )

    monkeypatch.setattr(run_eval, "TimberDetector", _StubEvalDetector)

    summary = run_eval.run_evaluation(
        config_path=cfg_path,
        output_dir=out_dir,
        sweep_images_override=[str(kf_dir / "20261212_131838" / "frame_000001.jpg")],
        sweep_confs=[0.20, 0.05],
        dataset_manifest_path=manifest_path,
    )

    assert len(summary["rear_audit"]) == 1
    assert summary["rear_audit"][0]["total_count"] >= 3
    assert "stack_logs_count" in summary["rear_audit"][0]
    assert "floor_poles_count" in summary["rear_audit"][0]
    assert len(summary["video_loading"]) == 2
    by_vid = {row["video_name"]: row for row in summary["video_loading"]}
    assert by_vid["20261212_131838.mp4"]["roi_profile"] == "landscape_side"
    assert by_vid["20261212_132807.mp4"]["roi_profile"] == "portrait_side"
    assert by_vid["20261212_131838.mp4"]["total_count"] == 1
    assert by_vid["20261212_132807.mp4"]["total_count"] == 1
    assert "pan_paused_frames" in by_vid["20261212_131838.mp4"]

    sweep = summary["confidence_sweep"][0]["thresholds"]
    assert sweep[0]["roles"]["timber"]["count"] == 0
    assert sweep[1]["roles"]["timber"]["count"] == 1
    assert summary["dataset_summary"]["total_keyframes"] == 1

    assert Path(summary["summary_json_path"]).exists()
    assert Path(summary["summary_md_path"]).exists()
