"""Verification tests for scripts.prepare_dataset and scripts.train_yolo_seg."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Optional

import cv2
import numpy as np
import pytest
import yaml

from scripts import prepare_dataset as prep_mod
from scripts import train_yolo_seg as train_mod
from src.detector import DetectionOutput
from src.schemas import AppConfig


def _write_dummy_jpg(path: Path, width: int = 320, height: int = 240, circles: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((height, width, 3), 35, dtype=np.uint8)
    if circles:
        for cx, cy, r in ((90, 120, 28), (160, 120, 28), (230, 120, 28)):
            cv2.circle(img, (cx, cy), r, (120, 165, 205), -1)
            cv2.circle(img, (cx, cy), r, (40, 50, 70), 2)
    assert cv2.imwrite(str(path), img)


def test_prepare_dataset_clip_level_split_and_prelabel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Dataset builder splits strictly at clip level and emits valid normalized YOLO-seg polygons."""
    kf_dir = tmp_path / "keyframes"
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "dataset"

    for clip in ("clip_a", "clip_b", "clip_c"):
        for idx in range(1, 4):
            _write_dummy_jpg(kf_dir / clip / f"frame_{idx:06d}.jpg")

    _write_dummy_jpg(raw_dir / "20261212_133119.jpg", width=400, height=300, circles=True)
    _write_dummy_jpg(raw_dir / "20261212_133121.jpg", width=400, height=300, circles=True)

    class _StubPrelabelDetector:
        def __init__(self, cfg: AppConfig) -> None:
            self.config = cfg

        def detect_frame(
            self,
            frame_bgr: np.ndarray,
            target_roles: tuple[str, ...] = ("timber", "grapple"),
            conf=None,
        ) -> DetectionOutput:
            h, w = frame_bgr.shape[:2]
            masks = np.zeros((2, h, w), dtype=bool)
            masks[0, 60:140, 40:220] = True
            masks[1, 20:90, 120:180] = True
            return DetectionOutput(
                masks=masks,
                boxes_xyxy=np.array([[40, 60, 220, 140], [120, 20, 180, 90]], dtype=np.float32),
                confidences=np.array([0.8, 0.75], dtype=np.float32),
                class_ids=np.array([0, 1], dtype=int),
                class_names=["wooden log", "excavator grapple"],
                roles=["timber", "grapple"],
            )

        def segment_rear_logs(self, image_bgr: np.ndarray, conf=None) -> DetectionOutput:
            h, w = image_bgr.shape[:2]
            return DetectionOutput.empty(h, w)

    monkeypatch.setattr(prep_mod, "TimberDetector", _StubPrelabelDetector)

    cfg_path = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"
    manifest = prep_mod.prepare_dataset(
        keyframes_dir=kf_dir,
        raw_dir=raw_dir,
        out_dir=out_dir,
        config_path=cfg_path,
        val_videos=["clip_b"],
        val_raw_images=["20261212_133121"],
        prelabel=True,
    )

    assert manifest["split_strategy"] == "video_clip_level"
    assert manifest["train_clips"] == ["clip_a", "clip_c"]
    assert manifest["val_clips"] == ["clip_b"]

    train_stems = {p.stem for p in (out_dir / "images" / "train").glob("*.jpg")}
    val_stems = {p.stem for p in (out_dir / "images" / "val").glob("*.jpg")}
    assert train_stems.isdisjoint(val_stems)
    assert all(s.startswith("clip_b_") or s == "20261212_133121" for s in val_stems)
    assert not any(s.startswith("clip_b_") for s in train_stems)

    data_yaml = yaml.safe_load((out_dir / "data.yaml").read_text(encoding="utf-8"))
    assert data_yaml["names"] == {0: "timber", 1: "grapple", 2: "rear_log_end"}

    # Validate YOLO-seg polygon syntax across generated label files
    label_files = list((out_dir / "labels" / "train").glob("*.txt")) + list(
        (out_dir / "labels" / "val").glob("*.txt")
    )
    assert len(label_files) == len(train_stems) + len(val_stems)
    for lbl in label_files:
        for line in lbl.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            cls_id = int(parts[0])
            coords = [float(x) for x in parts[1:]]
            assert cls_id in (0, 1, 2)
            assert len(coords) >= 6 and len(coords) % 2 == 0
            assert all(0.0 <= c <= 1.0 for c in coords)

    assert json.loads((out_dir / "dataset_manifest.json").read_text(encoding="utf-8"))["counts"]["total_annotations"] > 0


def test_train_yolo_seg_validates_and_exports_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """train_yolo_seg rejects missing/unlabeled datasets and copies best.pt cleanly when mocked."""
    ds_dir = tmp_path / "ds"
    for split in ("train", "val"):
        _write_dummy_jpg(ds_dir / "images" / split / "sample.jpg")
        (ds_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        (ds_dir / "labels" / split / "sample.txt").write_text("", encoding="utf-8")

    data_yaml = ds_dir / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(ds_dir),
                "train": "images/train",
                "val": "images/val",
                "names": {0: "timber", 1: "grapple", 2: "rear_log_end"},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="No non-empty training label"):
        train_mod._validate_dataset_yaml(data_yaml)

    # Populate valid label and mock ultralytics.YOLO
    (ds_dir / "labels" / "train" / "sample.txt").write_text(
        "0 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5\n",
        encoding="utf-8",
    )
    (ds_dir / "labels" / "val" / "sample.txt").write_text(
        "0 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5\n",
        encoding="utf-8",
    )

    fake_run_dir = tmp_path / "runs" / "segment" / "exp"
    fake_weights = fake_run_dir / "weights" / "best.pt"
    fake_weights.parent.mkdir(parents=True, exist_ok=True)
    fake_weights.write_bytes(b"FAKE_YOLO_WEIGHTS")

    class _FakeYOLO:
        def __init__(self, weights: str) -> None:
            self.weights = weights
            self.trainer = SimpleNamespace(best=str(fake_weights), save_dir=str(fake_run_dir))

        def train(self, **kwargs):
            return SimpleNamespace(save_dir=str(fake_run_dir))

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=_FakeYOLO))
    exported = tmp_path / "models" / "best.pt"
    out = train_mod.train_yolo_seg(
        data_yaml=data_yaml,
        model_weights="yolo11s-seg.pt",
        epochs=1,
        batch=2,
        device="cpu",
        output_path=exported,
    )
    assert out == exported
    assert exported.exists()
    assert exported.read_bytes() == b"FAKE_YOLO_WEIGHTS"


def test_validate_dataset_yaml_relative_path_without_path_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A relative data.yaml with no `path:` key resolves against its own folder, not twice."""
    ds_dir = tmp_path / "data" / "video_dataset"
    for split in ("train", "val"):
        _write_dummy_jpg(ds_dir / "images" / split / "a.jpg")
        (ds_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        (ds_dir / "labels" / split / "a.txt").write_text(
            "0 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5\n", encoding="utf-8"
        )
    (ds_dir / "data.yaml").write_text(
        yaml.safe_dump({"train": "images/train", "val": "images/val", "names": {0: "timber"}}),
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    stats = train_mod._validate_dataset_yaml(Path("data/video_dataset/data.yaml"))
    assert stats["train_images"] == 1
    assert stats["val_labels"] == 1


def test_prepare_dataset_burst_grouping_and_skip_occluded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Burst photos within burst_window_sec stay in one split and occluded/blurry frames are skipped."""
    kf_dir = tmp_path / "keyframes"
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "dataset"

    # Write sharp textured keyframes (checkerboard noise) vs one flat occluded frame
    def _write_sharp(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(0)
        img = rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8)
        assert cv2.imwrite(str(path), img)

    _write_sharp(kf_dir / "20261212_131838" / "frame_000001.jpg")
    _write_dummy_jpg(kf_dir / "20261212_131838" / "frame_000002.jpg")  # flat uniform -> occluded
    _write_sharp(kf_dir / "20261212_132901" / "frame_000001.jpg")

    # Burst trio within 2 seconds: MUST stay in the exact same split!
    _write_sharp(raw_dir / "20261212_133119.jpg")
    _write_sharp(raw_dir / "20261212_133120.jpg")
    _write_sharp(raw_dir / "20261212_133121.jpg")

    # Verify burst grouping directly
    groups = prep_mod.group_items_by_burst_window(
        [
            ("clip", "20261212_131838"),
            ("clip", "20261212_132901"),
            ("raw", "20261212_133119"),
            ("raw", "20261212_133120"),
            ("raw", "20261212_133121"),
        ],
        burst_window_sec=120.0,
    )
    burst_group = [g for g in groups if ("raw", "20261212_133119") in g][0]
    assert set(burst_group) == {
        ("raw", "20261212_133119"),
        ("raw", "20261212_133120"),
        ("raw", "20261212_133121"),
    }

    seen_timber_confs: list[Optional[float]] = []

    class _StubDetector:
        mode = "zero_shot"

        def __init__(self, cfg: AppConfig) -> None:
            self.config = cfg

        def detect_frame(self, frame_bgr: np.ndarray, target_roles=(), conf=None) -> DetectionOutput:
            h, w = frame_bgr.shape[:2]
            if target_roles == ("timber",):
                seen_timber_confs.append(conf)
                mask = np.zeros((1, h, w), dtype=bool)
                mask[0, 50:150, 50:200] = True
                return DetectionOutput(
                    masks=mask,
                    boxes_xyxy=np.array([[50, 50, 200, 150]], dtype=np.float32),
                    confidences=np.array([0.07], dtype=np.float32),
                    class_ids=np.array([0], dtype=int),
                    class_names=["wooden log"],
                    roles=["timber"],
                )
            return DetectionOutput.empty(h, w)

        def segment_rear_logs(self, image_bgr: np.ndarray, conf=None) -> DetectionOutput:
            h, w = image_bgr.shape[:2]
            return DetectionOutput.empty(h, w)

    monkeypatch.setattr(prep_mod, "TimberDetector", _StubDetector)
    cfg_path = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"
    manifest = prep_mod.prepare_dataset(
        keyframes_dir=kf_dir,
        raw_dir=raw_dir,
        out_dir=out_dir,
        config_path=cfg_path,
        burst_window_sec=120.0,
        skip_occluded=True,
        prelabel=True,
        timber_prelabel_conf=0.06,
    )

    assert manifest["counts"]["skipped_occluded"] == 1
    assert manifest["counts"]["skipped_occluded_files"] == ["20261212_131838/frame_000002.jpg"]
    # Burst trio must never split across train and val
    in_train = {"20261212_133119", "20261212_133120", "20261212_133121"} <= set(manifest["train_raw_images"])
    in_val = {"20261212_133119", "20261212_133120", "20261212_133121"} <= set(manifest["val_raw_images"])
    assert in_train ^ in_val
    assert seen_timber_confs and all(c == pytest.approx(0.06) for c in seen_timber_confs)

