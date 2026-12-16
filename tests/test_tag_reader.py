"""Verification tests for src.tag_reader and scripts.run_tag_reader."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts import run_tag_reader
from src.tag_reader import TagReadReport, TagReaderPipeline, read_tag_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_tag_reader_synthetic_tag_and_panel_rejection(tmp_path: Path) -> None:
    """TagReaderPipeline detects circular yellow tags + painted IDs and ignores solid yellow panels."""
    h, w = 600, 800
    img = np.full((h, w, 3), 45, dtype=np.uint8)

    # Dark warm wood end-face on the left with a bright yellow circular tag and white painted ID
    cv2.circle(img, (240, 300), 115, (52, 62, 74), -1)  # dark wood end-face
    cv2.circle(img, (215, 290), 26, (0, 215, 250), -1)  # bright yellow circular tag (d=52 -> 0.087*600)
    cv2.putText(img, "50570", (245, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (245, 245, 245), 2)

    # Solid yellow excavator panel on the right with a brighter yellow circular blob inside it (must be rejected!)
    cv2.rectangle(img, (520, 120), (760, 480), (0, 190, 235), -1)
    cv2.circle(img, (640, 300), 26, (0, 230, 255), -1)

    img_path = tmp_path / "synthetic_yard.jpg"
    assert cv2.imwrite(str(img_path), img)

    pipeline = TagReaderPipeline()
    report = pipeline.process_image(img_path, output_dir=tmp_path / "out", session_id="syn_tags")

    assert isinstance(report, TagReadReport)
    assert report.tagged_log_count == 1
    tag = report.tags[0]
    assert tag.center_xy[0] == pytest.approx(215.0, abs=4.0)
    assert tag.center_xy[1] == pytest.approx(290.0, abs=4.0)
    assert tag.diameter_px == pytest.approx(52.0, abs=6.0)
    assert Path(tag.crop_path).exists()
    assert tag.parent_end_crop_path is not None and Path(tag.parent_end_crop_path).exists()
    assert tag.painted_id_crop_path is not None and Path(tag.painted_id_crop_path).exists()
    assert report.annotated_image_path is not None and Path(report.annotated_image_path).exists()
    assert report.report_path is not None and Path(report.report_path).exists()

    parsed = json.loads(Path(report.report_path).read_text(encoding="utf-8"))
    assert parsed["tagged_log_count"] == 1


def test_tag_reader_real_yard_image_133406(tmp_path: Path) -> None:
    """TagReaderPipeline detects yellow SUN tags on real yard photo 20261212_133406.jpg."""
    real_img = PROJECT_ROOT / "data" / "raw" / "20261212_133406.jpg"
    if not real_img.exists():
        pytest.skip("Real yard image 20261212_133406.jpg not present")

    out_dir = tmp_path / "tag_eval"
    rc = run_tag_reader.main(
        [
            "--image",
            str(real_img),
            "--output-dir",
            str(out_dir),
            "--session-id",
            "test_133406",
        ]
    )
    assert rc == 0
    rep_path = out_dir / "reports" / "test_133406_tags_report.json"
    snap_path = out_dir / "snapshots" / "test_133406_tags.jpg"
    assert rep_path.exists()
    assert snap_path.exists()

    payload = json.loads(rep_path.read_text(encoding="utf-8"))
    assert payload["tagged_log_count"] >= 8
    assert payload["metadata"]["painted_id_crops_count"] >= 8


def test_read_tag_text_needs_agreement() -> None:
    """A tag number is reported only when rotations agree; a split vote reads as nothing."""
    crop = np.zeros((60, 60, 3), dtype=np.uint8)

    def _reader(numbers: list[str]):
        replies = iter(numbers)
        state = {"top": True}

        def _recognize(_line):
            top, state["top"] = state["top"], not state["top"]
            return ("SUN", 0.99) if top else (next(replies, ""), 0.99)

        return _recognize

    assert read_tag_text(crop, _reader(["643", "643", "643"]), "SUN") == "SUN 643"
    assert read_tag_text(crop, _reader(["643"]), "SUN") is None
    assert read_tag_text(crop, _reader(["643", "643", "648", "648"]), "SUN") is None
