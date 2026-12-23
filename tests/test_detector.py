"""Verification tests for src.detector contracts and lightweight helpers."""

from __future__ import annotations

import threading
import types

import numpy as np
import supervision as sv
import torch

from src.detector import DetectionOutput, TimberDetector
from src.schemas import AppConfig


def test_detection_output_empty_and_supervision() -> None:
    """Empty DetectionOutput converts cleanly to an empty sv.Detections."""
    empty = DetectionOutput.empty(height=120, width=160)
    assert len(empty) == 0
    assert empty.masks.shape == (0, 120, 160)
    assert empty.masks.dtype == bool
    assert empty.boxes_xyxy.shape == (0, 4)

    sv_det = empty.to_supervision()
    assert isinstance(sv_det, sv.Detections)
    assert len(sv_det) == 0


def test_detection_output_filter_by_role_and_supervision() -> None:
    """filter_by_role isolates target role and preserves alignment."""
    masks = np.zeros((2, 50, 60), dtype=bool)
    masks[0, 5:15, 5:45] = True
    masks[1, 20:40, 10:30] = True

    det = DetectionOutput(
        masks=masks,
        boxes_xyxy=np.array([[5, 5, 45, 15], [10, 20, 30, 40]], dtype=np.float32),
        confidences=np.array([0.9, 0.7], dtype=np.float32),
        class_ids=np.array([0, 4], dtype=int),
        class_names=["wooden log", "excavator grapple"],
        roles=["timber", "grapple"],
    )

    timber_only = det.filter_by_role("timber")
    assert len(timber_only) == 1
    assert timber_only.roles == ["timber"]
    assert timber_only.class_names == ["wooden log"]
    assert timber_only.masks.shape == (1, 50, 60)

    none_only = det.filter_by_role("rear_log_end")
    assert len(none_only) == 0
    assert none_only.masks.shape == (0, 50, 60)

    sv_det = det.to_supervision()
    assert len(sv_det) == 2
    assert sv_det.mask is not None and sv_det.mask.shape == (2, 50, 60)
    assert list(sv_det.data["role"]) == ["timber", "grapple"]


def test_custom_class_to_role_mapping() -> None:
    """TimberDetector maps custom class names to canonical roles cleanly."""
    det = object.__new__(TimberDetector)
    det.config = AppConfig()
    assert det._map_custom_class_to_role("wooden log") == "timber"
    assert det._map_custom_class_to_role("excavator grapple") == "grapple"
    assert det._map_custom_class_to_role("jcb arm") == "grapple"
    assert det._map_custom_class_to_role("round log end") == "rear_log_end"
    assert det._map_custom_class_to_role("unknown_object") == "timber"


def _detector_with_sam(predict) -> TimberDetector:
    """A detector that has only what ``masks_at_points`` uses: a SAM model and the inference lock."""
    detector = TimberDetector.__new__(TimberDetector)
    detector.sam_model = types.SimpleNamespace(predict=predict)
    detector.sam_is_fastsam = False
    detector._infer_lock = threading.Lock()
    return detector


def _sam_result(count: int, height: int = 8, width: int = 8):
    masks = types.SimpleNamespace(data=torch.ones((count, height, width), dtype=torch.bool))
    return [types.SimpleNamespace(masks=masks)]


def test_masks_at_points_asks_in_small_batches_without_sams_own_confidence_filter() -> None:
    calls: list[dict] = []

    def predict(image, points, labels, conf, verbose):
        calls.append({"shape": image.shape, "n": len(points), "conf": conf, "first": points[0]})
        return _sam_result(len(points))

    detector = _detector_with_sam(predict)
    photo = np.zeros((2000, 3000, 3), dtype=np.uint8)
    answer = detector.masks_at_points(photo, [(float(i), 10.0) for i in range(70)], long_side=1000)

    assert answer is not None
    masks, scale = answer
    assert abs(scale - 1000 / 3000) < 1e-9
    assert masks.shape == (70, 8, 8) and masks.dtype == np.uint8
    assert [c["n"] for c in calls] == [32, 32, 6]  # bounded batches
    assert all(c["conf"] == 0.0 for c in calls)  # SAM must not drop the masks it is unsure of
    assert calls[0]["shape"][:2] == (667, 1000)  # prompts go to the shrunk photo
    assert calls[1]["first"] == [32 * scale, 10.0 * scale]  # and are scaled with it


def test_masks_at_points_does_not_enlarge_a_small_photo() -> None:
    seen: list[tuple] = []

    def predict(image, points, labels, conf, verbose):
        seen.append(image.shape[:2])
        return _sam_result(len(points))

    answer = _detector_with_sam(predict).masks_at_points(np.zeros((300, 400, 3), np.uint8), [(5.0, 5.0)])
    assert answer is not None and answer[1] == 1.0
    assert seen == [(300, 400)]


def test_masks_at_points_gives_none_when_sam_cannot_answer() -> None:
    photo = np.zeros((100, 100, 3), dtype=np.uint8)
    points = [(10.0, 10.0), (20.0, 20.0)]

    no_sam = _detector_with_sam(lambda **kw: None)
    no_sam.sam_model = None
    assert no_sam.masks_at_points(photo, points) is None

    fast = _detector_with_sam(lambda **kw: None)
    fast.sam_is_fastsam = True  # FastSAM takes no point prompts
    assert fast.masks_at_points(photo, points) is None

    assert _detector_with_sam(lambda **kw: None).masks_at_points(photo, []) is None

    def boom(**kw):
        raise MemoryError("not enough memory")

    assert _detector_with_sam(boom).masks_at_points(photo, points) is None  # a second opinion never fails the audit

    def short(image, points, labels, conf, verbose):
        return _sam_result(len(points) - 1)  # a mask missing: the rest could not be matched to their prompts

    assert _detector_with_sam(short).masks_at_points(photo, points) is None
    assert _detector_with_sam(lambda **kw: [types.SimpleNamespace(masks=None)]).masks_at_points(photo, points) is None
