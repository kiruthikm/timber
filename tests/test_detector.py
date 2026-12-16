"""Verification tests for src.detector contracts and lightweight helpers."""

from __future__ import annotations

import numpy as np
import supervision as sv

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
