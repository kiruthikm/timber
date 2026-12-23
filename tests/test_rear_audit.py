"""Verification tests for src.rear_audit."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from PIL import Image

from src.detector import DetectionOutput, TimberDetector
from src.rear_audit import (
    RearAuditPipeline,
    _EXPOSURE_FLOOR_GREY,
    _EXPOSURE_MAX_GAIN,
    _LogCandidate,
    _OFF_STACK_GREEN,
    _OFF_STACK_MIN_CIRCLES,
    _Outline,
    _RESCUE_STARTS,
    _crescent_ratio,
    _mask_disc,
    _share_inside,
    _edge_seeds,
    _outline_is_an_edge_log,
    _lift_exposure,
    _looks_like_log_stack,
    _cut_off_circles,
    _interior_green,
    _vote_circles,
    _polish_outline,
    _free_space_seeds,
    _is_overlapping_candidate,
    _prepare_snap_image,
    _rim_edge_cover,
    _snap_outline,
    load_image_bgr,
)
from src.schemas import AppConfig, RearAuditReport
from src.volume import quarter_girth_cft


class _MockRearDetector:
    """Deterministic mock detector returning preset rear_log_end masks."""

    def __init__(self, output: DetectionOutput) -> None:
        self._output = output
        self.calls = 0

    def segment_rear_logs(self, image_bgr: np.ndarray, conf=None) -> DetectionOutput:
        self.calls += 1
        return self._output


def test_load_image_bgr_respects_exif_orientation(tmp_path: Path) -> None:
    """EXIF orientation tag 6 (90 CW display) is transposed upright on load."""
    # Create a landscape 40x20 raw image with top half red (in RGB) and bottom half blue
    rgb = np.zeros((20, 40, 3), dtype=np.uint8)
    rgb[:10, :, 0] = 255
    rgb[10:, :, 2] = 255
    img = Image.fromarray(rgb)
    exif = img.getexif()
    exif[274] = 6  # Rotate 270 CW / 90 CCW stored -> upright should be 40x20 portrait (H=40, W=20)
    out_path = tmp_path / "rotated.jpg"
    img.save(out_path, exif=exif)

    loaded = load_image_bgr(out_path)
    assert loaded.shape == (40, 20, 3)


def test_rear_audit_pipeline_detects_thin_logs_and_writes_outputs(tmp_path: Path) -> None:
    """RearAuditPipeline measures circular masks, flags THIN outliers, and saves snapshot/JSON."""
    h, w = 300, 400
    img = np.full((h, w, 3), 40, dtype=np.uint8)
    img_path = tmp_path / "rear_test.jpg"
    assert cv2.imwrite(str(img_path), img)

    # 3 normal logs (radius 30 -> diam ~60) and 1 thin log (radius 15 -> diam ~30 < 0.75 * 60 = 45)
    specs = [
        (100, 120, 30, 0.90),
        (200, 120, 30, 0.88),
        (300, 120, 30, 0.85),
        (150, 220, 15, 0.80),
    ]
    masks = np.zeros((len(specs), h, w), dtype=bool)
    boxes = np.zeros((len(specs), 4), dtype=np.float32)
    confs = np.zeros((len(specs),), dtype=np.float32)
    for i, (cx, cy, r, c) in enumerate(specs):
        canvas = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(canvas, (cx, cy), r, 1, -1)
        masks[i] = canvas.astype(bool)
        boxes[i] = [cx - r, cy - r, cx + r, cy + r]
        confs[i] = c

    det_out = DetectionOutput(
        masks=masks,
        boxes_xyxy=boxes,
        confidences=confs,
        class_ids=np.zeros((len(specs),), dtype=int),
        class_names=["round log end"] * len(specs),
        roles=["rear_log_end"] * len(specs),
    )

    cfg = AppConfig()
    cfg.rear_audit.pixel_to_cm = 0.5
    mock_det = _MockRearDetector(det_out)
    pipeline = RearAuditPipeline(
        config=cfg,
        detector=mock_det,  # type: ignore[arg-type]
        enable_hybrid_fallback=False,
    )

    out_dir = tmp_path / "out"
    report = pipeline.audit_image(img_path, output_dir=out_dir, session_id="unit_rear")

    assert isinstance(report, RearAuditReport)
    assert mock_det.calls == 1
    assert report.total_count == 4
    assert report.median_diameter_px == pytest.approx(60.0, abs=3.0)
    assert report.thin_count == 1
    assert sum(1 for log in report.logs if log.size_flag == "THIN") == 1
    assert sum(1 for log in report.logs if log.size_flag == "NORMAL") == 3
    assert all(log.diameter_cm is not None for log in report.logs)

    assert report.annotated_image_path is not None
    assert Path(report.annotated_image_path).exists()
    assert report.report_path is not None
    report_file = Path(report.report_path)
    assert report_file.exists()
    parsed = json.loads(report_file.read_text(encoding="utf-8"))
    assert parsed["total_count"] == 4
    assert parsed["thin_count"] == 1
    assert parsed["metadata"]["hybrid_fallback_used"] is False


def _grid_scene(missing_log: bool, middle_shade: int = 95) -> tuple[np.ndarray, list[_LogCandidate]]:
    """A 3x3 grid of lit log ends on dark gaps. The middle one is a faint log or an empty gap.

    Returns the photo and the eight outer logs as already-accepted candidates. ``middle_shade`` is
    the brightness of the middle log (the outer ones are 150; the gaps are 28).
    """
    image = np.full((700, 700, 3), 28, dtype=np.uint8)
    radius, centres = 70, [(160 + 170 * i, 160 + 170 * j) for j in range(3) for i in range(3)]
    existing: list[_LogCandidate] = []
    for cx, cy in centres:
        is_middle = (cx, cy) == (330, 330)
        if is_middle and not missing_log:
            continue  # an empty gap
        shade = middle_shade if is_middle else 150  # the middle log is dimmer, so the circle finders skip it
        cv2.circle(image, (cx, cy), radius, (shade * 0.8, shade * 0.9, shade), -1, cv2.LINE_AA)
        cv2.circle(image, (cx, cy), 48, (shade * 0.6, shade * 0.7, shade * 0.8), 2, cv2.LINE_AA)  # growth ring
        if not is_middle:
            existing.append(
                _LogCandidate(
                    center_xy=(float(cx), float(cy)),
                    diameter_px=2.0 * radius,
                    circularity=0.9,
                    area_px=math.pi * radius * radius,
                    confidence=0.45,
                    method="hough",
                )
            )
    return cv2.GaussianBlur(image, (0, 0), 1.2), existing


def _rescue_pipeline() -> RearAuditPipeline:
    cfg = AppConfig()
    cfg.rear_audit.min_area_px = 200
    return RearAuditPipeline(
        config=cfg,
        detector=_MockRearDetector(DetectionOutput.empty(700, 700)),  # type: ignore[arg-type]
        enable_hybrid_fallback=False,
    )


def test_free_space_seeds_find_the_hole_where_a_log_is_missing() -> None:
    """The middle of a ring of logs is a seed; a full grid, with only small gaps, has none."""
    _, around_hole = _grid_scene(missing_log=True)
    seeds = _free_space_seeds(around_hole)
    assert any(math.hypot(x - 330, y - 330) < 25 for x, y in seeds)

    full = around_hole + [
        _LogCandidate((330.0, 330.0), 140.0, 0.9, math.pi * 70**2, 0.45, "hough")
    ]
    assert not any(math.hypot(x - 330, y - 330) < 25 for x, y in _free_space_seeds(full))


def test_rescue_adds_a_faint_log_in_a_hole_and_leaves_accepted_logs_alone() -> None:
    """A log with a visible outline in the hole is added; the eight accepted logs are untouched."""
    image, existing = _grid_scene(missing_log=True)
    rescued = _rescue_pipeline()._rescue_missed_logs(image, list(existing), [])

    assert len(rescued) == len(existing) + 1
    assert all(a is b for a, b in zip(rescued, existing))  # same objects, same sizes, same places
    added = rescued[-1]
    assert added.method == "rescue"
    assert math.hypot(added.center_xy[0] - 330, added.center_xy[1] - 330) < 12
    assert added.diameter_px == pytest.approx(140.0, rel=0.15)


def _edge_scene() -> tuple[np.ndarray, list[_LogCandidate]]:
    """Four columns of logs in three rows with the bottom-right one gone and a dim log at the bottom.

    The dim log at (330, 500) has the open floor on its right, so the hole it leaves is open
    to one side by more than a hole inside the stack is.
    """
    image = np.full((700, 900, 3), 28, dtype=np.uint8)
    radius, existing = 70, []
    for j, cy in enumerate((160, 330, 500)):
        for i, cx in enumerate((160, 330, 500, 670)):
            if (i, j) == (3, 2):
                continue
            is_dim = (i, j) == (1, 2)
            shade = 95 if is_dim else 150
            cv2.circle(image, (cx, cy), radius, (shade * 0.8, shade * 0.9, shade), -1, cv2.LINE_AA)
            cv2.circle(image, (cx, cy), 48, (shade * 0.6, shade * 0.7, shade * 0.8), 2, cv2.LINE_AA)
            if not is_dim:
                existing.append(
                    _LogCandidate((float(cx), float(cy)), 2.0 * radius, 0.9, math.pi * radius * radius, 0.45, "hough")
                )
    return cv2.GaussianBlur(image, (0, 0), 1.2), existing


def test_rescue_finds_a_dim_log_at_the_edge_of_the_stack(monkeypatch: pytest.MonkeyPatch) -> None:
    """A hole open towards the floor is searched from a grid of starts, which finds the log in it."""
    image, existing = _edge_scene()
    rescued = _rescue_pipeline()._rescue_missed_logs(image, list(existing), [])

    added = [c for c in rescued if c.method == "rescue"]
    assert len(added) == 1
    assert math.hypot(added[0].center_xy[0] - 330, added[0].center_xy[1] - 500) < 12
    assert added[0].diameter_px == pytest.approx(140.0, rel=0.15)

    # With only the usual few starts the snap does not reach this log, so the grid is what finds it
    # (the separate outer-edge search would find this clear log too, so it is switched off here).
    monkeypatch.setattr("src.rear_audit._RESCUE_EDGE_STARTS", _RESCUE_STARTS)
    monkeypatch.setattr("src.rear_audit._edge_seeds", lambda *args: [])
    assert _rescue_pipeline()._rescue_missed_logs(image, list(existing), []) == existing


def _outer_log_scene(shade: int = 150, radius: int = 70, centre_x: int = 670) -> tuple[np.ndarray, list[_LogCandidate]]:
    """A 3x3 grid of accepted logs with one more log outside the stack, in the middle row.

    The extra log touches the right-hand log and has nothing else around it, so it is open on three
    sides: the usual rescue checks refuse a log like that, and no hole peak forms next to it.
    """
    image, existing = _grid_scene(missing_log=False)
    image = np.pad(image, ((0, 0), (0, 200), (0, 0)), constant_values=28)
    cv2.circle(image, (centre_x, 330), radius, (shade * 0.8, shade * 0.9, shade), -1, cv2.LINE_AA)
    cv2.circle(image, (centre_x, 330), int(0.69 * radius), (shade * 0.6, shade * 0.7, shade * 0.8), 2, cv2.LINE_AA)
    return cv2.GaussianBlur(image, (0, 0), 1.2), existing


def test_rescue_finds_a_log_on_the_outer_edge_of_the_stack() -> None:
    """A clear log beside the stack, open on three sides, is added; the accepted logs stay as they were."""
    image, existing = _outer_log_scene()
    rescued = _rescue_pipeline()._rescue_missed_logs(image, list(existing), [])

    assert len(rescued) == len(existing) + 1
    assert all(a is b for a, b in zip(rescued, existing))
    added = rescued[-1]
    assert added.method == "rescue"
    assert math.hypot(added.center_xy[0] - 670, added.center_xy[1] - 330) < 12
    assert added.diameter_px == pytest.approx(140.0, rel=0.15)


def test_rescue_adds_nothing_beside_the_stack_when_no_log_is_there() -> None:
    image, existing = _outer_log_scene(radius=1)  # a dot, not a log
    assert _rescue_pipeline()._rescue_missed_logs(image, list(existing), []) == existing


def test_edge_rescue_ignores_a_log_of_the_wrong_size() -> None:
    """A log one and a half times the others, touching the stack, is not one of this load's logs."""
    image, existing = _outer_log_scene(radius=105, centre_x=705)
    assert _rescue_pipeline()._rescue_missed_logs(image, list(existing), []) == existing


def test_edge_rescue_ignores_a_faint_log_beside_the_stack() -> None:
    """The outer edge is held to a clearer outline than the inside of the stack."""
    image, existing = _outer_log_scene(shade=52)
    assert _rescue_pipeline()._rescue_missed_logs(image, list(existing), []) == existing


def test_edge_rescue_is_not_anchored_on_circles_the_off_stack_filter_drops(monkeypatch: pytest.MonkeyPatch) -> None:
    """A circle on the truck's side wall must not let a chain of circles grow from it."""
    image, existing = _outer_log_scene()
    beside = next(c for c in existing if c.center_xy == (500.0, 330.0))  # the only log the extra one touches
    pipeline = _rescue_pipeline()
    monkeypatch.setattr(
        pipeline, "_drop_off_stack_circles", lambda img, cands: [c for c in cands if c is not beside]
    )
    assert pipeline._rescue_missed_logs(image, list(existing), []) == existing


def _clear_outline(**changes: float) -> _Outline:
    fields = dict(center_xy=(670.0, 330.0), radius=70.0, edge_cover=0.8, lit_face=0.8, fit_rms=0.05)
    fields.update(changes)
    return _Outline(**fields)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "changes",
    [
        {"radius": 55.0},  # under 0.8x the median radius
        {"radius": 85.0},  # over 1.2x
        {"edge_cover": 0.55, "lit_face": 0.95},  # evidence fine, rim cover under 0.6
        {"edge_cover": 0.95, "lit_face": 0.35},  # evidence fine, lit face under 0.4
        {"edge_cover": 0.6, "lit_face": 0.45},  # cover and lit face pass, evidence 0.525 is under 0.55
        {"fit_rms": 0.09},  # not round enough
        {"center_xy": (760.0, 330.0)},  # a gap of 50 px to the log it should touch (limit 35)
    ],
)
def test_edge_log_check_refuses_each_weak_measure(changes: dict[str, float]) -> None:
    _, existing = _outer_log_scene()
    assert _outline_is_an_edge_log(_clear_outline(), existing, 70.0, (0, 0))
    assert not _outline_is_an_edge_log(_clear_outline(**changes), existing, 70.0, (0, 0))


def test_edge_log_check_does_not_limit_the_open_sector() -> None:
    """The outline above is open on three sides, which the inside-the-stack check would refuse."""
    _, existing = _outer_log_scene()
    from src.rear_audit import _open_sector_deg

    assert _open_sector_deg(670.0, 330.0, 70.0, existing, 140.0) > 200.0
    assert _outline_is_an_edge_log(_clear_outline(), existing, 70.0, (0, 0))


def test_edge_log_check_reads_centres_in_the_photo_not_the_crop() -> None:
    """The snap works on a crop; the offset puts the outline back in photo coordinates."""
    _, existing = _outer_log_scene()
    far_right = [replace(c, center_xy=(c.center_xy[0] + 1000.0, c.center_xy[1])) for c in existing]
    in_crop = _clear_outline()  # centre (670, 330) in the crop, so (1670, 330) in the photo
    assert _outline_is_an_edge_log(in_crop, far_right, 70.0, (1000, 0))
    assert not _outline_is_an_edge_log(in_crop, far_right, 70.0, (0, 0))


def test_edge_seeds_sit_in_free_space_inside_the_photo() -> None:
    _, existing = _grid_scene(missing_log=True)
    seeds = _edge_seeds(existing, 70.0, (700, 700))
    assert seeds
    for x, y in seeds:
        assert 0 <= x < 700 and 0 <= y < 700
        gaps = [math.hypot(x - c.center_xy[0], y - c.center_xy[1]) - 70.0 for c in existing]
        assert min(gaps) >= 35.0 - 1e-6  # half a radius clear of every accepted log
    # nearby seeds are merged
    assert all(math.hypot(a[0] - b[0], a[1] - b[1]) > 35.0 for i, a in enumerate(seeds) for b in seeds[i + 1 :])


def test_edge_seeds_are_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    _, existing = _grid_scene(missing_log=True)
    monkeypatch.setattr("src.rear_audit._EDGE_MAX_SEEDS", 5)
    assert len(_edge_seeds(existing, 70.0, (700, 700))) == 5


def _disc_mask(shape_hw: tuple[int, int], scale: float, x: float, y: float, diameter: float) -> np.ndarray:
    """A filled disc on a canvas ``scale`` times the photo's size (what SAM hands back)."""
    mask = np.zeros((round(shape_hw[0] * scale), round(shape_hw[1] * scale)), dtype=np.uint8)
    cv2.circle(mask, (round(x * scale), round(y * scale)), max(1, round(0.5 * diameter * scale)), 1, -1)
    return mask


class _SamStub:
    """Answers the point prompts like SAM: each point gets the first prepared mask that holds it."""

    def __init__(self, masks: list[np.ndarray], scale: float = 0.5) -> None:
        self._masks, self.scale, self.calls, self.points = masks, scale, 0, []

    def segment_rear_logs(self, image_bgr: np.ndarray, conf=None) -> DetectionOutput:
        return DetectionOutput.empty(*image_bgr.shape[:2])  # the model finds no log ends

    def masks_at_points(self, image_bgr: np.ndarray, points, long_side: int = 1024):
        self.calls += 1
        self.points = list(points)
        out = np.zeros((len(points),) + self._masks[0].shape, dtype=np.uint8)
        for k, (x, y) in enumerate(points):
            for mask in self._masks:
                row, col = round(y * self.scale), round(x * self.scale)
                if 0 <= row < mask.shape[0] and 0 <= col < mask.shape[1] and mask[row, col]:
                    out[k] = mask
                    break
        return out, self.scale


def _sam_pipeline(masks: list[np.ndarray] | None) -> tuple[RearAuditPipeline, _SamStub | None]:
    pipeline = _rescue_pipeline()
    stub = None if masks is None else _SamStub(masks)
    if stub is not None:
        pipeline.detector = stub  # type: ignore[assignment]
    return pipeline, stub


def test_mask_disc_reads_centre_size_and_roundness_of_the_piece_under_the_point() -> None:
    mask = _disc_mask((400, 400), 1.0, 150, 120, 100)
    cv2.circle(mask, (330, 300), 30, 1, -1)  # another piece, not under the point
    disc = _mask_disc(mask, 150, 120)
    assert disc is not None
    assert disc.center_xy == pytest.approx((150, 120), abs=1.0)
    assert disc.diameter_px == pytest.approx(100, rel=0.03)
    assert disc.roundness > 0.97
    assert _mask_disc(mask, 250, 250) is None  # a point outside every mask
    assert _mask_disc(mask, 900, 900) is None  # or outside the photo
    tiny = np.zeros((50, 50), dtype=np.uint8)
    tiny[10:13, 10:13] = 1
    assert _mask_disc(tiny, 11, 11) is None  # a speck is not a log


def test_mask_disc_scores_a_mask_with_a_tail_or_a_flat_cut_as_not_round() -> None:
    tail = _disc_mask((400, 400), 1.0, 150, 150, 100)
    tail[140:160, 150:380] = 1
    cut = _disc_mask((400, 400), 1.0, 150, 150, 100)
    cut[165:, :] = 0
    for mask in (tail, cut):
        disc = _mask_disc(mask, 150, 140)
        assert disc is not None and disc.roundness < 0.85


def test_sam_check_adds_a_clean_round_log_the_finders_missed() -> None:
    image, existing = _grid_scene(missing_log=True)
    pipeline, stub = _sam_pipeline([_disc_mask((700, 700), 0.5, 330, 330, 140)])
    result = pipeline._sam_check_circles(image, list(existing))

    assert len(result) == len(existing) + 1
    assert all(a is b for a, b in zip(result, existing))
    added = result[-1]
    assert added.method == "rescue"
    assert math.hypot(added.center_xy[0] - 330, added.center_xy[1] - 330) < 10
    assert added.diameter_px == pytest.approx(140.0, rel=0.15)
    assert (pipeline.circles_sam_added, pipeline.circles_sam_moved, pipeline.sam_check_ran) == (1, 0, True)
    assert stub is not None and stub.calls == 1 and len(stub.points) >= len(existing)  # every centre was asked


def test_sam_check_moves_a_circle_that_sits_off_its_log_and_leaves_the_rest() -> None:
    image, existing = _grid_scene(missing_log=False)
    off = replace(existing[0], center_xy=(existing[0].center_xy[0], existing[0].center_xy[1] + 40.0))  # 0.29 diameters
    drawn = [off] + existing[1:]
    pipeline, _ = _sam_pipeline([_disc_mask((700, 700), 0.5, 160, 160, 140)])
    result = pipeline._sam_check_circles(image, list(drawn))

    assert len(result) == len(drawn)
    assert all(a is b for a, b in zip(result[1:], drawn[1:])) or {id(c) for c in result[1:]} <= {id(c) for c in drawn}
    moved = next(c for c in result if abs(c.center_xy[0] - 160) < 12 and abs(c.center_xy[1] - 160) < 12)
    assert moved.diameter_px == pytest.approx(140.0, rel=0.15)
    assert (pipeline.circles_sam_moved, pipeline.circles_sam_added) == (1, 0)


@pytest.mark.parametrize(
    ("new_cover", "old_cover", "moves"),
    [(0.9, 0.5, True), (0.7, 0.3, False), (0.9, 0.8, False)],  # weak new rim; new rim not clearly better than the old
)
def test_sam_check_moves_a_circle_only_when_the_image_backs_the_new_place(
    new_cover: float, old_cover: float, moves: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    image, existing = _grid_scene(missing_log=False)
    off = replace(existing[0], center_xy=(existing[0].center_xy[0], existing[0].center_xy[1] + 40.0))
    drawn = [off] + existing[1:]
    answers = iter([new_cover, old_cover])  # the new place is measured first, then the circle it would replace
    monkeypatch.setattr("src.rear_audit._rim_edge_cover", lambda *args: next(answers))
    pipeline, _ = _sam_pipeline([_disc_mask((700, 700), 0.5, 160, 160, 140)])
    result = pipeline._sam_check_circles(image, list(drawn))
    assert (result != drawn) is moves
    assert pipeline.circles_sam_moved == (1 if moves else 0)


def _spilling_circle(existing: list[_LogCandidate], diameter: float = 170.0, at: float = 175.0) -> list[_LogCandidate]:
    """The first log drawn too big and off to one side, so that it spills into the dark gap beside the log."""
    return [replace(existing[0], center_xy=(at, at), diameter_px=diameter)] + existing[1:]


def test_sam_check_shrinks_a_circle_that_spills_into_the_gap_beside_its_log() -> None:
    image, existing = _grid_scene(missing_log=False)
    drawn = _spilling_circle(existing)
    pipeline, _ = _sam_pipeline([_disc_mask((700, 700), 0.5, 160, 160, 140)])  # the log's own outline
    result = pipeline._sam_check_circles(image, list(drawn))

    assert len(result) == len(drawn)
    assert {id(c) for c in result[1:]} <= {id(c) for c in drawn}  # the other logs are untouched
    shrunk = next(c for c in result if abs(c.center_xy[0] - 160) < 12 and abs(c.center_xy[1] - 160) < 12)
    assert shrunk.diameter_px == pytest.approx(140.0, rel=0.12)
    assert (pipeline.circles_sam_shrunk, pipeline.circles_sam_moved, pipeline.circles_sam_added) == (1, 0, 0)


def test_sam_check_keeps_a_big_circle_when_the_mask_is_only_the_logs_heart(monkeypatch: pytest.MonkeyPatch) -> None:
    """Same masks, but the whole circle is wood: the circle is right and the mask found only the middle."""
    image, existing = _grid_scene(missing_log=False)
    cv2.circle(image, (175, 175), 85, (120, 135, 150), -1, cv2.LINE_AA)  # a big log face under the circle
    drawn = _spilling_circle(existing)
    pipeline, _ = _sam_pipeline([_disc_mask((700, 700), 0.5, 160, 160, 140)])
    assert pipeline._sam_check_circles(image, list(drawn)) == drawn
    assert pipeline.circles_sam_shrunk == 0


def test_the_crescent_of_a_spilling_circle_is_darker_than_the_log_face() -> None:
    image, _ = _grid_scene(missing_log=False)
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    spill = _crescent_ratio(grey, (175.0, 175.0), 170.0, (160.0, 160.0), 140.0)
    assert spill is not None and spill < 0.4  # dark gap around a lit log
    cv2.circle(grey, (175, 175), 85, 150, -1)
    wood = _crescent_ratio(grey, (175.0, 175.0), 170.0, (160.0, 160.0), 140.0)
    assert wood is not None and wood == pytest.approx(1.0, abs=0.02)
    assert _crescent_ratio(grey, (175.0, 175.0), 170.0, (175.0, 175.0), 170.0) is None  # no crescent to measure


def test_share_inside_is_the_part_of_the_inner_disc_within_the_outer_one() -> None:
    assert _share_inside((0, 0), 100, (0, 0), 200) == pytest.approx(1.0)
    assert _share_inside((300, 0), 100, (0, 0), 200) == pytest.approx(0.0)
    assert _share_inside((100, 0), 100, (0, 0), 200) == pytest.approx(0.5, abs=0.08)  # half out
    assert 0.8 < _share_inside((33, 0), 150, (0, 0), 170) < 0.85


@pytest.mark.parametrize(
    ("what", "mask_diameter", "mask_centre", "crescent_limit"),
    [
        ("mask not much smaller than the circle", 160.0, (167.0, 167.0), 9.0),
        ("mask over 0.2 diameters off the circle", 100.0, (149.5, 149.5), 9.0),
        ("mask mostly outside the circle", 150.0, (208.0, 175.0), 9.0),
        ("mask too small to be a log of this load", 80.0, (170.0, 170.0), 9.0),
    ],
)
def test_sam_check_does_not_shrink_when_the_mask_is_not_a_smaller_log_inside_the_circle(
    what: str, mask_diameter: float, mask_centre: tuple[float, float], crescent_limit: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("src.rear_audit._SAM_SHRINK_MAX_CRESCENT", crescent_limit)  # so that only the geometry decides
    image, existing = _grid_scene(missing_log=False)
    drawn = _spilling_circle(existing)
    mask = _disc_mask((700, 700), 0.5, mask_centre[0], mask_centre[1], mask_diameter)
    pipeline, _ = _sam_pipeline([mask])
    assert pipeline._sam_check_circles(image, list(drawn)) == drawn, what
    assert pipeline.circles_sam_shrunk == 0


def test_sam_check_does_not_shrink_onto_a_mask_that_is_not_round_enough() -> None:
    image, existing = _grid_scene(missing_log=False)
    drawn = _spilling_circle(existing)
    flat = _disc_mask((700, 700), 0.5, 160, 160, 140)
    flat[:70, :] = 0  # the top cut off by something in front
    disc = _mask_disc(flat, 87, 87)
    assert disc is not None and disc.roundness < 0.80
    pipeline, _ = _sam_pipeline([flat])
    assert pipeline._sam_check_circles(image, list(drawn)) == drawn


def test_sam_check_does_not_move_a_circle_onto_a_mask_that_is_not_a_log_of_this_load() -> None:
    """A clean disc twice the usual size is a gap or a bundle, not the log this circle was drawn on."""
    image, existing = _grid_scene(missing_log=False)
    off = replace(existing[0], center_xy=(existing[0].center_xy[0], existing[0].center_xy[1] + 40.0))
    drawn = [off] + existing[1:]
    pipeline, _ = _sam_pipeline([_disc_mask((700, 700), 0.5, 160, 160, 280)])
    assert pipeline._sam_check_circles(image, list(drawn)) == drawn


def test_sam_check_does_not_move_a_circle_into_its_neighbour() -> None:
    image, existing = _grid_scene(missing_log=False)
    off = replace(existing[0], center_xy=(existing[0].center_xy[0], existing[0].center_xy[1] + 40.0))
    drawn = [off] + existing[1:]
    pipeline, _ = _sam_pipeline([_disc_mask((700, 700), 0.5, 245, 160, 140)])  # half way to the next log
    assert pipeline._sam_check_circles(image, list(drawn)) == drawn


def test_sam_check_adds_no_more_than_its_share_of_the_stack() -> None:
    image = np.full((900, 900, 3), 28, dtype=np.uint8)
    centres = [(160 + 170 * i, 160 + 170 * j) for j in range(4) for i in range(4)]
    missing = {(330, 330), (500, 500), (330, 500)}
    existing, masks = [], []
    for cx, cy in centres:
        cv2.circle(image, (cx, cy), 70, (120, 135, 150), -1, cv2.LINE_AA)
        if (cx, cy) in missing:
            masks.append(_disc_mask((900, 900), 0.5, cx, cy, 140))
        else:
            existing.append(_LogCandidate((float(cx), float(cy)), 140.0, 0.9, math.pi * 70 * 70, 0.45, "hough"))
    pipeline, _ = _sam_pipeline(masks)
    result = pipeline._sam_check_circles(image, list(existing))
    assert len(existing) == 13
    assert pipeline.circles_sam_added == 2 == len(result) - len(existing)  # 15% of 13 is 1, and at least 2 are allowed


def test_sam_check_leaves_a_circle_alone_when_it_is_only_a_little_off_or_the_wrong_size() -> None:
    image, existing = _grid_scene(missing_log=False)
    nudged = replace(existing[0], center_xy=(existing[0].center_xy[0], existing[0].center_xy[1] + 20.0))  # 0.14
    drawn = [nudged] + existing[1:]
    pipeline, _ = _sam_pipeline([_disc_mask((700, 700), 0.5, 160, 160, 140)])
    assert pipeline._sam_check_circles(image, list(drawn)) == drawn
    assert pipeline.circles_sam_moved == 0

    # The mask is 15% bigger than the circle, centred on it: the size is not taken from the mask.
    pipeline, _ = _sam_pipeline([_disc_mask((700, 700), 0.5, 160, 160, 161)])
    assert pipeline._sam_check_circles(image, list(existing)) == existing


def test_sam_check_ignores_a_mask_that_is_not_a_clean_disc() -> None:
    image, existing = _grid_scene(missing_log=True)
    ragged = _disc_mask((700, 700), 0.5, 330, 330, 140)
    ragged[160:172, 165:300] = 1  # a tail along a neighbour, as a mask bleeding into a log's side does
    disc = _mask_disc(ragged, 165, 165)
    assert disc is not None and disc.roundness < 0.85
    pipeline, _ = _sam_pipeline([ragged])
    assert pipeline._sam_check_circles(image, list(existing)) == existing

    off = replace(existing[0], center_xy=(existing[0].center_xy[0], existing[0].center_xy[1] + 40.0))
    drawn = [off] + existing[1:]
    flat = _disc_mask((700, 700), 0.5, 160, 160, 140)
    flat[: flat.shape[0] // 2 - 20, :] = 0  # cut off by something in front
    pipeline, _ = _sam_pipeline([flat])
    assert pipeline._sam_check_circles(image, list(drawn)) == drawn


@pytest.mark.parametrize("diameter", [80.0, 108.0, 180.0, 210.0])
def test_sam_check_does_not_add_a_mask_of_the_wrong_size(diameter: float, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.rear_audit._SAM_MAX_TOUCH_GAP", 5.0)  # so that only the size can refuse it
    image, existing = _grid_scene(missing_log=True)
    pipeline, _ = _sam_pipeline([_disc_mask((700, 700), 0.5, 330, 330, diameter)])
    assert pipeline._sam_check_circles(image, list(existing)) == existing


@pytest.mark.parametrize("diameter", [115.0, 172.0])
def test_sam_check_adds_a_mask_at_the_edges_of_the_size_band(diameter: float, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.rear_audit._SAM_MAX_TOUCH_GAP", 5.0)
    image, existing = _grid_scene(missing_log=True)
    pipeline, _ = _sam_pipeline([_disc_mask((700, 700), 0.5, 330, 330, diameter)])
    assert len(pipeline._sam_check_circles(image, list(existing))) == len(existing) + 1


def test_sam_check_does_not_add_a_mask_that_lies_over_accepted_logs() -> None:
    image, existing = _grid_scene(missing_log=True)
    over = _disc_mask((700, 700), 0.5, 250, 160, 140)  # between two accepted logs, on both
    over |= _disc_mask((700, 700), 0.5, 160, 160, 140)
    pipeline, _ = _sam_pipeline([_disc_mask((700, 700), 0.5, 250, 160, 140)])
    assert pipeline._sam_check_circles(image, list(existing)) == existing


def test_sam_check_adds_only_a_log_that_touches_the_stack(monkeypatch: pytest.MonkeyPatch) -> None:
    image, existing = _grid_scene(missing_log=True)
    masks = [_disc_mask((700, 700), 0.5, 330, 330, 140)]
    pipeline, _ = _sam_pipeline(masks)
    assert len(pipeline._sam_check_circles(image, list(existing))) == len(existing) + 1
    monkeypatch.setattr("src.rear_audit._SAM_MAX_TOUCH_GAP", 0.05)  # the gaps to its neighbours are 30 px
    pipeline, _ = _sam_pipeline(masks)
    assert pipeline._sam_check_circles(image, list(existing)) == existing


def test_sam_check_is_skipped_without_sam_when_off_or_for_a_small_stack() -> None:
    image, existing = _grid_scene(missing_log=True)
    mask = [_disc_mask((700, 700), 0.5, 330, 330, 140)]

    pipeline, _ = _sam_pipeline(None)  # the mock detector has no masks_at_points
    assert pipeline._sam_check_circles(image, existing) is existing
    assert pipeline.sam_check_ran is False

    class _NoAnswer:
        def masks_at_points(self, *args, **kwargs):
            return None  # SAM not loaded, or it failed

    pipeline, _ = _sam_pipeline(None)
    pipeline.detector = _NoAnswer()  # type: ignore[assignment]
    assert pipeline._sam_check_circles(image, existing) is existing

    pipeline, stub = _sam_pipeline(mask)
    pipeline.config.rear_audit.sam_check = False
    assert pipeline._sam_check_circles(image, existing) is existing
    assert stub is not None and stub.calls == 0

    pipeline, stub = _sam_pipeline(mask)
    seven = existing[:7]
    assert pipeline._sam_check_circles(image, seven) is seven
    assert stub is not None and stub.calls == 0


def test_the_audit_asks_sam_once_after_the_count_is_settled(monkeypatch: pytest.MonkeyPatch) -> None:
    image, existing = _grid_scene(missing_log=True)
    pipeline, stub = _sam_pipeline([_disc_mask((700, 700), 0.5, 330, 330, 140)])
    pipeline.config.rear_audit.consensus_vote = False
    pipeline.enable_hybrid_fallback = True
    monkeypatch.setattr(pipeline, "_augment_with_fallback", lambda img, primary, region=None: (list(existing), True))

    ordered, *_ = pipeline._detect_ordered_candidates(image)

    assert len(ordered) == len(existing) + 1
    assert stub is not None and stub.calls == 1
    assert (pipeline.circles_sam_added, pipeline.sam_check_ran) == (1, True)
    pipeline._detect_ordered_candidates(image)  # the counters belong to one photo
    assert pipeline.circles_sam_added == 1


def test_polish_moves_an_outline_stuck_off_centre_onto_the_log() -> None:
    """An outline that settled 20 px off and a little small is pulled onto the log's own rim."""
    image, existing = _grid_scene(missing_log=True)
    smooth, sigma, x_off, y_off = _prepare_snap_image(image, existing, 70.0)
    stuck = _Outline(
        center_xy=(330.0 - x_off + 14.0, 330.0 - y_off - 14.0), radius=62.0, edge_cover=0.56, lit_face=0.56, fit_rms=0.05
    )

    polished = _polish_outline(smooth, sigma, stuck, existing, 70.0, (x_off, y_off))

    assert polished is not stuck
    assert polished.center_xy == pytest.approx((330.0 - x_off, 330.0 - y_off), abs=5.0)
    assert polished.radius == pytest.approx(70.0, abs=4.0)
    assert polished.evidence > stuck.evidence


def test_polish_keeps_an_outline_that_is_already_on_the_log() -> None:
    """When no start scores clearly higher the outline is returned as it was."""
    image, existing = _grid_scene(missing_log=True)
    smooth, sigma, x_off, y_off = _prepare_snap_image(image, existing, 70.0)
    on_the_log = _snap_outline(smooth, 330.0 - x_off, 330.0 - y_off, 70.0, sigma)
    assert on_the_log is not None

    assert _polish_outline(smooth, sigma, on_the_log, existing, 70.0, (x_off, y_off)) is on_the_log


def test_rescue_ignores_an_empty_gap_between_logs() -> None:
    """The same hole with nothing in it is a dark gap: the outline around it belongs to the neighbours."""
    image, existing = _grid_scene(missing_log=False)
    assert _rescue_pipeline()._rescue_missed_logs(image, list(existing), []) == existing


def test_rescue_needs_a_stack_to_reason_about() -> None:
    """With fewer than eight accepted logs there is no stack, so nothing is added."""
    image, existing = _grid_scene(missing_log=True)
    few = existing[:5]
    assert _rescue_pipeline()._rescue_missed_logs(image, list(few), []) == few


def _off_size(logs: list[_LogCandidate], scale: float = 1.15, shift: float = 12.0) -> list[_LogCandidate]:
    """The same logs as a circle finder might draw them: a little too big and off to one side."""
    return [
        replace(
            c,
            center_xy=(c.center_xy[0] + shift, c.center_xy[1] - shift),
            diameter_px=c.diameter_px * scale,
            area_px=c.area_px * scale * scale,
        )
        for c in logs
    ]


def test_refine_pulls_circles_onto_the_rim_of_each_log() -> None:
    """Circles 15% too big and 17 px off settle back on the 140 px logs they were drawn around."""
    image, logs = _grid_scene(missing_log=True)
    pipeline = _rescue_pipeline()
    refined = pipeline._refine_circle_sizes(image, _off_size(logs))

    assert pipeline.circles_refined == len(logs)
    for before, after in zip(logs, refined):
        assert after.diameter_px == pytest.approx(140.0, rel=0.04)
        assert math.hypot(after.center_xy[0] - before.center_xy[0], after.center_xy[1] - before.center_xy[1]) < 5.0
        assert after.area_px == pytest.approx(math.pi * (after.diameter_px / 2) ** 2)


def test_refine_keeps_a_circle_where_there_is_no_clear_outline() -> None:
    """On an even grey photo there is no rim to snap to, so the finder's circles stay as drawn."""
    _, logs = _grid_scene(missing_log=True)
    blank = np.full((700, 700, 3), 90, dtype=np.uint8)
    drawn = _off_size(logs)
    pipeline = _rescue_pipeline()
    refined = pipeline._refine_circle_sizes(blank, list(drawn))

    assert pipeline.circles_refined == 0
    assert all(a is b for a, b in zip(refined, drawn))


def test_refine_leaves_model_masks_and_floor_poles_alone() -> None:
    """Only circles from the shape finders are refined; a model mask or a floor pole keeps its size."""
    image, logs = _grid_scene(missing_log=True)
    mixed = [replace(c, method=m) for c, m in zip(_off_size(logs), ["primary", "floor_pole"] + ["hough"] * 6)]
    pipeline = _rescue_pipeline()
    refined = pipeline._refine_circle_sizes(image, list(mixed))

    assert refined[0] is mixed[0] and refined[1] is mixed[1]
    assert pipeline.circles_refined == 6
    assert all(r is not m for r, m in zip(refined[2:], mixed[2:]))


def test_refine_does_not_push_a_circle_into_its_neighbour() -> None:
    """A snap that would overlap the next log is dropped, so the circles stay a log apart."""
    image, logs = _grid_scene(missing_log=True)
    # Two circles drawn on one log: snapping either would land it on top of the other.
    twin = replace(logs[0], center_xy=(logs[0].center_xy[0] + 6.0, logs[0].center_xy[1]))
    drawn = [logs[0], twin] + _off_size(logs[1:])
    pipeline = _rescue_pipeline()
    refined = pipeline._refine_circle_sizes(image, list(drawn))

    assert refined[0] is drawn[0] and refined[1] is drawn[1]  # both stay as the finder drew them
    assert all(r is not d for r, d in zip(refined[2:], drawn[2:]))  # the other logs are refined


def _log_with_a_ring_inside(radius: float = 57.0) -> tuple[np.ndarray, list[_LogCandidate]]:
    """The grid scene with a strong ring well inside the first log, which a finder can stop on."""
    image, logs = _grid_scene(missing_log=True)
    cv2.circle(image, (160, 160), int(radius), (40, 45, 50), 3, cv2.LINE_AA)
    return cv2.GaussianBlur(image, (0, 0), 1.0), logs


def _drawn_small(logs: list[_LogCandidate], diameter: float = 90.0) -> list[_LogCandidate]:
    """The first log drawn on the ring inside it, 90 px across instead of 140; the others as they are."""
    small = replace(logs[0], diameter_px=diameter, area_px=math.pi * (diameter / 2) ** 2)
    return [small] + logs[1:]


def test_settle_carries_a_circle_stuck_on_a_ring_inside_the_log_out_to_the_rim() -> None:
    """One snap stops short of the rim (it only looks 30% out); snapping again until still reaches it."""
    image, logs = _log_with_a_ring_inside()
    drawn = _drawn_small(logs)

    once = _rescue_pipeline()._refine_circle_sizes(image, list(drawn))
    pipeline = _rescue_pipeline()
    settled = pipeline._settle_circle_sizes(image, list(drawn))

    assert once[0].diameter_px < 110.0  # a single snap leaves it on the inner ring
    assert settled[0].diameter_px == pytest.approx(140.0, rel=0.04)
    assert math.hypot(settled[0].center_xy[0] - 160.0, settled[0].center_xy[1] - 160.0) < 5.0
    assert settled[0].area_px == pytest.approx(math.pi * (settled[0].diameter_px / 2) ** 2)
    assert pipeline.circles_settled == 1
    assert all(a is b for a, b in zip(settled[1:], drawn[1:]))  # the logs that were right are not touched


def test_settle_leaves_circles_that_are_already_on_their_rim() -> None:
    """Correct circles come back as the very same objects, and nothing is reported as moved."""
    image, logs = _grid_scene(missing_log=True)
    pipeline = _rescue_pipeline()
    settled = pipeline._settle_circle_sizes(image, list(logs))

    assert pipeline.circles_settled == 0
    assert all(a is b for a, b in zip(settled, logs))


def test_settle_never_changes_which_logs_there_are() -> None:
    """Whatever it moves, the list keeps the same logs in the same order with the same methods."""
    image, logs = _log_with_a_ring_inside()
    drawn = _drawn_small(_off_size(logs, scale=1.1, shift=6.0))
    settled = _rescue_pipeline()._settle_circle_sizes(image, list(drawn))

    assert len(settled) == len(drawn)
    assert [c.method for c in settled] == [c.method for c in drawn]
    assert all(math.hypot(a.center_xy[0] - b.center_xy[0], a.center_xy[1] - b.center_xy[1]) < 40.0 for a, b in zip(settled, drawn))


def test_settle_keeps_a_circle_where_there_is_no_clear_outline() -> None:
    """On an even grey photo there is no rim to follow, so the circles stay as they were."""
    _, logs = _grid_scene(missing_log=True)
    blank = np.full((700, 700, 3), 90, dtype=np.uint8)
    drawn = _drawn_small(logs)
    pipeline = _rescue_pipeline()
    settled = pipeline._settle_circle_sizes(blank, list(drawn))

    assert pipeline.circles_settled == 0
    assert all(a is b for a, b in zip(settled, drawn))


def test_settle_leaves_model_masks_and_floor_poles_alone() -> None:
    """Only circles from the shape finders are followed; a model mask or a floor pole keeps its size."""
    image, logs = _log_with_a_ring_inside()
    small = _drawn_small(logs)
    mixed = [replace(small[0], method="primary"), replace(small[1], method="floor_pole")] + small[2:]
    settled = _rescue_pipeline()._settle_circle_sizes(image, list(mixed))

    assert settled[0] is mixed[0] and settled[1] is mixed[1]


def test_settle_does_not_push_a_circle_into_its_neighbour() -> None:
    """A move that would overlap the next circle is dropped, as in the refinement."""
    image, logs = _grid_scene(missing_log=True)
    twin = replace(logs[0], center_xy=(logs[0].center_xy[0] + 6.0, logs[0].center_xy[1]))
    drawn = [logs[0], twin] + logs[1:]
    settled = _rescue_pipeline()._settle_circle_sizes(image, list(drawn))

    assert settled[0] is drawn[0] and settled[1] is drawn[1]


def test_settle_does_not_run_away_from_the_size_it_started_with(monkeypatch) -> None:
    """The settled circle must stay within the allowed share of its starting size, however far the rim is."""
    image, logs = _log_with_a_ring_inside()
    drawn = _drawn_small(logs)  # 90 px; the rim is 140 px, 1.56 times as far out

    monkeypatch.setattr("src.rear_audit._SETTLE_RADIUS_BAND", (0.7, 1.3))
    pipeline = _rescue_pipeline()
    settled = pipeline._settle_circle_sizes(image, list(drawn))

    assert settled[0] is drawn[0] and pipeline.circles_settled == 0  # the rim is beyond the limit, so it stays


def _log_with_an_off_centre_ring(middle_shade: int = 95) -> tuple[np.ndarray, list[_LogCandidate]]:
    """The grid scene's middle log (ringed by eight others), with a strong ring inside it, off to one side.

    Returns the photo and the circle drawn on that ring, 88 px across, first in the list, then the eight
    outer logs. The ring is a clean round edge, so every check passes it, but the log's own rim (140 px
    across, centred at (330, 330)) is out of one snap's reach and its centre is 24 px away.
    """
    image, logs = _grid_scene(missing_log=True, middle_shade=middle_shade)
    ring = tuple(0.35 * c for c in (middle_shade * 0.8, middle_shade * 0.9, middle_shade))  # darker than the face
    cv2.circle(image, (350, 316), 44, ring, 3, cv2.LINE_AA)
    thin = _LogCandidate((350.0, 316.0), 88.0, 0.9, math.pi * 44.0**2, 0.45, "hough")
    return cv2.GaussianBlur(image, (0, 0), 1.0), [thin] + logs


def test_regrow_replaces_a_thin_circle_on_an_inner_ring_with_the_log_it_sits_in() -> None:
    """The thin circle is 0.63x the typical size and off-centre; the bigger, clearer outline it sits in wins."""
    image, drawn = _log_with_an_off_centre_ring()
    pipeline = _rescue_pipeline()
    settled = pipeline._settle_circle_sizes(image, list(drawn))
    assert settled[0].diameter_px < 105.0  # settling cannot reach it: the thin limit is 0.75 x 140

    regrown = pipeline._regrow_thin_circles(image, list(settled))

    assert regrown[0].diameter_px == pytest.approx(140.0, rel=0.04)
    assert math.hypot(regrown[0].center_xy[0] - 330.0, regrown[0].center_xy[1] - 330.0) < 6.0
    assert regrown[0].area_px == pytest.approx(math.pi * (regrown[0].diameter_px / 2) ** 2)
    assert pipeline.circles_regrown == 1
    assert all(a is b for a, b in zip(regrown[1:], settled[1:]))  # no other log is touched


def test_regrow_never_changes_which_logs_there_are() -> None:
    image, drawn = _log_with_an_off_centre_ring()
    regrown = _rescue_pipeline()._regrow_thin_circles(image, list(drawn))

    assert len(regrown) == len(drawn)
    assert [c.method for c in regrown] == [c.method for c in drawn]


def test_regrow_keeps_the_thin_circle_when_the_bigger_outline_is_fainter_than_it() -> None:
    """A faint outer rim around a crisp ring is no reason to leave the ring: the bigger outline must be clearer."""
    # the middle log stands out from the gap a little less, so its rim is about 0.86 clear: a clear rim
    # (the rescue would accept it) but fainter than the ring's 1.0, and under the 0.9 that counts as very clear
    image, drawn = _log_with_an_off_centre_ring(middle_shade=71)
    pipeline = _rescue_pipeline()
    regrown = pipeline._regrow_thin_circles(image, list(drawn))

    assert regrown[0] is drawn[0] and pipeline.circles_regrown == 0


def test_regrow_does_not_grow_a_thin_circle_onto_an_outline_that_does_not_enclose_it() -> None:
    """A circle straddling a big log's rim is not a ring inside that log, so it is not swapped for the log."""
    image, logs = _grid_scene(missing_log=True)
    cv2.circle(image, (375, 330), 34, (27, 31, 35), 3, cv2.LINE_AA)  # reaches 79 px from the log's centre; 1.1 x 70 = 77
    image = cv2.GaussianBlur(image, (0, 0), 1.0)
    straddling = _LogCandidate((375.0, 330.0), 68.0, 0.9, math.pi * 34.0**2, 0.45, "hough")
    pipeline = _rescue_pipeline()
    regrown = pipeline._regrow_thin_circles(image, [straddling] + logs)

    assert regrown[0] is straddling and pipeline.circles_regrown == 0


def test_regrow_leaves_a_log_that_is_really_small_alone() -> None:
    """A small log in a dark gap has no bigger outline around it, so it keeps the size it was read at."""
    image, logs = _grid_scene(missing_log=False)
    cv2.circle(image, (330, 330), 45, (120, 135, 150), -1, cv2.LINE_AA)
    cv2.circle(image, (330, 330), 30, (95, 105, 120), 2, cv2.LINE_AA)
    image = cv2.GaussianBlur(image, (0, 0), 1.2)
    small = _LogCandidate((330.0, 330.0), 90.0, 0.9, math.pi * 45.0**2, 0.45, "hough")
    drawn = logs + [small]
    pipeline = _rescue_pipeline()
    regrown = pipeline._regrow_thin_circles(image, list(drawn))

    assert regrown[-1] is small and pipeline.circles_regrown == 0


def test_regrow_only_looks_at_circles_under_the_thin_limit() -> None:
    """A circle at 0.8x the typical size is not THIN, so it is not searched even though a bigger outline exists."""
    image, drawn = _log_with_an_off_centre_ring()
    cv2.circle(image, (340, 324), 56, (40, 45, 50), 3, cv2.LINE_AA)  # a clean ring 112 px across: 0.8 x 140
    ring = replace(drawn[0], center_xy=(340.0, 324.0), diameter_px=112.0, area_px=math.pi * 56.0**2)
    pipeline = _rescue_pipeline()
    regrown = pipeline._regrow_thin_circles(image, [ring] + drawn[1:])

    assert regrown[0] is ring and pipeline.circles_regrown == 0


def test_regrow_leaves_model_masks_and_floor_poles_alone() -> None:
    image, drawn = _log_with_an_off_centre_ring()
    for method in ("primary", "floor_pole"):
        thin = replace(drawn[0], method=method)
        regrown = _rescue_pipeline()._regrow_thin_circles(image, [thin] + drawn[1:])
        assert regrown[0] is thin


def test_regrow_can_be_switched_off() -> None:
    image, drawn = _log_with_an_off_centre_ring()
    pipeline = _rescue_pipeline()
    pipeline.config.rear_audit.regrow_thin_circles = False
    regrown = pipeline._regrow_thin_circles(image, list(drawn))

    assert all(a is b for a, b in zip(regrown, drawn)) and pipeline.circles_regrown == 0


def test_regrow_does_not_push_a_circle_into_its_neighbour() -> None:
    """A bigger outline that would run into the next circle is dropped, so the thin circle stays."""
    image, drawn = _log_with_an_off_centre_ring()
    twin = replace(drawn[1], center_xy=(390.0, 386.0))  # a circle where the log's own rim would run
    crowded = [drawn[0], twin] + drawn[2:]
    pipeline = _rescue_pipeline()
    regrown = pipeline._regrow_thin_circles(image, list(crowded))

    assert regrown[0] is crowded[0] and pipeline.circles_regrown == 0


def test_prepare_snap_image_covers_the_stack_with_an_offset() -> None:
    """The image handed to the snapping is a crop of the stack; the offsets say where it sits."""
    image, logs = _grid_scene(missing_log=True)
    smooth, sigma, x_off, y_off = _prepare_snap_image(image, logs, 70.0)

    assert smooth.dtype == np.float32 and sigma >= 1.5
    assert 0 <= x_off < 160 and 0 <= y_off < 160
    assert smooth.shape[1] <= image.shape[1] - x_off and smooth.shape[0] <= image.shape[0] - y_off


def test_snap_outline_follows_the_edge_from_an_off_centre_start() -> None:
    """Starting 30% of a radius off, the circle settles on the log's own centre and size."""
    image = np.full((400, 400, 3), 30, dtype=np.uint8)
    cv2.circle(image, (200, 200), 80, (110, 130, 170), -1, cv2.LINE_AA)
    smooth = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (0, 0), 2.0).astype(np.float32)

    outline = _snap_outline(smooth, 200 + 24, 200 - 24, 72.0, sigma=2.0)

    assert outline is not None
    assert outline.center_xy == pytest.approx((200.0, 200.0), abs=4.0)
    assert outline.radius == pytest.approx(80.0, abs=4.0)
    assert outline.edge_cover > 0.9 and outline.lit_face > 0.9 and outline.fit_rms < 0.05


def _three_log_detection(h: int, w: int) -> DetectionOutput:
    """Three clean circles: two of radius 30 and one of radius 24."""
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


def test_rear_audit_reports_quarter_girth_volume_from_each_logs_own_diameter(tmp_path: Path) -> None:
    """With a scale and a length every log gets its own cft and the report carries the total."""
    h, w = 300, 400
    img_path = tmp_path / "rear_volume.jpg"
    assert cv2.imwrite(str(img_path), np.full((h, w, 3), 40, dtype=np.uint8))

    cfg = AppConfig()
    cfg.rear_audit.pixel_to_cm = 0.5
    cfg.rear_audit.log_length_m = 3.0
    pipeline = RearAuditPipeline(
        config=cfg,
        detector=_MockRearDetector(_three_log_detection(h, w)),  # type: ignore[arg-type]
        enable_hybrid_fallback=False,
    )
    report = pipeline.audit_image(img_path, output_dir=tmp_path / "out", session_id="vol")

    assert all(log.volume_cft is not None for log in report.logs)
    expected = [quarter_girth_cft(log.diameter_px * 0.5, 3.0) for log in report.logs]
    assert [log.volume_cft for log in report.logs] == pytest.approx(expected, abs=0.001)
    assert report.total_volume_cft == pytest.approx(sum(expected), abs=0.01)
    # The smaller log is not given the median size.
    assert min(log.volume_cft for log in report.logs) < max(log.volume_cft for log in report.logs)

    parsed = json.loads(Path(report.report_path).read_text(encoding="utf-8"))
    assert parsed["total_volume_cft"] == pytest.approx(report.total_volume_cft)
    assert parsed["metadata"]["volume"]["method"] == "quarter_girth"
    assert parsed["metadata"]["volume"]["log_length_m"] == 3.0


def test_rear_audit_gives_no_volume_without_both_scale_and_length(tmp_path: Path) -> None:
    """A diameter in cm alone is not a volume: the length of the logs is not in the photo."""
    h, w = 300, 400
    img_path = tmp_path / "rear_novol.jpg"
    assert cv2.imwrite(str(img_path), np.full((h, w, 3), 40, dtype=np.uint8))

    for scale, length in ((0.5, None), (None, 3.0)):
        cfg = AppConfig()
        cfg.rear_audit.pixel_to_cm = scale
        cfg.rear_audit.log_length_m = length
        pipeline = RearAuditPipeline(
            config=cfg,
            detector=_MockRearDetector(_three_log_detection(h, w)),  # type: ignore[arg-type]
            enable_hybrid_fallback=False,
        )
        report = pipeline.audit_image(img_path, output_dir=tmp_path / "out", session_id="novol")
        assert report.total_volume_cft is None
        assert all(log.volume_cft is None for log in report.logs)
        assert report.metadata["volume"] is None


def test_rear_audit_hybrid_fallback_detects_circles_when_primary_empty(tmp_path: Path) -> None:
    """When primary detector finds 0 logs, Hough/contour fallback finds crisp circular logs."""
    h, w = 400, 500
    img = np.full((h, w, 3), 30, dtype=np.uint8)
    for cx, cy, r in ((120, 180, 35), (250, 180, 35), (380, 180, 35), (250, 300, 18)):
        cv2.circle(img, (cx, cy), r, (120, 165, 205), -1)
        cv2.circle(img, (cx, cy), r, (35, 50, 75), 2)
    img_path = tmp_path / "synthetic_fallback.jpg"
    assert cv2.imwrite(str(img_path), img)

    cfg = AppConfig()
    cfg.rear_audit.min_area_px = 400
    mock_det = _MockRearDetector(DetectionOutput.empty(h, w))
    pipeline = RearAuditPipeline(
        config=cfg,
        detector=mock_det,  # type: ignore[arg-type]
        enable_hybrid_fallback=True,
    )
    report = pipeline.audit_image(img_path, output_dir=tmp_path / "out", session_id="fallback_unit")

    assert report.metadata["hybrid_fallback_used"] is True
    assert report.total_count >= 3
    assert report.metadata["detection_method"]["primary"] == 0
    assert report.metadata["circles_settled"] >= 0  # the settling pass reports how many circles it moved
    assert report.metadata["circles_regrown"] >= 0  # and the regrow pass how many thin circles it replaced
    assert (
        report.metadata["detection_method"]["hough"]
        + report.metadata["detection_method"]["contour"]
    ) == report.total_count
    assert report.annotated_image_path is not None and Path(report.annotated_image_path).exists()


def _crisp_circles_scene() -> tuple[np.ndarray, int, int]:
    """Four crisp lit log ends on a dark photo: the shape finders have no trouble with them."""
    h, w = 400, 500
    img = np.full((h, w, 3), 30, dtype=np.uint8)
    for cx, cy, r in ((120, 180, 35), (250, 180, 35), (380, 180, 35), (250, 300, 18)):
        cv2.circle(img, (cx, cy), r, (120, 165, 205), -1)
        cv2.circle(img, (cx, cy), r, (35, 50, 75), 2)
    return img, h, w


def test_shape_found_circles_report_how_much_of_their_rim_is_clear(tmp_path: Path) -> None:
    """Hough/contour/rescue circles have no confidence, so they carry the share of rim on a clear edge."""
    img, h, w = _crisp_circles_scene()
    img_path = tmp_path / "rim_cover.jpg"
    assert cv2.imwrite(str(img_path), img)

    cfg = AppConfig()
    cfg.rear_audit.min_area_px = 400
    pipeline = RearAuditPipeline(
        config=cfg,
        detector=_MockRearDetector(DetectionOutput.empty(h, w)),  # type: ignore[arg-type]
        enable_hybrid_fallback=True,
    )
    report = pipeline.audit_image(img_path, output_dir=tmp_path / "out", session_id="rim_cover")

    assert report.total_count >= 3
    assert all(log.confidence is None for log in report.logs)  # a rim measure is not a probability
    covers = [log.rim_edge_cover for log in report.logs]
    assert all(cover is not None and 0.0 <= cover <= 1.0 for cover in covers)
    assert min(covers) >= 0.5  # crisp, round rims count as clear

    # The measure is only reported: the count and the sizes are what they were without it.
    saved = json.loads(Path(report.report_path).read_text(encoding="utf-8"))
    assert [log["rim_edge_cover"] for log in saved["logs"]] == covers


def test_model_detections_keep_their_confidence_and_are_not_given_a_rim_measure(tmp_path: Path) -> None:
    """A model detection has a real confidence; the rim measure is for shape-found circles only."""
    h, w = 300, 400
    img = np.full((h, w, 3), 40, dtype=np.uint8)
    img_path = tmp_path / "model_only.jpg"
    assert cv2.imwrite(str(img_path), img)
    specs = [(100, 120, 30, 0.9), (200, 120, 30, 0.88), (300, 120, 30, 0.85)]
    masks = np.zeros((len(specs), h, w), dtype=bool)
    boxes = np.zeros((len(specs), 4), dtype=np.float32)
    for i, (cx, cy, r, _) in enumerate(specs):
        canvas = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(canvas, (cx, cy), r, 1, -1)
        masks[i] = canvas.astype(bool)
        boxes[i] = [cx - r, cy - r, cx + r, cy + r]
    output = DetectionOutput(
        masks=masks,
        boxes_xyxy=boxes,
        confidences=np.array([s[3] for s in specs], dtype=np.float32),
        class_ids=np.zeros((len(specs),), dtype=int),
        class_names=["round log end"] * len(specs),
        roles=["rear_log_end"] * len(specs),
    )
    pipeline = RearAuditPipeline(
        config=AppConfig(),
        detector=_MockRearDetector(output),  # type: ignore[arg-type]
        enable_hybrid_fallback=False,
    )
    report = pipeline.audit_image(img_path, output_dir=tmp_path / "out", session_id="model_only")

    assert report.total_count == 3
    assert all(log.confidence is not None for log in report.logs)
    assert all(log.rim_edge_cover is None for log in report.logs)


def test_a_circle_off_the_rim_scores_lower_than_one_on_it() -> None:
    """_rim_edge_cover: a circle on a log's rim reads clear; one well inside it (an inner ring) does not."""
    img = np.full((400, 400, 3), 30, dtype=np.uint8)
    cv2.circle(img, (200, 200), 100, (120, 165, 205), -1)
    smooth = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 2.0).astype(np.float32)
    on_rim = _rim_edge_cover(smooth, 2.0, 200.0, 200.0, 100.0)
    inside = _rim_edge_cover(smooth, 2.0, 200.0, 200.0, 70.0)  # 30% too small: no edge within reach
    assert on_rim >= 0.9
    assert inside <= 0.1


def _grey(level: int, h: int = 300, w: int = 400) -> np.ndarray:
    return np.full((h, w, 3), level, dtype=np.uint8)


def test_a_dim_photo_is_brightened_to_the_floor_and_a_bright_one_is_left_alone() -> None:
    bright = _grey(100)
    same, gain = _lift_exposure(bright)
    assert same is bright and gain == 1.0  # not even copied

    dim = _grey(33)
    lifted, gain = _lift_exposure(dim)
    assert gain == pytest.approx(_EXPOSURE_FLOOR_GREY / 33)
    assert lifted is not dim and int(np.median(lifted)) == int(_EXPOSURE_FLOOR_GREY)
    assert int(dim.max()) == 33  # the photo that was passed in is not changed

    assert _lift_exposure(_grey(5))[1] == _EXPOSURE_MAX_GAIN  # capped: more only amplifies noise
    black = _grey(0)
    same, gain = _lift_exposure(black)
    assert same is black and gain == 1.0  # nothing to lift


def _daylight_scene() -> tuple[np.ndarray, int, int]:
    """Four lit log ends on a mid-grey photo that is bright enough to need no lift."""
    h, w = 400, 500
    img = np.full((h, w, 3), 90, dtype=np.uint8)
    for cx, cy, r in ((120, 180, 35), (250, 180, 35), (380, 180, 35), (250, 300, 18)):
        cv2.circle(img, (cx, cy), r, (120, 165, 205), -1)
        cv2.circle(img, (cx, cy), r, (35, 50, 75), 2)
    return img, h, w


def _audit_scene(tmp_path: Path, img: np.ndarray, name: str, **rear_cfg):
    h, w = img.shape[:2]
    path = tmp_path / f"{name}.png"  # lossless, so the copies differ only in light
    assert cv2.imwrite(str(path), img)
    cfg = AppConfig()
    cfg.rear_audit.min_area_px = 400
    for key, value in rear_cfg.items():
        setattr(cfg.rear_audit, key, value)
    pipeline = RearAuditPipeline(
        config=cfg,
        detector=_MockRearDetector(DetectionOutput.empty(h, w)),  # type: ignore[arg-type]
        enable_hybrid_fallback=True,
    )
    return pipeline.audit_image(path, output_dir=tmp_path / "out", session_id=name)


def test_a_dim_copy_of_a_photo_is_counted_like_the_photo_and_says_how_much_it_was_lifted(tmp_path: Path) -> None:
    img, _, _ = _daylight_scene()
    # These crisp painted circles survive until about 15% light, far below real logs (the real
    # sample photos lose logs at 60%); at 15% the unlifted finders see nothing at all.
    dim = (img.astype(np.float32) * 0.15).astype(np.uint8)

    good = _audit_scene(tmp_path, img, "good")
    lifted = _audit_scene(tmp_path, dim, "dim")
    unlifted = _audit_scene(tmp_path, dim, "dim_off", lift_dim_photos=False)

    assert good.metadata["exposure_gain"] == 1.0  # bright enough: untouched
    assert lifted.metadata["exposure_gain"] == _EXPOSURE_MAX_GAIN  # 66 / 13.5 is more than the cap allows
    assert good.total_count >= 3
    assert lifted.total_count == good.total_count
    assert unlifted.metadata["exposure_gain"] == 1.0
    assert unlifted.total_count < good.total_count  # the failure the lift is for


def _candidate(x: float, y: float, d: float = 100.0, method: str = "hough") -> _LogCandidate:
    return _LogCandidate((x, y), d, 0.9, math.pi * (d / 2) ** 2, 0.45, method)  # type: ignore[arg-type]


def test_a_circle_is_kept_when_two_of_three_runs_draw_it() -> None:
    a, b, only_photo = _candidate(100, 100), _candidate(300, 100), _candidate(500, 100)
    photo = [a, b, only_photo]
    mirror = [_candidate(104, 98), _candidate(297, 102), _candidate(700, 100)]
    half = [_candidate(98, 101, 96), _candidate(702, 99, 104)]

    kept, stats = _vote_circles([photo, mirror, half])

    # Agreed circles keep the photo's own run (same object), one only the photo drew is dropped,
    # and one the two copies agree on is added at their median position and size.
    assert kept[0] is a and kept[1] is b
    assert only_photo not in kept
    assert len(kept) == 3
    added = kept[2]
    assert added.center_xy == pytest.approx((701.0, 99.5)) and added.diameter_px == pytest.approx(102.0)
    assert added.mask is None and added.rim_edge_cover is None
    assert stats == {"kept": 3, "dropped": 1, "added": 1}


def test_two_circles_of_one_run_are_never_voted_into_one_log() -> None:
    near = [_candidate(100, 100), _candidate(150, 100, 60)]  # one run, two circles close together
    kept, stats = _vote_circles([near, [_candidate(101, 100)], [_candidate(100, 101)]])

    assert len(kept) == 1 and kept[0] is near[0]
    assert stats["dropped"] == 1  # the second circle has no vote from any other run


def test_a_circle_the_copies_agree_on_is_not_added_on_top_of_a_kept_one() -> None:
    a = _candidate(100, 100)
    overlapping = _candidate(170, 100)  # centres 70 apart, under 0.8 of the two radii (80): the same log twice
    kept, stats = _vote_circles([[a], [_candidate(100, 100), overlapping], [_candidate(101, 100), overlapping]])

    assert kept == [a] and stats == {"kept": 1, "dropped": 1, "added": 0}


def _vote_pipeline(tmp_path: Path, monkeypatch, runs: list[list[_LogCandidate]]) -> RearAuditPipeline:
    """A pipeline whose finders return ``runs`` in order: the photo, its mirror image, its half-size copy."""
    monkeypatch.setattr("src.rear_audit._VOTE_MIN_SHORT_SIDE", 100)  # the synthetic photos are small
    cfg = AppConfig()
    pipeline = RearAuditPipeline(
        config=cfg,
        detector=_MockRearDetector(DetectionOutput.empty(300, 400)),  # type: ignore[arg-type]
        enable_hybrid_fallback=True,
    )
    queue = list(runs)

    def fake(image_bgr, primary_candidates, region=None):  # noqa: ANN001
        pipeline.circles_refined, pipeline.circles_settled, pipeline.circles_regrown = 99, 99, 99  # what a variant run leaves behind
        pipeline.circles_off_stack = 99
        return queue.pop(0), True

    monkeypatch.setattr(pipeline, "_augment_with_fallback", fake)
    return pipeline


def _grid(d: float = 40.0) -> list[_LogCandidate]:
    return [_candidate(60.0 + 90.0 * i, 60.0 + 80.0 * j, d) for j in range(3) for i in range(4)]


def _mirrored(circles: list[_LogCandidate], width: int) -> list[_LogCandidate]:
    return [replace(c, center_xy=(width - 1 - c.center_xy[0], c.center_xy[1])) for c in circles]


def _halved(circles: list[_LogCandidate]) -> list[_LogCandidate]:
    return [
        replace(c, center_xy=((c.center_xy[0] - 0.5) / 2, (c.center_xy[1] - 0.5) / 2), diameter_px=c.diameter_px / 2)
        for c in circles
    ]


def test_the_variant_runs_are_mapped_back_into_the_photo_before_they_vote(tmp_path: Path, monkeypatch) -> None:
    photo = _grid()
    pipeline = _vote_pipeline(tmp_path, monkeypatch, [_mirrored(photo, 400), _halved(photo)])
    pipeline.circles_refined, pipeline.circles_settled, pipeline.circles_regrown = 7, 3, 1
    pipeline.circles_off_stack = 2

    kept = pipeline._vote_over_variants(_grey(60, 300, 400), photo)

    assert len(kept) == 12 and all(k is p for k, p in zip(kept, photo))  # every circle agreed on
    assert pipeline.consensus == {
        "applied": True, "run_counts": [12, 12, 12], "spread": 0, "kept": 12, "dropped": 0, "added": 0,
    }
    assert (pipeline.circles_refined, pipeline.circles_settled, pipeline.circles_regrown) == (7, 3, 1)  # the photo's own run is what is reported
    assert pipeline.circles_off_stack == 2


def test_each_variant_run_searches_the_same_part_of_the_scene_as_the_photo(tmp_path: Path, monkeypatch) -> None:
    """The mirrored copy gets the photo's box flipped and the half-size copy gets it halved, not a fixed box."""
    photo = _grid()
    pipeline = _vote_pipeline(tmp_path, monkeypatch, [_mirrored(photo, 400), _halved(photo)])
    pipeline.config.rear_audit.bed_region = [0.1, 0.2, 0.6, 0.8]  # x 40-240, y 60-240 in a 400 x 300 photo
    seen: list = []
    fake = pipeline._augment_with_fallback

    def recording(image_bgr, primary_candidates, region=None):  # noqa: ANN001
        seen.append((image_bgr.shape[:2], region))
        return fake(image_bgr, primary_candidates, region)

    monkeypatch.setattr(pipeline, "_augment_with_fallback", recording)

    pipeline._vote_over_variants(_grey(60, 300, 400), photo)

    assert seen == [((300, 400), (160, 60, 360, 240)), ((150, 200), (20, 30, 120, 120))]


def test_a_vote_that_would_drop_most_of_the_photos_circles_is_not_trusted(tmp_path: Path, monkeypatch) -> None:
    photo = _grid()
    pipeline = _vote_pipeline(tmp_path, monkeypatch, [[], []])  # both copies find nothing

    kept = pipeline._vote_over_variants(_grey(60, 300, 400), photo)

    assert kept is photo
    assert pipeline.consensus["applied"] is False and pipeline.consensus["run_counts"] == [12, 0, 0]


def test_the_report_says_when_the_runs_disagree_and_the_vote_is_in_the_metadata(tmp_path: Path, monkeypatch) -> None:
    photo = _grid()
    # The mirror run finds only half the logs, so the three counts differ by 6.
    runs = [photo, _mirrored(photo[:6], 400), _halved(photo)]
    pipeline = _vote_pipeline(tmp_path, monkeypatch, runs)
    path = tmp_path / "unstable.png"
    assert cv2.imwrite(str(path), _grey(120, 300, 400))

    report = pipeline.audit_image(path, output_dir=tmp_path / "out", session_id="unstable", allow_non_stack=True)

    consensus = report.metadata["consensus"]
    assert consensus["run_counts"] == [12, 6, 12] and consensus["spread"] == 6 and consensus["applied"] is True
    assert report.total_count == 12  # photo and half-size copy agree on all twelve
    unstable = [c for c in report.metadata["photo_checks"] if c["code"] == "count_unstable"]
    assert len(unstable) == 1 and unstable[0]["severity"] == "note" and "12, 6 and 12" in unstable[0]["message"]


def test_small_photos_and_switched_off_votes_run_the_finders_once(tmp_path: Path) -> None:
    img, _, _ = _crisp_circles_scene()  # 500 x 400: under the size the vote needs

    small = _audit_scene(tmp_path, img, "small")
    off = _audit_scene(tmp_path, img, "off", consensus_vote=False)

    assert small.metadata["consensus"] is None and off.metadata["consensus"] is None


@pytest.mark.parametrize("given", [None, "truck_a.jpg"])
def test_the_report_names_the_upload_not_the_temporary_copy(tmp_path: Path, given: str | None) -> None:
    """source_name replaces the path of the file that was read; without it the path is recorded as before."""
    img, h, w = _crisp_circles_scene()
    temp_copy = tmp_path / "timber_rear_xyz" / "upload.jpg"
    temp_copy.parent.mkdir()
    assert cv2.imwrite(str(temp_copy), img)
    cfg = AppConfig()
    cfg.rear_audit.min_area_px = 400
    pipeline = RearAuditPipeline(
        config=cfg,
        detector=_MockRearDetector(DetectionOutput.empty(h, w)),  # type: ignore[arg-type]
        enable_hybrid_fallback=True,
    )
    report = pipeline.audit_image(
        temp_copy, output_dir=tmp_path / "out", session_id="named", source_name=given
    )

    expected = given if given else str(temp_copy)
    assert report.source_file == expected
    saved = json.loads(Path(report.report_path).read_text(encoding="utf-8"))
    assert saved["source_file"] == expected


def test_rear_audit_extract_masks_and_export_yolo_seg(tmp_path: Path) -> None:
    """extract_log_masks and export_yolo_seg_labels return aligned masks and normalized polygons."""
    h, w = 300, 400
    img = np.full((h, w, 3), 35, dtype=np.uint8)
    for cx, cy, r in ((100, 140, 28), (220, 140, 28), (320, 140, 16)):
        cv2.circle(img, (cx, cy), r, (120, 165, 205), -1)
        cv2.circle(img, (cx, cy), r, (40, 50, 70), 2)

    # Provide 1 primary mask and let hybrid fallback supply the rest
    primary_mask = np.zeros((h, w), dtype=bool)
    canvas = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(canvas, (100, 140), 28, 1, -1)
    primary_mask[:] = canvas.astype(bool)

    primary_det = DetectionOutput(
        masks=primary_mask[None, ...],
        boxes_xyxy=np.array([[72, 112, 128, 168]], dtype=np.float32),
        confidences=np.array([0.85], dtype=np.float32),
        class_ids=np.array([2], dtype=int),
        class_names=["round log end"],
        roles=["rear_log_end"],
    )

    cfg = AppConfig()
    cfg.rear_audit.min_area_px = 400
    pipeline = RearAuditPipeline(
        config=cfg,
        detector=_MockRearDetector(primary_det),  # type: ignore[arg-type]
        enable_hybrid_fallback=True,
    )

    det_masks = pipeline.extract_log_masks(img, class_id=2)
    assert len(det_masks) >= 2
    assert det_masks.masks.shape == (len(det_masks), h, w)
    assert det_masks.masks.dtype == bool
    assert all(r == "rear_log_end" for r in det_masks.roles)
    assert all(int(c) == 2 for c in det_masks.class_ids)

    yolo_lines = pipeline.export_yolo_seg_labels(img, class_id=2, num_points=24)
    assert len(yolo_lines) == len(det_masks)
    for line in yolo_lines:
        parts = line.split()
        assert int(parts[0]) == 2
        coords = [float(v) for v in parts[1:]]
        assert len(coords) >= 6 and len(coords) % 2 == 0
        assert all(0.0 <= v <= 1.0 for v in coords)


def test_rear_audit_overlap_wall_suppression_and_custom_mode(tmp_path: Path) -> None:
    """Overlap sum-radius filter, oversized wall-outlier filter, and custom-mode fallback suppression work."""
    # 1. Sum-radius overlap check (< 0.80 * (r1 + r2) is rejected, >= 0.80 * (r1 + r2) kept)
    kept = [
        _LogCandidate(
            center_xy=(200.0, 200.0),
            diameter_px=100.0,
            circularity=0.9,
            area_px=7854.0,
            confidence=0.9,
            method="hough",
        )
    ]
    overlapping = _LogCandidate(
        center_xy=(270.0, 200.0),  # dist=70 < 0.80 * (50 + 50) = 80
        diameter_px=100.0,
        circularity=0.9,
        area_px=7854.0,
        confidence=0.45,
        method="hough",
    )
    adjacent = _LogCandidate(
        center_xy=(295.0, 200.0),  # dist=95 >= 80
        diameter_px=100.0,
        circularity=0.9,
        area_px=7854.0,
        confidence=0.45,
        method="hough",
    )
    assert _is_overlapping_candidate(overlapping, kept) is True
    assert _is_overlapping_candidate(adjacent, kept) is False

    # 2. Oversized edge outlier filter drops weak/wall-outside fallback circles while keeping strong central ones
    core = [
        _LogCandidate((200.0 + i * 100.0, 200.0), 200.0, 0.9, 31416.0, 0.45, "hough", ring_support=0.9)
        for i in range(10)
    ]
    wall_outlier = _LogCandidate((1300.0, 200.0), 320.0, 0.9, 80424.0, 0.45, "hough", ring_support=0.8)
    weak_oversized = _LogCandidate((500.0, 300.0), 310.0, 0.9, 75476.0, 0.45, "hough", ring_support=0.50)
    valid_big = _LogCandidate((500.0, 350.0), 310.0, 0.9, 75476.0, 0.45, "hough", ring_support=0.85)
    filtered = RearAuditPipeline._filter_oversized_edge_outliers(
        core + [wall_outlier, weak_oversized, valid_big]
    )
    assert wall_outlier not in filtered
    assert weak_oversized not in filtered
    assert valid_big in filtered

    # 3. Custom mode suppresses Hough/contour fallback even when primary returns 0
    h, w = 300, 400
    img = np.full((h, w, 3), 30, dtype=np.uint8)
    cv2.circle(img, (200, 150), 40, (120, 165, 205), -1)
    cv2.circle(img, (200, 150), 40, (35, 50, 75), 2)
    img_path = tmp_path / "custom_no_fallback.jpg"
    assert cv2.imwrite(str(img_path), img)

    cfg = AppConfig()
    cfg.model.mode = "custom"
    pipeline = RearAuditPipeline(
        config=cfg,
        detector=_MockRearDetector(DetectionOutput.empty(h, w)),  # type: ignore[arg-type]
        enable_hybrid_fallback=True,
    )
    rep = pipeline.audit_image(img_path, output_dir=tmp_path / "out", session_id="custom_mode")
    assert rep.metadata["hybrid_fallback_used"] is False
    assert rep.total_count == 0


def _stack_with_floor_poles_scene() -> tuple[np.ndarray, int, int, list]:
    """A small stack with a shadowed log and two dark poles lying on the bright truck floor."""
    h, w = 480, 560
    img = np.full((h, w, 3), 25, dtype=np.uint8)
    # Bright truck-bed floor in lower region below 2-row stack (floor_ref ~ 190 -> dark_thr ~ 82)
    img[240:465, 40:520] = (175, 185, 195)

    # 5 visible stack logs across 2 rows + 1 dark shadowed inner/bottom log (low contrast)
    stack_specs = [
        (140, 120, 38, (120, 165, 205), (35, 50, 75)),
        (260, 120, 38, (120, 165, 205), (35, 50, 75)),
        (380, 120, 38, (120, 165, 205), (35, 50, 75)),
        (140, 200, 38, (120, 165, 205), (35, 50, 75)),
        (380, 200, 38, (120, 165, 205), (35, 50, 75)),
        (260, 200, 36, (44, 48, 52), (82, 86, 90)),
    ]
    for cx, cy, r, fill, edge in stack_specs:
        cv2.circle(img, (cx, cy), r, fill, -1)
        cv2.circle(img, (cx, cy), r, edge, 2)

    # 2 oblique dark poles on the floor (angle ~45 deg, width ~28px -> 0.37 * med_d)
    cv2.line(img, (120, 290), (200, 390), (38, 42, 46), 28)
    cv2.line(img, (290, 285), (370, 385), (38, 42, 46), 28)
    return img, h, w, stack_specs


def test_rear_audit_clahe_dark_log_and_floor_pole_detection(tmp_path: Path) -> None:
    """CLAHE stack pass recovers dark corner logs and floor-pole detector isolates oblique bed poles."""
    img, h, w, stack_specs = _stack_with_floor_poles_scene()

    img_path = tmp_path / "clahe_and_poles.jpg"
    assert cv2.imwrite(str(img_path), img)

    cfg = AppConfig()
    cfg.rear_audit.min_area_px = 400
    cfg.rear_audit.count_floor_logs = True  # floor logs are only counted when asked for
    pipeline = RearAuditPipeline(
        config=cfg,
        detector=_MockRearDetector(DetectionOutput.empty(h, w)),  # type: ignore[arg-type]
        enable_hybrid_fallback=True,
        enable_floor_pole_detection=True,
    )

    # Direct CLAHE pass test given the 5 bright stack logs enclosing dark log (260, 200)
    seed_cands = [
        _LogCandidate((float(cx), float(cy)), float(2 * r), 0.9, math.pi * r * r, 0.45, "hough")
        for cx, cy, r, _, _ in stack_specs[:5]
    ]
    clahe_out = pipeline._augment_with_clahe_stack_pass(img, seed_cands, scale=1.0)
    assert len(clahe_out) >= 6

    # Full audit detects stack logs + 2 floor poles, while extract_log_masks stays stack-only
    report = pipeline.audit_image(img_path, output_dir=tmp_path / "out", session_id="clahe_poles")
    assert report.metadata["floor_poles_count"] == 2
    assert report.metadata["stack_logs_count"] >= 5
    assert report.total_count == report.metadata["stack_logs_count"] + 2
    assert report.metadata["detection_method"]["floor_pole"] == 2
    floor = [log for log in report.logs if log.location == "floor"]
    assert len(floor) == 2
    assert all(log.size_flag is None and log.diameter_px is None for log in floor)
    assert all(log.confidence is None for log in report.logs)
    assert report.thin_count == 0

    stack_masks = pipeline.extract_log_masks(img, class_id=2)
    assert len(stack_masks) == report.metadata["stack_logs_count"]





def test_floor_logs_are_not_counted_unless_asked_for(tmp_path: Path) -> None:
    """Logs lying on the truck floor are not part of the load: by default they are not found or counted."""
    img, h, w, _ = _stack_with_floor_poles_scene()
    img_path = tmp_path / "no_floor.jpg"
    assert cv2.imwrite(str(img_path), img)

    cfg = AppConfig()
    cfg.rear_audit.min_area_px = 400
    cfg.rear_audit.pixel_to_cm = 0.5
    cfg.rear_audit.log_length_m = 3.0
    assert cfg.rear_audit.count_floor_logs is False  # the default
    pipeline = RearAuditPipeline(
        config=cfg,
        detector=_MockRearDetector(DetectionOutput.empty(h, w)),  # type: ignore[arg-type]
        enable_hybrid_fallback=True,
    )
    report = pipeline.audit_image(img_path, output_dir=tmp_path / "out", session_id="no_floor")

    assert report.metadata["count_floor_logs"] is False
    assert report.metadata["floor_poles_count"] == 0 and report.metadata["detection_method"]["floor_pole"] == 0
    assert all(log.location == "stack" for log in report.logs)
    assert report.total_count == report.metadata["stack_logs_count"] >= 5
    # Every log is measured, so none is added to the volume at the median size.
    assert report.metadata["volume"]["estimated_log_count"] == 0
    expected = sum(quarter_girth_cft(log.diameter_px * 0.5, 3.0) for log in report.logs)
    assert report.total_volume_cft == pytest.approx(expected, rel=1e-3)

    cfg.rear_audit.count_floor_logs = True
    counted = RearAuditPipeline(
        config=cfg,
        detector=_MockRearDetector(DetectionOutput.empty(h, w)),  # type: ignore[arg-type]
        enable_hybrid_fallback=True,
    ).audit_image(img_path, output_dir=tmp_path / "out", session_id="with_floor")
    assert counted.metadata["count_floor_logs"] is True
    assert counted.metadata["floor_poles_count"] == 2
    assert counted.total_count == report.total_count + 2
    assert counted.total_volume_cft > report.total_volume_cft  # the floor logs now add volume


def test_looks_like_log_stack_flags_uneven_overlapping_circles() -> None:
    """Evenly sized touching circles pass; widely varying overlapping ones are flagged."""

    def _circle(x: float, y: float, d: float) -> _LogCandidate:
        return _LogCandidate((x, y), d, 0.9, d * d, 0.4, "hough")

    stack = [_circle(100.0 * i, 0.0, 95.0 + 5 * (i % 3)) for i in range(8)]
    clutter = [_circle(40.0 * i, 0.0, 40.0 if i % 2 else 200.0) for i in range(8)]
    assert _looks_like_log_stack(stack) is True
    assert _looks_like_log_stack(clutter) is False


def test_audit_image_reports_no_logs_when_marks_are_not_a_stack(tmp_path: Path, monkeypatch) -> None:
    """A photo that fails the stack check has no count unless the caller insists."""
    pipeline = RearAuditPipeline(config=AppConfig(), detector=MagicMock())
    clutter = [
        _LogCandidate((100.0 + 40 * i, 200.0), 40.0 if i % 2 else 200.0, 0.9, 5000.0, 0.45, "hough")
        for i in range(8)
    ]
    monkeypatch.setattr(pipeline, "_detect_ordered_candidates", lambda image: (clutter, 0, 0, True))
    photo = tmp_path / "yard.jpg"
    cv2.imwrite(str(photo), np.zeros((480, 640, 3), dtype=np.uint8))

    rejected = pipeline.audit_image(photo, output_dir=tmp_path / "out")
    assert rejected.metadata["stack_rejected"] is True
    assert (rejected.total_count, rejected.logs) == (0, [])

    forced = pipeline.audit_image(photo, output_dir=tmp_path / "out", allow_non_stack=True)
    assert forced.metadata["stack_rejected"] is False
    assert forced.metadata["looks_like_stack"] is False
    assert forced.total_count == 8


@pytest.mark.parametrize(
    ("names", "shape_finding"),
    [({0: "timber", 1: "grapple"}, True), ({0: "timber", 1: "rear_log_end"}, False)],
)
def test_custom_video_model_does_not_switch_off_rear_shape_finding(
    names: dict[int, str], shape_finding: bool
) -> None:
    """Only a custom model that knows rear log ends replaces shape-finding on rear photos."""
    cfg = AppConfig()
    cfg.model.mode = "custom"
    detector = TimberDetector.__new__(TimberDetector)  # skip loading weights
    detector.config = cfg
    detector.detector_model = MagicMock(names=names)
    pipeline = RearAuditPipeline(config=cfg, detector=detector, enable_hybrid_fallback=True)

    assert pipeline._should_run_fallback(0) is shape_finding


# --- Circles that are not on the stack ---------------------------------------------------------------------


def _stack_grid(columns: int = 5, rows: int = 4, d: float = 60.0, pitch: float = 66.0, method: str = "hough") -> list[_LogCandidate]:
    """A packed block of circles: neighbours are 6 px apart."""
    return [_candidate(200.0 + c * pitch, 200.0 + r * pitch, d, method) for r in range(rows) for c in range(columns)]


def test_a_single_circle_far_from_the_stack_is_cut_off_and_one_beside_it_is_not() -> None:
    grid = _stack_grid()
    far = _candidate(900.0, 200.0, 60.0)
    beside = _candidate(200.0 + 5 * 66.0, 200.0, 60.0)  # one more in the first row: touching its neighbour

    assert _cut_off_circles(grid + [far]) == {len(grid)}
    assert _cut_off_circles(grid + [beside]) == set()


def test_a_small_group_cut_off_from_the_stack_goes_but_not_when_there_is_no_main_body() -> None:
    grid = _stack_grid()
    pair = [_candidate(900.0, 200.0, 60.0), _candidate(966.0, 200.0, 60.0)]
    assert _cut_off_circles(grid + pair) == {len(grid), len(grid) + 1}

    four = [_candidate(900.0 + 66.0 * i, 200.0, 60.0) for i in range(4)]
    assert _cut_off_circles(grid + four) == set()  # 4 is more than a stray group

    # circles scattered all over, with no body holding most of them (as on a side view): nothing is "the
    # stack", so nothing is called cut off
    body = _stack_grid(columns=7, rows=2)  # 14 circles
    scattered = [_candidate(100.0 + 150.0 * (i % 5), 520.0 + 90.0 * (i // 5), 60.0) for i in range(10)]
    assert len(body) < 0.6 * (len(body) + len(scattered))
    assert _cut_off_circles(body + scattered) == set()


def test_cut_off_judges_nothing_when_there_are_too_few_circles_to_know_the_stack() -> None:
    few = _stack_grid(columns=3, rows=3)  # 9 circles
    assert len(few) < _OFF_STACK_MIN_CIRCLES
    assert _cut_off_circles(few + [_candidate(900.0, 200.0, 60.0)]) == set()


def _painted(circles: list[_LogCandidate], colours: dict[int, tuple[int, int, int]], size=(700, 1000)) -> np.ndarray:
    image = np.full((*size, 3), 40, dtype=np.uint8)
    for index, cand in enumerate(circles):
        cv2.circle(image, (int(cand.center_xy[0]), int(cand.center_xy[1])), int(cand.diameter_px / 2), colours.get(index, (70, 110, 170)), -1)
    return image


def test_the_inside_of_a_wood_coloured_circle_is_red_and_a_leafy_one_is_green() -> None:
    wood, leaf = _candidate(100.0, 100.0, 80.0), _candidate(300.0, 100.0, 80.0)
    image = _painted([wood, leaf], {1: (60, 140, 70)}, size=(300, 500))  # BGR: green leaves

    redness_wood, redness_leaf = _interior_green(image, [wood, leaf])

    assert redness_wood > 5.0 and redness_leaf < -5.0


def test_off_stack_drops_a_green_circle_touching_the_stack_and_a_far_one_and_nothing_else() -> None:
    grid = _stack_grid()
    green_beside = _candidate(200.0 + 5 * 66.0, 200.0, 60.0)  # touches the stack, so only its colour gives it away
    far = _candidate(900.0, 600.0, 60.0)
    circles = grid + [green_beside, far]
    image = _painted(circles, {len(grid): (60, 140, 70)})
    pipeline = _rescue_pipeline()

    kept = pipeline._drop_off_stack_circles(image, list(circles))

    assert kept == grid  # the same circle objects, in the same order
    assert all(a is b for a, b in zip(kept, grid))
    assert pipeline.circles_off_stack == 2


def test_off_stack_hands_the_list_back_untouched_when_every_circle_is_on_the_stack() -> None:
    grid = _stack_grid()
    image = _painted(grid, {})
    pipeline = _rescue_pipeline()
    circles = list(grid)

    kept = pipeline._drop_off_stack_circles(image, circles)

    assert kept is circles and pipeline.circles_off_stack == 0


def test_off_stack_never_judges_model_masks_or_floor_poles() -> None:
    grid = _stack_grid()
    far_model = _candidate(900.0, 600.0, 60.0, method="primary")
    green_pole = _candidate(900.0, 200.0, 60.0, method="floor_pole")
    circles = grid + [far_model, green_pole]
    image = _painted(circles, {len(grid) + 1: (60, 140, 70)})

    kept = _rescue_pipeline()._drop_off_stack_circles(image, list(circles))

    assert len(kept) == len(circles)


def test_a_bed_region_drops_circles_centred_outside_it_and_is_where_the_finders_search() -> None:
    grid = _stack_grid()  # x 200-500, y 200-400 in a 1000 x 700 photo
    outside = [_candidate(700.0, 300.0, 60.0), _candidate(300.0, 600.0, 60.0)]
    circles = grid + outside
    image = _painted(circles, {})
    pipeline = _rescue_pipeline()
    pipeline.config.rear_audit.bed_region = [0.15, 0.2, 0.6, 0.65]  # x 150-600, y 140-455

    kept = pipeline._drop_off_stack_circles(image, list(circles))

    assert len(kept) == len(grid) and pipeline.circles_off_stack == 2
    assert pipeline._estimate_truck_region((700, 1000), []) == (150, 140, 600, 455)
    assert pipeline._estimate_truck_region((700, 1000), grid[:5]) == (150, 140, 600, 455)  # it beats the estimate


def test_no_bed_region_is_the_default_and_a_bad_one_is_refused() -> None:
    assert AppConfig().rear_audit.bed_region is None
    for bad in ([0.5, 0.2, 0.4, 0.8], [0.0, 0.0, 1.0], [0.1, 0.1, 1.2, 0.9], [0.1, 0.5, 0.9, 0.5]):
        with pytest.raises(ValueError):
            AppConfig.model_validate({"rear_audit": {"bed_region": bad}})


# --- A side view is not a count ---------------------------------------------------------------------------


def _striped(height: int = 700, width: int = 1000) -> np.ndarray:
    """Long horizontal bark lines: the sides of logs."""
    image = np.full((height, width, 3), 40, dtype=np.uint8)
    rng = np.random.default_rng(2)
    for y in range(80, height - 80, 9):
        cv2.line(image, (60, y), (width - 60, y + int(rng.integers(-1, 2))), (int(rng.integers(70, 130)),) * 3, 3)
    return cv2.GaussianBlur(image, (0, 0), 1.2)


def _ringed(circles: list[_LogCandidate], height: int = 700, width: int = 1000) -> np.ndarray:
    image = np.full((height, width, 3), 40, dtype=np.uint8)
    for c in circles:
        centre, radius = (int(c.center_xy[0]), int(c.center_xy[1])), int(c.diameter_px / 2)
        cv2.circle(image, centre, radius, (90, 120, 160), -1)
        for ring in range(1, 4):
            cv2.circle(image, centre, int(radius * ring / 4), (50, 70, 100), 2)
        cv2.line(image, (centre[0] - radius // 2, centre[1] - radius // 3), (centre[0] + radius // 3, centre[1] + radius // 2), (50, 70, 100), 2)
    return cv2.GaussianBlur(image, (0, 0), 1.2)


def _audit_marks(tmp_path: Path, image: np.ndarray, circles: list[_LogCandidate], name: str, filtered: int = 0, **kwargs):
    """Audit ``image`` with the finders' result fixed to ``circles``."""
    h, w = image.shape[:2]
    path = tmp_path / f"{name}.png"
    assert cv2.imwrite(str(path), image)
    pipeline = RearAuditPipeline(
        config=AppConfig(),
        detector=_MockRearDetector(DetectionOutput.empty(h, w)),  # type: ignore[arg-type]
        enable_hybrid_fallback=True,
    )
    pipeline._detect_ordered_candidates = lambda _image: (list(circles), filtered, filtered, True)  # type: ignore[method-assign]
    return pipeline.audit_image(path, output_dir=tmp_path / "out", session_id=name, **kwargs)


def test_circles_on_the_side_of_a_load_are_rejected_with_a_reason(tmp_path: Path) -> None:
    grid = _stack_grid()
    report = _audit_marks(tmp_path, _striped(), grid, "side")

    codes = [c["code"] for c in report.metadata["photo_checks"]]
    assert report.metadata["stack_rejected"] is True and report.total_count == 0
    assert "wrong_view" in codes  # the reason is kept, as "too dark" is
    assert report.metadata["view_alignment"] >= 0.4
    wrong = next(c for c in report.metadata["photo_checks"] if c["code"] == "wrong_view")
    assert wrong["severity"] == "retake"


def test_a_side_view_counted_anyway_keeps_its_marks_and_still_says_retake(tmp_path: Path) -> None:
    grid = _stack_grid()
    report = _audit_marks(tmp_path, _striped(), grid, "side_forced", allow_non_stack=True)

    assert report.metadata["stack_rejected"] is False and report.total_count == len(grid)
    assert any(c["code"] == "wrong_view" for c in report.metadata["photo_checks"])


def test_circles_on_log_ends_seen_from_behind_are_not_a_side_view(tmp_path: Path) -> None:
    grid = _stack_grid()
    report = _audit_marks(tmp_path, _ringed(grid), grid, "rear")

    assert report.metadata["stack_rejected"] is False and report.total_count == len(grid)
    assert report.metadata["view_alignment"] < 0.4
    assert all(c["code"] != "wrong_view" for c in report.metadata["photo_checks"])


def test_the_view_is_not_judged_on_marks_the_model_made(tmp_path: Path) -> None:
    """Model detections are end faces by definition; only shape-found marks are checked for their view."""
    grid = _stack_grid()
    report = _audit_marks(tmp_path, _striped(), grid, "model_marks", filtered=len(grid))

    assert report.metadata["view_alignment"] is None
    assert report.metadata["stack_rejected"] is False
