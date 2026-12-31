"""Counting log ends from SAM outlines: choosing the outlines, and how the audit uses them."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterator, Optional

import cv2
import numpy as np
import pytest

from src.detector import DetectionOutput
from src.log_outlines import (
    LogOutline,
    bitten_logs,
    drop_dark_gaps,
    drop_loose_oddities,
    grid_points,
    merge_outlines,
    nearer_ends,
    outline_from_mask,
    select_log_ends,
    stack_region,
)
from src.rear_audit import RearAuditPipeline
from src.schemas import load_settings

STACK = [(300.0 + 110.0 * col, 260.0 + 110.0 * row) for row in range(4) for col in range(5)]


# A photo without any edge direction, so nothing in it looks like a side view.
NOISE = np.random.default_rng(7).integers(60, 200, (1200, 1600, 3), dtype=np.uint8)


def _disc(x: float, y: float, d: float = 100.0, agreement: float = 1.0) -> LogOutline:
    return LogOutline((x, y), d, 0.98, 0.95, 0.95, agreement)


def _logits(draw: Any, size: int = 256) -> np.ndarray:
    canvas = np.zeros((size, size), dtype=np.uint8)
    draw(canvas)
    return np.where(canvas > 0, 5.0, -5.0).astype(np.float32)


def test_an_oval_log_end_is_measured_in_photo_pixels() -> None:
    mask = _logits(lambda c: cv2.ellipse(c, (100, 80), (20, 15), 30, 0, 360, 1, -1))

    outline = outline_from_mask(mask, (400.0, 320.0), scale=0.25)

    assert outline is not None
    assert outline.center_xy == pytest.approx((400.0, 320.0), abs=4.0)
    assert outline.diameter_px == pytest.approx(2 * math.sqrt(20 * 15) * 4, rel=0.06)
    assert outline.aspect == pytest.approx(0.75, abs=0.05)


@pytest.mark.parametrize(
    "draw",
    [
        lambda c: cv2.rectangle(c, (40, 72), (160, 88), 1, -1),  # the long side of a log
        lambda c: cv2.fillPoly(c, [np.array([[60, 40], [100, 80], [140, 40], [140, 120], [60, 120]])], 1),
        lambda c: cv2.circle(c, (30, 30), 12, 1, -1),  # not under the point
        lambda c: cv2.rectangle(c, (0, 0), (255, 200), 1, -1),  # the background
    ],
)
def test_a_mask_that_is_not_shaped_like_a_log_end_is_refused(draw: Any) -> None:
    assert outline_from_mask(_logits(draw), (400.0, 340.0), scale=0.25) is None


def test_points_on_one_log_make_one_outline_and_a_lone_point_counts_for_little() -> None:
    same = [_disc(300 + i % 3, 300, 100 + i % 2) for i in range(12)]

    merged = merge_outlines([*same, _disc(600, 300)], step=25.0)

    assert [round(o.agreement, 2) for o in merged] == [pytest.approx(0.95, abs=0.06), 0.08]


def test_only_one_stack_of_alike_logs_is_kept() -> None:
    logs = [_disc(x, y, 95 + 3 * (i % 4)) for i, (x, y) in enumerate(STACK)]
    strays = [
        _disc(1400, 900),  # a log lying in the yard
        _disc(190, 260, 30),  # far too small
        _disc(345, 270, 100, agreement=0.6),  # half on one log and half on the next
        _disc(300, 700, 100, agreement=0.2),  # hardly any point agrees
    ]

    kept = select_log_ends([*strays, *logs], short_side=1200.0)

    assert sorted(o.center_xy for o in kept) == sorted(STACK)


def test_too_few_alike_outlines_are_not_a_stack() -> None:
    assert select_log_ends([_disc(x, y) for x, y in STACK[:7]], short_side=1200.0) == []
    assert select_log_ends([], short_side=1200.0) == []
    assert merge_outlines([], step=20.0) == []


def test_a_dark_gap_is_dropped_and_a_dark_log_is_not() -> None:
    gray = np.full((800, 1000), 20, dtype=np.uint8)
    for x, y in STACK:
        cv2.circle(gray, (int(x), int(y)), 50, 120, -1)
    cv2.circle(gray, (int(STACK[3][0]), int(STACK[3][1])), 50, 78, -1)  # a weathered log, 0.65 of the rest
    cv2.circle(gray, (int(STACK[7][0]), int(STACK[7][1])), 50, 45, -1)  # a hole

    kept = drop_dark_gaps([_disc(x, y) for x, y in STACK], gray)

    assert {o.center_xy for o in kept} == set(STACK) - {STACK[7]}
    assert drop_dark_gaps([], gray) == []


def test_logs_in_shade_are_kept_and_gaps_in_shade_are_not() -> None:
    gray = np.full((800, 1000), 20, dtype=np.uint8)
    for x, y in STACK:
        cv2.circle(gray, (int(x), int(y)), 50, 42 if x < 480 else 120, -1)  # two columns in deep shade
    holes = {STACK[6]: 18, STACK[13]: 30, STACK[14]: 18}  # one in the shade, two side by side in the light
    for (x, y), level in holes.items():
        cv2.circle(gray, (int(x), int(y)), 50, level, -1)

    kept = drop_dark_gaps([_disc(x, y) for x, y in STACK], gray)

    assert {o.center_xy for o in kept} == set(STACK) - set(holes)


def _refused(draw: Any, point: tuple[float, float], score: float = 0.97, agree: int = 6) -> list[tuple[np.ndarray, float]]:
    """What SAM's outline of a drawn shape leaves behind when ``outline_from_mask`` refuses it."""
    refused: list[tuple[np.ndarray, float]] = []
    canvas = np.zeros((250, 250), dtype=np.uint8)
    draw(canvas)
    logits = np.where(canvas > 0, 5.0, -5.0).astype(np.float32)
    for _ in range(agree):
        assert outline_from_mask(logits, point, 0.25, score, refused) is None
    assert len(refused) == agree
    return refused


FOOT = (300.0, 260.0 + 4 * 110.0)  # under the bottom row, where loose logs lie in front


def _bitten(canvas: np.ndarray, at: tuple[float, float] = FOOT) -> None:
    x, y = int(at[0] / 4), int(at[1] / 4)
    cv2.circle(canvas, (x, y), 12, 1, -1)
    cv2.rectangle(canvas, (x - 1, y + 3), (x + 7, y + 14), 0, -1)  # a loose log in front of its foot


def _lit(level: int = 110) -> np.ndarray:
    gray = np.full((1000, 1000), 20, dtype=np.uint8)
    for x, y in STACK:
        cv2.circle(gray, (int(x), int(y)), 50, 120, -1)
    cv2.circle(gray, (int(FOOT[0]), int(FOOT[1])), 50, level, -1)
    return gray


def test_a_partly_hidden_log_is_added_at_its_full_size() -> None:
    logs = [_disc(x, y) for x, y in STACK]
    refused = _refused(_bitten, (FOOT[0] - 20, FOOT[1] - 20))

    (found,) = bitten_logs(refused, logs, _lit(), step=40.0)

    assert found.center_xy == pytest.approx(FOOT, abs=5.0)
    assert found.diameter_px == pytest.approx(100.0, rel=0.07)


def _triangle(canvas: np.ndarray) -> None:
    x, y = int(FOOT[0] / 4), int(FOOT[1] / 4)
    cv2.fillPoly(canvas, [np.array([[x - 14, y + 10], [x + 14, y + 10], [x, y - 14]])], 1)


def _mostly_hidden(canvas: np.ndarray) -> None:
    x, y = int(FOOT[0] / 4), int(FOOT[1] / 4)
    cv2.circle(canvas, (x, y), 12, 1, -1)
    cv2.rectangle(canvas, (x - 14, y), (x + 14, y + 14), 0, -1)


def _with_a_tail(canvas: np.ndarray) -> None:
    x, y = int(FOOT[0] / 4), int(FOOT[1] / 4)
    cv2.circle(canvas, (x, y), 12, 1, -1)
    cv2.rectangle(canvas, (x, y - 5), (x + 26, y + 5), 1, -1)  # the end and side of a log lying askew


@pytest.mark.parametrize(
    ("draw", "score", "agree", "level"),
    [
        (_triangle, 0.97, 6, 110),
        (_with_a_tail, 0.97, 6, 110),
        (_mostly_hidden, 0.97, 6, 110),  # too little of it left to tell
        (_bitten, 0.80, 6, 110),  # SAM is not sure
        (_bitten, 0.97, 1, 110),  # only one point found it
        (_bitten, 0.97, 6, 25),  # a hole
        (lambda c: _bitten(c, at=(300.0, 860.0)), 0.97, 6, 110),  # a loose log on the floor, apart from the stack
        (lambda c: _bitten(c, at=(310.0, 590.0)), 0.97, 6, 110),  # a log already counted
    ],
)
def test_other_ragged_shapes_are_not_taken_for_hidden_logs(draw: Any, score: float, agree: int, level: int) -> None:
    canvas = np.zeros((250, 250), dtype=np.uint8)
    draw(canvas)
    rows, columns = np.nonzero(canvas)
    point = (4.0 * float(columns[0]) + 2.0, 4.0 * float(rows[0]) + 2.0)

    assert bitten_logs(_refused(draw, point, score, agree), [_disc(x, y) for x, y in STACK], _lit(level), step=40.0) == []


def test_hidden_logs_are_only_looked_for_beside_a_stack() -> None:
    assert bitten_logs(_refused(_bitten, (280.0, 680.0)), [_disc(x, y) for x, y in STACK[:7]], _lit(), step=40.0) == []


WOOD, WALL = (70, 95, 140), (125, 125, 125)
BESIDE = (300.0 - 110.0, 260.0 + 330.0)  # left of the bottom row: one log beside it


def _painted(marks: dict[tuple[float, float], tuple[int, int, int]]) -> np.ndarray:
    image = np.full((800, 1000, 3), 40, dtype=np.uint8)
    for index, ((x, y), colour) in enumerate(marks.items()):
        shade = 1.0 + 0.05 * (index % 5 - 2)  # no two logs are quite alike
        cv2.circle(image, (int(x), int(y)), 50, [int(c * shade) for c in colour], -1)
    return image


@pytest.mark.parametrize(
    ("place", "colour", "dropped"),
    [
        (BESIDE, WALL, True),  # background beside the stack
        (BESIDE, WOOD, False),  # a real log sticking out
        (STACK[7], WALL, False),  # an odd-coloured log inside the stack
        (STACK[0], WALL, False),  # and one on its corner, held by two neighbours at a right angle
    ],
)
def test_only_a_mark_that_is_both_loose_and_an_odd_colour_is_dropped(
    place: tuple[float, float], colour: tuple[int, int, int], dropped: bool
) -> None:
    marks = {**{spot: WOOD for spot in STACK}, place: colour}

    kept = drop_loose_oddities([_disc(x, y) for x, y in marks], _painted(marks))

    assert {o.center_xy for o in kept} == set(marks) - ({place} if dropped else set())


def test_a_handful_of_marks_is_too_few_to_call_one_odd() -> None:
    marks = {**{spot: WOOD for spot in STACK[:5]}, (850.0, 260.0): WALL}

    assert len(drop_loose_oddities([_disc(x, y) for x, y in marks], _painted(marks))) == 6


def _boxes(centres: list[tuple[float, float]], d: float = 100.0) -> np.ndarray:
    return np.array([[x - d / 2, y - d / 2, x + d / 2, y + d / 2] for x, y in centres], dtype=np.float32)


def test_the_stack_is_where_the_crowd_of_alike_boxes_is() -> None:
    boxes = np.vstack([_boxes(STACK), _boxes([(1500, 1000)]), _boxes([(600, 600)], 900)])

    found = stack_region(boxes, (1200, 1600))

    assert found is not None
    (left, top, right, bottom), typical = found
    assert typical == pytest.approx(100.0)
    assert (left, top, right, bottom) == pytest.approx((100.0, 60.0, 940.0, 790.0))
    assert stack_region(_boxes(STACK[:5]), (1200, 1600)) is None
    assert stack_region(np.empty((0, 4)), (1200, 1600)) is None


def test_the_number_of_points_is_bounded() -> None:
    points, step = grid_points((0.0, 0.0, 4000.0, 3000.0), typical=40.0)

    assert len(points) <= 750 and step > 40.0


class _SamDetector:
    """Stands in for the models: SAM answers with the disc drawn under a point."""

    def __init__(self, discs: list[tuple[float, float, float]], boxes: Optional[np.ndarray]) -> None:
        self.discs, self.boxes, self.asked = discs, boxes, 0
        self.bitten: Optional[tuple[float, float]] = None  # the disc with something in front of it

    def segment_rear_logs(self, image_bgr: np.ndarray, conf: Optional[float] = None) -> DetectionOutput:
        return DetectionOutput.empty(*image_bgr.shape[:2])

    def faint_boxes(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        return self.boxes

    def mask_logits_at_points(
        self, image_bgr: np.ndarray, points: list[tuple[float, float]], reach_px: float | None = None
    ) -> Iterator[tuple[int, np.ndarray, np.ndarray, float]]:
        self.asked += 1
        scale = 256.0 / max(image_bgr.shape[:2])
        corner = (NOISE[:-1, :-1] == image_bgr[0, 0]).all(axis=2) & (NOISE[1:, 1:] == image_bgr[1, 1]).all(axis=2)
        top, left = (int(v[0]) for v in np.nonzero(corner))  # where this crop sits in the photo
        for index, (x, y) in enumerate(points):
            answer = np.full((3, 256, 256), -5.0, dtype=np.float32)
            for cx, cy, d in self.discs:
                if math.hypot(cx - left - x, cy - top - y) < d / 2:
                    canvas = np.zeros((256, 256), dtype=np.uint8)
                    centre = (round((cx - left) * scale * 16), round((cy - top) * scale * 16))
                    cv2.circle(canvas, centre, round(d / 2 * scale * 16), 1, -1, shift=4)
                    if (cx, cy) == self.bitten:
                        px, py = round((cx - left) * scale), round((cy - top) * scale)
                        canvas[py + round(0.15 * d * scale):, px:] = 0
                    answer[0][canvas > 0] = 5.0
            yield index, answer, np.array([0.95, 0.5, 0.5], dtype=np.float32), scale


def _photo(path: Path) -> Path:
    cv2.imwrite(str(path), NOISE)
    return path


def _pipeline(detector: _SamDetector) -> RearAuditPipeline:
    config = load_settings()
    config.rear_audit.lift_dim_photos = False
    return RearAuditPipeline(config, detector)  # type: ignore[arg-type]


def test_the_audit_counts_the_outlined_logs_at_their_place_in_the_photo(tmp_path: Path) -> None:
    detector = _SamDetector([(x, y, 100.0) for x, y in STACK], _boxes(STACK))

    report = _pipeline(detector).audit_image(_photo(tmp_path / "p.png"), tmp_path, "outlined")

    assert report.total_count == len(STACK)
    assert report.metadata["detection_method"]["outline"] == len(STACK)
    for x, y in STACK:
        nearest = min(report.logs, key=lambda log: math.hypot(log.center_xy[0] - x, log.center_xy[1] - y))
        assert nearest.center_xy == pytest.approx((x, y), abs=8.0)
        assert nearest.diameter_px == pytest.approx(100.0, rel=0.08)


def test_the_audit_counts_a_partly_hidden_log(tmp_path: Path) -> None:
    detector = _SamDetector([(x, y, 100.0) for x, y in STACK], _boxes(STACK))
    detector.bitten = STACK[-1]

    report = _pipeline(detector).audit_image(_photo(tmp_path / "p.png"), tmp_path, "hidden")

    assert report.total_count == len(STACK)
    log = min(report.logs, key=lambda log: math.dist(log.center_xy, STACK[-1]))
    assert log.center_xy == pytest.approx(STACK[-1], abs=8.0)
    assert log.diameter_px == pytest.approx(100.0, rel=0.1)


def test_a_bed_region_leaves_out_logs_beyond_it(tmp_path: Path) -> None:
    pipeline = _pipeline(_SamDetector([(x, y, 100.0) for x, y in STACK], _boxes(STACK)))
    pipeline.config.rear_audit.bed_region = [0.0, 0.0, 0.42, 1.0]  # cuts off the last column

    report = pipeline.audit_image(_photo(tmp_path / "p.png"), tmp_path, "bed")

    assert report.total_count == 16


def test_the_search_goes_on_where_the_stack_runs_past_the_faint_boxes(tmp_path: Path) -> None:
    tall = [(x, 150.0 + 110.0 * row) for row in range(9) for x in (300.0, 410.0, 520.0, 630.0, 740.0)]
    detector = _SamDetector([(x, y, 100.0) for x, y in tall], _boxes(tall[:10]))  # boxes on two rows of nine

    report = _pipeline(detector).audit_image(_photo(tmp_path / "p.png"), tmp_path, "tall")

    assert report.total_count == len(tall)
    assert 1 < detector.asked <= 4


def test_a_stack_missed_at_first_is_looked_for_in_a_clearer_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    detector = _SamDetector([(x, y, 100.0) for x, y in STACK], None)
    looks: list[bool] = []

    def look(image_bgr: np.ndarray) -> np.ndarray:
        looks.append(np.array_equal(image_bgr, NOISE))
        return np.empty((0, 4), dtype=np.float32) if looks[-1] else _boxes(STACK)

    monkeypatch.setattr(detector, "faint_boxes", look)
    # The stand-in for SAM only knows crops of the photo itself, so this also shows the copy is not measured.
    report = _pipeline(detector).audit_image(_photo(tmp_path / "p.png"), tmp_path, "hazy")

    assert looks == [True, False]
    assert report.metadata["detection_method"]["outline"] == len(STACK)


@pytest.mark.parametrize("why", ["off", "no boxes", "no stack", "failed"])
def test_the_circle_finders_run_when_no_stack_is_outlined(
    why: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    boxes = {"no boxes": None, "no stack": np.empty((0, 4), dtype=np.float32)}.get(why, _boxes(STACK))
    detector = _SamDetector([(x, y, 100.0) for x, y in STACK], boxes)
    if why == "failed":
        def broken(*_: Any) -> Iterator[Any]:
            raise RuntimeError("not enough memory")
            yield
        monkeypatch.setattr(detector, "mask_logits_at_points", broken)
    pipeline = _pipeline(detector)
    pipeline.config.rear_audit.outline_finder = why != "off"
    ran: list[bool] = []
    monkeypatch.setattr(pipeline, "_augment_with_fallback", lambda *a, **k: (ran.append(True) or [], True))

    report = pipeline.audit_image(_photo(tmp_path / "p.png"), tmp_path, "fallback")

    assert ran and report.metadata["detection_method"]["outline"] == 0


def test_only_clear_and_larger_ends_beside_the_stack_belong_to_a_nearer_one() -> None:
    logs = [_disc(x, y) for x, y in STACK]
    front = [_disc(300.0 + 200.0 * i, 800.0, 180.0) for i in range(6)]
    others = [
        _disc(302.0, 802.0, 170.0),  # the first one again
        _disc(1500.0, 300.0, 110.0),  # a log of the usual size
        _disc(1300.0, 300.0, 400.0),  # far too large
        _disc(1300.0, 500.0, 180.0, agreement=0.3),  # hardly any point agrees
        _disc(355.0, 315.0, 160.0),  # on the counted logs
    ]

    assert sorted(o.center_xy for o in nearer_ends([*logs, *front, *others], logs)) == sorted(o.center_xy for o in front)
    assert nearer_ends(front, []) == []


@pytest.mark.parametrize(("in_front", "warned"), [(0, False), (2, False), (6, True)])
def test_a_second_stack_in_front_is_not_left_out_silently(in_front: int, warned: bool, tmp_path: Path) -> None:
    front = [(280.0 + 200.0 * i, 740.0, 190.0) for i in range(in_front)]
    detector = _SamDetector([*((x, y, 100.0) for x, y in STACK), *front], _boxes([*STACK, *((300.0 + 110.0 * i, 700.0) for i in range(10))]))

    report = _pipeline(detector).audit_image(_photo(tmp_path / "p.png"), tmp_path, "two")

    assert report.total_count == len(STACK)  # the count itself is as before
    found = [c for c in report.metadata["photo_checks"] if c["code"] == "second_stack"]
    assert [c["severity"] for c in found] == (["retake"] if warned else [])


@pytest.mark.parametrize(("circles", "too_few"), [(3, True), (20, False), (0, False)])
def test_a_few_round_shapes_are_marked_as_too_few_to_tell(
    circles: int, too_few: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.rear_audit import _LogCandidate

    pipeline = _pipeline(_SamDetector([], None))
    found = [_LogCandidate((x, y), 100.0, 0.9, 7854.0, 0.4, "hough") for x, y in STACK[:circles]]
    monkeypatch.setattr(pipeline, "_augment_with_fallback", lambda *a, **k: (found, True))

    report = pipeline.audit_image(_photo(tmp_path / "p.png"), tmp_path, "few")

    assert report.metadata["too_few_to_tell"] is too_few and report.total_count == circles


@pytest.mark.parametrize(("share", "rejected"), [(0.07, True), (0.30, True), (0.41, False), (None, False)])
def test_circles_that_sam_sees_nothing_round_under_are_refused_as_a_side_view(
    share: Optional[float], rejected: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.rear_audit import _LogCandidate

    pipeline = _pipeline(_SamDetector([], None))
    circles = [_LogCandidate((x, y), 100.0, 0.9, 7854.0, 0.4, "hough") for x, y in STACK]
    monkeypatch.setattr(pipeline, "_augment_with_fallback", lambda *a, **k: (circles, True))

    def check(_: np.ndarray, found: list[_LogCandidate]) -> list[_LogCandidate]:
        pipeline.sam_confirmed_share = share
        return found

    monkeypatch.setattr(pipeline, "_sam_check_circles", check)
    photo = _photo(tmp_path / "p.png")

    report = pipeline.audit_image(photo, tmp_path, "side")
    insisted = pipeline.audit_image(photo, tmp_path, "forced", allow_non_stack=True)

    assert (report.total_count == 0) is rejected and report.metadata["stack_rejected"] is rejected
    assert ("wrong_view" in [c["code"] for c in report.metadata["photo_checks"]]) is rejected
    assert insisted.total_count == len(STACK)
