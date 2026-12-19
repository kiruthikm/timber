"""Tests for lining up two photos of a log stack and finding which logs are new."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from src import photo_match as pm
from src.reference_board import MarkerReading


def _stack(rows: int = 6, cols: int = 8, pitch: float = 120.0, seed: int = 1) -> list[pm.Circle]:
    """A staggered stack of logs with the uneven sizes and spacing of a real one."""
    rng = np.random.default_rng(seed)
    circles: list[pm.Circle] = []
    for r in range(rows):
        for c in range(cols):
            x = 300 + c * pitch + (pitch / 2 if r % 2 else 0) + rng.normal(0, 0.05 * pitch)
            y = 400 + r * pitch * 0.87 + rng.normal(0, 0.05 * pitch)
            circles.append((x, y, pitch * 0.95 * (1 + rng.normal(0, 0.08))))
    return circles


def _moved(circles, matrix: np.ndarray, seed: int, position_noise: float = 0.04, size_noise: float = 0.05):
    """The same logs as another photo sees them: transformed, with detection noise."""
    rng = np.random.default_rng(seed)
    scale = math.sqrt(abs(np.linalg.det(matrix[:2, :2])))
    out = []
    for x, y, d in circles:
        px, py = cv2.perspectiveTransform(np.float32([[[x, y]]]), matrix)[0, 0]
        out.append(
            (
                float(px) + rng.normal(0, position_noise * d),
                float(py) + rng.normal(0, position_noise * d),
                d * scale * (1 + rng.normal(0, size_noise)),
            )
        )
    return out


def _view(scale: float, degrees: float, dx: float, dy: float, tilt: float = 0.0) -> np.ndarray:
    a = math.radians(degrees)
    return np.array(
        [
            [scale * math.cos(a), -scale * math.sin(a), dx],
            [scale * math.sin(a), scale * math.cos(a), dy],
            [tilt, -tilt, 1.0],
        ]
    )


def test_same_photo_twice_matches_every_log():
    stack = _stack()
    result = pm.match_logs(stack, stack)
    assert result.method == "identity"
    assert result.confident
    assert (result.matched, result.new, result.lost) == (len(stack), 0, 0)
    assert result.pairs == [(i, i) for i in range(len(stack))]
    assert result.median_offset == 0.0


def test_new_logs_are_found_individually():
    earlier = _stack(rows=5)
    later = _stack(rows=6)  # same first five rows, one more row loaded on top
    result = pm.match_logs(earlier, later)
    assert result.confident
    assert result.new == 8
    assert result.lost == 0
    assert result.new_indices == list(range(len(earlier), len(later)))


def test_a_missed_log_and_a_new_log_do_not_cancel_out():
    earlier = _stack()
    later = list(earlier)
    gone = {3, 17}
    later = [c for i, c in enumerate(later) if i not in gone]
    added = [(1500.0, 420.0, 110.0), (1500.0, 540.0, 105.0)]
    later += added
    assert len(later) == len(earlier)  # subtracting the counts would say 0 new logs
    result = pm.match_logs(earlier, later)
    assert result.confident
    assert result.new == 2
    assert result.lost == 2
    assert set(result.lost_indices) == gone
    assert set(result.new_indices) == {len(later) - 2, len(later) - 1}


def test_camera_moved_between_photos_circles_only():
    earlier = _stack()
    matrix = _view(scale=1.12, degrees=4.0, dx=-140.0, dy=95.0, tilt=2e-5)
    later = _moved(earlier, matrix, seed=7)
    later = later[:-3]  # three logs of the later photo were not detected
    later += [(2000.0, 700.0, 120.0), (2130.0, 700.0, 118.0)]  # two new logs, off to the side
    result = pm.match_logs(earlier, later)
    assert result.confident
    assert result.method in ("pattern", "board", "features")
    assert result.new == 2
    assert set(result.new_indices) == {len(later) - 2, len(later) - 1}
    assert result.lost == 3


def test_a_new_row_on_a_nearly_periodic_stack_is_not_taken_for_a_shift():
    pitch = 100.0
    earlier = [(200 + c * pitch, 300 + r * pitch, 95.0) for r in range(5) for c in range(8)]
    # The camera moved half a log to the right and a new row was loaded below.
    later = [(x - pitch / 2, y, d) for x, y, d in earlier]
    later += [(200 + c * pitch - pitch / 2, 300 + 5 * pitch, 95.0) for c in range(8)]
    result = pm.match_logs(earlier, later)
    assert result.confident
    assert result.new == 8
    assert result.lost == 0


def test_no_earlier_photo_means_everything_is_new():
    stack = _stack(rows=2, cols=3)
    result = pm.match_logs([], stack)
    assert result.method == "none"
    assert result.confident
    assert result.new == len(stack)
    assert result.new_indices == list(range(len(stack)))


def test_no_logs_in_the_later_photo_is_not_trusted():
    stack = _stack(rows=2, cols=3)
    result = pm.match_logs(stack, [])
    assert not result.confident
    assert result.lost == len(stack)
    assert result.notes


def test_an_unrelated_stack_is_not_confident():
    earlier = _stack(seed=1)
    rng = np.random.default_rng(5)
    later = [(float(rng.uniform(0, 2000)), float(rng.uniform(0, 1500)), float(rng.uniform(60, 160))) for _ in range(40)]
    result = pm.match_logs(earlier, later)
    assert not result.confident
    assert any("cannot be told reliably" in note for note in result.notes)


def test_pairing_is_one_to_one():
    # Two logs of the earlier photo sit on one log of the later photo: only the closer one pairs.
    a = np.array([[100.0, 100.0, 100.0], [140.0, 100.0, 100.0]])
    b = np.array([[110.0, 100.0, 100.0]])
    pairs = pm._pair_up(a, b)
    assert pairs == [(0, 0, pytest.approx(0.1))]


def test_pairing_ignores_logs_of_a_very_different_size():
    a = np.array([[100.0, 100.0, 100.0]])
    assert pm._pair_up(a, np.array([[100.0, 100.0, 30.0]])) == []
    assert pm._pair_up(a, np.array([[100.0, 100.0, 300.0]])) == []
    assert len(pm._pair_up(a, np.array([[100.0, 100.0, 70.0]]))) == 1


def _marker(marker_id: int, matrix: np.ndarray, origin=(100.0, 100.0), side=200.0) -> MarkerReading:
    square = np.float32(
        [[origin[0], origin[1]], [origin[0] + side, origin[1]], [origin[0] + side, origin[1] + side], [origin[0], origin[1] + side]]
    )
    moved = cv2.perspectiveTransform(square.reshape(-1, 1, 2), matrix).reshape(4, 2)
    return MarkerReading(
        marker_id=marker_id,
        center_xy=(float(moved[:, 0].mean()), float(moved[:, 1].mean())),
        side_px=float(np.linalg.norm(moved[0] - moved[1])),
        corners=[(float(x), float(y)) for x, y in moved],
    )


def test_a_reference_board_in_both_photos_gives_the_shift():
    earlier = _stack()
    matrix = _view(scale=0.9, degrees=-3.0, dx=420.0, dy=-180.0)
    later = _moved(earlier, matrix, seed=3, position_noise=0.02, size_noise=0.02)
    markers_a = [_marker(0, np.eye(3)), _marker(1, np.eye(3), origin=(900.0, 100.0))]
    markers_b = [_marker(0, matrix), _marker(1, matrix, origin=(900.0, 100.0))]

    fitted = pm._board_homography(markers_a, markers_b)
    assert fitted is not None
    probe = cv2.perspectiveTransform(np.float32([[[500.0, 600.0]]]), fitted)[0, 0]
    truth = cv2.perspectiveTransform(np.float32([[[500.0, 600.0]]]), matrix)[0, 0]
    assert np.hypot(*(probe - truth)) < 1.0

    result = pm.match_logs(earlier, later, markers_a=markers_a, markers_b=markers_b)
    assert result.method == "board"
    assert (result.matched, result.new, result.lost) == (len(earlier), 0, 0)


def test_a_board_seen_in_only_one_photo_is_not_used():
    assert pm._board_homography([_marker(0, np.eye(3))], [_marker(5, np.eye(3))]) is None
    assert pm._board_homography([], []) is None


def _textured_photo(circles, size=(1400, 2000), seed=0) -> np.ndarray:
    """A grey photo with blurred-noise texture, so there is something for keypoints to hold."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 255, size=size, dtype=np.uint8)
    noise = cv2.GaussianBlur(noise, (0, 0), 2.5)
    noise = cv2.normalize(noise, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(noise, cv2.COLOR_GRAY2BGR)


def test_image_keypoints_line_up_two_photos():
    earlier = _stack()
    image_a = _textured_photo(earlier)
    matrix = _view(scale=1.1, degrees=5.0, dx=-120.0, dy=80.0)
    image_b = cv2.warpPerspective(image_a, matrix, (image_a.shape[1], image_a.shape[0]), borderMode=cv2.BORDER_REFLECT)
    later = _moved(earlier, matrix, seed=11, position_noise=0.01, size_noise=0.01)

    fitted = pm._feature_homography(image_a, np.asarray(earlier), image_b, np.asarray(later))
    assert fitted is not None
    mapped = pm._map_circles(np.asarray(earlier), fitted)
    errors = np.hypot(mapped[:, 0] - np.asarray(later)[:, 0], mapped[:, 1] - np.asarray(later)[:, 1])
    assert float(np.median(errors)) < 5.0

    result = pm.match_logs(earlier, later, image_a, image_b)
    assert result.confident
    assert (result.matched, result.new, result.lost) == (len(earlier), 0, 0)


def test_keypoints_on_a_blank_photo_are_skipped_not_fatal():
    earlier = _stack()
    blank = np.full((1400, 2000, 3), 127, dtype=np.uint8)
    result = pm.match_logs(earlier, earlier, blank, blank)
    assert result.confident
    assert any("keypoints" in note for note in result.notes)


def test_a_flipped_or_collapsed_shift_is_not_plausible():
    assert not pm._plausible(None)
    assert not pm._plausible(np.diag([1.0, -1.0, 1.0]))  # a mirror image
    assert not pm._plausible(np.diag([0.01, 0.01, 1.0]))  # everything squeezed to a point
    assert not pm._plausible(np.full((3, 3), np.nan))
    assert pm._plausible(np.eye(3))
