"""Verification tests for src.photo_quality: spotting a photo that should be retaken."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.photo_quality import PhotoCheck, check_photo, scene_brightness, scene_roi, sharpness, verdict
from src.reference_board import BoardScale, MarkerReading


def _stack_photo(width: int = 2400, height: int = 1800, seed: int = 3):
    """A grey photo with a 4 x 6 stack of textured log ends; returns the photo and the circles."""
    rng = np.random.default_rng(seed)
    base = rng.integers(40, 200, size=(height, width), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (0, 0), 1.2)
    image = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    circles = []
    for row in range(4):
        for col in range(6):
            circles.append((600.0 + col * 260.0, 500.0 + row * 260.0, 240.0))
    return image, circles


def _codes(checks) -> list[str]:
    return [check.code for check in checks]


def _marker(tilt: float = 1.0) -> MarkerReading:
    w = 100.0
    corners = [(0.0, 0.0), (w, 0.0), (w, w * tilt), (0.0, w * tilt)]
    return MarkerReading(marker_id=0, center_xy=(50.0, 50.0), side_px=w, corners=corners)


def _board(tilt: float = 1.0) -> BoardScale:
    return BoardScale(cm_per_px=0.15, marker_cm=15.0, marker_count=1, spread_pct=0.0, markers=[_marker(tilt)])


def test_a_sharp_well_lit_photo_of_a_whole_stack_has_no_problems() -> None:
    image, circles = _stack_photo()

    assert check_photo(image, circles) == []
    assert verdict([]) == "ok"


def test_a_blurry_photo_is_to_be_retaken_but_a_slightly_soft_one_is_not() -> None:
    image, circles = _stack_photo()
    assert "blurry" not in _codes(check_photo(cv2.GaussianBlur(image, (0, 0), 0.8), circles))

    checks = check_photo(cv2.GaussianBlur(image, (0, 0), 6), circles)

    assert _codes(checks) == ["blurry"] and checks[0].severity == "retake"
    assert verdict(checks) == "retake"
    assert "Hold the phone still" in checks[0].message


def test_sharpness_does_not_change_when_a_photo_is_darker() -> None:
    image, circles = _stack_photo()
    gray = cv2.cvtColor(image[500:1500, 500:2200], cv2.COLOR_BGR2GRAY)

    assert sharpness((gray * 0.5).astype(np.uint8)) == pytest.approx(sharpness(gray), rel=0.15)


def test_a_dark_photo_is_to_be_retaken_for_darkness_not_blur() -> None:
    image, circles = _stack_photo()
    dark = (image * 0.2).astype(np.uint8)

    checks = check_photo(dark, circles)

    assert _codes(checks) == ["too_dark"] and checks[0].severity == "retake"


def test_scene_roi_is_the_truck_bed_of_a_large_photo_and_the_whole_of_a_small_one() -> None:
    assert scene_roi(3060, 4080) == (734, 612, 3672, 2570)
    assert scene_roi(480, 640) == (0, 0, 640, 480)


def test_scene_brightness_reads_the_bed_region_and_ignores_a_bright_sky() -> None:
    image = np.full((1800, 2400, 3), 40, dtype=np.uint8)
    image[:300] = 250  # sky above the region the finders search
    assert scene_brightness(image) == pytest.approx(40.0, abs=1.0)
    assert scene_brightness((image * 0.5).astype(np.uint8)) == pytest.approx(20.0, abs=1.0)


def test_a_photo_with_no_stack_found_is_called_too_dark_only_when_it_is_dark_all_over() -> None:
    image, _ = _stack_photo()

    assert check_photo(image, []) == []  # bright, nothing to say
    checks = check_photo((image * 0.1).astype(np.uint8), [])

    assert _codes(checks) == ["too_dark"] and checks[0].severity == "retake"
    assert "too dark to see the log ends" in checks[0].message


def test_glare_is_a_note_not_a_reason_to_retake() -> None:
    image, circles = _stack_photo()
    bright = image.copy()
    bright[700:950, 700:1200] = 255  # a patch of the stack washed out by the sun, about 8% of it

    checks = check_photo(bright, circles)

    assert _codes(checks) == ["glare"] and checks[0].severity == "note"
    assert verdict(checks) == "ok"


def test_a_stack_running_off_the_edge_names_the_edges() -> None:
    image, circles = _stack_photo()
    shifted = [(x - 520.0, y, d) for x, y, d in circles]  # the first column now hangs off the left edge

    checks = check_photo(image, shifted)

    assert _codes(checks) == ["stack_cut_off"]
    assert "left edge" in checks[0].message and "right" not in checks[0].message.split("edge")[0]
    both = check_photo(image, [(x - 520.0, y + 700.0, d) for x, y, d in circles])
    assert "left and bottom edge" in both[0].message


def test_a_missing_board_is_a_retake_unless_the_camera_has_its_own_scale() -> None:
    image, circles = _stack_photo()

    assert _codes(check_photo(image, circles, board=None, board_expected=False)) == []
    missing = check_photo(image, circles, board=None, board_expected=True)
    assert _codes(missing) == ["board_missing"] and missing[0].severity == "retake"
    fallback = check_photo(image, circles, board=None, board_expected=True, has_other_scale=True)
    assert fallback[0].severity == "note" and "camera setup scale" in fallback[0].message


def test_a_board_turned_away_from_the_camera_is_a_retake() -> None:
    image, circles = _stack_photo()

    assert check_photo(image, circles, board=_board(1.0), board_expected=True) == []
    assert check_photo(image, circles, board=_board(0.93), board_expected=True) == []
    tilted = check_photo(image, circles, board=_board(0.7), board_expected=True)
    assert _codes(tilted) == ["board_tilted"] and tilted[0].severity == "retake" and tilted[0].value == pytest.approx(0.7)


def test_a_low_resolution_photo_with_tiny_logs_gets_notes() -> None:
    image, circles = _stack_photo()
    small = cv2.resize(image, None, fx=0.2, fy=0.2, interpolation=cv2.INTER_AREA)

    checks = check_photo(small, [(x / 5, y / 5, d / 5) for x, y, d in circles])

    # (Averaging a noise texture down also makes it look blurry, which says nothing about these two.)
    assert {"low_resolution", "logs_small"} <= set(_codes(checks))
    assert all(check.severity == "note" for check in checks if check.code in ("low_resolution", "logs_small"))


def test_retake_reasons_come_before_notes() -> None:
    image, circles = _stack_photo()
    bright_blur = image.copy()
    bright_blur[700:950, 700:1200] = 255
    bright_blur = cv2.GaussianBlur(bright_blur, (0, 0), 6)

    checks = check_photo(bright_blur, circles)

    assert [c.severity for c in checks] == sorted((c.severity for c in checks), key=lambda s: s != "retake")
    assert checks[0].severity == "retake" and "glare" in _codes(checks)


def test_a_photo_with_no_logs_only_gets_the_checks_that_need_none() -> None:
    image, _ = _stack_photo(width=900, height=700)

    checks = check_photo(image, [])

    assert _codes(checks) == ["low_resolution"]
    assert isinstance(checks[0], PhotoCheck)
