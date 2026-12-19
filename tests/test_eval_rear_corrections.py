"""Verification tests for scripts/eval_rear_corrections.py scoring helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_rear_corrections.py"
_spec = importlib.util.spec_from_file_location("eval_rear_corrections", SCRIPT)
evalmod = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
_spec.loader.exec_module(evalmod)  # type: ignore[union-attr]


def _mark(x: float, y: float, source: str = "detected", location: str = "stack", d: float = 100.0) -> dict:
    return {"x": x, "y": y, "diameter_px": d, "location": location, "source": source}


def test_score_counts_found_added_and_extra_logs() -> None:
    """Checked logs are matched to circles; unmatched circles are extra, hand-added logs are tracked."""
    circles = [(100.0, 100.0, 100.0), (300.0, 100.0, 100.0), (900.0, 900.0, 100.0)]
    marks = [
        _mark(102, 98),  # found
        _mark(300, 104),  # found
        _mark(500, 100, source="added"),  # the audit still misses this one
        _mark(700, 700, source="added"),  # no circle near it either
        _mark(50, 50, location="floor"),  # floor marks are not scored
    ]

    score = evalmod.score_marks(circles, marks)

    assert score == {"checked": 4, "found": 2, "added_by_hand": 2, "added_now_found": 0, "extra": 1}


def test_score_credits_a_hand_added_log_that_is_now_found() -> None:
    circles = [(100.0, 100.0, 100.0), (500.0, 100.0, 90.0)]
    marks = [_mark(100, 100), _mark(505, 96, source="added", d=100.0)]

    score = evalmod.score_marks(circles, marks)

    assert (score["found"], score["added_now_found"], score["extra"]) == (2, 1, 0)


def test_one_circle_cannot_satisfy_two_marks() -> None:
    """Two checked marks side by side need two circles, so a single circle leaves one unfound."""
    score = evalmod.score_marks([(100.0, 100.0, 100.0)], [_mark(100, 100), _mark(130, 100)])

    assert (score["checked"], score["found"], score["extra"]) == (2, 1, 0)


def test_find_photo_prefers_the_original_upload_over_the_resaved_copy(tmp_path: Path) -> None:
    raw, snaps = tmp_path / "raw", tmp_path / "snapshots"
    raw.mkdir()
    snaps.mkdir()
    (snaps / "IMG_1_ab12cd34_source.jpg").write_bytes(b"copy")

    assert evalmod.find_photo("IMG_1_ab12cd34", raw, snaps) == snaps / "IMG_1_ab12cd34_source.jpg"
    (raw / "IMG_1.jpg").write_bytes(b"original")
    assert evalmod.find_photo("IMG_1_ab12cd34", raw, snaps) == raw / "IMG_1.jpg"
    assert evalmod.find_photo("IMG_2_00000000", raw, snaps) is None
