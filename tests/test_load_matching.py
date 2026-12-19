"""Tests for src.load_matching: matching each set's photo with the photo before it."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src import load_matching
from src.load_matching import refresh_load_matches, session_circles
from src.loads import LoadStore, SetPhoto
from src.schemas import RearAuditConfig


def _stack(rows: int, cols: int = 8, pitch: float = 120.0, seed: int = 1) -> list[tuple[float, float, float]]:
    rng = np.random.default_rng(seed)
    out = []
    for r in range(rows):
        for c in range(cols):
            x = 300 + c * pitch + (pitch / 2 if r % 2 else 0) + rng.normal(0, 0.05 * pitch)
            y = 400 + r * pitch * 0.87 + rng.normal(0, 0.05 * pitch)
            out.append((float(x), float(y), float(pitch * 0.95 * (1 + rng.normal(0, 0.08)))))
    return out


def _write_report(outputs: Path, session: str, circles, floor=()) -> None:
    logs = [
        {"log_id": i + 1, "center_xy": [x, y], "location": "stack", "diameter_px": d} for i, (x, y, d) in enumerate(circles)
    ] + [{"log_id": 900 + i, "center_xy": [x, y], "location": "floor", "diameter_px": d} for i, (x, y, d) in enumerate(floor)]
    path = outputs / "reports" / f"{session}_rear_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"session_id": session, "total_count": len(circles), "logs": logs}), encoding="utf-8")


def _write_checked(outputs: Path, session: str, circles) -> None:
    marks = [{"x": x, "y": y, "diameter_px": d, "location": "stack", "source": "detected"} for x, y, d in circles]
    path = outputs / "corrections" / f"{session}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"session_id": session, "total": len(circles), "marks": marks}), encoding="utf-8")


def _write_source(outputs: Path, session: str) -> None:
    path = outputs / "snapshots" / f"{session}_source.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full((1500, 2200, 3), 90, dtype=np.uint8))


def _load_with_two_photos(tmp_path: Path, first, second):
    store = LoadStore(tmp_path)
    load = store.create("MATCH 1")
    store.add_set(load.load_id)
    store.add_set(load.load_id)
    store.set_photo(load.load_id, 1, SetPhoto(session_id="photo_one", count=len(first)))
    store.set_photo(load.load_id, 2, SetPhoto(session_id="photo_two", count=len(second)))
    return store, load.load_id


def test_a_second_photo_is_matched_against_the_first_and_its_new_logs_are_kept(tmp_path: Path) -> None:
    first, second = _stack(4), _stack(5)
    for session, circles in (("photo_one", first), ("photo_two", second)):
        _write_report(tmp_path, session, circles)
        _write_source(tmp_path, session)
    store, load_id = _load_with_two_photos(tmp_path, first, second)

    refreshed = refresh_load_matches(store, load_id, tmp_path, RearAuditConfig())

    assert refreshed.sets[0].match is None  # nothing before the first photo
    found = refreshed.sets[1].match
    assert found is not None and found.confident
    assert (found.matched, found.new, found.lost) == (len(first), len(second) - len(first), 0)
    assert found.session_id == "photo_two" and found.previous_session_id == "photo_one"
    assert found.new_logs == second[len(first):]
    assert found.overlay == "snapshots/photo_two_new_vs_photo_one.jpg"
    picture = cv2.imread(str(tmp_path / found.overlay))
    assert picture is not None and picture.shape == (1500, 2200, 3)
    assert store.get(load_id).sets[1].match == found  # saved, not only returned


def test_a_pair_is_not_matched_again_while_nothing_changed(tmp_path: Path, monkeypatch) -> None:
    first, second = _stack(4), _stack(5)
    for session, circles in (("photo_one", first), ("photo_two", second)):
        _write_report(tmp_path, session, circles)
    store, load_id = _load_with_two_photos(tmp_path, first, second)
    calls = []
    real = load_matching.match_logs
    monkeypatch.setattr(load_matching, "match_logs", lambda *a, **k: calls.append(1) or real(*a, **k))

    refresh_load_matches(store, load_id, tmp_path, RearAuditConfig())
    refresh_load_matches(store, load_id, tmp_path, RearAuditConfig())
    assert len(calls) == 1

    # A person fixes the second photo: the pair is matched again, with the checked marks.
    _write_checked(tmp_path, "photo_two", second[:-1])
    store.update_photo_by_session("photo_two", len(second) - 1, None, checked=True)
    refreshed = refresh_load_matches(store, load_id, tmp_path, RearAuditConfig())
    assert len(calls) == 2
    assert refreshed.sets[1].match.new == len(second) - 1 - len(first)


def test_a_photo_whose_logs_do_not_add_up_to_its_count_is_not_matched(tmp_path: Path) -> None:
    first, second = _stack(4), _stack(5)
    _write_report(tmp_path, "photo_one", first)
    _write_report(tmp_path, "photo_two", second[:-2])  # the saved logs say 38, the load holds 40
    store, load_id = _load_with_two_photos(tmp_path, first, second)

    assert refresh_load_matches(store, load_id, tmp_path, RearAuditConfig()).sets[1].match is None


def test_missing_saved_results_leave_the_set_unmatched_without_failing(tmp_path: Path) -> None:
    first, second = _stack(4), _stack(5)
    store, load_id = _load_with_two_photos(tmp_path, first, second)  # no files at all

    assert refresh_load_matches(store, load_id, tmp_path, RearAuditConfig()).sets[1].match is None


def test_switching_matching_off_clears_stored_matches(tmp_path: Path) -> None:
    first, second = _stack(4), _stack(5)
    for session, circles in (("photo_one", first), ("photo_two", second)):
        _write_report(tmp_path, session, circles)
    store, load_id = _load_with_two_photos(tmp_path, first, second)
    assert refresh_load_matches(store, load_id, tmp_path, RearAuditConfig()).sets[1].match is not None

    assert refresh_load_matches(store, load_id, tmp_path, RearAuditConfig(), enabled=False).sets[1].match is None


def test_set_only_loads_are_not_matched(tmp_path: Path) -> None:
    first, second = _stack(4), _stack(5)
    for session, circles in (("photo_one", first), ("photo_two", second)):
        _write_report(tmp_path, session, circles)
    store = LoadStore(tmp_path)
    load = store.create("SETONLY", photo_scope="set_only")
    store.add_set(load.load_id)
    store.add_set(load.load_id)
    store.set_photo(load.load_id, 1, SetPhoto(session_id="photo_one", count=len(first)))
    store.set_photo(load.load_id, 2, SetPhoto(session_id="photo_two", count=len(second)))

    assert refresh_load_matches(store, load.load_id, tmp_path, RearAuditConfig()).sets[1].match is None


def test_a_matcher_that_breaks_does_not_break_the_load(tmp_path: Path, monkeypatch, caplog) -> None:
    first, second = _stack(4), _stack(5)
    for session, circles in (("photo_one", first), ("photo_two", second)):
        _write_report(tmp_path, session, circles)
    store, load_id = _load_with_two_photos(tmp_path, first, second)

    def broken(*args, **kwargs):
        raise cv2.error("boom")

    monkeypatch.setattr(load_matching, "match_logs", broken)

    assert refresh_load_matches(store, load_id, tmp_path, RearAuditConfig()).sets[1].match is None
    assert "Could not match the logs of set 2" in caplog.text


def test_a_photo_in_the_middle_of_a_gap_is_matched_with_the_last_photo(tmp_path: Path) -> None:
    first, third = _stack(3), _stack(5)
    for session, circles in (("photo_one", first), ("photo_three", third)):
        _write_report(tmp_path, session, circles)
    store = LoadStore(tmp_path)
    load = store.create("GAP")
    for _ in range(3):
        store.add_set(load.load_id)
    store.set_photo(load.load_id, 1, SetPhoto(session_id="photo_one", count=len(first)))
    store.set_photo(load.load_id, 3, SetPhoto(session_id="photo_three", count=len(third)))

    refreshed = refresh_load_matches(store, load.load_id, tmp_path, RearAuditConfig())

    assert refreshed.sets[1].match is None and refreshed.sets[2].match.previous_session_id == "photo_one"


def test_session_circles_prefer_the_checked_marks_and_drop_floor_logs_the_count_leaves_out(tmp_path: Path) -> None:
    stack = _stack(3)
    floor = [(100.0, 1400.0, 90.0)]
    _write_report(tmp_path, "draft", stack, floor=floor)
    assert session_circles(tmp_path, "draft", len(stack)) == stack  # floor log dropped: counts agree
    assert len(session_circles(tmp_path, "draft", len(stack) + 1)) == len(stack) + 1  # counted floor log kept
    assert session_circles(tmp_path, "draft", len(stack) + 5) is None

    _write_checked(tmp_path, "draft", stack[:-1])
    assert session_circles(tmp_path, "draft", len(stack) - 1) == stack[:-1]  # the checked marks win


def test_a_log_with_no_size_gets_the_typical_one(tmp_path: Path) -> None:
    path = tmp_path / "corrections" / "unsized.json"
    path.parent.mkdir(parents=True)
    marks = [
        {"x": 10, "y": 10, "diameter_px": 100, "location": "stack"},
        {"x": 200, "y": 10, "diameter_px": 120, "location": "stack"},
        {"x": 400, "y": 10, "diameter_px": None, "location": "stack"},
    ]
    path.write_text(json.dumps({"session_id": "unsized", "total": 3, "marks": marks}), encoding="utf-8")

    assert session_circles(tmp_path, "unsized", 3)[2] == (400.0, 10.0, 110.0)


@pytest.mark.parametrize("body", ['{"marks": [{"x": 1}]}', '{"marks": "nope"}', "not json"])
def test_unreadable_saved_results_are_not_usable(tmp_path: Path, body: str) -> None:
    path = tmp_path / "corrections" / "bad.json"
    path.parent.mkdir(parents=True)
    path.write_text(body, encoding="utf-8")

    assert session_circles(tmp_path, "bad", 1) is None
