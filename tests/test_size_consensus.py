"""Tests for src.size_consensus: checking each log's size against the other photos of the stack."""

from __future__ import annotations

import pytest

from src.size_consensus import AGREE, FIX, SizeFix, apply_size_fixes, reconcile_sizes


def _photo(sizes: list[float], scale: float = 1.0) -> list[tuple[float, float, float]]:
    """A row of logs, ``sizes`` wide, as one photo of them at ``scale``."""
    return [(100.0 * (i + 1) * scale, 200.0 * scale, d * scale) for i, d in enumerate(sizes)]


def _identity(count: int) -> list[tuple[int, int]]:
    return [(i, i) for i in range(count)]


STACK = [200.0, 240.0, 260.0, 220.0, 250.0]  # logs every photo reads the same; the scales are worked out from them


def _with_log(size: float) -> list[tuple[float, float, float]]:
    """A photo of the stack plus one more log (index 5) that this photo reads as ``size``."""
    return _photo(STACK + [size])


def test_a_reading_the_other_photos_agree_against_is_replaced_by_their_size() -> None:
    base = [200.0, 240.0, 260.0, 220.0, 250.0]
    one, two, three = _photo(base), _photo(base), _photo(base)
    two[1] = (two[1][0], two[1][1], 160.0)  # photo two locked onto a ring inside the log

    results = reconcile_sizes([one, two, three], [_identity(5), _identity(5)])

    assert results[0].corrected == [] and results[2].corrected == []
    (fix,) = results[1].corrected
    assert (fix.index, fix.diameter_px, fix.fixed_px) == (1, 160.0, pytest.approx(240.0))
    assert (fix.x, fix.y) == (two[1][0], two[1][1])
    assert fix.readings_px == [240.0, 160.0, 240.0]
    assert results[1].volume_ratio == pytest.approx((240**2 + 200**2 + 260**2 + 220**2 + 250**2) / (160**2 + 200**2 + 260**2 + 220**2 + 250**2))
    assert [r.compared for r in results] == [5, 5, 5]


def test_photos_at_different_scales_are_compared_on_one_scale() -> None:
    base = [200.0, 240.0, 260.0, 220.0, 250.0, 230.0]
    one = _photo(base)
    two = _photo(base, scale=1.25)  # taken from closer: everything is 25% bigger
    three = _photo(base)
    two[2] = (two[2][0], two[2][1], 1.25 * 260.0 * 1.4)  # one reading 40% too big

    results = reconcile_sizes([one, two, three], [_identity(6), _identity(6)])

    assert [len(r.corrected) for r in results] == [0, 1, 0]
    fix = results[1].corrected[0]
    assert fix.index == 2 and fix.fixed_px == pytest.approx(1.25 * 260.0, rel=1e-3)  # in photo two's own pixels


def test_photos_that_agree_within_the_normal_noise_change_nothing() -> None:
    base = [200.0, 240.0, 260.0, 220.0]
    noisy = [_photo([d * (1 + e) for d in base]) for e in (0.0, 0.02, -0.02)]
    noisy[1][0] = (noisy[1][0][0], noisy[1][0][1], 200.0 * 1.04)

    results = reconcile_sizes(noisy, [_identity(4), _identity(4)])

    assert all(not r.corrected and not r.disagree and r.volume_ratio == 1.0 for r in results)


def test_a_reading_between_agree_and_fix_away_is_left_alone() -> None:
    off = 1.0 + (AGREE + FIX) / 2  # off by more than the photos agree to, less than a misread
    one, two, three = _with_log(200.0), _with_log(200.0), _with_log(200.0 * off)

    results = reconcile_sizes([one, two, three], [_identity(6), _identity(6)])

    assert all(not r.corrected and not r.disagree for r in results)


def test_three_different_readings_are_flagged_not_changed() -> None:
    # One good reading (the largest) and two that locked onto rings: no two agree, so none is picked.
    one, two, three = _with_log(202.0), _with_log(230.0), _with_log(296.0)

    results = reconcile_sizes([one, two, three], [_identity(6), _identity(6)])

    assert all(not r.corrected for r in results)
    for r, own in zip(results, (202.0, 230.0, 296.0)):
        (flag,) = r.disagree
        assert flag.index == 5 and flag.fixed_px is None and flag.diameter_px == own
        assert flag.readings_px == [202.0, 230.0, 296.0]
        assert r.volume_ratio == 1.0


def test_two_photos_that_disagree_are_flagged_and_two_that_agree_are_not() -> None:
    one = _photo(STACK + [200.0, 240.0])
    two = _photo(STACK + [200.0 * 1.3, 240.0 * 1.02])

    results = reconcile_sizes([one, two], [_identity(7)])

    assert all(not r.corrected for r in results)
    assert [f.index for f in results[0].disagree] == [5] == [f.index for f in results[1].disagree]
    assert [r.compared for r in results] == [7, 7]


def test_a_tie_between_two_groups_is_flagged_not_decided() -> None:
    photos = [_with_log(200.0), _with_log(202.0), _with_log(260.0), _with_log(262.0)]

    results = reconcile_sizes(photos, [_identity(6)] * 3)

    assert all(not r.corrected and len(r.disagree) == 1 for r in results)


def test_a_large_majority_still_fixes_two_wrong_readings() -> None:
    photos = [_with_log(s) for s in (200.0, 201.0, 202.0, 140.0, 300.0)]

    results = reconcile_sizes(photos, [_identity(6)] * 4)

    assert [len(r.corrected) for r in results] == [0, 0, 0, 1, 1]
    assert results[3].corrected[0].fixed_px == pytest.approx(201.0)
    assert results[4].corrected[0].fixed_px == pytest.approx(201.0)


def test_logs_seen_in_one_photo_only_are_not_compared() -> None:
    one = _photo([200.0, 240.0, 260.0])
    two = _photo([200.0, 240.0, 260.0, 90.0])  # a log new in photo two
    three = _photo([200.0, 240.0, 260.0, 300.0])

    results = reconcile_sizes([one, two, three], [_identity(3), _identity(3)])

    assert [r.compared for r in results] == [3, 3, 3]
    assert all(not r.corrected and not r.disagree for r in results)


def test_photos_with_no_match_between_them_are_not_compared() -> None:
    base = [200.0, 240.0, 260.0, 220.0]
    one, two, three = _photo(base), _photo(base), _photo(base)
    three[0] = (three[0][0], three[0][1], 100.0)

    results = reconcile_sizes([one, two, three], [_identity(4), None])

    assert [r.compared for r in results] == [4, 4, 0]  # photo three is on its own
    assert all(not r.corrected and not r.disagree for r in results)


def test_pairs_must_match_the_photos() -> None:
    with pytest.raises(ValueError):
        reconcile_sizes([_photo([200.0]), _photo([200.0])], [])


def test_a_single_photo_has_nothing_to_compare_with() -> None:
    (only,) = reconcile_sizes([_photo([200.0, 240.0])], [])

    assert only.compared == 0 and not only.corrected and not only.disagree and only.volume_ratio == 1.0


def test_apply_size_fixes_changes_diameters_only() -> None:
    circles = [(10.0, 20.0, 100.0), (30.0, 40.0, 150.0)]
    fix = SizeFix(index=1, x=30.0, y=40.0, diameter_px=150.0, fixed_px=120.0)
    flag = SizeFix(index=0, x=10.0, y=20.0, diameter_px=100.0)

    assert apply_size_fixes(circles, [fix, flag]) == [(10.0, 20.0, 100.0), (30.0, 40.0, 120.0)]
