"""Tests for src.size_consensus: checking each log's size against the other photos of the stack."""

from __future__ import annotations

import pytest

from src.size_consensus import AGREE, FIX, SizeFix, apply_size_fixes, find_tracks, locate_log, reconcile_sizes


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


# --- the sizes a person chose ------------------------------------------------------------------


def _flagged() -> tuple[list, list, list, list[tuple[int, int]]]:
    """Three photos of a stack in which log 5 reads 202, 230 and 296 px: no vote can pick one."""
    photos = [_with_log(202.0), _with_log(230.0), _with_log(296.0)]
    return photos[0], photos[1], photos[2], _identity(6)


def test_a_chosen_size_decides_the_log_in_every_photo() -> None:
    one, two, three, link = _flagged()
    x, y, _ = two[5]

    results = reconcile_sizes([one, two, three], [link, link], picks=[(1, x, y, 296.0)], labels=[4, 5, 6])

    for r, own in zip(results, (202.0, 230.0, 296.0)):
        assert not r.disagree and not r.corrected
        (entry,) = r.picked
        assert (entry.index, entry.diameter_px, entry.fixed_px) == (5, own, pytest.approx(296.0))
        assert entry.readings_px == [202.0, 230.0, 296.0] and entry.sets == [4, 5, 6] and entry.chosen == 2
        assert r.volume_ratio == pytest.approx((296.0**2 + sum(d * d for d in STACK)) / (own**2 + sum(d * d for d in STACK)))


def test_a_chosen_size_is_worked_out_in_each_photos_own_pixels() -> None:
    one = _photo(STACK + [200.0])
    two = _photo(STACK + [260.0], scale=1.25)  # closer: 25% bigger
    three = _photo(STACK + [300.0])
    link = _identity(6)
    x, y, _ = one[5]

    results = reconcile_sizes([one, two, three], [link, link], picks=[(0, x, y, 200.0)])

    assert [r.picked[0].fixed_px for r in results] == [pytest.approx(200.0), pytest.approx(250.0), pytest.approx(200.0)]


def test_a_chosen_size_that_is_none_of_the_readings_is_still_used() -> None:
    one, two, three, link = _flagged()
    x, y, _ = one[5]

    results = reconcile_sizes([one, two, three], [link, link], picks=[(0, x, y, 250.0)])

    assert all(r.picked[0].fixed_px == pytest.approx(250.0) and r.picked[0].chosen is None for r in results)


def test_a_chosen_size_wins_over_the_vote() -> None:
    photos = [_with_log(240.0), _with_log(240.0), _with_log(160.0)]  # two photos agree, one reads small
    link = _identity(6)
    x, y, _ = photos[2][5]

    voted = reconcile_sizes(photos, [link, link])
    chosen = reconcile_sizes(photos, [link, link], picks=[(2, x, y, 160.0)])

    assert [len(r.corrected) for r in voted] == [0, 0, 1]
    assert all(not r.corrected and len(r.picked) == 1 and r.picked[0].fixed_px == pytest.approx(160.0) for r in chosen)


def test_a_later_choice_replaces_an_earlier_one_for_the_same_log() -> None:
    one, two, three, link = _flagged()
    first, second = one[5], three[5]

    results = reconcile_sizes(
        [one, two, three], [link, link], picks=[(0, first[0], first[1], 202.0), (2, second[0], second[1], 296.0)]
    )

    assert all(r.picked[0].fixed_px == pytest.approx(296.0) for r in results)


def test_a_choice_whose_log_is_gone_or_alone_is_ignored() -> None:
    one, two, three, link = _flagged()
    far = (5000.0, 5000.0)

    nowhere = reconcile_sizes([one, two, three], [link, link], picks=[(1, far[0], far[1], 296.0)])
    out_of_range = reconcile_sizes([one, two, three], [link, link], picks=[(7, 1.0, 1.0, 296.0), (0, 1.0, 1.0, -5.0)])

    for results in (nowhere, out_of_range):
        assert all(not r.picked and len(r.disagree) == 1 for r in results)


def test_a_choice_on_a_log_seen_in_one_photo_only_is_ignored() -> None:
    one = _photo(STACK + [200.0])
    two = _photo(STACK)
    x, y, _ = one[5]

    results = reconcile_sizes([one, two], [_identity(5)], picks=[(0, x, y, 180.0)])

    assert all(not r.picked and r.volume_ratio == 1.0 for r in results)


def test_a_choice_is_found_by_where_its_log_sits_not_by_its_number() -> None:
    one, two, three, link = _flagged()
    x, y, _ = two[5]
    shifted = [one[5]] + one[:5]  # photo one was recounted and the log is now number 0
    link_shifted = [(0, 5)] + [(i + 1, i) for i in range(5)]

    results = reconcile_sizes([shifted, two, three], [link_shifted, link], picks=[(1, x, y, 230.0)])

    assert results[0].picked[0].index == 0 and results[0].picked[0].fixed_px == pytest.approx(230.0)
    assert locate_log(two, x + 3.0, y - 2.0, 230.0) == 5 and locate_log(two, x + 500.0, y, 230.0) is None


def test_find_tracks_follows_the_same_log_through_the_photos() -> None:
    photos = [_photo(STACK), _photo(STACK), _photo(STACK)]

    scale, tracks = find_tracks(photos, [_identity(5), _identity(5)])

    assert scale == [pytest.approx(1.0)] * 3
    assert sorted(tracks) == [[(0, i), (1, i), (2, i)] for i in range(5)]
