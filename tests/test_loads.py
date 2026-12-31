"""Verification tests for src.loads: sets of a truck load compared photo against camera."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.photo_quality import PhotoCheck
from src.size_consensus import SizeFix
from src.loads import (
    Load,
    LoadNotFound,
    LoadSet,
    LoadStore,
    SetMatch,
    SetNotFound,
    SetPhoto,
    SetVideo,
    SizeCheck,
    SizePick,
    summarize_load,
)
from tests.stores import load_store, records_in


def _load(sets: list[LoadSet], scope: str = "cumulative") -> Load:
    return Load(load_id="TN01_20261219_ab12", plate="TN01", photo_scope=scope, created_at="2026-12-19T10:00:00", sets=sets)


def _set(index: int, video: int | None = None, photo: int | None = None, volume: float | None = None,
         checked: bool = True) -> LoadSet:
    return LoadSet(
        index=index,
        video=None if video is None else SetVideo(count=video),
        photo=None if photo is None else SetPhoto(session_id=f"s{index}", count=photo, volume_cft=volume, checked=checked),
    )


def test_cumulative_photos_give_the_new_logs_of_each_set_and_agree_with_the_camera() -> None:
    load = _load([_set(1, 10, 10, 100.0), _set(2, 12, 22, 230.0), _set(3, 8, 30, 310.0)])

    report = summarize_load(load)

    assert [r.photo_new_count for r in report.sets] == [10, 12, 8]
    assert [r.status for r in report.sets] == ["ok", "ok", "ok"]
    assert [r.photo_new_volume_cft for r in report.sets] == pytest.approx([100.0, 130.0, 80.0])
    assert (report.photo_total, report.video_total, report.difference) == (30, 30, 0)
    assert report.volume_cft == pytest.approx(310.0) and report.volume_complete
    assert report.status == "ok" and report.sets_ok == 3 and report.sets_to_review == 0


def test_a_set_is_flagged_only_when_the_counts_differ_by_more_than_the_tolerance() -> None:
    # 1 log or 5% of the photo's new count, whichever is larger.
    for new, camera, expected in (
        (20, 19, "ok"),  # 1 log: allowed
        (20, 17, "mismatch"),  # 3 logs of 20: more than max(1, 1)
        (60, 58, "ok"),  # 5% of 60 is 3
        (60, 56, "mismatch"),  # 4 logs: more than 3
        (20, 22, "mismatch"),  # the camera counted more than the photo shows
    ):
        report = summarize_load(_load([_set(1, camera, new)]))
        assert report.sets[0].status == expected, (new, camera)
    flagged = summarize_load(_load([_set(1, 17, 20)]))
    assert flagged.sets[0].difference == 3 and flagged.sets[0].allowed_difference == 1
    assert "3 more in the photo" in flagged.sets[0].message
    assert flagged.status == "needs_review" and "Check set 1" in flagged.message
    # A wider tolerance accepts it.
    assert summarize_load(_load([_set(1, 17, 20)]), tolerance_logs=3).sets[0].status == "ok"


def test_a_set_with_no_photo_waits_and_the_next_photo_is_compared_with_every_set_since() -> None:
    load = _load([_set(1, 10, 10), _set(2, 12, None), _set(3, 8, 30)])

    report = summarize_load(load)

    second, third = report.sets[1], report.sets[2]
    assert second.status == "covered" and second.covered_by == 3 and second.covers == [2]
    # Photo 3 shows 20 new logs: sets 2 and 3 together, 12 + 8 from the camera.
    assert third.covers == [2, 3] and third.photo_new_count == 20 and third.status == "ok"
    assert "sets 2-3 together" in third.message
    # Set 2 cannot be photographed any more, so it must not hold the load back.
    assert report.status == "ok" and "every set agrees" in report.message.lower()


def test_a_skipped_photo_holds_the_load_only_until_a_later_photo_agrees() -> None:
    last_skipped = summarize_load(_load([_set(1, 10, 10), _set(2, 12)]))
    assert last_skipped.sets[1].status == "no_photo" and last_skipped.status == "in_progress"

    unchecked = summarize_load(_load([_set(1, 10), _set(2, 12, 22, checked=False)]))
    assert unchecked.status == "in_progress" and "not checked yet" in unchecked.message

    wrong = summarize_load(_load([_set(1, 10), _set(2, 12, 30)]))
    assert wrong.sets[0].status == "covered" and wrong.status == "needs_review"

    # A photo of one set only says nothing about the set before it.
    set_only = summarize_load(_load([_set(1, 10), _set(2, 12, 12)], scope="set_only"))
    assert set_only.sets[0].status == "no_photo" and set_only.status == "in_progress"


def test_a_cumulative_photo_with_fewer_logs_than_the_one_before_is_flagged() -> None:
    report = summarize_load(_load([_set(1, 22, 22), _set(2, 5, 20)]))

    assert report.sets[1].status == "check_photo" and report.sets[1].photo_new_count == -2
    assert "fewer than the 22" in report.sets[1].message
    assert report.status == "needs_review" and report.sets_to_review == 1


def test_a_photo_without_a_camera_count_cannot_be_cross_checked() -> None:
    report = summarize_load(_load([_set(1, None, 10)]))

    assert report.sets[0].status == "no_video" and report.sets[0].difference is None
    assert report.status == "in_progress" and "no camera count" in report.message


@pytest.mark.parametrize(
    ("sets", "missing"),
    [
        ([_set(1, 20), _set(2, None, 20)], "set 2"),  # the counts happen to be equal: not an agreement
        ([_set(1), _set(2, 20, 40)], "set 1"),  # the counts differ: not a mismatch either
        ([_set(1), _set(2, 20), _set(3, None, 60)], "sets 1, 3"),
    ],
)
def test_sets_compared_together_need_a_camera_count_each(sets: list[LoadSet], missing: str) -> None:
    report = summarize_load(_load(sets))

    last = report.sets[-1]
    assert last.status == "no_video" and last.difference is None
    assert f"No bay-camera count for {missing}" in last.message
    assert {r.status for r in report.sets} <= {"no_video", "covered"}  # nothing waits for a photo any more
    assert last.photo_new_count == sets[-1].photo.count
    assert report.status == "in_progress" and report.difference == 0 and report.sets_to_review == 0


@pytest.mark.parametrize("skipped", [_set(1), _set(1, 10)])
def test_a_set_only_photo_is_compared_with_its_own_set_and_no_other(skipped: LoadSet) -> None:
    report = summarize_load(_load([skipped, _set(2, 12, 12)], scope="set_only"))

    assert report.sets[1].status == "ok" and report.sets[1].covers == [2] and report.sets[1].difference == 0


def test_the_load_is_not_ok_until_every_photo_count_has_been_checked_by_a_person() -> None:
    draft = summarize_load(_load([_set(1, 10, 10, checked=False)]))

    assert draft.sets[0].status == "ok" and draft.sets[0].photo_checked is False
    assert draft.status == "in_progress" and "not checked yet" in draft.message
    assert draft.sets_ok == 0


def test_set_only_photos_count_each_set_on_its_own_and_add_up() -> None:
    load = _load([_set(1, 10, 10, 100.0), _set(2, 12, 12, 130.0), _set(3, 8, 9, 85.0)], scope="set_only")

    report = summarize_load(load)

    assert [r.photo_new_count for r in report.sets] == [10, 12, 9]
    assert [r.status for r in report.sets] == ["ok", "ok", "ok"]
    assert (report.photo_total, report.video_total, report.difference) == (31, 30, 1)
    assert report.volume_cft == pytest.approx(315.0) and report.volume_complete


def test_the_volume_is_left_out_when_a_photo_has_none() -> None:
    cumulative = summarize_load(_load([_set(1, 10, 10, 100.0), _set(2, 12, 22, None)]))
    assert cumulative.volume_cft is None and cumulative.volume_complete is False
    assert cumulative.sets[1].photo_new_volume_cft is None

    set_only = summarize_load(_load([_set(1, 10, 10, 100.0), _set(2, 12, 12, None)], scope="set_only"))
    assert set_only.volume_cft is None and set_only.volume_complete is False


def test_an_empty_load_and_empty_sets_are_reported_as_such() -> None:
    assert summarize_load(_load([])).status == "empty"
    report = summarize_load(_load([_set(1)]))
    assert report.sets[0].status == "empty" and report.status == "in_progress"
    assert report.volume_cft is None and report.photo_total == 0


def test_sets_are_compared_in_set_order_whatever_order_they_were_stored() -> None:
    report = summarize_load(_load([_set(2, 12, 22), _set(1, 10, 10)]))
    assert [r.index for r in report.sets] == [1, 2]
    assert [r.photo_new_count for r in report.sets] == [10, 12]


def _match(index: int, previous: int, count: int, new: int, lost: int, confident: bool = True) -> SetMatch:
    """A stored match of set ``index``'s photo against the photo of the set before it."""
    return SetMatch(
        session_id=f"s{index}",
        previous_session_id=f"s{previous}",
        count=count,
        previous_count=0,  # filled in by _matched
        method="features",
        confident=confident,
        matched=count - new,
        new=new,
        lost=lost,
    )


def _matched(sets: list[LoadSet], *matches: tuple[int, int, int, int, bool]) -> Load:
    """A load whose sets carry matches: ``(set, previous set, new, lost, confident)``."""
    by_index = {s.index: s for s in sets}
    for index, previous, new, lost, confident in matches:
        count, earlier = by_index[index].photo.count, by_index[previous].photo.count
        found = _match(index, previous, count, new, lost, confident)
        by_index[index].match = found.model_copy(update={"previous_count": earlier})
    return _load(sets)


def test_matched_new_logs_replace_the_difference_of_counts() -> None:
    # Subtraction says 2 new (22 - 20), but one old log was missed in photo 2 and 3 logs are new.
    load = _matched([_set(1, 20, 20), _set(2, 3, 22)], (2, 1, 3, 1, True))

    second = summarize_load(load).sets[1]

    assert second.photo_new_count == 3 and second.new_by == "match" and second.new_by_subtraction == 2
    assert second.lost_count == 1 and second.match_method == "features"
    assert second.status == "ok"  # 3 new against the camera's 3
    assert "1 log(s) of the earlier photo were not found again" in second.message


def test_without_a_match_the_counts_are_subtracted() -> None:
    report = summarize_load(_load([_set(1, 20, 20), _set(2, 2, 22)]))

    assert report.sets[0].new_by is None  # nothing to match the first photo against
    assert report.sets[1].new_by == "subtraction" and report.sets[1].photo_new_count == 2
    assert report.sets[1].new_by_subtraction is None and report.sets[1].lost_count is None


def test_an_untrusted_match_is_ignored_and_says_so() -> None:
    load = _matched([_set(1, 20, 20), _set(2, 2, 22)], (2, 1, 9, 7, False))

    second = summarize_load(load).sets[1]

    assert second.new_by == "subtraction" and second.photo_new_count == 2 and second.status == "ok"
    assert second.match_method == "features" and second.lost_count is None
    assert "could not be matched reliably" in second.message


def test_a_match_is_ignored_once_a_photo_was_replaced_or_recounted() -> None:
    matched = _matched([_set(1, 20, 20), _set(2, 3, 22)], (2, 1, 3, 1, True))
    assert summarize_load(matched).sets[1].new_by == "match"

    recounted = _matched([_set(1, 20, 20), _set(2, 3, 22)], (2, 1, 3, 1, True))
    recounted.sets[0].photo = recounted.sets[0].photo.model_copy(update={"count": 21})  # earlier photo checked
    assert summarize_load(recounted).sets[1].new_by == "subtraction"

    replaced = _matched([_set(1, 20, 20), _set(2, 3, 22)], (2, 1, 3, 1, True))
    replaced.sets[1].photo = replaced.sets[1].photo.model_copy(update={"session_id": "another"})
    assert summarize_load(replaced).sets[1].new_by == "subtraction"


def test_many_older_logs_missing_from_the_new_photo_is_flagged_even_when_the_counts_agree() -> None:
    # 40 logs before; the new photo has 40 + 5 - 5: five new, but five old ones cannot be found.
    load = _matched([_set(1, 40, 40), _set(2, 5, 40)], (2, 1, 5, 5, True))

    second = summarize_load(load).sets[1]

    assert second.status == "check_photo" and second.lost_count == 5
    assert "5 logs of the earlier photo (allowed 2)" in second.message
    assert summarize_load(load).status == "needs_review"


def test_a_few_lost_logs_within_the_tolerance_are_only_noted() -> None:
    load = _matched([_set(1, 40, 40), _set(2, 5, 46)], (2, 1, 8, 2, True))
    load.sets[1].video = SetVideo(count=8)

    second = summarize_load(load).sets[1]

    assert second.status == "ok" and second.photo_new_count == 8 and second.lost_count == 2
    assert "2 log(s) of the earlier photo were not found again" in second.message


def test_a_photo_after_a_gap_is_matched_against_the_last_photo_not_the_set_before() -> None:
    # Set 2 has no photo; set 3's photo was matched against set 1's.
    load = _matched([_set(1, 10, 10), _set(2, 12, None), _set(3, 8, 30)], (3, 1, 20, 0, True))

    third = summarize_load(load).sets[2]

    assert third.new_by == "match" and third.photo_new_count == 20 and third.covers == [2, 3]


def test_set_only_photos_never_use_a_match() -> None:
    load = _matched([_set(1, 10, 10), _set(2, 12, 12)], (2, 1, 1, 0, True))
    load.photo_scope = "set_only"

    assert summarize_load(load).sets[1].new_by is None
    assert summarize_load(load).sets[1].photo_new_count == 12


def test_a_photos_quality_checks_are_kept_when_its_count_is_checked(tmp_path: Path) -> None:
    store = load_store(tmp_path)
    load = store.create("A1")
    store.add_set(load.load_id)
    blurry = PhotoCheck(code="blurry", severity="retake", message="The photo is blurry.")
    store.set_photo(load.load_id, 1, SetPhoto(session_id="one", count=10, checks=[blurry]))
    assert SetPhoto(session_id="two", count=1).checks == []  # older saved loads have none

    store.update_photo_by_session("one", 11, 120.0, checked=True)

    photo = store.get(load.load_id).sets[0].photo
    assert photo.count == 11 and photo.checks == [blurry]


def test_replacing_a_photo_drops_its_stored_match(tmp_path: Path) -> None:
    store = load_store(tmp_path)
    load = store.create("A1")
    store.add_set(load.load_id)
    store.add_set(load.load_id)
    store.set_photo(load.load_id, 1, SetPhoto(session_id="one", count=10))
    store.set_photo(load.load_id, 2, SetPhoto(session_id="two", count=12))
    found = SetMatch(
        session_id="two", previous_session_id="one", count=12, previous_count=10, method="pattern",
        confident=True, matched=10, new=2, lost=0, new_logs=[(1.0, 2.0, 3.0)],
    )
    store.set_match(load.load_id, 2, found)
    assert store.get(load.load_id).sets[1].match == found

    store.set_photo(load.load_id, 2, SetPhoto(session_id="two", count=12))

    assert store.get(load.load_id).sets[1].match is None
    store.set_match(load.load_id, 2, found)
    store.set_match(load.load_id, 2, None)
    assert store.get(load.load_id).sets[1].match is None


def test_the_store_creates_numbers_and_saves_sets(tmp_path: Path) -> None:
    store = load_store(tmp_path)

    load = store.create("tn 01 ab 1234", "cumulative", "  first truck ")
    assert load.load_id.startswith("TN-01-AB-1234_") and load.notes == "first truck" and load.sets == []
    assert [store.add_set(load.load_id).index for _ in range(3)] == [1, 2, 3]

    store.set_video(load.load_id, 2, 12)
    store.set_photo(load.load_id, 2, SetPhoto(session_id="p2", count=22, volume_cft=230.5))
    store.set_video(load.load_id, 2, 13, session_id="vid_a")

    again = load_store(tmp_path).get(load.load_id)  # a new store reads what was saved
    second = again.sets[1]
    assert second.video.count == 13 and second.video.source == "session" and second.video.session_id == "vid_a"
    assert second.photo.count == 22 and second.photo.volume_cft == 230.5 and second.photo.checked is False
    assert again.sets[0].video is None


def test_the_store_updates_a_photo_by_session_when_the_count_is_checked(tmp_path: Path) -> None:
    store = load_store(tmp_path)
    first, second = store.create("A1"), store.create("B2")
    for load in (first, second):
        store.add_set(load.load_id)
    store.set_photo(first.load_id, 1, SetPhoto(session_id="shared", count=20))
    store.set_photo(second.load_id, 1, SetPhoto(session_id="other", count=9))

    updated = store.update_photo_by_session("shared", 21, 215.0, checked=True)

    assert updated == [(first.load_id, 1)]
    photo = store.get(first.load_id).sets[0].photo
    assert (photo.count, photo.volume_cft, photo.checked) == (21, 215.0, True)
    assert store.get(second.load_id).sets[0].photo.count == 9  # untouched
    assert store.update_photo_by_session("nobody", 1, None, True) == []


def test_the_store_rejects_bad_plates_unknown_loads_and_unknown_sets(tmp_path: Path) -> None:
    store = load_store(tmp_path)
    for bad in ("", "   ", "-AB", "A" * 21, "AB/12", "AB;12"):
        with pytest.raises(ValueError, match="plate"):
            store.create(bad)
    with pytest.raises(LoadNotFound):
        store.get("missing_20261219_0000")
    with pytest.raises(LoadNotFound):
        store.get("../../etc/passwd")
    load = store.create("AB12")
    with pytest.raises(SetNotFound):
        store.set_video(load.load_id, 1, 5)
    with pytest.raises(SetNotFound):
        store.require_set(load.load_id, 3)
    store.add_set(load.load_id)
    assert store.require_set(load.load_id, 1).load_id == load.load_id
    with pytest.raises(ValueError):
        SetVideo(count=-1)


def test_the_store_lists_loads_newest_first_and_skips_files_that_are_not_loads(tmp_path: Path) -> None:
    store = load_store(tmp_path)
    older = store.create("OLD1")
    newer = store.create("NEW2")
    # Same-second creation: make the order explicit.
    for load, stamp in ((older, "2026-12-19T09:00:00"), (newer, "2026-12-19T11:00:00")):
        store._write(load.model_copy(update={"created_at": stamp}))
    records_in(tmp_path).put("loads", "junk", "{not json")

    assert [l.plate for l in store.all_loads()] == ["NEW2", "OLD1"]
    assert load_store(tmp_path / "empty").all_loads() == []


def _sizes(
    session: str, count: int, corrected: int = 0, disagree: int = 0, ratio: float = 1.0, picked: int = 0
) -> SizeCheck:
    fix = SizeFix(index=0, x=1.0, y=2.0, diameter_px=100.0, fixed_px=120.0, readings_px=[120.0, 100.0, 120.0])
    return SizeCheck(
        session_id=session, count=count, photos=3, compared=count,
        corrected=[fix] * corrected, disagree=[fix.model_copy(update={"fixed_px": None})] * disagree,
        picked=[fix.model_copy(update={"chosen": 0})] * picked, volume_ratio=ratio,
    )


def test_the_size_check_is_reported_per_set_and_the_checked_volume_is_kept_apart() -> None:
    sets = [_set(1, photo=10, volume=100.0), _set(2, photo=20, volume=200.0), _set(3, photo=30, volume=300.0)]
    sets[1].sizes = _sizes("s2", 20, corrected=3, disagree=1, ratio=1.05)
    sets[2].sizes = _sizes("s3", 30, corrected=2, ratio=0.98)

    report = summarize_load(_load(sets))

    first, second, third = report.sets
    assert (first.sizes_corrected, first.photo_volume_checked_cft) == (None, None)
    assert (second.sizes_corrected, second.sizes_disagree, second.photo_volume_checked_cft) == (3, 1, 210.0)
    assert (third.sizes_corrected, third.photo_volume_checked_cft) == (2, 294.0)
    assert report.volume_cft == 300.0  # the check never changes the photo's own volume
    assert report.volume_size_checked_cft == 294.0  # the last photo's, corrected


def test_a_check_that_found_nothing_to_correct_gives_no_checked_volume() -> None:
    sets = [_set(1, photo=10, volume=100.0), _set(2, photo=20, volume=200.0)]
    sets[1].sizes = _sizes("s2", 20, corrected=0, disagree=2)

    report = summarize_load(_load(sets))

    assert (report.sets[1].sizes_corrected, report.sets[1].sizes_disagree) == (0, 2)
    assert report.sets[1].photo_volume_checked_cft is None and report.volume_size_checked_cft is None


def test_only_the_last_photo_decides_the_checked_volume_of_the_load() -> None:
    sets = [_set(1, photo=10, volume=100.0), _set(2, photo=20, volume=200.0)]
    sets[0].sizes = _sizes("s1", 10, corrected=1, ratio=1.2)

    report = summarize_load(_load(sets))

    assert report.sets[0].photo_volume_checked_cft == 120.0
    assert report.volume_size_checked_cft is None  # photo two is the load, and it has no correction


def test_a_size_check_is_ignored_once_its_photo_was_replaced_or_recounted() -> None:
    sets = [_set(1, photo=10, volume=100.0), _set(2, photo=21, volume=200.0)]
    sets[1].sizes = _sizes("s2", 20, corrected=3, ratio=1.05)  # checked when the photo held 20 logs
    sets[0].sizes = _sizes("another_photo", 10, corrected=1, ratio=1.2)

    report = summarize_load(_load(sets))

    assert all(r.sizes_corrected is None and r.photo_volume_checked_cft is None for r in report.sets)
    assert report.volume_size_checked_cft is None


def test_set_only_photos_have_no_size_check() -> None:
    sets = [_set(1, photo=10, volume=100.0), _set(2, photo=20, volume=200.0)]
    report = summarize_load(_load(sets, scope="set_only"))

    assert report.volume_size_checked_cft is None


def test_replacing_a_photo_drops_its_size_check_and_the_store_keeps_one(tmp_path: Path) -> None:
    store = load_store(tmp_path)
    load = store.create("A2")
    store.add_set(load.load_id)
    store.set_photo(load.load_id, 1, SetPhoto(session_id="one", count=10))
    check = _sizes("one", 10, corrected=1, disagree=1)
    store.set_sizes(load.load_id, 1, check)
    assert store.get(load.load_id).sets[0].sizes == check

    store.set_photo(load.load_id, 1, SetPhoto(session_id="one", count=10))

    assert store.get(load.load_id).sets[0].sizes is None


def test_a_size_a_person_chose_counts_towards_the_checked_volume() -> None:
    sets = [_set(1, photo=10, volume=100.0), _set(2, photo=20, volume=200.0)]
    sets[1].sizes = _sizes("s2", 20, picked=2, ratio=1.1)

    report = summarize_load(_load(sets))

    second = report.sets[1]
    assert (second.sizes_picked, second.sizes_corrected, second.sizes_disagree) == (2, 0, 0)
    assert second.photo_volume_checked_cft == pytest.approx(220.0) and report.volume_size_checked_cft == pytest.approx(220.0)


def test_the_store_keeps_the_sizes_a_person_chose_and_the_newest_when_there_are_too_many(tmp_path: Path) -> None:
    store = load_store(tmp_path)
    load = store.create("A3")
    picks = [SizePick(session_id="one", x=float(i), y=2.0, diameter_px=100.0 + i) for i in range(600)]

    store.set_size_picks(load.load_id, picks)

    kept = store.get(load.load_id).size_picks
    assert len(kept) == 500 and kept[0].x == 100.0 and kept[-1].x == 599.0  # the oldest went
    store.set_size_picks(load.load_id, [])
    assert store.get(load.load_id).size_picks == []


def test_a_chosen_size_must_be_positive() -> None:
    with pytest.raises(ValueError):
        SizePick(session_id="one", x=1.0, y=2.0, diameter_px=0.0)
