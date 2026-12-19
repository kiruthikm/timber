"""Verification tests for src.loads: sets of a truck load compared photo against camera."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.loads import (
    Load,
    LoadNotFound,
    LoadSet,
    LoadStore,
    SetNotFound,
    SetPhoto,
    SetVideo,
    summarize_load,
)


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
    assert second.status == "no_photo" and second.covers == [2]
    # Photo 3 shows 20 new logs: sets 2 and 3 together, 12 + 8 from the camera.
    assert third.covers == [2, 3] and third.photo_new_count == 20 and third.status == "ok"
    assert "sets 2-3 together" in third.message
    assert report.status == "in_progress" and "waiting for a photo" in report.message.lower()


def test_a_cumulative_photo_with_fewer_logs_than_the_one_before_is_flagged() -> None:
    report = summarize_load(_load([_set(1, 22, 22), _set(2, 5, 20)]))

    assert report.sets[1].status == "check_photo" and report.sets[1].photo_new_count == -2
    assert "fewer than the 22" in report.sets[1].message
    assert report.status == "needs_review" and report.sets_to_review == 1


def test_a_photo_without_a_camera_count_cannot_be_cross_checked() -> None:
    report = summarize_load(_load([_set(1, None, 10)]))

    assert report.sets[0].status == "no_video" and report.sets[0].difference is None
    assert report.status == "in_progress" and "no camera count" in report.message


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


def test_the_store_creates_numbers_and_saves_sets(tmp_path: Path) -> None:
    store = LoadStore(tmp_path)

    load = store.create("tn 01 ab 1234", "cumulative", "  first truck ")
    assert load.load_id.startswith("TN-01-AB-1234_") and load.notes == "first truck" and load.sets == []
    assert [store.add_set(load.load_id).index for _ in range(3)] == [1, 2, 3]

    store.set_video(load.load_id, 2, 12)
    store.set_photo(load.load_id, 2, SetPhoto(session_id="p2", count=22, volume_cft=230.5))
    store.set_video(load.load_id, 2, 13, session_id="vid_a")

    again = LoadStore(tmp_path).get(load.load_id)  # a new store reads what was saved
    second = again.sets[1]
    assert second.video.count == 13 and second.video.source == "session" and second.video.session_id == "vid_a"
    assert second.photo.count == 22 and second.photo.volume_cft == 230.5 and second.photo.checked is False
    assert again.sets[0].video is None
    assert not list((tmp_path / "loads").glob("*.tmp"))  # writes are atomic: no leftovers


def test_the_store_updates_a_photo_by_session_when_the_count_is_checked(tmp_path: Path) -> None:
    store = LoadStore(tmp_path)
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
    store = LoadStore(tmp_path)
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
    store = LoadStore(tmp_path)
    older = store.create("OLD1")
    newer = store.create("NEW2")
    # Same-second creation: make the order explicit.
    for load, stamp in ((older, "2026-12-19T09:00:00"), (newer, "2026-12-19T11:00:00")):
        (store.directory / f"{load.load_id}.json").write_text(load.model_copy(update={"created_at": stamp}).model_dump_json(), encoding="utf-8")
    (store.directory / "junk.json").write_text("{not json", encoding="utf-8")

    assert [l.plate for l in store.all_loads()] == ["NEW2", "OLD1"]
    assert LoadStore(tmp_path / "empty").all_loads() == []
