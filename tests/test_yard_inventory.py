"""Registering logs: two ends, the length, twins, corrections, and going on after an interruption."""

from __future__ import annotations

import math

import pytest

from src.schemas import AppConfig
from src.yard.commercial import volume
from src.yard.errors import Conflict, NotThere, YardError
from tests.yard_kit import Kit, end_jpg, new_key


@pytest.fixture
def kit(tmp_path) -> Kit:
    return Kit(tmp_path)


def known(kit: Kit, jpg: bytes):
    """The log a photo of a cut end is recognised as."""
    return kit.inventory.recognise(kit.inventory.look(kit.keep(jpg).file)[1])[0].log_id


def codes(measured) -> set[str]:
    return {check.code for check in measured.checks if check.severity == "retake"}


def test_a_log_is_measured_on_both_ends_and_registered(kit):
    zone = kit.inventory.add_zone("North", "Ravi")
    log_id = kit.inventory.start("phone-1", "Ravi", zone_id=zone, species=" Teak  wood ")
    assert kit.inventory.view(log_id).missing == ["end A", "end B", "length"]
    kit.shoot(log_id, "A", end_jpg(1, 44, 40))
    kit.shoot(log_id, "B", end_jpg(501, 38, 36))
    kit.inventory.register(log_id, "Ravi", length_m=3.8, tag="A-17")
    log = kit.inventory.view(log_id)
    assert (log.code, log.status, log.species, log.zone, log.tag) == ("TL-000001", "available", "Teak wood", "North", "A-17")
    a, b = (log.ends[end].accepted for end in "AB")
    assert a.diameter_cm == pytest.approx(math.sqrt(44 * 40), rel=0.015) and b.diameter_cm == pytest.approx(math.sqrt(38 * 36), rel=0.015)
    assert log.chosen_end == "B" and log.diameter_cm == pytest.approx(b.diameter_cm, abs=0.01)
    assert log.cft == pytest.approx(volume(log.diameter_cm, 3.8).cft) and log.formula == "hoppus-whole-girth/1"
    assert log.biometric == "good" and log.provisional  # nobody has confirmed the commercial rule yet
    assert a.outline and a.markers[0]["marker_id"] == 0 and a.error_cm > 0
    assert (kit.yard.photos.root / "photos").is_dir() and [h.what for h in log.history] == ["registered", "log started"]


def test_figures_are_shown_before_registering_but_the_log_is_not_stock(kit):
    log_id = kit.inventory.start("phone-1", "Ravi", length_m=3.0)
    kit.shoot(log_id, "A", end_jpg(1))
    kit.shoot(log_id, "B", end_jpg(501))
    log = kit.inventory.view(log_id)
    assert log.cft and log.missing == [] and log.provisional and log.status == "incomplete"
    assert kit.inventory.find().total == 0 and kit.inventory.find(statuses=["incomplete"]).total == 1


@pytest.mark.parametrize("ends, length, code", [("A", 3.8, "end_b_missing"), ("", 3.8, "end_a_missing"), ("AB", None, "length_missing"), ("AB", 0.05, "length_unlikely"), ("AB", 38.0, "length_unlikely")])
def test_an_unfinished_log_cannot_be_registered(kit, ends, length, code):
    log_id = kit.inventory.start("phone-1", "Ravi")
    for number, end in enumerate(ends):
        kit.shoot(log_id, end, end_jpg(1 + 500 * number))
    with pytest.raises(YardError) as refused:
        kit.inventory.register(log_id, "Ravi", length_m=length)
    assert refused.value.code == code and kit.inventory.view(log_id).status == "incomplete"


def test_a_photo_without_a_marker_is_refused_and_can_be_taken_again(kit):
    log_id = kit.inventory.start("phone-1", "Ravi")
    kit.shoot(log_id, "A", end_jpg(1, marker=False))
    end = kit.inventory.view(log_id).ends["A"]
    assert end.accepted is None and end.latest.state == "refused" and codes(end.latest) == {"marker_missing"}
    kit.shoot(log_id, "A", end_jpg(1))
    end = kit.inventory.view(log_id).ends["A"]
    assert end.accepted.revision == 2 and end.latest is None


def test_a_bad_photo_never_replaces_a_good_measurement(kit):
    log_id = kit.inventory.start("phone-1", "Ravi")
    kit.shoot(log_id, "A", end_jpg(1))
    before = kit.inventory.view(log_id).ends["A"]
    kit.shoot(log_id, "A", end_jpg(1, light=0.12))
    after = kit.inventory.view(log_id).ends["A"]
    assert after.accepted.id == before.accepted.id and after.latest.state in ("refused", "failed") and after.face.id == before.face.id


def test_the_same_end_twice_is_noticed(kit):
    log_id = kit.inventory.start("phone-1", "Ravi")
    kit.shoot(log_id, "A", end_jpg(1))
    kit.shoot(log_id, "B", end_jpg(1, roll=70))
    assert codes(kit.inventory.view(log_id).ends["B"].latest) == {"same_end"}
    with pytest.raises(YardError):
        kit.inventory.register(log_id, "Ravi", length_m=3)


def test_the_tape_can_stand_in_for_a_photo_but_says_why(kit):
    log_id = kit.inventory.start("phone-1", "Ravi", length_m=3.0)
    kit.shoot(log_id, "A", end_jpg(1, marker=False))
    kit.shoot(log_id, "B", end_jpg(501))
    with pytest.raises(YardError) as refused:
        kit.inventory.add_tape(log_id, "A", 118.0, " ", "tape-1", "Ravi")
    assert refused.value.code == "reason_needed"
    first = kit.inventory.add_tape(log_id, "A", 118.0, "Marker was lost", "tape-1", "Ravi")
    assert kit.inventory.add_tape(log_id, "A", 118.0, "Marker was lost", "tape-1", "Ravi") == first
    kit.inventory.register(log_id, "Ravi")
    log = kit.inventory.view(log_id)
    end = log.ends["A"].accepted
    assert (end.source, end.reason) == ("tape", "Marker was lost") and end.diameter_cm == pytest.approx(118 / math.pi, abs=0.01)
    assert log.biometric == "good"  # the photo without a marker still shows the wood


# --- twice the same ----------------------------------------------------------------------------------------------


def test_registering_the_same_log_again_is_stopped(kit):
    first = kit.add_log(1)
    again = kit.inventory.start("phone-2", "Mani")
    kit.shoot(again, "A", end_jpg(501, 38, 34, roll=40), by="Mani")  # its ends the other way round
    kit.shoot(again, "B", end_jpg(1, 40, 36, roll=-80), by="Mani")
    twin = kit.inventory.view(again).ends["A"].accepted.twin
    assert (twin.log_id, twin.state) == (first, "accepted") and twin.points > 25
    with pytest.raises(Conflict) as refused:
        kit.inventory.register(again, "Mani", length_m=3.8)
    assert refused.value.code == "twin" and "TL-000001" in refused.value.message
    kit.inventory.void(again, "Mani", "Registered already", same_as="tl-000001")
    assert kit.inventory.view(again).status == "void" and kit.inventory.find().total == 1


def test_a_twin_can_be_registered_with_a_reason_that_is_kept(kit):
    kit.add_log(1)
    other = kit.inventory.start("phone-2", "Mani")
    kit.shoot(other, "A", end_jpg(1, roll=10))
    kit.shoot(other, "B", end_jpg(777))
    kit.inventory.register(other, "Mani", length_m=3.8, twin_reason="Checked, lies beside the first")
    assert "Checked, lies beside the first" in [h.reason for h in kit.inventory.view(other).history]


def test_other_logs_are_no_twins(kit):
    for face in (1, 2, 3):
        kit.add_log(face)
    assert kit.inventory.find().total == 3 and all(end.accepted.twin is None for end in kit.inventory.view(3).ends.values())


def test_everything_can_be_sent_twice(kit):
    """A phone that lost the answer sends again. Nothing may come out double."""
    log_id = kit.inventory.start("phone-1", "Ravi")
    assert kit.inventory.start("phone-1", "Ravi") == log_id
    kept = kit.keep(end_jpg(1))
    made = kit.inventory.add_photo(log_id, "A", kept, "photo-1", "Ravi")
    assert kit.inventory.add_photo(log_id, "A", kit.keep(end_jpg(1)), "photo-1", "Ravi") == made
    assert kit.work() == 1
    kit.shoot(log_id, "B", end_jpg(501))
    kit.inventory.register(log_id, "Ravi", length_m=3.8)
    kit.inventory.register(log_id, "Ravi", length_m=9.9)
    log = kit.inventory.view(log_id)
    assert log.length_m == 3.8 and log.ends["A"].accepted.revision == 1 and kit.inventory.find().total == 1


def test_one_photo_cannot_serve_two_ends(kit):
    log_id = kit.inventory.start("phone-1", "Ravi")
    kit.shoot(log_id, "A", end_jpg(1))
    for log, end in ((log_id, "B"), (kit.inventory.start("phone-2", "Ravi"), "A")):
        with pytest.raises(Conflict) as refused:
            kit.shoot(log, end, end_jpg(1))
        assert refused.value.code == "photo_used" and "end A of TL-000001" in refused.value.message


def test_a_key_of_another_log_is_refused(kit):
    first, second = kit.inventory.start("phone-1", "Ravi"), kit.inventory.start("phone-2", "Ravi")
    kit.inventory.add_photo(first, "A", kit.keep(end_jpg(1)), "photo-1", "Ravi")
    with pytest.raises(Conflict):
        kit.inventory.add_photo(second, "A", kit.keep(end_jpg(2)), "photo-1", "Ravi")


# --- interruptions -----------------------------------------------------------------------------------------------


def test_work_goes_on_after_the_app_was_stopped(kit):
    log_id = kit.inventory.start("phone-1", "Ravi")
    kit.inventory.add_photo(log_id, "A", kit.keep(end_jpg(1)), "photo-1", "Ravi")
    with kit.db.change() as q:  # the app died in the middle of the job
        q.rows("UPDATE jobs SET state = 'running'")
    yard = kit.open()
    assert kit.inventory.view(log_id).ends["A"].latest.state == "waiting"
    yard.start()
    try:
        for _ in range(200):
            if kit.inventory.view(log_id).ends["A"].accepted:
                break
            yard.jobs._stopping or __import__("time").sleep(0.05)
    finally:
        yard.stop()
    assert kit.inventory.view(log_id).ends["A"].accepted


def test_a_log_is_recognised_after_a_restart(kit):
    kit.add_log(1)
    kit.open()
    reading, face = kit.inventory.look(kit.keep(end_jpg(501, 38, 34, roll=25)).file)
    answer, _ = kit.inventory.recognise(face)
    assert (answer.state, answer.log_id, answer.end) == ("accepted", "TL-000001", "B")


def test_a_photo_that_cannot_be_measured_says_so(kit, monkeypatch):
    log_id = kit.inventory.start("phone-1", "Ravi")
    monkeypatch.setattr("src.yard.inventory.read_end", lambda *a, **k: (_ for _ in ()).throw(ValueError("The picture is odd.")))
    kit.shoot(log_id, "A", end_jpg(1))
    latest = kit.inventory.view(log_id).ends["A"].latest
    assert latest.state == "failed" and latest.checks[0].message == "The picture is odd."


def test_a_passing_failure_is_tried_again(kit, monkeypatch):
    log_id, real, calls = kit.inventory.start("phone-1", "Ravi"), kit.inventory.measure, []

    def shaky(measurement_id):
        calls.append(measurement_id)
        if len(calls) == 1:
            raise MemoryError("Unable to allocate 100 MiB")
        real(measurement_id)

    from src.yard.jobs import Handler

    kit.yard.jobs.handle("measure", Handler(shaky, kit.inventory._not_measured))
    kit.shoot(log_id, "A", end_jpg(1))
    assert kit.inventory.view(log_id).ends["A"].latest.state == "waiting"
    with kit.db.change() as q:
        q.rows("UPDATE jobs SET not_before = created_at")
    kit.work()
    assert len(calls) == 2 and kit.inventory.view(log_id).ends["A"].accepted


# --- corrections -------------------------------------------------------------------------------------------------


def test_a_registered_log_is_changed_only_with_a_reason_and_keeps_its_past(kit):
    log_id = kit.add_log(1)
    old = kit.inventory.view(log_id)
    with pytest.raises(YardError):
        kit.inventory.change(log_id, "Ravi", old.version, {"length_m": 4.1}, None)
    kit.inventory.change(log_id, "Ravi", old.version, {"length_m": 4.1, "note": "end trimmed"}, "Typed wrong")
    new = kit.inventory.view(log_id)
    assert new.cft == pytest.approx(old.cft * 4.1 / 3.8) and new.code == old.code
    entry = new.history[0]
    assert (entry.reason, entry.before["length_m"], entry.after["length_m"]) == ("Typed wrong", 3.8, 4.1) and entry.before["cft"] == old.cft


def test_measuring_a_registered_log_again_needs_a_reason(kit):
    log_id = kit.add_log(1, a_cm=44, b_cm=42)
    before = kit.inventory.view(log_id)
    with pytest.raises(YardError) as refused:
        kit.shoot(log_id, "A", end_jpg(1, 39, 35))
    assert refused.value.code == "reason_needed"
    kit.shoot(log_id, "A", end_jpg(1, 39, 35), reason="Outline was wrong")
    after = kit.inventory.view(log_id)
    assert after.chosen_end == "A" and after.cft < before.cft and after.history[0].what == "measured again"
    with kit.db.read() as q:
        assert [r["state"] for r in q.rows("SELECT state FROM measurements WHERE log_id = ? AND log_end = 'A' ORDER BY revision", log_id)] == ["replaced", "accepted"]


def test_another_log_is_not_measured_as_a_registered_one(kit):
    first, second = kit.add_log(1), kit.add_log(2)
    before = kit.inventory.view(first)
    kit.shoot(first, "A", end_jpg(2, 30, 28), reason="Checked with a better photo")
    after = kit.inventory.view(first)
    assert codes(after.ends["A"].latest) == {"other_log"} and "This is TL-000002" in after.ends["A"].latest.checks[-1].message
    kit.inventory.outline_again(first, "A", "sure-1", "Ravi", same_log=True, reason="I read its tag")
    kit.work()
    assert codes(kit.inventory.view(first).ends["A"].latest) == {"other_log"}  # the wood says which log it is, so this cannot be talked away
    assert (kit.inventory.view(first).cft, kit.inventory.view(first).diameter_cm) == (before.cft, before.diameter_cm)
    assert known(kit, end_jpg(1, roll=30)) == "TL-000001" and kit.inventory.view(second).ends["A"].face


def test_a_log_whose_wood_has_changed_is_measured_again_on_the_word_of_a_person(kit):
    log_id = kit.add_log(1)
    kit.shoot(log_id, "A", end_jpg(77, 30, 28), reason="Checked with a better photo")
    latest = kit.inventory.view(log_id).ends["A"].latest
    assert codes(latest) == {"other_log"} and "does not look like end A of TL-000001" in latest.checks[-1].message
    with pytest.raises(YardError) as refused:
        kit.inventory.outline_again(log_id, "A", "sure-1", "Ravi", same_log=True)
    assert refused.value.code == "reason_needed"
    kit.inventory.outline_again(log_id, "A", "sure-2", "Ravi", same_log=True, reason="Its ends have dried, I read its number")
    kit.work()
    log = kit.inventory.view(log_id)
    assert log.ends["A"].accepted.diameter_cm == pytest.approx(29, abs=0.6) and log.history[0].reason == "Its ends have dried, I read its number"
    assert known(kit, end_jpg(77, roll=30)) == "TL-000001"  # and it is known by its new look


def test_a_tape_keeps_the_photo_the_end_is_recognised_by(kit):
    log_id = kit.add_log(1)
    good = kit.inventory.view(log_id).ends["A"].accepted.photo_id
    kit.shoot(log_id, "A", end_jpg(77), reason="Checked with a better photo")
    kit.inventory.add_tape(log_id, "A", 120.0, "The photo was refused", "tape-1", "Ravi")
    assert kit.inventory.view(log_id).ends["A"].accepted.photo_id == good


def test_two_ends_of_very_different_size_are_asked_about(kit):
    log_id = kit.inventory.start("phone-1", "Ravi")
    kit.shoot(log_id, "A", end_jpg(1, 44, 40))
    kit.shoot(log_id, "B", end_jpg(502, 26, 24))
    with pytest.raises(Conflict) as refused:
        kit.inventory.register(log_id, "Ravi", length_m=3.8)
    assert refused.value.code == "ends_differ" and "42 cm" in refused.value.message and "25 cm" in refused.value.message
    kit.inventory.register(log_id, "Ravi", length_m=3.8, ends_reason="It is much thicker at the root")
    log = kit.inventory.view(log_id)
    assert log.status == "available" and "It is much thicker at the root" in [entry.reason for entry in log.history]
    kit.config.measurement.end_difference_pct = None  # the question can be switched off
    other = kit.inventory.start("phone-2", "Ravi")
    kit.shoot(other, "A", end_jpg(5, 44, 40))
    kit.shoot(other, "B", end_jpg(505, 26, 24))
    kit.inventory.register(other, "Ravi", length_m=3.8)


def test_an_outline_drawn_by_hand_needs_a_reason(kit):
    log_id = kit.inventory.start("phone-1", "Ravi")
    kit.shoot(log_id, "A", end_jpg(1))
    outline = kit.inventory.view(log_id).ends["A"].accepted.outline[::12]
    with pytest.raises(YardError):
        kit.inventory.outline_again(log_id, "A", "again-1", "Ravi", drawn=outline)
    kit.inventory.outline_again(log_id, "A", "again-2", "Ravi", drawn=outline, reason="Bark was left out")
    kit.inventory.outline_again(log_id, "A", "again-3", "Ravi", tap=(480, 480))
    assert kit.work() == 2
    end = kit.inventory.view(log_id).ends["A"]
    assert end.accepted.revision == 3 and end.accepted.outlined_by == "tapped"


def test_two_people_changing_one_log(kit):
    log_id = kit.add_log(1)
    seen = kit.inventory.view(log_id).version
    kit.inventory.change(log_id, "Ravi", seen, {"species": "Neem"}, None)
    with pytest.raises(Conflict) as refused:
        kit.inventory.change(log_id, "Mani", seen, {"species": "Teak"}, None)
    assert refused.value.code == "changed_meanwhile" and kit.inventory.view(log_id).species == "Neem"


def test_a_tag_is_on_one_log_only(kit):
    kit.inventory.change(kit.add_log(1), "Ravi", 2, {"tag": "A-17"}, None)
    second = kit.add_log(2)
    with pytest.raises(Conflict) as refused:
        kit.inventory.change(second, "Ravi", kit.inventory.view(second).version, {"tag": "a-17"}, None)
    assert refused.value.code == "tag_used"


def test_the_commercial_rule_is_kept_with_the_log(tmp_path):
    kit = Kit(tmp_path)
    kit.config.measurement.basis, kit.config.measurement.rule_confirmed = "narrowest", True
    log = kit.inventory.view(kit.add_log(1, a_cm=44, b_cm=40))
    assert log.diameter_cm == pytest.approx(36, rel=0.02) and not log.provisional and log.rule.startswith("Narrowest width")
    kit.config.measurement.basis = "area"
    assert kit.inventory.view(log.id).rule == log.rule and kit.inventory.view(log.id).cft == log.cft
    assert isinstance(kit.config, AppConfig)


# --- the list ----------------------------------------------------------------------------------------------------


def test_finding_logs(kit):
    north, south = kit.inventory.add_zone("North", "Ravi"), kit.inventory.add_zone("South", "Ravi")
    logs = [kit.add_log(face, zone_id=zone, species=species, b_cm=size) for face, zone, species, size in ((1, north, "Teak", 30), (2, north, "Neem", 36), (3, south, "Teak", 38))]
    find = kit.inventory.find
    assert [l.id for l in find().items] == logs[::-1] and find().total_cft == pytest.approx(sum(l.cft for l in find().items))
    assert [l.id for l in find(zone_id=north).items] == logs[1::-1]
    assert {l.id for l in find(species="teak").items} == {logs[0], logs[2]}
    assert [l.id for l in find(text="00002").items] == [logs[1]] and find(text="100%").total == 0
    assert [l.id for l in find(sort="diameter").items] == logs[::-1] and [l.id for l in find(min_cm=30, max_cm=35).items] == [logs[1]]
    page = find(limit=1, offset=1)
    assert [l.id for l in page.items] == [logs[1]] and page.total == 3
    assert [(z.name, z.logs) for z in kit.inventory.zones()] == [("North", 2), ("South", 1)]
    assert [(c.status, c.logs) for c in kit.inventory.counts()] == [("available", 3)]


def test_moving_logs_and_closing_a_zone(kit):
    north, south = kit.inventory.add_zone("North", "Ravi"), kit.inventory.add_zone("South", "Ravi")
    log_id = kit.add_log(1, zone_id=north)
    with pytest.raises(Conflict):
        kit.inventory.close_zone(north, "Ravi")
    assert kit.inventory.move([log_id, log_id], south, "Ravi") == 1 and kit.inventory.move([log_id], south, "Ravi") == 0
    kit.inventory.close_zone(north, "Ravi")
    moved = kit.inventory.view(log_id).history[0]
    assert (moved.what, moved.after, moved.basis) == ("moved", {"from_zone": "North", "to_zone": "South"}, "recorded")
    assert kit.inventory.add_zone("north", "Ravi") == north  # opened again under its old number


def test_a_cancelled_log_is_gone_from_the_search_but_not_from_the_records(kit):
    log_id = kit.add_log(1)
    with pytest.raises(YardError):
        kit.inventory.void(log_id, "Ravi", None)
    kit.inventory.void(log_id, "Ravi", "Burnt")
    assert kit.inventory.find().total == 0 and kit.inventory.view(log_id).history[0].reason == "Burnt"
    assert kit.inventory.view(kit.add_log(1)).status == "available"  # the same wood may be registered anew
    with pytest.raises(NotThere):
        kit.inventory.view(99)


# --- more pictures -----------------------------------------------------------------------------------------------


def test_another_picture_of_an_end_must_show_that_end(kit):
    log_id = kit.add_log(1)
    kit.inventory.add_view(log_id, "A", kit.keep(end_jpg(1, roll=33, light=0.8, marker=False)), "Ravi")
    assert len(kit.inventory.view(log_id).more_faces) == 1
    with pytest.raises(Conflict) as refused:
        kit.inventory.add_view(log_id, "A", kit.keep(end_jpg(9)), "Ravi")
    assert refused.value.code == "other_face"


def test_fingerprints_of_an_older_version_are_made_anew(kit):
    kit.add_log(1)
    with kit.db.change() as q:
        q.rows("UPDATE fingerprints SET extractor = 'sift-360/0'")
    kit.open()
    with kit.db.read() as q:
        assert q.value("SELECT COUNT(*) FROM fingerprints WHERE extractor = 'sift-360/0'") == 0
    _, face = kit.inventory.look(kit.keep(end_jpg(1, roll=20)).file)
    assert kit.inventory.recognise(face)[0].state == "accepted"


@pytest.mark.parametrize("data, code", [(b"", "not_a_photo"), (b"MZ\x90\x00 not a photo", "not_a_photo"), (b"<svg xmlns='http://www.w3.org/2000/svg'/>", "not_a_photo")])
def test_files_that_are_no_photos_are_refused_and_removed(kit, data, code):
    with pytest.raises(YardError) as refused:
        kit.keep(data)
    assert refused.value.code == code and not list((kit.yard.photos.root / "incoming").iterdir())


def test_a_photo_that_was_cut_short_is_refused(kit):
    with pytest.raises(YardError) as refused:
        kit.keep(end_jpg(1)[: len(end_jpg(1)) // 2])
    assert "cut short" in refused.value.message


def test_photos_are_kept_byte_for_byte(kit):
    kept = kit.keep(end_jpg(1), "IMG 1.jpg")
    assert kit.yard.photos.path(kept.file).read_bytes() == end_jpg(1)
    assert kit.keep(end_jpg(1)).file == kept.file and new_key() != new_key()
    preview = kit.yard.photos.preview(kept.file, 300)
    assert preview.is_file() and preview == kit.yard.photos.preview(kept.file, 320)


def test_a_draft_is_filled_in_step_by_step_and_never_undoes_a_finished_log(kit):
    zone = kit.inventory.add_zone("South", "Ravi")
    first = kit.inventory.draft("draft-key-1", "Ravi", {"length_m": 3.5})
    assert kit.inventory.draft("draft-key-1", "Ravi", {"species": " teak ", "zone_id": zone}) == first
    view = kit.inventory.view(first)
    assert (view.length_m, view.species, view.zone, view.status) == (3.5, "teak", "South", "incomplete")
    version = view.version
    kit.inventory.draft("draft-key-1", "Ravi", {"species": "teak", "zone_id": zone})
    assert kit.inventory.view(first).version == version, "sending the same again changes nothing"
    kit.shoot(first, "A", end_jpg(21))
    kit.shoot(first, "B", end_jpg(521))
    kit.inventory.register(first, "Ravi")
    assert kit.inventory.draft("draft-key-1", "Ravi", {"length_m": 9.9, "species": "oak"}) == first
    after = kit.inventory.view(first)
    assert (after.length_m, after.species) == (3.5, "teak"), "a late message from a phone cannot change stock"
