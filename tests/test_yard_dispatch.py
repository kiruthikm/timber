"""Trucks from the first log to the manifest, with real photos, jobs and database, and a stand-in for the models."""

from __future__ import annotations

import threading

import pytest

from src.yard.dispatch import plate_of
from src.yard.errors import Conflict, NotThere, YardError
from tests.yard_kit import Kit, dated, end_jpg, new_key, own_five_logs, truck_jpg


@pytest.fixture
def yard(tmp_path) -> Kit:
    return own_five_logs(tmp_path)


def face_of(kit: Kit, session: int, state: str):
    return next(f for p in kit.dispatch.view(session).truck_scan.photos for f in p.faces if f.state == state)


def test_a_truck_from_loading_to_manifest(yard):
    one, two, three, four, five = yard.logs
    session = yard.load(zone_id=yard.zone, party="Sample Traders")
    yard.snap(session, 2, 1)  # from behind, in no particular order
    yard.snap(session, 503, 501, view="front")  # from the front: the other ends, one of them known already
    yard.ground(session, 5)
    view = yard.dispatch.view(session)
    assert yard.standings(session) == {one: "verified", two: "verified", three: "verified", four: "inferred"}
    assert view.result.totals.repeat_sightings == 1 and view.before == 5 and view.logs == 4
    each = yard.inventory.view(one).cft
    assert view.result.totals.confirmed_cft == pytest.approx(3 * each, rel=0.05) and view.result.totals.provisional_cft == pytest.approx(each, rel=0.05)
    assert [yard.status(log) for log in yard.logs] == ["verified", "verified", "verified", "loaded_inferred", "available"]

    with pytest.raises(YardError) as refused:  # one log was only inferred, so the supervisor must say why
        yard.approve(session, reason=None)
    assert refused.value.code == "reason_needed"
    number = yard.approve(session, "Fourth log is in the middle, seen by the driver")
    manifest = yard.dispatch.manifest(session)
    assert (manifest.number, manifest.supervisor, manifest.truck) == (number, "Owner", "TN01AB1234")
    assert {line.code: line.standing for line in manifest.lines} == {yard.code(log): how for log, how in zip(yard.logs, ("verified", "verified", "verified", "inferred"))}
    line = manifest.lines[0]
    assert line.end_a_cm and line.end_b_cm and line.diameter_cm == pytest.approx(min(line.end_a_cm, line.end_b_cm), abs=0.01) and len(line.photo_ids) == 2
    assert [yard.status(log) for log in yard.logs] == ["dispatched"] * 4 + ["available"]
    log = yard.inventory.view(four)
    assert log.truck == "TN01AB1234" and (log.history[0].what, log.history[0].basis) == ("dispatched", "inferred")

    yard.dispatch.deliver(session, "Owner")
    assert yard.status(one) == "delivered" and yard.dispatch.view(session).status == "delivered"


def test_loading_needs_no_order_no_list_and_no_zone(yard):
    session = yard.load("tn-09 cd 5678")
    yard.snap(session, 4, 2)
    view = yard.dispatch.view(session)
    assert view.truck == "TN09CD5678" and yard.standings(session) == {yard.logs[1]: "verified", yard.logs[3]: "verified"}
    assert yard.problems(session) == {"no_zone"}


def test_a_log_that_is_not_registered_is_shown_as_unknown(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1, 77)
    view = yard.dispatch.view(session)
    assert [face.kind for face in view.result.open_faces] == ["unknown"] and "faces_unknown" in yard.problems(session)
    assert view.result.totals.verified_logs == 1 and face_of(yard, session, "unknown").log_id is None


def test_an_unknown_log_on_two_photos_is_one_log(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1, 77)
    yard.snap(session, 77, 2, seed=1)
    result = yard.dispatch.view(session).result
    assert len(result.open_faces) == 1 and len(result.open_faces[0].also) == 1


def test_a_face_that_is_mostly_hidden_is_not_forced_onto_a_log(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1, 2, hidden=(2,))
    result = yard.dispatch.view(session).result
    assert yard.standings(session) == {yard.logs[0]: "verified"} and len(result.open_faces) == 1


def test_a_log_on_two_trucks_belongs_to_neither(yard):
    first, second = yard.load("TN01AB1234"), yard.load("TN01AB9999")
    yard.snap(first, 1, 2)
    assert yard.status(yard.logs[0]) == "verified"
    yard.snap(second, 1, seed=2)
    for session, other in ((first, "TN01AB9999"), (second, "TN01AB1234")):
        line = next(line for line in yard.dispatch.view(session).result.lines if line.log_id == yard.logs[0])
        assert line.kind == "conflict" and other in " ".join(line.why)
    assert yard.status(yard.logs[0]) == "review" and yard.status(yard.logs[1]) == "verified"
    with pytest.raises(YardError):  # nothing else is on the second truck
        yard.approve(second)
    yard.dispatch.decide(face_of(yard, second, "accepted").id, "rejected", "Owner", reason="Old photo of the first truck")
    assert yard.standings(first)[yard.logs[0]] == "verified" and yard.status(yard.logs[0]) == "verified"


def test_a_dispatched_log_cannot_leave_again(yard):
    first = yard.load("TN01AB1234")
    yard.snap(first, 1)
    yard.approve(first)
    second = yard.load("TN01AB9999")
    yard.snap(second, 1, 2, seed=3)
    view = yard.dispatch.view(second)
    assert {line.log_id: line.kind for line in view.result.lines} == {yard.logs[0]: "conflict", yard.logs[1]: "verified"}
    yard.approve(second)
    assert [line.log_id for line in yard.dispatch.manifest(second).lines] == [yard.logs[1]]
    assert yard.inventory.view(yard.logs[0]).truck == "TN01AB1234"


def test_two_trucks_loading_from_one_zone_infer_nothing(yard):
    first, second = yard.load("TN01AB1234", zone_id=yard.zone), yard.load("TN01AB9999", zone_id=yard.zone)
    yard.snap(first, 1)
    yard.snap(second, 2, seed=4)
    yard.ground(first, 4, 5)
    assert yard.standings(first) == {yard.logs[0]: "verified", yard.logs[2]: "unresolved"} and "zone_shared" in yard.problems(first)
    yard.dispatch.cancel(second, "Ravi", "Truck broke down")
    assert yard.standings(first)[yard.logs[1]] == yard.standings(first)[yard.logs[2]] == "inferred"


def test_a_log_hidden_on_an_earlier_truck_is_not_given_to_the_next_one(yard):
    first = yard.load("TN01AB1111", zone_id=yard.zone)
    yard.snap(first, 1)  # 2 and 3 are hidden in the load, and nobody photographs the ground
    yard.approve(first)
    second = yard.load("TN01AB2222", zone_id=yard.zone)
    yard.snap(second, 4, seed=3)
    yard.ground(second, 5)
    assert yard.standings(second) == {yard.logs[3]: "verified", yard.logs[1]: "unresolved", yard.logs[2]: "unresolved"}
    why = " ".join(next(line for line in yard.dispatch.view(second).result.lines if line.log_id == yard.logs[1]).why)
    assert "TN01AB1111 (20" in why and "zone_shared" in yard.problems(second)


def test_a_truck_that_named_no_zone_may_have_taken_it_too(yard):
    somewhere = yard.load("TN01AB1111")
    yard.snap(somewhere, 1)
    yard.approve(somewhere)
    second = yard.load("TN01AB2222", zone_id=yard.zone)
    yard.snap(second, 2, 3, seed=3)
    yard.ground(second, 5)
    assert yard.standings(second)[yard.logs[3]] == "unresolved" and "zone_shared" in yard.problems(second)


def test_photos_of_the_ground_after_each_truck_keep_the_next_one_certain(yard):
    first = yard.load("TN01AB1111", zone_id=yard.zone)
    yard.snap(first, 1)
    yard.ground(first, 3, 4, 5)
    assert yard.standings(first)[yard.logs[1]] == "inferred"
    yard.approve(first)
    second = yard.load("TN01AB2222", zone_id=yard.zone)
    yard.snap(second, 3, seed=3)
    yard.ground(second, 5, seed=53)
    assert yard.standings(second) == {yard.logs[2]: "verified", yard.logs[3]: "inferred"}
    assert "known to lie in North on 20" in next(line for line in yard.dispatch.view(second).result.lines if line.log_id == yard.logs[3]).why[0]


def test_a_log_seen_on_the_ground_later_is_taken_off_the_truck(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1, 2)
    yard.ground(session, 4, 5)
    assert yard.standings(session)[yard.logs[2]] == "inferred" and yard.status(yard.logs[2]) == "loaded_inferred"
    south = yard.inventory.add_zone("South", "Ravi")
    stock = yard.dispatch.start_ground_scan("Ravi", zone_id=south)
    yard._scan(stock, truck_jpg((1, 3), (), 61), "ground")
    assert yard.standings(session) == {yard.logs[0]: "unresolved", yard.logs[1]: "verified"}  # 1 is in two places, 3 is not on the truck
    assert yard.status(yard.logs[2]) == "available" and yard.status(yard.logs[0]) == "review" and "conflict" in yard.problems(session)


def test_a_log_on_a_manifest_that_lies_in_the_yard_is_pointed_out(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1, 2)
    yard.approve(session)
    stock = yard.dispatch.start_ground_scan("Ravi", zone_id=yard.zone)
    yard._scan(stock, truck_jpg((1, 3), (), 60), "ground")
    view = yard.dispatch.scan(stock)
    assert [log.id for log in view.gone] == [yard.logs[0]] and not view.not_recorded
    task = next(task for task in yard.yard.reports.tasks() if task.code == "gone_but_seen")
    assert (task.log_id, task.session_id) == (yard.logs[0], session) and "TN01AB1234" in task.text and "North" in task.text


def test_an_approved_loading_keeps_its_list_whatever_is_learnt_later(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1, 2)
    yard.ground(session, 4, 5)
    yard.approve(session)
    approved = yard.dispatch.view(session).result
    stock = yard.dispatch.start_ground_scan("Ravi", zone_id=yard.zone)
    yard._scan(stock, truck_jpg((3, 4, 5), (), 62), "ground")  # it lay there all the time
    assert yard.dispatch.view(session).result == approved and yard.standings(session)[yard.logs[2]] == "inferred"
    assert [task.log_id for task in yard.yard.reports.tasks() if task.code == "gone_but_seen"] == [yard.logs[2]]
    yard.dispatch.reopen(session, "Owner", "TL-000003 lies in the yard")
    assert set(yard.standings(session)) == set(yard.logs[:2]) and yard.status(yard.logs[2]) == "available"
    assert not [task for task in yard.yard.reports.tasks() if task.code == "gone_but_seen"]


def test_an_old_photo_does_not_show_what_is_left(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1, 2)
    scan = yard.dispatch.start_ground_scan("Ravi", session_id=session)
    yard._scan(scan, dated(truck_jpg((4, 5), (), 50), hours_ago=5), "ground")
    yard.dispatch.finish_ground_scan(scan, True, "Ravi", 2)
    assert yard.standings(session)[yard.logs[2]] == "unresolved" and "ground_photo_old" in yard.problems(session)
    assert "before loading began" in (yard.dispatch.scan(scan).photos[0].problem or "")
    fresh = yard.dispatch.start_ground_scan("Ravi", session_id=session)
    yard._scan(fresh, dated(truck_jpg((4, 5), (), 57), hours_ago=0), "ground")
    yard.dispatch.finish_ground_scan(fresh, True, "Ravi", 2)
    assert yard.standings(session)[yard.logs[2]] == "inferred" and yard.dispatch.scan(fresh).photos[0].problem is None


def test_a_log_on_the_ground_that_cannot_be_read_stops_the_inference(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1, 2)
    scan = yard.ground(session, 4, 5, 88, counted=2)  # the third is a post, as it turns out
    assert yard.standings(session)[yard.logs[2]] == "unresolved" and "ground_unread" in yard.problems(session)
    stranger = next(f for p in yard.dispatch.scan(scan).photos for f in p.faces if f.state == "unknown")
    yard.dispatch.decide(stranger.id, "rejected", "Ravi", reason="A post, not one of our logs")
    assert yard.standings(session)[yard.logs[2]] == "inferred"


def test_a_log_the_photos_of_the_ground_missed_is_not_put_on_the_truck(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1, 2, 3)
    scan = yard.ground(session, 4, counted=2)  # log 5 lies there too, but the app did not find its end
    assert yard.standings(session)[yard.logs[4]] == "unresolved" and "ground_count" in yard.problems(session)
    assert yard.dispatch.scan(scan).doubt == "Somebody counted 2 logs left in North, but the photos show 1."
    yard._scan(scan, truck_jpg((5,), (), 51), "ground")
    assert yard.dispatch.scan(scan).counted is None  # one more photo: it has to be finished again
    yard.dispatch.finish_ground_scan(scan, True, "Ravi", 2)
    assert set(yard.standings(session)) == set(yard.logs[:3]) and "ground_count" not in yard.problems(session)


def test_a_ground_photo_without_any_log_end_proves_nothing(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1, 2, 3)
    scan = yard.dispatch.start_ground_scan("Ravi", session_id=session)
    yard._scan(scan, truck_jpg((), (), 52), "ground")  # blurred, or from the side
    yard.dispatch.finish_ground_scan(scan, True, "Ravi", 2)
    assert yard.standings(session)[yard.logs[3]] == yard.standings(session)[yard.logs[4]] == "unresolved"


def test_all_logs_are_in_the_photos_only_when_somebody_counted_them(yard):
    session = yard.load(zone_id=yard.zone)
    scan = yard.dispatch.start_ground_scan("Ravi", session_id=session)
    for counted, code in ((None, "count_needed"), (-1, "count_unlikely")):
        with pytest.raises(YardError) as refused:
            yard.dispatch.finish_ground_scan(scan, True, "Ravi", counted)
        assert refused.value.code == code
    yard.dispatch.finish_ground_scan(scan, False, "Ravi")
    assert not yard.dispatch.scan(scan).complete


def test_moves_during_loading_are_taken_into_account(yard):
    south = yard.inventory.add_zone("South", "Ravi")
    session = yard.load(zone_id=yard.zone)
    yard.inventory.move([yard.logs[2]], south, "Ravi")
    late = yard.add_log(6, zone_id=yard.zone)
    yard.snap(session, 1, 2)
    yard.ground(session, 4, 5)
    assert yard.standings(session) == {yard.logs[0]: "verified", yard.logs[1]: "verified", late: "inferred"}


def test_a_photo_added_after_the_ground_scan_opens_it_again(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1, 2, 3)
    scan = yard.ground(session, 4)
    assert yard.standings(session)[yard.logs[4]] == "inferred"
    yard._scan(scan, truck_jpg((5,), (), 51), "ground")
    assert not yard.dispatch.scan(scan).complete and yard.logs[4] not in yard.standings(session)


def test_an_empty_zone_can_be_a_complete_scan(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1, 2, 3)
    yard.ground(session)
    assert yard.standings(session)[yard.logs[3]] == yard.standings(session)[yard.logs[4]] == "inferred"


def test_the_status_goes_back_when_the_evidence_does(yard):
    session = yard.load(zone_id=yard.zone)
    photo = yard.snap(session, 1, 2)
    with pytest.raises(YardError):
        yard.dispatch.remove_photo(photo, "Ravi", "")
    yard.dispatch.remove_photo(photo, "Ravi", "Wrong truck")
    assert yard.standings(session) == {} and yard.status(yard.logs[0]) == "available"
    assert [h.what for h in yard.inventory.view(yard.logs[0]).history[:2]] == ["available", "verified"]


def test_people_settle_what_the_photos_cannot(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1, 2, hidden=(2,))
    face = next(f for f in yard.dispatch.view(session).truck_scan.photos[0].faces if f.state != "accepted")
    for log in yard.logs[1:]:  # the wood does not show enough of any of them, so the person must say how they know
        with pytest.raises(YardError) as refused:
            yard.dispatch.decide(face.id, "confirmed", "Mani", code=yard.code(log))
        assert refused.value.code == "reason_needed"
    yard.dispatch.decide(face.id, "confirmed", "Mani", code="tl-000002", reason="Number painted on it")
    line = next(line for line in yard.dispatch.view(session).result.lines if line.log_id == yard.logs[1])
    assert line.standing == "confirmed" and line.why == ["Mani named it in a photo: Number painted on it"]  # not "recognised by its wood"
    assert yard.standings(session)[yard.logs[0]] == "verified"
    assert next(f for f in yard.dispatch.view(session).truck_scan.photos[0].faces if f.id == face.id).by_person
    with pytest.raises(Conflict) as refused:
        yard.dispatch.decide(face.id, "confirmed", "Mani", code="TL-000001", reason="Same")
    assert refused.value.code == "log_taken"
    yard.dispatch.claim(session, ["TL-000003"], "on_truck", "Mani", "Seen from the cabin side")
    assert yard.standings(session)[yard.logs[2]] == "confirmed" and yard.status(yard.logs[2]) == "verified"
    yard.dispatch.claim(session, ["TL-000003"], None, "Mani")
    assert yard.logs[2] not in yard.standings(session) and yard.status(yard.logs[2]) == "available"


def test_agreeing_with_the_wood_is_not_another_kind_of_proof(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1)
    face = face_of(yard, session, "accepted")
    yard.dispatch.decide(face.id, "confirmed", "Mani", code="TL-000001")
    assert yard.standings(session)[yard.logs[0]] == "verified" and not face_of(yard, session, "accepted").by_person
    yard.dispatch.decide(face.id, "confirmed", "Mani", code="TL-000003", reason="Its number says so")  # against the wood
    assert yard.standings(session) == {yard.logs[2]: "confirmed"} and face_of(yard, session, "accepted").by_person


def test_what_a_person_said_stays_their_word_on_later_photos(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1, 77)
    yard.dispatch.decide(face_of(yard, session, "unknown").id, "confirmed", "Mani", code="TL-000003", reason="Its number says so")
    yard.snap(session, 77, 2, seed=1)  # the same end again
    result = yard.dispatch.view(session).result
    line = next(line for line in result.lines if line.log_id == yard.logs[2])
    assert (line.standing, len(line.faces)) == ("confirmed", 2) and not result.open_faces  # never "recognised by its wood"


def test_an_answer_holds_for_the_same_end_on_every_photo(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1, 77)
    yard.snap(session, 77, 2, seed=1)
    first, second = [f.id for p in yard.dispatch.view(session).truck_scan.photos for f in p.faces if f.state == "unknown"]
    assert yard.dispatch.review(first).also == yard.dispatch.review(second).also == 1
    yard.dispatch.decide(first, "confirmed", "Mani", code="TL-000003", reason="Its number says so")
    result = yard.dispatch.view(session).result
    assert not result.open_faces and next(line for line in result.lines if line.log_id == yard.logs[2]).standing == "confirmed"
    yard.dispatch.decide(second, "rejected", "Mani")
    result = yard.dispatch.view(session).result
    assert yard.logs[2] not in yard.standings(session) and [len(face.also) for face in result.open_faces] == [1]
    assert {f.decision for p in yard.dispatch.view(session).truck_scan.photos for f in p.faces if f.id in (first, second)} == {"rejected"}


def test_refusing_a_match_refuses_it_on_every_photo_of_that_end(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1)
    yard.snap(session, 1, 2, seed=1)  # recognised a second time by itself
    yard.dispatch.decide(face_of(yard, session, "accepted").id, "rejected", "Mani", reason="Different crack")
    assert yard.standings(session) == {yard.logs[1]: "verified"} and yard.status(yard.logs[0]) == "available"
    assert [len(face.also) for face in yard.dispatch.view(session).result.open_faces] == [1]  # one end, on two photos
    yard.snap(session, 1, seed=2)  # and it stays refused when it is photographed once more
    assert yard.standings(session) == {yard.logs[1]: "verified"} and [len(face.also) for face in yard.dispatch.view(session).result.open_faces] == [2]


def test_the_wood_is_heard_again_when_it_names_a_log_the_person_was_not_shown(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1, 6)
    yard.dispatch.decide(face_of(yard, session, "unknown").id, "rejected", "Mani", reason="Not one of ours")
    late = yard.add_log(6, zone_id=yard.zone)  # it is one of ours after all, and is registered now
    yard.snap(session, 6, 2, seed=1)
    view = yard.dispatch.view(session)
    assert late not in yard.standings(session) and [face.kind for face in view.result.open_faces] == ["review"]
    asked = next(f for p in view.truck_scan.photos for f in p.faces if f.state == "review")
    assert yard.code(late) in asked.reason and "Mani" in asked.reason
    yard.dispatch.decide(asked.id, "confirmed", "Mani", code=yard.code(late))
    assert yard.standings(session)[late] in ("verified", "confirmed") and not yard.dispatch.view(session).result.open_faces


def test_a_better_photo_settles_an_end_that_was_left_open(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 77, 6)
    face = next(f for f in yard.dispatch.view(session).truck_scan.photos[0].faces if f.x > 400)  # the second of the two
    yard.dispatch.decide(face.id, "left_open", "Mani", reason="Too little can be seen")
    late = yard.add_log(6, zone_id=yard.zone)
    yard.snap(session, 6, seed=1)
    result = yard.dispatch.view(session).result
    assert next(line for line in result.lines if line.log_id == late).standing == "verified" and len(result.open_faces) == 1


def test_a_photo_left_out_by_mistake_can_be_added_again(yard):
    session = yard.load(zone_id=yard.zone)
    photo = yard.snap(session, 1, 77)
    yard.dispatch.decide(face_of(yard, session, "unknown").id, "confirmed", "Mani", code="TL-000003", reason="Its number says so")
    yard.dispatch.remove_photo(photo, "Ravi", "Wrong truck")
    yard.snap(session, 77, 2, seed=1)
    assert yard.standings(session) == {yard.logs[1]: "verified"}
    assert yard.snap(session, 1, 77) == photo
    view = yard.dispatch.view(session)
    assert [p.state for p in view.truck_scan.photos] == ["read", "read"] and view.truck_scan.photos[0].problem is None
    assert yard.standings(session) == {yard.logs[0]: "verified", yard.logs[1]: "verified", yard.logs[2]: "confirmed"} and not view.result.open_faces
    assert "photo added again" in [entry.what for entry in view.history]


def test_an_unread_end_still_counts_when_its_first_photo_is_left_out(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1, 2)
    scan = yard.dispatch.start_ground_scan("Ravi", session_id=session)
    first = yard._scan(scan, truck_jpg((4, 5, 88), (), 50), "ground")
    yard._scan(scan, truck_jpg((88, 4, 5), (), 51), "ground")
    yard.dispatch.finish_ground_scan(scan, True, "Ravi", 3)
    yard.dispatch.remove_photo(first, "Ravi", "Too blurred")
    assert yard.standings(session)[yard.logs[2]] == "unresolved" and "ground_unread" in yard.problems(session)


def test_a_match_that_is_left_open_is_a_question(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1)
    yard.dispatch.decide(face_of(yard, session, "accepted").id, "left_open", "Mani", reason="Will be checked at unloading")
    assert [face.kind for face in yard.dispatch.view(session).result.open_faces] == ["review"] and "faces_review" in yard.problems(session)


def test_refusing_a_match_needs_a_reason_and_is_kept(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1)
    face = face_of(yard, session, "accepted")
    with pytest.raises(YardError):
        yard.dispatch.decide(face.id, "rejected", "Mani")
    yard.dispatch.decide(face.id, "rejected", "Mani", reason="Different crack")
    entry = yard.dispatch.view(session).history[0]
    assert (entry.what, entry.by, entry.reason, entry.before["log"]) == ("face rejected", "Mani", "Different crack", "TL-000001")


def test_logs_set_aside_that_did_not_come(yard):
    session = yard.load(zone_id=yard.zone)
    yard.dispatch.claim(session, ["TL-000001", "TL-000002"], "expected", "Ravi")
    assert yard.status(yard.logs[0]) == "allocated"
    other = yard.load("TN01AB9999")
    with pytest.raises(Conflict):
        yard.dispatch.claim(other, ["TL-000001"], "expected", "Ravi")
    yard.snap(session, 1, 3)
    kinds = {line.log_id: line.kind for line in yard.dispatch.view(session).result.lines}
    assert kinds == {yard.logs[0]: "verified", yard.logs[2]: "verified", yard.logs[1]: "missing"} and "missing" in yard.problems(session)


def test_a_missed_log_end_can_be_tapped(yard):
    session = yard.load(zone_id=yard.zone)
    yard.dispatch._find_ends = lambda *a: type("E", (), {"circles": [], "checks": []})()
    photo = yard.snap(session, 1, 2)
    view = yard.dispatch.view(session).truck_scan.photos[0]
    assert view.faces == [] and "Tap on them" in view.problem
    x, y = 900 - 118 * 2400 / 420, 600 - 60 * 2400 / 420
    yard.dispatch.tap_face(photo, x, y, "Ravi")
    assert yard.standings(session) == {yard.logs[0]: "verified"}
    with pytest.raises(Conflict) as refused:
        yard.dispatch.tap_face(photo, x + 9, y, "Ravi")
    assert refused.value.code == "face_known"
    with pytest.raises(YardError):
        yard.dispatch.tap_face(photo, 1700, 1100, "Ravi")


def test_the_same_log_twice_in_one_photo_is_left_to_a_person(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1, 501)  # both ends of one log cannot face the camera
    faces = yard.dispatch.view(session).truck_scan.photos[0].faces
    assert sorted(face.state for face in faces) == ["accepted", "review"] and yard.standings(session) == {yard.logs[0]: "verified"}


def test_photos_can_be_sent_twice_but_not_to_another_truck(yard):
    first, second = yard.load("TN01AB1234"), yard.load("TN01AB9999")
    scan = yard.dispatch.view(first).truck_scan.id
    made = yard.dispatch.add_photo(scan, yard.keep(truck_jpg((1, 2))), "key-1", "rear", "Ravi")
    assert yard.dispatch.add_photo(scan, yard.keep(truck_jpg((1, 2))), "key-1", "rear", "Ravi") == made
    assert yard.dispatch.add_photo(scan, yard.keep(truck_jpg((1, 2))), "key-2", "rear", "Ravi") == made
    with pytest.raises(Conflict) as refused:
        yard.dispatch.add_photo(yard.dispatch.view(second).truck_scan.id, yard.keep(truck_jpg((1, 2))), "key-3", "rear", "Ravi")
    assert refused.value.code == "photo_used" and "LS-00001" in refused.value.message
    assert yard.work() == 1


def test_counts_by_other_means_are_compared(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1, 2)
    yard.dispatch.edit(session, "Ravi", counts={"video": 4}, loaded=True)
    view = yard.dispatch.view(session)
    assert view.result.counts == {"video": 4, "rear photo": 2} and "count_higher" in yard.problems(session) and view.loaded_at
    assert view.result.totals.verified_logs == 2
    with pytest.raises(YardError):
        yard.dispatch.edit(session, "Ravi", counts={"guess": 4})


def test_a_decision_holds_on_a_photo_that_is_read_at_the_same_moment(yard, monkeypatch):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1)
    look, reading = yard.dispatch._same_end, threading.Thread(target=yard.work)

    def while_a_photo_is_read(face_id):
        also = look(face_id)
        yard.dispatch.add_photo(yard.dispatch.view(session).truck_scan.id, yard.keep(truck_jpg((1,), (), 1)), new_key("photo"), "rear", "Ravi")
        reading.start()
        reading.join(2)
        return also

    monkeypatch.setattr(yard.dispatch, "_same_end", while_a_photo_is_read)
    yard.dispatch.decide(face_of(yard, session, "accepted").id, "rejected", "Ravi", reason="The wood is different")
    reading.join(30)
    faces = [face for photo in yard.dispatch.view(session).truck_scan.photos for face in photo.faces]
    assert [face.decision for face in faces] == ["rejected", "rejected"] and yard.standings(session) == {}


# --- the end of a loading ----------------------------------------------------------------------------------------


def test_nothing_is_approved_while_photos_are_being_read(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1)
    yard.dispatch.add_photo(yard.dispatch.view(session).truck_scan.id, yard.keep(truck_jpg((2,), (), 9)), new_key("photo"), "rear", "Ravi")
    with pytest.raises(Conflict) as refused:
        yard.approve(session)
    assert refused.value.code == "still_reading" and yard.dispatch.view(session).reading == 1


def test_an_empty_truck_cannot_be_approved(yard):
    with pytest.raises(YardError) as refused:
        yard.approve(yard.load())
    assert refused.value.code == "nothing_loaded"


@pytest.mark.parametrize("meanwhile", [
    lambda yard, session: yard.dispatch.edit(session, "Ravi", party="Other Traders"),
    lambda yard, session: yard.snap(session, 2, seed=1),
    lambda yard, session: yard.dispatch.claim(session, ["TL-000003"], "on_truck", "Ravi", "I read its tag"),
    lambda yard, session: yard.dispatch.decide(face_of(yard, session, "accepted").id, "rejected", "Ravi", reason="The wood is different"),
    lambda yard, session: yard.inventory.change(yard.logs[0], "Ravi", yard.inventory.view(yard.logs[0]).version, {"length_m": 3.0}, "It was cut"),
], ids=["another buyer", "another log in a photo", "a log confirmed", "a match refused", "another length"])
def test_only_what_was_shown_can_be_approved(yard, meanwhile):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1)
    shown = yard.dispatch.view(session).version
    meanwhile(yard, session)
    with pytest.raises(Conflict) as refused:
        yard.dispatch.approve(session, "Owner", shown, "Fine")
    assert refused.value.code == "changed_meanwhile" and yard.dispatch.view(session).status == "open"


def test_one_more_photo_of_the_same_logs_does_not_stop_an_approval(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1)
    shown = yard.dispatch.view(session).version
    yard.snap(session, 1, view="close", seed=1)
    yard.dispatch.approve(session, "Owner", shown, "The other logs stayed here")
    assert len(yard.dispatch.manifest(session).lines[0].photo_ids) == 2


def test_approving_does_not_bring_back_a_cancelled_log(yard):
    session = yard.load(zone_id=yard.zone)
    yard.dispatch.claim(session, ["TL-000005"], "expected", "Ravi")
    yard.snap(session, 1)
    yard.inventory.void(yard.logs[4], "Owner", "Registered twice")
    yard.approve(session)
    assert yard.status(yard.logs[4]) == "void"


def test_reopening_voids_the_manifest_and_keeps_it(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1, 2)
    first = yard.approve(session)
    with pytest.raises(Conflict):
        yard.snap(session, 3, seed=7)
    with pytest.raises(YardError):
        yard.dispatch.reopen(session, "Owner", None)
    yard.dispatch.reopen(session, "Owner", "A log was forgotten")
    assert yard.status(yard.logs[0]) == "verified" and yard.dispatch.view(session).manifest is None
    yard.snap(session, 3, seed=7)
    second = yard.approve(session)
    assert first != second and len(yard.dispatch.manifest(session).lines) == 3 and yard.dispatch.manifest(session).revision == 2
    assert len(yard.dispatch.manifest(session, first).lines) == 2  # the old one can still be read


def test_a_manifest_does_not_change_when_the_settings_do(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1)
    yard.approve(session)
    before = yard.dispatch.manifest(session)
    yard.config.measurement.basis = "narrowest"
    assert yard.dispatch.manifest(session) == before


def test_holding_cancelling_and_starting_again(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1)
    yard.dispatch.hold(session, "Owner", "Papers missing")
    assert yard.dispatch.view(session).reason == "Papers missing" and [s.id for s in yard.dispatch.find()] == [session]
    yard.dispatch.resume(session, "Owner")
    with pytest.raises(Conflict) as refused:
        yard.load()
    assert refused.value.code == "truck_busy"
    yard.dispatch.cancel(session, "Owner", "Buyer left")
    assert yard.status(yard.logs[0]) == "available" and yard.dispatch.find() == []
    assert yard.load() != session and yard.dispatch.find(statuses=["cancelled"])[0].id == session


def test_starting_twice_gives_one_loading(yard):
    assert yard.dispatch.start("phone-1", "TN01AB1234", "Ravi") == yard.dispatch.start("phone-1", "TN01AB1234", "Ravi")


def test_taking_stock_of_a_zone(yard):
    south = yard.inventory.add_zone("South", "Ravi")
    stray = yard.add_log(9, zone_id=south)
    scan = yard.dispatch.start_ground_scan("Ravi", zone_id=yard.zone)
    yard._scan(scan, truck_jpg((1, 2, 3, 9), (), 60), "ground")
    yard.dispatch.finish_ground_scan(scan, True, "Ravi", 4)
    view = yard.dispatch.scan(scan)
    assert [log.id for log in view.not_seen] == yard.logs[3:] and [log.id for log in view.not_recorded] == [stray]
    assert yard.status(yard.logs[3]) == "available"  # not being seen changes nothing by itself


def test_the_review_shows_the_evidence(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1)
    review = yard.dispatch.review(face_of(yard, session, "accepted").id)
    best = review.candidates[0]
    assert best.log.code == "TL-000001" and best.points >= review.accept_points and len(best.pairs) >= best.points
    assert (yard.yard.photos.root / best.picture.removeprefix("/yard/files/")).is_file()


def test_reading_goes_on_after_a_restart_and_a_failed_photo_can_be_read_again(yard):
    session = yard.load(zone_id=yard.zone)
    broken = yard.dispatch._find_ends

    def fail(*_):
        raise ValueError("The photo is odd.")

    yard.dispatch._find_ends = fail
    photo = yard.snap(session, 1)
    view = yard.dispatch.view(session).truck_scan.photos[0]
    assert (view.state, view.problem) == ("failed", "The photo is odd.")
    yard.dispatch._find_ends = broken
    yard.dispatch.read_again(photo)
    yard.open()
    yard.work()
    assert yard.standings(session) == {yard.logs[0]: "verified"}


@pytest.mark.parametrize("text", ["", "TN", "---", "X" * 20])
def test_a_plate_must_look_like_one(text):
    with pytest.raises(YardError):
        plate_of(text)


def test_what_is_not_there_is_said(yard):
    session = yard.load()
    for ask in (lambda: yard.dispatch.view(99), lambda: yard.dispatch.scan(99), lambda: yard.dispatch.review(99), lambda: yard.dispatch.claim(session, ["TL-9"], "expected", "Ravi"), lambda: yard.dispatch.manifest(session)):
        with pytest.raises(NotThere):
            ask()


def test_a_log_on_a_truck_cannot_be_changed_behind_its_back(yard):
    session = yard.load(zone_id=yard.zone)
    yard.snap(session, 1)
    with pytest.raises(Conflict):
        yard.inventory.void(yard.logs[0], "Owner", "Mistake")
    yard.approve(session)
    log = yard.inventory.view(yard.logs[0])
    for change in (lambda: yard.inventory.change(log.id, "Ravi", log.version, {"length_m": 2.0}, "Wrong"), lambda: yard.shoot(log.id, "A", end_jpg(1, 30, 28), reason="Wrong"), lambda: yard.inventory.move([log.id], yard.zone, "Ravi")):
        with pytest.raises(Conflict) as refused:
            change()
        assert refused.value.code == "log_gone"
