"""What may be concluded about a truck, and what may not."""

from __future__ import annotations

from src.yard.ends import counted_behind, drop_doubles
from src.yard.reconcile import Claim, Evidence, FaceSeen, GroundScan, LogFacts, Result, reconcile

LOGS = {number: LogFacts(code=f"TL-{number}", cft=10.0) for number in range(1, 11)}


def seen(*log_ids: int, start: int = 100) -> list[FaceSeen]:
    return [FaceSeen(face_id=start + place, state="accepted", log_id=log_id) for place, log_id in enumerate(log_ids)]


def weigh(**evidence) -> Result:
    return reconcile(Evidence(**{"logs": LOGS, "zone": "North", "before": {1, 2, 3, 4, 5}, **evidence}))


def standings(result: Result) -> dict[int, str]:
    return {line.log_id: line.standing for line in result.lines}


def kinds(result: Result) -> dict[int, str]:
    return {line.log_id: line.kind for line in result.lines}


def problems(result: Result) -> set[str]:
    return {problem.code for problem in result.problems}


FULL_SCAN = GroundScan(seen={4, 5}, counted=2, complete=True)


def test_seen_logs_are_verified_and_hidden_ones_only_inferred():
    result = weigh(faces=seen(1, 2), after=FULL_SCAN)
    assert standings(result) == {1: "verified", 2: "verified", 3: "inferred"}
    assert (result.totals.confirmed_cft, result.totals.provisional_cft) == (20.0, 10.0)
    assert "inferred" in problems(result)  # the supervisor is told, every time


def test_the_mark_changes_with_what_is_released_and_with_nothing_else():
    result = weigh(faces=seen(1, 2), after=FULL_SCAN)
    assert result.mark() == weigh(faces=seen(1, 2) + seen(2, start=200), after=FULL_SCAN).mark()  # one more photo of the same log
    others = [weigh(faces=seen(1), after=FULL_SCAN), weigh(faces=seen(1, 2)), weigh(faces=seen(1, 2), after=FULL_SCAN, counts={"video": 9}),
              weigh(faces=seen(1, 2), after=FULL_SCAN, logs=LOGS | {1: LogFacts(code="TL-1", cft=9.5)}), weigh(faces=seen(1), after=FULL_SCAN, claims={2: Claim(claim="on_truck", reason="Its tag", by="Ravi")})]
    assert len({result.mark()} | {other.mark() for other in others}) == 6


def test_nothing_is_inferred_without_a_scan_of_the_ground():
    result = weigh(faces=seen(1, 2))
    assert standings(result) == {1: "verified", 2: "verified"} and "no_ground_scan" in problems(result)


def test_an_incomplete_scan_proves_nothing():
    result = weigh(faces=seen(1), after=GroundScan(seen={4, 5}, counted=2, complete=False))
    assert standings(result) == {1: "verified", 2: "unresolved", 3: "unresolved"}
    assert kinds(result)[2] == "insufficient" and "ground_scan_incomplete" in problems(result)


def test_a_log_that_could_not_be_read_on_the_ground_is_no_proof_that_another_left():
    result = weigh(faces=seen(1), after=GroundScan(seen={4, 5}, unread=1, counted=3, complete=True))
    assert standings(result)[2] == standings(result)[3] == "unresolved" and result.totals.provisional_cft == 0
    assert any("may be any log that is missing" in why for why in result.lines[1].why)


def test_logs_the_photos_of_the_ground_missed_stop_the_inference():
    result = weigh(faces=seen(1), after=GroundScan(seen={4, 5}, counted=3, complete=True))
    assert standings(result) == {1: "verified", 2: "unresolved", 3: "unresolved"} and "ground_count" in problems(result)
    assert "counted 3 logs" in " ".join(result.lines[1].why) and "photos show 2" in " ".join(result.lines[1].why)
    # Without a count nobody can tell whether the photos show everything, and a count below what is seen is no count.
    for counted in (None, 1):
        assert standings(weigh(faces=seen(1), after=GroundScan(seen={4, 5}, counted=counted, complete=True)))[2] == "unresolved"


def test_a_log_in_the_background_does_not_stand_in_for_one_that_was_missed():
    """3 lies there but was missed. Log 9 of another zone is in the photo, so the numbers alone would agree."""
    result = weigh(faces=seen(1, 2), after=GroundScan(seen={4, 5, 9}, counted=3, complete=True))
    assert standings(result)[3] == "unresolved" and "photos show 2, and 1 not recorded there" in " ".join(result.lines[2].why)
    assert standings(weigh(faces=seen(1, 2), after=GroundScan(seen={4, 5, 9}, counted=2, complete=True)))[3] == "inferred"


def test_photos_from_before_the_loading_do_not_show_what_it_left():
    result = weigh(faces=seen(1), after=GroundScan(seen={4, 5}, counted=2, old_photos=1, complete=True))
    assert standings(result)[2] == "unresolved" and "ground_photo_old" in problems(result)


def test_an_inferred_log_says_when_it_was_last_known_to_be_there():
    result = weigh(faces=seen(1), after=FULL_SCAN, last_known={2: "2026-12-01"})
    assert "known to lie in North on 2026-12-01" in result.lines[1].why[0] and "2026" not in result.lines[2].why[0]


def test_a_log_that_an_earlier_truck_may_have_taken_is_not_given_to_the_last_one():
    result = weigh(faces=seen(1), after=FULL_SCAN, rivals={2: ["TN01AB9999 (2026-12-10)"]})
    assert standings(result) == {1: "verified", 2: "unresolved", 3: "inferred"} and "zone_shared" in problems(result)
    assert "TN01AB9999 (2026-12-10) was loaded after it was last known to lie in North" in " ".join(result.lines[1].why)
    # Another truck there is no question as long as no log is missing.
    assert "zone_shared" not in problems(weigh(faces=seen(1, 2, 3), after=FULL_SCAN, rivals={4: ["TN01AB9999 (2026-12-10)"]}))


def test_a_log_seen_on_the_ground_later_is_not_on_the_truck():
    result = weigh(faces=seen(1), after=FULL_SCAN, seen_later={1: "South on 2026-12-30", 2: "North on 2026-12-30"})
    assert kinds(result) == {1: "conflict", 3: "inferred"} and "seen lying in South on 2026-12-30" in " ".join(result.lines[0].why)


def test_a_log_known_to_be_on_the_other_truck_is_left_out():
    result = weigh(faces=seen(1), after=FULL_SCAN, elsewhere={2: "TN01AB9999"})
    assert standings(result) == {1: "verified", 3: "inferred"}


def test_arrivals_and_transfers_are_taken_into_account():
    result = weigh(faces=seen(1), arrived={6}, taken_away={2}, after=FULL_SCAN)
    assert standings(result) == {1: "verified", 3: "inferred", 6: "inferred"}  # 2 went to another zone, 6 came in and left


def test_it_is_identities_that_are_compared_not_numbers():
    """Three left and three are on the truck. But they are not the same three."""
    result = weigh(faces=seen(1, 2, 8), after=FULL_SCAN)
    assert kinds(result) == {1: "verified", 2: "verified", 8: "unexpected", 3: "inferred"}
    assert "unexpected" in problems(result)


def test_a_substituted_log_shows_even_when_the_count_is_right():
    claims = {number: Claim(claim="expected") for number in (1, 2, 3)}
    faces = [*seen(1, 2), FaceSeen(face_id=150, state="unknown")]
    result = weigh(faces=faces, claims=claims, after=GroundScan(seen={3, 4, 5}, counted=3, complete=True), counts={"rear photo": 3})
    assert kinds(result)[3] == "missing" and [face.kind for face in result.open_faces] == ["unknown"]
    assert {"missing", "faces_unknown", "count_higher"} <= problems(result)


def test_equal_counts_are_never_called_proof():
    result = weigh(faces=seen(1, 2), before={1, 2}, after=GroundScan(counted=0, complete=True), counts={"rear photo": 2, "video": 2})
    assert problems(result) == set() and all("count" not in why for line in result.lines for why in line.why)


def test_on_the_truck_and_on_the_ground_is_a_contradiction():
    result = weigh(faces=seen(1, 4), after=FULL_SCAN)
    assert kinds(result)[4] == "conflict" and standings(result)[4] == "unresolved" and result.totals.confirmed_cft == 10.0


def test_a_log_on_two_trucks_counts_for_neither():
    result = weigh(faces=seen(1, 2), elsewhere={2: "TN01AB9999"})
    assert kinds(result) == {1: "verified", 2: "conflict"} and "conflict" in problems(result)


def test_a_log_seen_on_several_photos_and_at_both_ends_counts_once():
    result = weigh(faces=[*seen(1, 2), *seen(1, 1, start=200)])
    assert result.totals.verified_logs == 2 and result.totals.confirmed_cft == 20.0 and result.totals.repeat_sightings == 2
    assert result.lines[0].faces == [100, 200, 201]


def test_an_unknown_log_on_two_photos_counts_once():
    faces = [FaceSeen(face_id=1, state="low_quality"), FaceSeen(face_id=2, state="unknown", same_as=1), FaceSeen(face_id=3, state="unknown")]
    result = weigh(faces=faces)
    assert [(face.face_id, face.kind, face.also) for face in result.open_faces] == [(2, "unknown", [1]), (3, "unknown", [])]


def test_a_person_can_confirm_and_deny_with_a_reason():
    claims = {2: Claim(claim="on_truck", reason="Tag A-17 read", by="Mani"), 3: Claim(claim="not_on_truck", reason="Taken off again", by="Mani")}
    result = weigh(faces=seen(1), claims=claims, after=FULL_SCAN)
    assert standings(result) == {1: "verified", 2: "confirmed"}  # 3 is gone from the ground but not on this truck
    assert "Tag A-17 read" in result.lines[1].why[0] and result.totals.confirmed_cft == 20.0


def test_a_person_and_a_photo_that_disagree_are_not_settled_silently():
    claims = {1: Claim(claim="not_on_truck", reason="I did not see it", by="Mani")}
    assert kinds(weigh(faces=seen(1), claims=claims))[1] == "conflict"


def test_seen_loading_is_no_proof_of_being_on_the_truck():
    claims = {8: Claim(claim="loading_seen", by="Mani")}
    result = weigh(faces=seen(1), claims=claims)
    assert kinds(result)[8] == "insufficient" and result.totals.confirmed_logs == 0


def test_an_unfinished_log_on_the_truck_has_no_volume_and_stays_open():
    result = reconcile(Evidence(logs={1: LogFacts(code="TL-1")}, faces=seen(1)))
    assert kinds(result) == {1: "conflict"} and result.totals.confirmed_cft == 0


def test_a_truck_that_loaded_from_anywhere_has_no_inferences():
    result = weigh(faces=seen(1, 9), zone=None, before=set(), after=None)
    assert kinds(result) == {1: "verified", 9: "verified"} and "no_zone" in problems(result)


def test_no_evidence_at_all_is_said():
    result = weigh()
    assert result.lines == [] and "no_truck_photos" in problems(result)


def test_counts_are_compared_but_do_not_change_the_result():
    result = weigh(faces=seen(1, 2), counts={"video": 5, "rear photo": 1})
    assert result.totals.verified_logs == 2 and "count_higher" in problems(result) and "count_lower" not in problems(result)


def test_two_rings_on_one_log_are_one():
    assert drop_doubles([(100, 100, 80), (106, 102, 60), (220, 100, 70)]) == [(100, 100, 80), (220, 100, 70)]
    assert counted_behind([("rear", 40), ("rear", 44), ("side", 90), ("rear", None)]) == 44 and counted_behind([("front", 9)]) is None


def test_a_log_named_by_a_person_is_confirmed_not_recognised():
    named = FaceSeen(face_id=200, state="accepted", log_id=2, said_by="Mani", said_why="Number painted on it")
    result = weigh(faces=[*seen(1), named])
    assert standings(result) == {1: "verified", 2: "confirmed"} and result.lines[1].why == ["Mani named it in a photo: Number painted on it"]
    assert result.totals.verified_logs == 1 and result.totals.confirmed_logs == 1
    assert standings(weigh(faces=[*seen(2), named])) == {2: "verified"}  # seen again in another photo, this time by its wood
    assert kinds(weigh(faces=[named], before={1, 3})) == {2: "unexpected"}
