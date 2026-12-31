"""Recognising a face again, refusing the ones that are not enrolled, and the search among many."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.schemas import TimberIdConfig
from src.yard.closeup import SIDE, closeup, disc
from src.yard.gallery import Enrolled, Gallery
from src.yard.timberid import Candidate, Fingerprint, best_of_each_log, compare, decide, fingerprint, printed_label
from tests.yard_scenes import wood

LIMITS = TimberIdConfig()


def photo_of(seed: int, *, turn: float = 0.0, size: int = 420, slant: float = 1.0, light: float = 1.0, side: int = 600) -> np.ndarray:
    """A picture of wood number ``seed`` on a plain ground, ``size`` pixels across."""
    face = wood(seed, 480)
    warp = cv2.getRotationMatrix2D((240, 240), turn, size / 480)
    warp[:, 2] += side / 2 - 240
    warp[0] = [warp[0, 0] * slant, warp[0, 1] * slant, (warp[0, 2] - side / 2) * slant + side / 2]
    picture = cv2.warpAffine(face, warp, (side, side), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    return np.clip(picture * light + np.random.default_rng(seed + 1).normal(0, 3, picture.shape), 0, 255).astype(np.uint8)


def print_of(seed: int, **how) -> Fingerprint:
    size, side = how.get("size", 420), how.get("side", 600)
    return fingerprint(closeup(photo_of(seed, **how), disc(side / 2, side / 2, size * 0.94)))


def candidate(log: str, points: int, spread: float = 0.5, end: str = "A") -> Candidate:
    return Candidate(log_id=log, end=end, points=points, spread=spread)


@pytest.mark.parametrize("how", [{"turn": 137}, {"size": 130, "side": 200}, {"slant": 0.85, "turn": 20}, {"light": 0.5}, {"size": 520, "turn": -60}])
def test_the_same_face_is_found_again(how):
    result = compare(print_of(1, **how), print_of(1))
    assert result.points >= LIMITS.accept_points and result.spread > LIMITS.min_spread


def test_the_turn_and_the_pairs_are_reported_for_the_review_screen():
    result = compare(print_of(1, turn=90), print_of(1))
    assert abs(abs(result.turn_deg) - 90) < 3 and result.scale == pytest.approx(1, abs=0.05)
    assert len(result.pairs) >= result.points and all(0 <= v <= SIDE for pair in result.pairs for v in pair)


def test_other_faces_are_not_found():
    one = print_of(1)
    assert max(compare(one, print_of(seed)).points for seed in range(2, 14)) < LIMITS.review_points


def test_a_fingerprint_survives_saving():
    one = print_of(3)
    again = Fingerprint.unpack(one.pack())
    assert np.array_equal(again.spots, one.spots) and np.abs(again.points - one.points).max() < 0.04
    assert compare(again, one).points > 100


def test_fingerprints_of_another_version_are_never_compared():
    one = print_of(1)
    assert compare(one, Fingerprint(one.points, one.spots, "sift-360/0")).points == 0


def test_a_printed_tag_does_not_count():
    """Two different logs with the same yellow tag, which would match on the print alone."""
    prints = []
    for seed in (1, 2):
        photo = photo_of(seed)
        cv2.rectangle(photo, (240, 250), (370, 330), (20, 200, 235), -1)
        cv2.putText(photo, "TN 4471", (246, 285), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (10, 10, 10), 2)
        cv2.putText(photo, "88120-5", (246, 318), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (10, 10, 10), 2)
        face = closeup(photo, disc(300, 300, 400))
        assert printed_label(face.picture, face.mask)[180, 185] == 255
        prints.append(fingerprint(face))
    assert compare(*prints).points < LIMITS.review_points
    plain = closeup(photo_of(1), disc(300, 300, 400))
    assert not printed_label(plain.picture, plain.mask).any()


# --- the answer --------------------------------------------------------------------------------------------------


def test_a_clear_match_is_accepted():
    answer = decide([candidate("TL-1", 80), candidate("TL-2", 5)], LIMITS)
    assert (answer.state, answer.log_id, answer.end) == ("accepted", "TL-1", "A")


def test_the_best_match_is_not_accepted_for_being_the_best():
    answer = decide([candidate("TL-1", 9), candidate("TL-2", 2)], LIMITS)
    assert (answer.state, answer.log_id) == ("unknown", None)
    assert answer.candidates[0].log_id == "TL-1"  # still shown to the person who looks


def test_two_logs_that_are_too_alike_are_left_open():
    answer = decide([candidate("TL-1", 60), candidate("TL-2", 40)], LIMITS)
    assert (answer.state, answer.log_id) == ("ambiguous", None)


def test_both_ends_of_one_log_are_not_rivals():
    answer = decide([candidate("TL-1", 60, end="A"), candidate("TL-1", 50, end="B"), candidate("TL-2", 4)], LIMITS)
    assert (answer.state, answer.end) == ("accepted", "A")
    assert [c.log_id for c in best_of_each_log([candidate("TL-1", 60), candidate("TL-1", 50, end="B")])] == ["TL-1"]


def test_weak_evidence_goes_to_a_person():
    assert decide([candidate("TL-1", 18)], LIMITS).state == "review"
    assert decide([candidate("TL-1", 60, spread=0.03)], LIMITS).state == "review"  # all in one spot


def test_a_poor_photo_is_not_called_an_unknown_log():
    assert decide([candidate("TL-1", 3)], LIMITS, readable=False).state == "low_quality"
    assert decide([candidate("TL-1", 3)], LIMITS, spots=40).state == "insufficient"
    assert decide([], LIMITS).state == "unknown"


def test_no_answer_carries_a_percentage():
    for points in (3, 18, 60):
        assert "%" not in decide([candidate("TL-1", points)], LIMITS).reason


# --- the search --------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def enrolled() -> dict[int, Fingerprint]:
    return {seed: print_of(seed) for seed in range(1, 41)}


def test_the_right_face_is_found_among_many(enrolled):
    gallery = Gallery(enrolled.__getitem__)
    gallery.replace((Enrolled(seed, f"TL-{seed}", "A"), print_) for seed, print_ in enrolled.items())
    assert len(gallery) == 40
    for seed in (3, 17, 38):
        found = gallery.search(print_of(seed, turn=50, size=200, side=300), 5)
        assert found[0].candidate.log_id == f"TL-{seed}" and len(found) <= 10
        assert decide([f.candidate for f in found], LIMITS).log_id == f"TL-{seed}"
    stranger = decide([f.candidate for f in gallery.search(print_of(99), 5)], LIMITS)
    assert stranger.state == "unknown"


def test_a_log_can_be_left_out_removed_and_added_once(enrolled):
    gallery = Gallery(enrolled.__getitem__)
    gallery.replace((Enrolled(seed, f"TL-{seed}", "A"), print_) for seed, print_ in enrolled.items())
    look = print_of(7, turn=30)
    assert all(f.candidate.log_id != "TL-7" for f in gallery.search(look, 5, leave_out={"TL-7"}))
    gallery.remove({7})
    assert len(gallery) == 39 and gallery.search(look)[0].candidate.points < LIMITS.review_points
    for _ in range(2):
        gallery.add(Enrolled(7, "TL-7", "A"), enrolled[7])
    assert len(gallery) == 40 and gallery.search(look)[0].candidate.log_id == "TL-7"


def test_an_empty_gallery_and_an_empty_face_are_no_error(enrolled):
    nothing = Fingerprint(np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8))
    gallery = Gallery(enrolled.__getitem__)
    assert gallery.search(print_of(1)) == []
    gallery.add(Enrolled(1, "TL-1", "A"), enrolled[1])
    gallery.add(Enrolled(2, "TL-2", "A"), nothing)
    assert len(gallery) == 1 and gallery.search(nothing)[0].candidate.points == 0
