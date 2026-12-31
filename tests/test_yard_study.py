"""The field study: what a tape says, later photos, and the folder that is scored."""

from __future__ import annotations

import pytest

from src.yard.errors import Conflict, YardError
from src.yard.evaluation import Dataset
from src.yard.study import Conditions, Truth
from tests.yard_kit import Kit, end_jpg, new_key, own_five_logs


@pytest.fixture
def kit(tmp_path) -> Kit:
    return own_five_logs(tmp_path)


def add(kit: Kit, jpg: bytes, log_id=None, end="A", key=None, **conditions) -> int:
    return kit.yard.study.add_photo(kit.keep(jpg), key or new_key("study"), "Ravi", end=end, conditions=Conditions(**conditions), log_id=log_id)


def test_the_tape_is_kept_beside_the_log_and_does_not_change_it(kit):
    study, log_id = kit.yard.study, kit.logs[0]
    before = kit.inventory.view(log_id)
    study.save_truth(log_id, Truth(girth_a_cm=121.5, girth_b_cm=118, length_m=3.79, note="  two   tapes "), "Mani")
    after = kit.inventory.view(log_id)
    assert (after.cft, after.version, after.length_m) == (before.cft, before.version, before.length_m)
    view = study.view(log_id)
    assert view.measured == 1 and view.items[0].truth == Truth(girth_a_cm=121.5, girth_b_cm=118, length_m=3.79, note="two tapes")
    study.save_truth(log_id, Truth(girth_a_cm=122), "Mani")
    view = study.view()
    assert view.measured == 0, "one end alone is not a measured log"
    assert view.items[0].truth.girth_b_cm is None


def test_a_log_that_is_not_registered_has_no_tape_measurement(kit):
    log_id = kit.inventory.start(new_key("log"), "Ravi")
    with pytest.raises(Conflict):
        kit.yard.study.save_truth(log_id, Truth(girth_a_cm=100), "Mani")


def test_later_photos_of_known_and_of_unregistered_logs(kit):
    study, log_id = kit.yard.study, kit.logs[0]
    one = add(kit, end_jpg(1, light=0.7), log_id, light="shade", distance_m=3, key="study-key-1")
    assert add(kit, end_jpg(1, light=0.7), log_id, light="shade", distance_m=3, key="study-key-1") == one, "sending it again changes nothing"
    add(kit, end_jpg(77), None, stranger="X1", state="wet")
    view = study.view()
    assert (view.again, view.strangers, view.photos) == (1, 1, 2)
    assert {item.name: item.log_id for item in view.items} == {kit.code(log_id): log_id, "X1": None}
    assert study.view(log_id).items[0].photos[0].conditions.light == "shade"


def test_a_photo_needs_one_owner(kit):
    with pytest.raises(YardError) as nobody:
        add(kit, end_jpg(1, light=0.7))
    with pytest.raises(YardError) as both:
        add(kit, end_jpg(1, light=0.7), kit.logs[0], stranger="X1")
    assert nobody.value.code == both.value.code == "log_needed"


def test_the_photo_a_log_was_registered_with_proves_nothing(kit):
    with pytest.raises(Conflict) as again:
        add(kit, end_jpg(1, 40.0, 36.0), kit.logs[0])
    assert again.value.code == "photo_used"


def test_a_photo_filed_under_the_wrong_log_can_be_taken_out(kit):
    study = kit.yard.study
    made = add(kit, end_jpg(2, light=0.7), kit.logs[0])
    with pytest.raises(YardError) as silent:
        study.remove_photo(made, "Ravi", "")
    assert silent.value.code == "reason_needed"
    study.remove_photo(made, "Ravi", "this is the second log")
    assert study.view().photos == 0


def test_the_exported_folder_can_be_scored(kit, tmp_path):
    study = kit.yard.study
    study.save_truth(kit.logs[0], Truth(girth_a_cm=120, girth_b_cm=114, length_m=3.8), "Mani")
    add(kit, end_jpg(1, light=0.7), kit.logs[0], light="shade", distance_m=2, tap=(480, 480))
    add(kit, end_jpg(77), None, stranger="X1")
    folder = tmp_path / "out"
    assert study.export(folder) == {"logs": 1, "photos": 4}
    data = Dataset.load(folder)
    code = kit.code(kit.logs[0])
    assert data.enrolled == {code}, "the stranger has no reference photo, so it counts as unknown"
    truth = data.logs[code]
    assert (truth.girth_a_cm, truth.girth_b_cm, truth.length_m, truth.app_length_m) == (120, 114, 3.8, 3.8)
    assert truth.app_a_cm == pytest.approx(kit.inventory.view(kit.logs[0]).ends["A"].accepted.size.tape_cm, abs=0.001)
    assert truth.minutes is not None and truth.minutes < 5
    query = next(shot for shot in data.of("query") if shot.log == code)
    assert (query.light, query.distance_m, query.x) == ("shade", 2, 480)
    assert {shot.end for shot in data.of("reference")} == {"A", "B"}
    assert all((folder / shot.file).is_file() for shot in data.shots)
    with pytest.raises(YardError):
        study.export(folder)


def test_an_outline_drawn_by_hand_goes_into_the_folder(kit, tmp_path):
    import numpy as np

    log_id = kit.inventory.start(new_key("log"), "Ravi")
    kit.shoot(log_id, "A", end_jpg(30))
    kit.shoot(log_id, "B", end_jpg(530))
    turn = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    drawn = [(480 + 150 * np.cos(a), 480 + 135 * np.sin(a)) for a in turn]
    kit.inventory.outline_again(log_id, "A", new_key("outline"), "Ravi", drawn=drawn, reason="the found line was wrong")
    kit.work()
    kit.inventory.register(log_id, "Ravi", length_m=3.0)
    kit.yard.study.save_truth(log_id, Truth(girth_a_cm=120, girth_b_cm=114), "Mani")
    kit.yard.study.export(tmp_path / "out")
    shot = next(s for s in Dataset.load(tmp_path / "out").of("reference") if s.end == "A")
    assert np.allclose(shot.outline(), drawn, atol=0.06)
