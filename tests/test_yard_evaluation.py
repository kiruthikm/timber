"""The scoring of a field study: that it counts right, and above all that it does not hide what went wrong."""

from __future__ import annotations

from functools import partial
import json
import math
from pathlib import Path

import pytest

from src.schemas import load_settings
from src.yard.dispatch import Dispatch
from src.yard.errors import YardError
from src.yard.evaluation import Dataset, evaluate, is_tuning, share
from src.yard.study import LOG_COLUMNS, PHOTO_COLUMNS, TRUCK_COLUMNS, write_table
from tests.yard_kit import end_jpg, find_patches, truck_jpg
from tests.yard_scenes import ColourSam

CONFIG = load_settings(Path(__file__).resolve().parent.parent / "config" / "settings.yaml")
FACE_PX = 285.0  # how wide a face of 40 x 36 cm is in the small test photos


def shot(folder: Path, jpg: bytes, log: str, end: str = "A", role: str = "reference", ring: bool = True, **more) -> dict:
    """Write a photo and return its row. With ``ring`` the place of the face is given, so no model is needed."""
    name = f"photos/{log}-{end}-{role}-{len(list((folder / 'photos').iterdir()))}.jpg"
    (folder / name).write_bytes(jpg)
    return {"file": name, "log": log, "end": end, "role": role, **({"x": 480, "y": 480, "diameter_px": FACE_PX} if ring else {}), **more}


@pytest.fixture
def folder(tmp_path) -> Path:
    (tmp_path / "set" / "photos").mkdir(parents=True)
    return tmp_path / "set"


def save(folder: Path, shots: list[dict], logs: list[dict] = (), trucks: list[dict] = ()) -> Path:
    for name, columns, rows in (("photos.csv", PHOTO_COLUMNS, shots), ("logs.csv", LOG_COLUMNS, logs), ("trucks.csv", TRUCK_COLUMNS, trucks)):
        write_table(folder / name, columns, [[row.get(column) for column in columns] for row in rows])
    return folder


def score(folder: Path, *parts: str) -> dict:
    return evaluate(folder, CONFIG, ColourSam, folder / "report", parts=parts)


def test_a_share_comes_with_how_sure_it_is():
    assert share(20, 20) == {"count": 20, "of": 20, "pct": 100.0, "low": 83.9, "high": 100.0}
    assert share(0, 20)["high"] == pytest.approx(16.1)
    assert share(50, 100)["low"] == pytest.approx(40.4, abs=0.1)
    assert share(0, 0)["pct"] is None


def test_a_log_is_always_on_the_same_side_of_the_split():
    names = [f"TL-{number:06d}" for number in range(2000)]
    tuning = {name for name in names if is_tuning(name)}
    assert 0.27 < len(tuning) / 2000 < 0.33
    assert tuning == {name for name in names if is_tuning(name)}


@pytest.mark.parametrize("rows, problem", [
    ([], "no photos.csv"),
    ([{"file": "photos/none.jpg", "log": "a", "end": "A", "role": "query"}], "not in the folder"),
    ([{"file": "photos/x.jpg", "log": "a", "end": "C", "role": "query"}], "line 2, column end"),
    ([{"file": "photos/x.jpg", "log": "a", "end": "A", "role": "query", "x": "left"}], "line 2, column x"),
])
def test_a_table_with_mistakes_says_where(folder, rows, problem):
    (folder / "photos" / "x.jpg").write_bytes(b"x")
    save(folder, rows)
    with pytest.raises(YardError) as wrong:
        Dataset.load(folder)
    assert problem in wrong.value.message


def test_an_unknown_column_is_not_ignored(folder):
    save(folder, [shot(folder, end_jpg(1), "a")])
    table = folder / "photos.csv"
    table.write_text(table.read_text(encoding="utf-8-sig").replace("diameter_px", "diameter"), encoding="utf-8")
    with pytest.raises(YardError) as wrong:
        Dataset.load(folder)
    assert "diameter" in wrong.value.message


def test_right_wrong_and_unknown_logs_are_counted_apart(folder):
    shots = []
    for face in range(1, 7):
        shots += [shot(folder, end_jpg(face), f"log-{face}", taken_at="2026-12-01T09:00:00"), shot(folder, end_jpg(face + 500), f"log-{face}", "B")]
        shots.append(shot(folder, end_jpg(face, light=0.6, roll=30), f"log-{face}", role="query", light="shade", distance_m=2.5, taken_at="2026-12-08T10:00:00"))
    shots.append(shot(folder, end_jpg(80), "stranger", role="query"))
    # Somebody filed the photo of log 2 under log 1. The app is right and the label is wrong: scoring must show it.
    shots.append(shot(folder, end_jpg(2, light=0.8), "log-1", role="query", note="wrong label"))
    report = score(save(folder, shots), "timberid", "altered")
    everything = report["timberid"]["all"]
    assert everything["faces"] == 7 and everything["strangers"] == 1
    assert everything["accepted_right"]["count"] == 6 and everything["accepted_wrong"]["count"] == 1
    assert everything["strangers_accepted"]["count"] == 0
    assert report["timberid"]["failure_count"] == 1
    failure = report["timberid"]["failures"][0]
    assert (failure["answer"], failure["log"], failure["nearest_other"]) == ("wrong", "log-1", "log-2")
    assert (folder / "report" / "failures" / failure["picture"]).is_file()
    assert report["timberid"]["hours_apart"]["median"] == pytest.approx(7 * 24 + 1) and not report["timberid"]["easy"]
    assert report["timberid"]["by_condition"]["light"]["shade"]["accepted_right"]["count"] == 6
    tuned, tested = report["timberid"]["tuning"]["faces"], report["timberid"]["test"]["faces"] + report["timberid"]["test"]["strangers"]
    assert tuned + tested == 8, "every photo is on one side of the split"
    rows = report["altered"]["rows"]
    assert rows["as taken"]["accepted_right"]["count"] == 6 and rows["blurred by 2% of its width"]["accepted_right"]["count"] < 6
    text = (folder / "report" / "report.md").read_text(encoding="utf-8")
    assert "**Wrong log**" in text and "log-1" in text and "95% range" in text


def test_photos_taken_minutes_apart_are_called_an_easy_case(folder):
    shots = [shot(folder, end_jpg(1), "a", taken_at="2026-12-01T09:00:00"), shot(folder, end_jpg(1, light=0.8), "a", role="query", taken_at="2026-12-01T09:01:00")]
    report = score(save(folder, shots), "timberid")
    assert report["timberid"]["easy"]
    text = (folder / "report" / "report.md").read_text(encoding="utf-8")
    assert "easy case" in text and "Only" in text


def test_sizes_are_compared_with_the_tape_end_by_end(folder):
    shots, logs = [], []
    for face, width in ((1, 40.0), (2, 44.0), (3, 36.0)):
        name, height = f"log-{face}", width - 4
        a, b = width / 2, height / 2
        girth = math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))  # Ramanujan, for an ellipse
        shots += [shot(folder, end_jpg(face, width, height), name, ring=False), shot(folder, end_jpg(face + 500, width, height), name, "B", ring=False)]
        logs.append({"log": name, "girth_a_cm": girth, "girth_b_cm": girth + (30 if face == 3 else 0), "length_m": 3.8, "app_a_cm": girth / math.pi, "app_b_cm": girth / math.pi, "app_length_m": 3.8 if face < 3 else 3.6,
                     "app_cft": 40.0, "minutes": face})
    shots.append(shot(folder, end_jpg(9, marker=False), "log-9", ring=False))
    logs.append({"log": "log-9", "girth_a_cm": 120})
    m = score(save(folder, shots, logs), "measurement")["measurement"]
    assert m["photos"] == 7 and m["accepted"]["count"] == 6 and m["refused_because"] == {"marker_missing": 1}
    assert m["diameter_cm"]["median"] < 0.4 and m["within_1_cm"]["count"] == 5
    assert m["worst"][0]["log"] == "log-3" and m["worst"][0]["off_cm"] == pytest.approx(-30 / math.pi, abs=0.5), "a large error is shown, not averaged away"
    assert m["length_m"]["max"] == pytest.approx(0.2) and m["minutes_per_log"] == 2
    assert m["cft_per_log"]["n"] == 3 and m["cft_total"]["app"] == 120


def test_without_a_tape_nothing_is_claimed(folder):
    save(folder, [shot(folder, end_jpg(1), "a", ring=False)])
    report = score(folder, "measurement", "trucks", "sides")
    assert report["trucks"] is None and report["sides"] is None
    assert "nothing is known about the accuracy" in (folder / "report" / "report.md").read_text(encoding="utf-8")


def test_a_truck_is_replayed_through_the_app(folder, monkeypatch):
    monkeypatch.setattr("src.yard.app.Dispatch", partial(Dispatch, finder=find_patches))
    shots, logs = [], []
    for face in (1, 2, 3, 4):
        shots += [shot(folder, end_jpg(face), f"log-{face}", ring=False), shot(folder, end_jpg(face + 500, 38, 34), f"log-{face}", "B", ring=False)]
        logs.append({"log": f"log-{face}", "girth_a_cm": 120, "girth_b_cm": 113, "length_m": 3.8})
    seen, left = shot(folder, truck_jpg((1, 2, 90)), "log-1", role="query", ring=False, place="truck", group="T1"), shot(folder, truck_jpg((4,), seed=9), "log-4", role="query", ring=False, place="left", group="T1")
    trucks = [{"truck": "T1", "log": f"log-{face}", "loaded": "yes" if face < 4 else "no"} for face in (1, 2, 3, 4)] + [{"truck": "T1", "log": "never-registered", "loaded": "yes"}]
    result = score(save(folder, [*shots, seen, left], logs, trucks), "trucks")["trucks"]
    truck = result["trucks"][0]
    assert result["not_registered"] == []
    assert (truck["loaded"], truck["not_registered_on_purpose"], truck["faces_found"]) == (4, 1, 3)
    assert (truck["verified_right"], truck["verified_wrong"], truck["inferred_right"], truck["inferred_wrong"], truck["missed"]) == (2, 0, 1, 0, 0)
    assert truck["open_faces"] == 1, "the log that was never registered is seen, and belongs to nobody"
    assert truck["confirmed_cft"] + truck["provisional_cft"] == pytest.approx(truck["true_cft"], abs=0.02)
    # The same truck, but the truth says that log 2 stayed behind: the app's mistake must show.
    trucks[1]["loaded"] = "no"
    wrong = score(save(folder, [*shots, seen, left], logs, trucks), "trucks")["trucks"]["trucks"][0]
    assert wrong["verified_wrong"] == 1 and wrong["wrong_logs"] == ["log-2"]


def test_the_report_is_also_there_for_programs(folder):
    save(folder, [shot(folder, end_jpg(1), "a"), shot(folder, end_jpg(1, light=0.8), "a", role="query")])
    report = score(folder, "timberid")
    assert json.loads((folder / "report" / "report.json").read_text(encoding="utf-8"))["timberid"]["all"] == report["timberid"]["all"]
