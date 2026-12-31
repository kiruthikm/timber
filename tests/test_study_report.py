"""Verification tests for scripts/study_report.py (scoring the system against a tape-measure study)."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

from src.loads import LoadStore, SetPhoto
from src.schemas import AppConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location("study_report", PROJECT_ROOT / "scripts" / "study_report.py")
sr = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
sys.modules["study_report"] = sr
_spec.loader.exec_module(sr)


def _cfg() -> AppConfig:
    return AppConfig()


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _draft(outputs: Path, session: str, count: int) -> None:
    _write(outputs / "reports" / f"{session}_rear_report.json", {"session_id": session, "total_count": count, "logs": []})


def _checked(outputs: Path, session: str, diameters_px: list[float], cm_per_px: float | None = 0.25,
             scale_source: str | None = "reference_board") -> None:
    marks = [{"x": 10.0 + 50 * i, "y": 10.0, "diameter_px": d, "location": "stack", "source": "detected"} for i, d in enumerate(diameters_px)]
    _write(
        outputs / "corrections" / f"{session}.json",
        {"session_id": session, "total": len(marks), "marks": marks, "cm_per_px": cm_per_px, "log_length_m": 3.8,
         "scale_source": scale_source},
    )


def _load(store: LoadStore, plate: str, cameras: list[int | None], photos: list[tuple[str, int] | None], scope: str = "cumulative") -> str:
    load = store.create(plate, photo_scope=scope)
    for index, (camera, photo) in enumerate(zip(cameras, photos), start=1):
        store.add_set(load.load_id)
        if camera is not None:
            store.set_video(load.load_id, index, camera)
        if photo is not None:
            store.set_photo(load.load_id, index, SetPhoto(session_id=photo[0], count=photo[1], checked=True))
    return load.load_id


def _truth(path: Path, text: str) -> sr.Truth:
    path.write_text("load_id,set,true_logs,tape_cft,note\n" + text, encoding="utf-8")
    return sr.read_truth_csv(path)


def _cft(diameters_cm: list[float], length_m: float = 3.8) -> float:
    return sum((math.pi * d / 100.0 / 4.0) ** 2 * length_m * 35.3146667 for d in diameters_cm)


def test_the_hand_tally_file_is_read_with_sets_and_whole_loads(tmp_path: Path) -> None:
    truth = _truth(tmp_path / "t.csv", "L1,1,24,,by hand\nL1,2,23,,\nL1,,47,1210.5,finished\n\nL2,,,900,tape only\n")

    assert truth.sets == {("L1", 1): 24, ("L1", 2): 23}
    assert truth.tape_cft == {"L1": 1210.5, "L2": 900.0} and truth.total_logs == {"L1": 47}
    assert truth.load_ids() == ["L1", "L2"]


@pytest.mark.parametrize(
    "rows, message",
    [
        ("L1,1,,,\n", "needs true_logs"),
        ("L1,1,20,1000,\n", "tape_cft belongs on the whole-load row"),
        ("L1,1,20,,\nL1,1,21,,\n", "listed twice"),
        ("L1,0,20,,\n", "start at 1"),
        ("L1,,-3,,\n", "cannot be negative"),
        ("L1,,,-5,\n", "must be positive"),
        ("L1,,,,\n", "needs true_logs or tape_cft"),
        (",1,20,,\n", "load_id is empty"),
        ("L1,x,20,,\n", "invalid literal"),
    ],
)
def test_a_bad_tally_row_is_rejected_with_its_line_number(tmp_path: Path, rows: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _truth(tmp_path / "t.csv", rows)


def test_a_tally_file_missing_a_column_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "t.csv"
    path.write_text("load_id,set\nL1,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="needs the columns"):
        sr.read_truth_csv(path)


def test_error_stats_give_bias_typical_miss_and_the_share_within_tolerance() -> None:
    stats = sr.error_stats([(10, 10), (22, 20), (28, 30), (50, 50)], tolerance_logs=1, tolerance_pct=5.0)

    assert stats["n"] == 4 and stats["exact"] == 2
    assert stats["mean_error"] == 0.0 and stats["mean_abs_error"] == 1.0
    assert stats["bias_pct"] == 0.0
    # 22 vs 20 is 2 off, more than max(1, 5% of 20 = 1); 28 vs 30 is 2 off, within max(1, 5% of 30 = 1.5 -> 2).
    assert stats["within_tolerance"] == 3
    assert stats["worst"] == 2
    assert sr.error_stats([], 1, 5.0) == {"n": 0}


def test_whole_study_scores_counts_cross_check_and_cft(tmp_path: Path) -> None:
    outputs = tmp_path / "out"
    store = load_store(outputs)

    # Load A: three sets, camera slightly off in set 3; photo drafts miss a log that the person adds in set 2.
    a = _load(store, "A", [10, 12, 9], [("a1", 10), ("a2", 22), ("a3", 30)])
    for session, draft, sizes in (("a1", 10, [40.0] * 10), ("a2", 21, [40.0] * 22), ("a3", 30, [40.0] * 30)):
        _draft(outputs, session, draft)
        _checked(outputs, session, [d / 0.25 for d in sizes])
    # Load B: the photo missed 5 logs and the camera was right: flagged, camera right.
    b = _load(store, "B", [20], [("b1", 15)])
    _draft(outputs, "b1", 15)
    _checked(outputs, "b1", [160.0] * 15)
    # Load C: camera and photo both undercount by 6: they agree, so the check cannot see it.
    c = _load(store, "C", [14], [("c1", 14)])
    _draft(outputs, "c1", 14)
    _checked(outputs, "c1", [160.0] * 14)

    tapes = {a: _cft([40.0] * 30) * 1.05, b: _cft([40.0] * 20) * 1.05, c: _cft([40.0] * 20) * 0.95}
    truth = _truth(
        tmp_path / "t.csv",
        f"{a},1,10,,\n{a},2,12,,\n{a},3,8,,\n{a},,30,{tapes[a]},\n"
        f"{b},1,20,,\n{b},,20,{tapes[b]},\n{c},1,20,,\n{c},,20,{tapes[c]},\n",
    )

    result = sr.evaluate(store, truth, outputs, _cfg())

    assert result["loads_in_truth"] == 3 and result["loads_missing"] == []
    camera = result["camera_vs_tally"]
    assert camera["n"] == 5 and camera["exact"] == 3  # set 3 of A is +1, C is -6
    assert camera["worst"] == -6
    draft = result["photo_draft_vs_tally"]  # against the hand tally of everything on the truck so far
    assert draft["n"] == 5 and draft["exact"] == 2 and draft["worst"] == -6  # a2 21 vs 22, b1 15 vs 20, c1 14 vs 20
    assert draft["mean_error"] == pytest.approx((0 - 1 + 0 + -5 + -6) / 5)
    checked = result["photo_checked_vs_tally"]
    assert checked["exact"] == 3  # b1 and c1 stay wrong; the person fixed a2
    assert result["photos_changed_by_check"] == {"changed": 1, "of": 5}
    assert result["final_total_vs_tally"]["n"] == 3
    # New logs per set: set 1 is the first photo of A, B and C; the rest are by subtraction (no matches stored).
    assert result["new_logs_vs_tally"]["subtraction"]["n"] == 2
    assert result["new_logs_vs_tally"]["first_photo"]["n"] == 3
    cross = result["cross_check"]
    assert cross == {"agreed_and_right": 3, "flagged_camera_right": 1, "agreed_but_wrong": 1}

    volume = result["volume"]
    assert [row["load_id"] for row in volume["loads"]] == sorted([a, b, c])
    by_load = {row["load_id"]: row for row in volume["loads"]}
    # The photo of A shows 30 logs of 40 cm, exactly what the tape tally was built from, less 5%.
    assert by_load[a]["system_cft"] == pytest.approx(_cft([40.0] * 30), abs=0.1)
    assert by_load[a]["error_pct"] == pytest.approx(100 * (1 / 1.05 - 1), abs=0.1)
    # B and C have 15 and 14 logs against a tape volume of 20: the system reads far low.
    assert by_load[b]["error_pct"] < -20 and by_load[c]["error_pct"] < -20
    # B and C have the wrong count, so they are shown but kept out of the fit; one load is too few for a factor.
    assert by_load[b]["count_differs"] == "photo count 15, hand tally 20" and by_load[a]["count_differs"] is None
    assert volume["calibration"] is None and "Need at least" in volume["problem"]
    assert len(volume["left_out"]) == 2 and "would absorb the missing logs" in volume["left_out"][0]

    text = sr.format_report(result)
    assert "Tape-measure study: 3 load(s)" in text and "agreed, but at least one was wrong" in text
    assert "<- count differs" in text and "no correction fitted" in text


def test_loads_with_the_right_count_give_the_correction_factor_and_range(tmp_path: Path) -> None:
    outputs = tmp_path / "out"
    store = load_store(outputs)
    rows = []
    # The tape volume is 5%, 10% and 8% above what 40 cm logs give: the system reads about 7% low.
    for name, logs, tape_over in (("P", 20, 1.05), ("Q", 25, 1.10), ("R", 30, 1.08)):
        load = _load(store, name, [logs], [(f"{name.lower()}1", logs)])
        _draft(outputs, f"{name.lower()}1", logs)
        _checked(outputs, f"{name.lower()}1", [160.0] * logs)
        rows.append(f"{load},1,{logs},,\n{load},,{logs},{_cft([40.0] * logs) * tape_over},\n")
    truth = _truth(tmp_path / "t.csv", "".join(rows))

    result = sr.evaluate(store, truth, outputs, _cfg())

    fit = result["volume"]["calibration"]
    assert fit["loads"] == 3 and fit["factor"] == pytest.approx(1.08, abs=0.001)  # the median of 1.05, 1.10, 1.08
    assert result["volume"]["left_out"] == []
    text = sr.format_report(result)
    assert "volume_correction_factor: 1.08" in text and "Paste under rear_audit" in text and "volume_error_pct" in text


def test_a_load_that_is_not_saved_is_reported_not_fatal(tmp_path: Path) -> None:
    store = load_store(tmp_path / "out")
    truth = _truth(tmp_path / "t.csv", "NOPE_20261219_0000,1,10,,\n")

    result = sr.evaluate(store, truth, tmp_path / "out", _cfg())

    assert result["loads_missing"] == ["NOPE_20261219_0000"]
    assert result["camera_vs_tally"] == {"n": 0}
    assert "no data yet" in sr.format_report(result) and "Not found among the saved loads" in sr.format_report(result)


def test_cumulative_tallies_stop_at_the_first_set_with_no_tally(tmp_path: Path) -> None:
    outputs = tmp_path / "out"
    store = load_store(outputs)
    load = _load(store, "D", [10, 12, 8], [("d1", 10), ("d2", 22), ("d3", 30)])
    for session, count in (("d1", 10), ("d2", 22), ("d3", 30)):
        _draft(outputs, session, count)
    truth = _truth(tmp_path / "t.csv", f"{load},1,10,,\n{load},3,8,,\n")  # set 2 was never tallied

    result = sr.evaluate(store, truth, outputs, _cfg())

    # Only the first photo can be judged: after set 2 the number of logs on the truck is not known.
    assert result["photo_draft_vs_tally"]["n"] == 1
    assert result["camera_vs_tally"]["n"] == 2  # the camera of sets 1 and 3 can still be scored


def test_a_photo_after_a_gap_is_scored_against_the_sets_it_covers(tmp_path: Path) -> None:
    outputs = tmp_path / "out"
    store = load_store(outputs)
    load = _load(store, "E", [10, 12, 8], [("e1", 10), None, ("e3", 30)])
    truth = _truth(tmp_path / "t.csv", f"{load},1,10,,\n{load},2,12,,\n{load},3,8,,\n")

    result = sr.evaluate(store, truth, outputs, _cfg())

    rows = {row["set"]: row for row in result["sets"]}
    assert rows[3]["true"] == 20 and rows[3]["photo_new"] == 20 and rows[3]["camera"] == 8
    assert result["cross_check"] == {"agreed_and_right": 2}  # set 1; sets 2+3 together: 12 + 8 = 20


def test_set_only_photos_are_scored_against_their_own_set(tmp_path: Path) -> None:
    outputs = tmp_path / "out"
    store = load_store(outputs)
    load = _load(store, "F", [10, 12], [("f1", 10), ("f2", 11)], scope="set_only")
    _draft(outputs, "f1", 10)
    _draft(outputs, "f2", 9)
    truth = _truth(tmp_path / "t.csv", f"{load},1,10,,\n{load},2,12,,\n")

    result = sr.evaluate(store, truth, outputs, _cfg())

    draft = result["photo_draft_vs_tally"]
    assert draft["n"] == 2 and draft["exact"] == 1 and draft["worst"] == -3


def test_the_photo_cft_is_left_out_when_it_has_no_scale(tmp_path: Path) -> None:
    outputs = tmp_path / "out"
    store = load_store(outputs)
    load = _load(store, "G", [5], [("g1", 5)])
    _draft(outputs, "g1", 5)
    truth = _truth(tmp_path / "t.csv", f"{load},1,5,,\n{load},,5,300,\n")

    result = sr.evaluate(store, truth, outputs, _cfg())

    assert result["volume"]["loads"] == [] and result["volume"]["calibration"] is None
    assert any("has no scale" in text for text in result["skipped"])


def test_too_few_loads_for_a_correction_says_so(tmp_path: Path) -> None:
    outputs = tmp_path / "out"
    store = load_store(outputs)
    load = _load(store, "H", [20], [("h1", 20)])
    _draft(outputs, "h1", 20)
    _checked(outputs, "h1", [160.0] * 20)
    truth = _truth(tmp_path / "t.csv", f"{load},1,20,,\n{load},,20,{_cft([40.0] * 20)},\n")

    result = sr.evaluate(store, truth, outputs, _cfg())

    assert len(result["volume"]["loads"]) == 1 and result["volume"]["calibration"] is None
    assert "Need at least" in result["volume"]["problem"]
    assert "no correction fitted" in sr.format_report(result)


def test_the_photo_diameter_is_compared_with_the_tape_only_when_the_scale_was_measured(tmp_path: Path) -> None:
    outputs = tmp_path / "out"
    store = load_store(outputs)
    good = _load(store, "I", [4], [("i1", 4)])
    guessed = _load(store, "J", [4], [("j1", 4)])
    _checked(outputs, "i1", [160.0, 160.0, 170.0, 150.0], cm_per_px=0.25, scale_source="reference_board")  # 40 cm average
    _checked(outputs, "j1", [160.0] * 4, cm_per_px=0.25, scale_source="typical_diameter")
    truth = _truth(tmp_path / "t.csv", f"{good},1,4,,\n{guessed},1,4,,\n")
    diameters = {good: [38.0, 39.0, 42.0, 41.0], guessed: [40.0] * 4}

    result = sr.evaluate(store, truth, outputs, _cfg(), diameters)

    assert [row["load_id"] for row in result["diameters"]] == [good]
    row = result["diameters"][0]
    assert row["tape_mean_cm"] == 40.0 and row["photo_mean_cm"] == 40.0 and row["photo_over_tape"] == 1.0
    assert any("guess from the logs themselves" in text for text in result["skipped"])


def test_the_diameter_file_is_checked(tmp_path: Path) -> None:
    path = tmp_path / "d.csv"
    path.write_text("load_id,diameter_cm\nL1,38\nL1,41.5\nL2,40\n", encoding="utf-8")
    assert sr.read_diameters_csv(path) == {"L1": [38.0, 41.5], "L2": [40.0]}
    path.write_text("load_id,diameter_cm\nL1,-3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be positive"):
        sr.read_diameters_csv(path)
    path.write_text("load,cm\nL1,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="needs the columns"):
        sr.read_diameters_csv(path)


def test_the_command_prints_a_template_and_a_report_and_writes_json(
    tmp_path: Path, capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sr, "open_records", lambda _config: records_in(tmp_path / "out"))
    assert sr.main(["--template"]) == 0
    assert capsys.readouterr().out.startswith("load_id,set,true_logs,tape_cft,note")

    outputs = tmp_path / "out"
    store = load_store(outputs)
    load = _load(store, "K", [10], [("k1", 10)])
    _draft(outputs, "k1", 10)
    truth_path = tmp_path / "t.csv"
    truth_path.write_text(f"load_id,set,true_logs,tape_cft,note\n{load},1,10,,\n", encoding="utf-8")
    out_json = tmp_path / "result.json"

    assert sr.main(["--truth", str(truth_path), "--outputs", str(outputs), "--json", str(out_json)]) == 0
    assert "Tape-measure study: 1 load(s)" in capsys.readouterr().out
    assert json.loads(out_json.read_text(encoding="utf-8"))["camera_vs_tally"]["exact"] == 1

    truth_path.write_text("load_id,set,true_logs,tape_cft,note\nK,1,,,\n", encoding="utf-8")
    assert sr.main(["--truth", str(truth_path), "--outputs", str(outputs)]) == 2
    assert "Cannot read the study files" in capsys.readouterr().out
from tests.stores import load_store, records_in
