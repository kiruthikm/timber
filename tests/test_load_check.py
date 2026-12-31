"""Verification tests for the phone flow: marks, sizes, the log sheet, the sign-off and the hand tally."""

from __future__ import annotations

import io
import json
import math
import os
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.api import create_app
from src.load_check import check_load, overall_accuracy, size_accuracy
from src.loads import BoardSpot, ExtraLog, HandCheck, Load, LoadSet, LoadTally, LogLength, SetPhoto, SidePhoto, SignOff, StackLength, StackScale
from src.log_length import read_length
from src.log_sheet import load_sheet, signed_copy
from src.reference_board import find_board_scale, marker_image
from src.tally_compare import parse_tally
from test_api import _build_test_config, _encode_dummy_jpg_bytes, _StubApiDetector

MARK = {"location": "stack", "source": "detected", "diameter_px": 48}


def _stack(index: int, photo: int | None = None, checked: bool = True, truck: int | None = None, extra: int = 0) -> LoadSet:
    return LoadSet(
        index=index,
        photo=None if photo is None else SetPhoto(session_id=f"s{index}", count=photo, checked=checked),
        hand_count=truck,
        extra_logs=[ExtraLog(girth_cm=98)] * extra,
    )


def _load(*sets: LoadSet, length: float | None = 3.8) -> Load:
    return Load(load_id="TN1", plate="TN 1", photo_scope="set_only", party="SAMPLE", grade="K", created_at="2026-12-24T10:00:00+00:00", sets=list(sets), length_m=length)


def _files(outputs: Path, load: Load, board: bool = True, warning: str | None = None, tilted: bool = False) -> None:
    """The saved photo results of a load: every log 40 px wide, at 0.5 cm per pixel."""
    for item in load.sets:
        if item.photo is None:
            continue
        logs = [{"log_id": n, "center_xy": [100.0 * n, 50.0], "diameter_px": 40.0} for n in range(1, item.photo.count + 1)]
        scale = {"source": "reference_board" if board else None, "cm_per_px": 0.5 if board else None, "warning": warning}
        checks = [{"code": "board_tilted"}] if tilted else []
        report = {"logs": logs, "metadata": {"scale": scale, "photo_checks": checks}}
        marks = [{"x": log["center_xy"][0], "y": 50.0, "diameter_px": 40.0, "location": "stack", "source": "detected"} for log in logs]
        for folder, name, data in (("reports", f"{item.photo.session_id}_rear_report.json", report), ("corrections", f"{item.photo.session_id}.json", {"marks": marks})):
            (outputs / folder).mkdir(exist_ok=True)
            (outputs / folder / name).write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.parametrize(
    ("load", "board", "stage", "label", "problem"),
    [
        (_load(), True, "photos", "0 of 0 photos", "Add a stack"),
        (_load(_stack(1, 4), _stack(2)), True, "photos", "1 of 2 photos", "photo of stack 2"),
        (_load(_stack(1, 4, checked=False)), True, "marks", "Check marks, stack 1", "marks of stack 1"),
        (_load(_stack(1, 4), _stack(2, 5)), False, "sizes", "No sizes, stacks 1 and 2", "No size board"),
        (_load(_stack(1, 4), length=None), True, "sizes", "Enter log length", "length of the logs"),
        (_load(_stack(1, 4, truck=5)), True, "differs", "Check stack 1", "4 logs on the sheet, but 5 were counted"),
        (_load(_stack(1, 4, truck=5, extra=1)), True, "ready", "Ready to sign off", ""),  # the hidden log was added
        (_load(_stack(1, 4), _stack(2, 5, truck=5)), True, "ready", "Ready to sign off", ""),  # no count on the truck is needed
    ],
)
def test_each_step_of_a_load_says_what_is_left(tmp_path: Path, load: Load, board: bool, stage: str, label: str, problem: str) -> None:
    _files(tmp_path, load, board)
    check = check_load(load, load_sheet(tmp_path, load))

    assert (check.stage, check.label) == (stage, label)
    assert problem in " ".join(check.problems) and bool(check.problems) == (stage != "ready")


def test_a_load_without_party_or_grade_cannot_be_signed(tmp_path: Path) -> None:
    load = _load(_stack(1, 4))
    _files(tmp_path, load)
    load.grade = " "
    check = check_load(load, load_sheet(tmp_path, load))
    assert (check.stage, check.label, check.problems) == ("details", "Enter grade", ["Enter the grade."])
    load.party = ""
    assert check_load(load, load_sheet(tmp_path, load)).problems == ["Enter the party and grade."]


def test_the_sheet_uses_the_tallys_own_formula_on_whole_centimetres(tmp_path: Path) -> None:
    load = _load(_stack(1, 2), _stack(2, 1, extra=1))
    _files(tmp_path, load)
    sheet = load_sheet(tmp_path, load)

    assert [(r.number, r.stack, r.girth_cm, r.source) for r in sheet.rows] == [
        (1, 1, 63, "photo"), (2, 1, 63, "photo"), (3, 2, 63, "photo"), (4, 2, 98, "tape")]  # 40 px x 0.5 x pi = 62.8
    assert sheet.rows[3].cft == pytest.approx(98 * 98 * 3.8 / 160000 * 35.315)
    assert sheet.total_cft == pytest.approx(sum(r.cft for r in sheet.rows)) == pytest.approx(sum(s.cft for s in sheet.stacks))
    assert load_sheet(tmp_path, load, factor=1.1).total_cft == pytest.approx(sheet.total_cft * 1.1)


def test_logs_nobody_measured_get_the_middle_size_and_say_so(tmp_path: Path) -> None:
    load = _load(_stack(1, 3))
    load.sets[0].extra_logs = [ExtraLog()]
    _files(tmp_path, load)
    path = tmp_path / "corrections" / "s1.json"
    marks = json.loads(path.read_text())["marks"]
    marks[0]["diameter_px"], marks[1]["diameter_px"] = 60.0, None
    marks[2] = {**marks[2], "diameter_px": 30.0, "source": "added"}  # its size on the screen is not its own
    path.write_text(json.dumps({"marks": marks}))

    assert [(r.girth_cm, r.source) for r in load_sheet(tmp_path, load).rows] == [(94, "photo")] + [(94, "estimate")] * 3


@pytest.mark.parametrize("bad", [{"warning": "The markers disagree by 12%"}, {"tilted": True}])
def test_a_tilted_board_gives_no_sizes_until_a_log_is_measured(tmp_path: Path, bad: dict) -> None:
    load = _load(_stack(1, 2))
    _files(tmp_path, load, **bad)
    sheet = load_sheet(tmp_path, load)
    assert sheet.total_cft is None and "tilted" in sheet.stacks[0].size_problem

    load.sets[0].scale = StackScale(session_id="s1", girth_cm=88, cm_per_px=88 / math.pi / 40, x=100, y=50)
    sheet = load_sheet(tmp_path, load)
    assert [r.girth_cm for r in sheet.rows] == [88, 88] and sheet.stacks[0].size_source == "tape"
    load.sets[0].scale.session_id = "another"  # it says nothing about any other photo
    assert load_sheet(tmp_path, load).total_cft is None


def test_a_signed_sheet_does_not_change_with_the_settings_or_the_files(tmp_path: Path) -> None:
    load = _load(_stack(1, 2))
    _files(tmp_path, load)
    before = load_sheet(tmp_path, load, 1.05)
    load.signed = SignOff(name="Asha", at="2026-12-24T11:00:00+00:00", sheet=signed_copy(before))
    (tmp_path / "corrections" / "s1.json").unlink()

    after = load_sheet(tmp_path, load, 1.3)
    assert after.rows == before.rows and after.total_cft == before.total_cft and after.factor == 1.05


def _held_up(tmp_path: Path, *stacks: tuple[int, int, int] | None, scope: str = "set_only", extra: int = 0):
    """The check of a load whose stacks had this many marks kept, added and removed; None: checked before that was kept."""
    load = _load(*(_stack(n, sum(s[:2]) if s else 4, extra=extra) for n, s in enumerate(stacks, 1))).model_copy(update={"photo_scope": scope})
    for item, stack in zip(load.sets, stacks):
        item.photo.hand_check = HandCheck(kept=stack[0], added=stack[1], removed=stack[2]) if stack else None
    return check_load(load, load_sheet(tmp_path, load, 1.0))


def test_the_accuracy_of_a_load_counts_the_logs_of_all_its_stacks(tmp_path: Path) -> None:
    held_up = _held_up(tmp_path, (46, 2, 0), (54, 0, 1), extra=1).accuracy

    assert held_up.model_dump() == {"logs": 102, "found": 100, "added": 2, "removed": 1, "found_pct": 98.0}  # 98.04; the hidden logs are left out
    assert _held_up(tmp_path, (2999, 1, 0)).accuracy.found_pct == 99.9  # never 100 with a log missed
    assert _held_up(tmp_path, (48, 0, 0)).accuracy.found_pct == 100.0


def test_a_load_has_no_accuracy_until_every_stack_is_checked(tmp_path: Path) -> None:
    assert _held_up(tmp_path, (46, 2, 0), None).accuracy is None
    assert _held_up(tmp_path, (46, 2, 0), scope="cumulative").accuracy is None  # its photos show the same logs again
    assert check_load(_load(), load_sheet(tmp_path, _load(), 1.0)).accuracy is None
    draft = _load(_stack(1, 4, checked=False))
    draft.sets[0].photo.hand_check = HandCheck(kept=4, added=0, removed=0)
    assert check_load(draft, load_sheet(tmp_path, draft, 1.0)).accuracy is None


def test_the_overall_accuracy_counts_logs_and_not_loads(tmp_path: Path) -> None:
    small, large, old = _held_up(tmp_path, (5, 5, 0)), _held_up(tmp_path, (190, 0, 0)), _held_up(tmp_path, None)

    overall = overall_accuracy([small, old, large])

    assert (overall.loads, overall.logs, overall.found, overall.found_pct, overall.unchanged_loads) == (2, 200, 195, 97.5, 1)
    assert overall_accuracy([old]) is None and overall_accuracy([]) is None


def test_every_measure_is_there_for_the_logs_the_stacks_and_the_consignment(tmp_path: Path) -> None:
    load = _load(_stack(1, 2), _stack(2, 5, extra=1))
    _files(tmp_path, load)
    load.sets[0].photo.hand_check = HandCheck(kept=1, added=1, removed=0)
    load.sets[1].photo.hand_check = HandCheck(kept=5, added=0, removed=2)
    sheet = load_sheet(tmp_path, load, 1.0)
    check = check_load(load, sheet)
    one, two, whole = check.stacks[0].figures, check.stacks[1].figures, check.totals

    assert [(row.number, row.stack, row.stack_log) for row in sheet.rows] == [(1, 1, 1), (2, 1, 2), *((n, 2, n - 2) for n in range(3, 9))]
    assert (one.logs, two.logs, whole.logs) == (2, 6, 8)
    for name in ("icbm", "jas_cbm", "cft"):
        assert getattr(one, name) + getattr(two, name) == pytest.approx(getattr(whole, name))
        assert sum(getattr(row, name) for row in sheet.rows) == pytest.approx(getattr(whole, name))
    # Two logs of 63 cm, and five of 63 cm with a hidden one of 98 cm: not the average of the two averages.
    assert (one.mean_girth_cm, two.min_girth_cm, two.max_girth_cm) == (63, 63, 98)
    assert whole.mean_girth_cm == pytest.approx((7 * 63 + 98) / 8) != (one.mean_girth_cm + two.mean_girth_cm) / 2
    assert [stack.accuracy.found_pct for stack in check.stacks] == [50, 100] and check.accuracy.found_pct == 85.7
    assert check.stacks[1].accuracy.removed == 2

    # A log says where its ring is; one that no photo shows has no ring. The sign-off keeps all of it.
    assert sheet.rows[-1].marked_by == "hidden" and sheet.rows[-1].x is None
    assert all(row.x is not None and row.marked_by in ("app", "person") for row in sheet.rows[:-1])
    load.signed = SignOff(name="Asha", at="2026-12-24T12:00:00+00:00", sheet=signed_copy(sheet))
    signed = check_load(load, load_sheet(tmp_path, load, 1.0))
    assert load_sheet(tmp_path, load, 1.0).rows == sheet.rows
    assert signed.totals == whole and [stack.figures for stack in signed.stacks] == [one, two]
    # Sheets signed before this was kept still open, without a way to the photo.
    for log in load.signed.sheet.logs:
        log.marked_by = log.x = log.y = None
    assert check_load(load, load_sheet(tmp_path, load, 1.0)).totals == whole


def test_a_finished_stack_has_its_figures_before_the_others_are_checked(tmp_path: Path) -> None:
    load = _load(_stack(1, 2), _stack(2, 5, checked=False))
    _files(tmp_path, load)
    check = check_load(load, load_sheet(tmp_path, load, 1.0))

    assert check.stacks[0].figures.logs == 2
    assert check.stacks[1].figures is None and check.stacks[1].accuracy is None and check.totals is None


def _tallied(tmp_path: Path, logs: int, girth: float | None, cft: float):
    """A signed load of four logs of 63 cm (40 px at 0.5 cm) beside a hand tally."""
    load = _load(_stack(1, 4))
    _files(tmp_path, load)
    sheet = load_sheet(tmp_path, load, 1.0)
    load.signed = SignOff(name="Asha", at="2026-12-24T12:00:00+00:00", sheet=signed_copy(sheet))
    load.tally = LoadTally(filename="t.csv", logs=logs, total_cft=cft, mean_girth_cm=girth)
    return check_load(load, load_sheet(tmp_path, load, 1.0))


def test_girth_and_cft_are_compared_with_the_hand_tally(tmp_path: Path) -> None:
    own = _tallied(tmp_path, 4, 60.0, 10.0)
    volume = 4 * 63 * 63 * 3.8 / 160000

    assert own.totals.mean_girth_cm == 63 and own.totals.icbm == pytest.approx(volume)
    assert own.totals.jas_cbm == pytest.approx(volume / 0.7854, rel=1e-3)
    assert own.cft == pytest.approx(volume * 35.315, rel=1e-4)
    assert own.hand_tally.girth_difference_pct == pytest.approx(5.0)
    assert own.hand_tally.cft_difference_pct == pytest.approx(100 * (own.cft / 10 - 1))
    assert check_load(_load(_stack(1, 4)), load_sheet(tmp_path / "none", _load(_stack(1, 4)), 1.0)).totals is None


def test_sizes_too_large_and_too_small_do_not_cancel_out(tmp_path: Path) -> None:
    cft = _tallied(tmp_path, 4, 63.0, 10.0).cft
    large, small = _tallied(tmp_path, 4, 60.0, cft / 1.10), _tallied(tmp_path, 4, 70.0, cft / 0.96)
    old = _tallied(tmp_path, 4, None, cft)  # a tally added before its girths were kept

    both = size_accuracy([large, small, old])

    assert both.loads == 3
    assert both.cft_mean_pct == pytest.approx((10 + 4 + 0) / 3, abs=0.01) and both.cft_worst_pct == pytest.approx(10, abs=0.01)
    assert both.girth_mean_pct == pytest.approx((5 + 10) / 2)
    assert size_accuracy([check_load(_load(_stack(1, 4)), load_sheet(tmp_path, _load(_stack(1, 4)), 1.0))]) is None


@pytest.fixture
def client(tmp_path: Path):
    with TestClient(create_app(config=_build_test_config(tmp_path), detector=_StubApiDetector())) as test_client:
        yield test_client


def _start(client: TestClient, stacks: int = 1) -> str:
    body = {"plate": "TN 1", "party": "=1+1", "grade": "A", "stacks": stacks, "photo_scope": "set_only", "length_m": 3.8}
    created = client.post("/loads", json=body)
    assert created.status_code == 200, created.text
    assert len(created.json()["sets"]) == stacks
    return f"/loads/{created.json()['load_id']}"


def _photo(client: TestClient, load: str, session: str, index: int = 1):
    return client.post(
        "/analyze/rear-image",
        params={"session_id": session, "load_id": load.split("/")[-1], "set_index": index},
        files={"file": ("p.jpg", _encode_dummy_jpg_bytes())},
    )


def _sheet(logs: int) -> dict:
    rows = "\n".join(f"{i},{i},3.8,90" for i in range(1, logs + 1))
    return {"file": ("tally.csv", f"SR NO,LOG NO,LEN,GIRTH\n{rows}\n".encode())}


def test_a_load_goes_from_photo_to_sign_off_and_is_then_locked(client: TestClient) -> None:
    load = _start(client)
    found = _photo(client, load, "p1").json()["total_count"]
    marks = client.get(f"{load}/sets/1/marks").json()
    assert (marks["width"], marks["height"], len(marks["marks"]), marks["checked"]) == (320, 240, found, False)
    assert client.get(marks["image_url"]).status_code == 200

    # One found log is taken out and one is added; both are still known when the marks are opened again.
    kept = [{k: m[k] for k in ("x", "y", "diameter_px", "location", "source")} for m in marks["marks"][1:]]
    added = {"x": 20.5, "y": 200.25, "diameter_px": 30, "location": "stack", "source": "added"}
    correction = {"session_id": "p1", "marks": [*kept, added], "removed_log_ids": [marks["marks"][0]["id"]]}
    assert client.post("/corrections/rear", json=correction).status_code == 200
    again = client.get(f"{load}/sets/1/marks").json()
    assert again["checked"] and [m["removed"] for m in again["marks"]] == [True] + [False] * found
    assert again["marks"][-1]["source"] == "added" and again["marks"][-1]["x"] == 20.5
    held_up = client.get(load).json()["check"]["accuracy"]
    assert (held_up["logs"], held_up["found"], held_up["added"], held_up["removed"]) == (found, found - 1, 1, 1)

    # The photo has no size board, so one log measured with a tape gives the sizes.
    refused = client.put(f"{load}/sign-off", json={"name": "Asha"})
    assert refused.status_code == 400 and "No size board" in refused.json()["detail"]
    ring = marks["marks"][1]
    tape = {"session_id": "p1", "x": ring["x"] + 1, "y": ring["y"], "girth_cm": 90}
    assert client.put(f"{load}/sets/1/scale", json={**tape, "session_id": "p9"}).status_code == 400
    assert client.put(f"{load}/sets/1/scale", json={**tape, "x": 20.5, "y": 200.25}).status_code == 400  # the added ring
    sized = client.put(f"{load}/sets/1/scale", json=tape).json()
    assert sized["check"]["stage"] == "ready" and len(sized["sheet"]["rows"]) == found
    assert 90 in [row["girth_cm"] for row in sized["sheet"]["rows"]]
    assert client.get(f"{load}/sets/1/marks").json()["scale"]["source"] == "tape"
    # One more log was counted on the truck than the photo shows; it is added by its girth.
    assert client.put(f"{load}/sets/1/counts", json={"hand_count": found + 1}).json()["check"]["stage"] == "differs"
    assert client.put(f"{load}/sign-off", json={"name": "Asha"}).status_code == 400
    assert client.get(f"{load}/summary.xlsx").status_code == 409
    assert client.put(f"{load}/tally", files=_sheet(found + 1)).status_code == 400  # the hand tally comes afterwards
    assert client.post(f"{load}/sets/1/extra-logs", json={"girth_cm": 5}).status_code == 422
    client.post(f"{load}/sets/1/extra-logs", json={"girth_cm": None})
    assert client.delete(f"{load}/sets/1/extra-logs/4").status_code == 400
    assert client.delete(f"{load}/sets/1/extra-logs/0").json()["check"]["stage"] == "differs"
    assert client.post(f"{load}/sets/1/extra-logs", json={"girth_cm": 98}).json()["check"]["stage"] == "ready"
    changed = client.patch(load, json={"length_m": 4.0, "grade": " K "}).json()
    assert (changed["length_m"], changed["grade"], changed["party"]) == (4.0, "K", "=1+1")
    other = {"session_id": "p1", "x": ring["x"], "y": ring["y"], "length_m": 2.9}
    assert client.put(f"{load}/sets/1/log-length", json={**other, "x": 1.0}).status_code == 400  # no log there
    assert client.put(f"{load}/sets/1/log-length", json=other).json()["check"]["stacks"][0]["other_lengths"] == 1
    assert client.get(f"{load}/sets/1/marks").json()["log_lengths"] == [{"x": ring["x"], "y": ring["y"], "length_m": 2.9}]
    assert client.put(f"{load}/sign-off", json={"name": "  "}).status_code == 422
    signed = client.put(f"{load}/sign-off", json={"name": " Asha "}).json()
    assert signed["signed"]["name"] == "Asha" and signed["check"]["stage"] == "signed"
    listed = client.get("/loads").json()
    assert listed["loads"][0]["check"]["label"] == "Signed off"
    assert (listed["accuracy"]["loads"], listed["accuracy"]["added"], listed["accuracy"]["tally_loads"]) == (1, 1, 0)

    before = client.get(load).json()
    for change in (
        client.put(f"{load}/sets/1/counts", json={"hand_count": 1}),
        client.put(f"{load}/sets/1/scale", json=tape),
        client.delete(f"{load}/sets/1/scale"),
        client.post(f"{load}/sets/1/extra-logs", json={"girth_cm": 98}),
        client.delete(f"{load}/sets/1/extra-logs/0"),
        client.patch(load, json={"length_m": 5}),
        client.put(f"{load}/sets/1/length", json={"length_m": 5}),
        client.delete(f"{load}/sets/1/length"),
        client.put(f"{load}/sets/1/log-length", json=other),
        client.put(f"{load}/sets/1/side-photo", files=_side_photo()),
        client.post(f"{load}/sets"),
        client.put(f"{load}/sets/1/video", json={"count": 3}),
        client.put(f"{load}/sets/1/photo", json={"session_id": "p1"}),
        client.post("/corrections/rear", json={**correction, "marks": kept}),
        client.put(f"{load}/sign-off", json={"name": "Ravi"}),
        _photo(client, load, "p2"),
    ):
        assert change.status_code == 409 and "signed off by Asha" in change.json()["detail"]
    assert client.get(load).json() == before
    assert len(client.get(f"{load}/sets/1/marks").json()["marks"]) == found + 1  # the saved marks too

    book = client.get(f"{load}/summary.xlsx")
    assert re.search(r'filename="1\. [\d.]+\.xlsx"', book.headers["content-disposition"])
    parts = zipfile.ZipFile(io.BytesIO(book.content))
    pages = parts.read("xl/workbook.xml").decode()
    assert re.findall(r'<sheet name="([^"]+)"', pages)[1:] == ["Stacks", "Sign-off"]
    stacks = parts.read("xl/worksheets/sheet2.xml").decode()
    assert stacks.count("<row ") == 3  # the headings, one stack and the consignment
    assert b"<f>" not in parts.read("xl/worksheets/sheet3.xml")  # a party named "=1+1" stays text
    assert b"=1+1" in parts.read("xl/sharedStrings.xml")
    # The file reads back as a tally sheet with the same logs and CFT as the screen.
    own = parse_tally(book.content, "own.xlsx")
    assert own.girths_cm == [row["girth_cm"] for row in before["sheet"]["rows"]]
    assert own.total_cft == pytest.approx(before["check"]["cft"]) and sorted({log.length_m for log in own.logs}) == [2.9, 4.0]

    compared = client.put(f"{load}/tally", files={"file": ("own.xlsx", book.content)}).json()["check"]["hand_tally"]
    girths = [row["girth_cm"] for row in before["sheet"]["rows"]]
    assert compared["mean_girth_cm"] == pytest.approx(sum(girths) / len(girths)) and compared["girth_difference_pct"] == pytest.approx(0)
    assert client.get("/loads").json()["size_accuracy"]["loads"] == 1
    assert compared["logs_difference"] == 0 and compared["cft_difference_pct"] == pytest.approx(0, abs=0.05)
    overall = client.get("/loads").json()["accuracy"]
    assert (overall["tally_loads"], overall["tally_same"], overall["unchanged_loads"]) == (1, 1, 0)
    assert client.put(f"{load}/tally", files=_sheet(found)).json()["check"]["hand_tally"]["logs_difference"] == 1
    assert client.get("/loads").json()["accuracy"]["tally_same"] == 0
    assert client.get(load).json()["sheet"] == before["sheet"]
    assert client.delete(f"{load}/tally").json()["check"]["hand_tally"] is None

    assert client.delete(f"{load}/sign-off").json()["signed"] is None
    assert client.delete(f"{load}/sets/1/scale").json()["check"]["stage"] == "sizes"


def test_a_log_length_comes_from_the_log_then_the_stack_then_the_load(tmp_path: Path) -> None:
    load = _load(_stack(1, 2), _stack(2, 2), length=3.8)
    load.length_source = "preset"
    load.sets[1].length = StackLength(length_m=6.0, source="measured", margin_cm=9)
    load.sets[1].log_lengths = [LogLength(x=200, y=50, length_m=2.5)]
    load.sets[1].extra_logs = [ExtraLog(), ExtraLog(girth_cm=80, length_m=3.0)]
    _files(tmp_path, load)
    sheet = load_sheet(tmp_path, load)

    assert [(r.length_m, r.length_source) for r in sheet.rows] == [
        (3.8, "preset"), (3.8, "preset"), (6.0, "measured"), (2.5, "typed"), (6.0, "measured"), (3.0, "typed")]
    assert sheet.rows[3].cft == pytest.approx(63 * 63 * 2.5 / 160000 * 35.315)
    assert sheet.stacks[1].other_lengths == 2
    load.length_m = None  # stack 2 has its own, stack 1 has none
    assert check_load(load, load_sheet(tmp_path, load)).problems == ["Enter the length of the logs of stack 1."]


def _side(*spots: tuple[float, float, float]) -> SidePhoto:
    return SidePhoto(photo_id="s", width=1000, height=600, board=[BoardSpot(x=x, y=300, side_px=side, ratio=r) for x, side, r in spots])


def test_a_length_is_read_only_with_the_board_at_the_middle_of_the_log() -> None:
    ends = ((120.0, 300.0), (880.0, 300.0))  # 760 px at 15 cm per 30 px is 3.8 m
    read = read_length(_side((480, 30, 1.0), (520, 30, 1.0)), ends, 15.0, [3.0, 3.8, 6.0])
    assert (read.length_m, read.usual_m, read.problem) == (3.8, 3.8, None) and 10 <= read.margin_cm <= 20
    assert read_length(_side((500, 30, 1.0)), ends, 15.0, [3.0]).usual_m is None
    assert read_length(_side((560, 30, 1.0)), ends, 15.0).margin_cm > read.margin_cm
    for photo, tapped, word in (
        (_side(), ends, "No size board"),
        (_side((250, 30, 1.0)), ends, "not at the middle"),
        (_side((500, 30, 0.85)), ends, "turned away"),
        (_side((500, 30, 1.0)), ((480.0, 300.0), (520.0, 300.0)), "too close"),
        (_side((500, 30, 1.0)), ((120.0, 20.0), (880.0, 20.0)), "too far from this log"),
        (_side((500, 30, 1.0)), ((-5.0, 300.0), (880.0, 300.0)), "inside the photo"),
    ):
        read = read_length(photo, tapped, 15.0)
        assert read.length_m is None and word in read.problem


def _side_photo(board: bool = True) -> dict:
    picture = np.full((600, 1000, 3), 120, np.uint8)
    if board:
        picture[260:340, 460:540] = 255
        picture[270:330, 470:530] = marker_image(0, 60)[..., None]  # 15 cm in 60 px
    return {"file": ("side.png", cv2.imencode(".png", picture)[1].tobytes())}


def test_a_stack_length_is_typed_or_measured_in_a_side_photo(client: TestClient) -> None:
    cfg = client.app.state.config
    cfg.rear_audit.reference_marker_cm, cfg.rear_audit.log_length_m, cfg.loads.log_lengths_m = 15.0, 3.8, [3.0]
    assert client.get("/log-lengths").json() == {"usual_m": [3.0, 3.8], "default_m": 3.8}
    load = _start(client, stacks=2)
    assert client.patch(load, json={"length_m": 3.0}).json()["length_source"] == "preset"

    def stack() -> dict:
        return client.get(load).json()["check"]["stacks"][1]

    assert client.put(f"{load}/sets/2/length", json={"length_m": 0.1}).status_code == 422
    assert client.put(f"{load}/sets/9/length", json={"length_m": 4}).status_code == 404
    client.put(f"{load}/sets/2/length", json={"length_m": 4.1})
    assert (stack()["length_m"], stack()["length_source"]) == (4.1, "typed")

    saved = client.put(f"{load}/sets/2/side-photo", files=_side_photo())
    assert saved.status_code == 200 and stack()["length_m"] == 4.1  # a typed length stays
    assert client.get(saved.json()["side_pictures"]["2"]).status_code == 200
    photo = saved.json()["sets"][1]["side_photo"]["photo_id"]
    tapped = {"photo_id": photo, "ends": [[20, 300], [980, 300]]}  # 960 px at 15 cm per 60 px
    read = client.post(f"{load}/sets/2/measure-length", json=tapped).json()
    assert read["length_m"] == pytest.approx(2.4, abs=0.04) and stack()["length_m"] == 4.1  # nothing saved yet
    client.put(f"{load}/sets/2/length", json=tapped)
    assert (stack()["length_m"], stack()["length_source"]) == (read["length_m"], "measured")
    off = client.put(f"{load}/sets/2/length", json={**tapped, "ends": [[500, 300], [980, 300]]})
    assert off.status_code == 400 and "middle" in off.json()["detail"]

    client.put(f"{load}/sets/2/side-photo", files=_side_photo(board=False))  # the old measurement goes with its photo
    assert (stack()["length_m"], stack()["length_source"]) == (3.0, "preset")
    assert client.put(f"{load}/sets/2/length", json=tapped).status_code == 400
    assert client.put(f"{load}/sets/2/side-photo", files={"file": ("a.jpg", b"no photo")}).status_code == 400
    client.put(f"{load}/sets/2/length", json={"length_m": 5})
    assert client.delete(f"{load}/sets/2/length").json()["check"]["stacks"][1]["length_m"] == 3.0


def test_a_new_photo_drops_the_size_taken_from_the_old_one(client: TestClient) -> None:
    load = _start(client)
    _photo(client, load, "p1")
    ring = client.get(f"{load}/sets/1/marks").json()["marks"][0]
    client.put(f"{load}/sets/1/scale", json={"session_id": "p1", "x": ring["x"], "y": ring["y"], "girth_cm": 90})
    assert client.get(load).json()["sets"][0]["scale"]["girth_cm"] == 90
    _photo(client, load, "p2")
    assert client.get(load).json()["sets"][0]["scale"] is None


def test_the_printed_size_board_is_found_at_its_real_size(client: TestClient) -> None:
    assert client.get("/size-board.pdf").status_code == 404  # none set up in the test settings
    client.app.state.config.rear_audit.reference_marker_cm = 15.0
    pdf = client.get("/size-board.pdf")
    assert pdf.headers["content-type"] == "application/pdf" and pdf.content.count(b"/Type /Page\n") == 2
    pages = re.findall(rb"\xff\xd8\xff.*?\xff\xd9", pdf.content, re.S)  # each page is one JPEG at 300 dpi
    for marker_id, page in enumerate(pages):
        picture = cv2.imdecode(np.frombuffer(page, np.uint8), cv2.IMREAD_COLOR)
        found = find_board_scale(picture, 15.0, allowed_ids=[0, 1])
        assert [m.marker_id for m in found.markers] == [marker_id]
        assert found.cm_per_px == pytest.approx(2.54 / 300, rel=0.002)
    assert len(pages) == 2
    client.app.state.config.rear_audit.reference_marker_cm = 18.0  # no room for the white border on A4
    assert client.get("/size-board.pdf").status_code == 404


def test_a_stack_has_a_small_picture_cropped_to_its_logs(client: TestClient, tmp_path: Path) -> None:
    load = _start(client, stacks=2)
    assert client.get(f"{load}/sets/1/picture.jpg").status_code == 404
    _photo(client, load, "p1")

    row = client.get("/loads").json()["loads"][0]
    assert row["check"]["total"] is None and list(row["pictures"]) == ["1"] and row["pictures"] == client.get(load).json()["pictures"]
    picture = client.get(row["pictures"]["1"])
    assert picture.headers["content-type"] == "image/jpeg"
    marks = client.get(f"{load}/sets/1/marks").json()["marks"]
    left = max(0, int(min(m["x"] - m["diameter_px"] for m in marks)))
    right = min(320, int(max(m["x"] + m["diameter_px"] for m in marks)))
    with Image.open(io.BytesIO(picture.content)) as small:
        assert small.width == right - left

    kept = next(tmp_path.rglob("stack_pictures/p1.jpg"))
    made = kept.stat().st_mtime_ns
    client.get(row["pictures"]["1"])
    assert kept.stat().st_mtime_ns == made  # made once
    next(tmp_path.rglob("snapshots/p1_source.jpg")).write_bytes(b"not a photo")
    os.utime(kept, (0, 0))
    assert client.get(row["pictures"]["1"]).status_code == 404


def test_only_the_last_stack_and_only_an_empty_one_can_be_removed(client: TestClient) -> None:
    load = _start(client, stacks=3)

    assert client.delete(f"{load}/sets/1").status_code == 400
    assert client.delete(f"{load}/sets/9").status_code == 404
    assert len(client.delete(f"{load}/sets/3").json()["sets"]) == 2
    client.put(f"{load}/sets/2/counts", json={"hand_count": 5})
    assert client.delete(f"{load}/sets/2").status_code == 400


def test_bad_input_is_refused_with_a_reason(client: TestClient) -> None:
    load = _start(client)

    assert client.get(f"{load}/sets/1/marks").status_code == 404
    assert client.put(f"{load}/tally", files={"file": ("photo.jpg", b"\x00\x01")}).status_code == 400
    assert client.post(f"{load}/sets/1/extra-logs", json={"girth_cm": 98}).status_code == 400  # no checked photo yet
    assert client.patch(load, json={"length_m": 0}).status_code == 422
    assert client.patch(load, json={"party": " "}).status_code == client.patch(load, json={"grade": ""}).status_code == 422
    assert client.put(f"{load}/sets/1/counts", json={"hand_count": -1}).status_code == 422
    assert client.put("/loads/none/sets/1/counts", json={"hand_count": 1}).status_code == 404
    assert [client.post("/loads", json={"plate": "TN 2", "party": "A", "grade": "K", "stacks": n}).status_code for n in (0, -1, 201, 1, 25)] == [422, 422, 422, 200, 200]
    one = client.post("/loads", json={"plate": "TN 3", "party": "A", "grade": "K", "stacks": 1, "photo_scope": "set_only"}).json()["load_id"]
    refused = client.delete(f"/loads/{one}/sets/1")
    assert refused.status_code >= 400 and refused.json()["detail"] == "A consignment has at least one stack."
    assert len(client.get(f"/loads/{one}").json()["sets"]) == 1
    # A load whose photos show the whole stack so far is followed on a page of its own.
    other = client.post("/loads", json={"plate": "TN 3", "party": "A", "grade": "K"}).json()["load_id"]
    assert "one photo per stack" in client.put(f"/loads/{other}/sign-off", json={"name": "Asha"}).json()["detail"]


def test_the_screens_are_served(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200 and "/phone/app.js" in page.text
    assert client.get("/phone/app.js").headers["content-type"].startswith("text/javascript")
    for name in ("office.js", "account.js", "tools.js", "outbox.js", "yard.js", "measure.js", "dispatch.js", "study.js"):
        assert f"/phone/{name}" in page.text
        assert client.get(f"/phone/{name}").headers["content-type"].startswith("text/javascript")
    assert client.get("/phone/yard.css").status_code == 200 and client.get("/phone/app.webmanifest").json()["start_url"] == "/"
    assert client.get("/phone/icon.svg").headers["content-type"].startswith("image/svg+xml")
    assert client.get("/phone/app.css").headers["content-type"].startswith("text/css")
    assert client.get("/phone/other.js").status_code == 422
    assert "/phone/app.js" in client.get("/tools").text  # an old link still opens the app


def test_the_copy_for_dead_spots_has_every_file_of_the_page(client: TestClient) -> None:
    """A file missing from it would leave the page half dead without a connection."""
    script = client.get("/sw.js")
    assert script.headers["content-type"].startswith("text/javascript")
    kept = set(re.findall(r'"([\w.]+\.(?:js|css|svg|webmanifest))"', script.text))
    assert kept == set(re.findall(r'/phone/([\w.]+)"', client.get("/").text))


def test_no_two_scripts_of_the_screens_use_one_name() -> None:
    """They share one page, where a second function of the same name replaces the first without a word."""
    folder = Path(__file__).resolve().parent.parent / "src" / "static" / "phone"
    names = [name for file in sorted(folder.glob("*.js"))
             for name in re.findall(r"^(?:async )?(?:function|const|let) (\w+)", file.read_text(encoding="utf-8"), re.M)]
    assert len(names) > 100 and sorted({name for name in names if names.count(name) > 1}) == []
