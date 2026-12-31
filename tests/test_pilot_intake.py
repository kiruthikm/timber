"""Verification tests for scripts/pilot_intake.py (one pilot truck into the system, in one go)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from test_api import _build_test_config, _encode_dummy_jpg_bytes, _encode_dummy_mp4_bytes, _StubApiDetector

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("pilot_intake", PROJECT_ROOT / "scripts" / "pilot_intake.py")
pi = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
sys.modules["pilot_intake"] = pi
_spec.loader.exec_module(pi)


def _folder(tmp_path: Path, sheet: str, *files: str) -> Path:
    folder = tmp_path / "TN01AB1234_20261220"
    folder.mkdir()
    (folder / "sheet.csv").write_text("set,hand_count,video_file,photo_file,note\n" + sheet, encoding="utf-8")
    for name in files:
        (folder / name).write_bytes(b"x")
    return folder


def test_the_sheet_is_read_in_set_order_with_its_files(tmp_path: Path) -> None:
    folder = _folder(tmp_path, "2,23,v2.mp4,p2.jpg,second\n1,24,v1.mp4,,\n\n3,,,p3.png,\n", "v1.mp4", "v2.mp4", "p2.jpg", "p3.png")

    rows = pi.read_sheet(folder)

    assert [r.set for r in rows] == [1, 2, 3]
    assert rows[0].hand_count == 24 and rows[0].photo_file is None and rows[0].video_file == folder / "v1.mp4"
    assert rows[1].note == "second" and rows[2].hand_count is None and rows[2].video_file is None


@pytest.mark.parametrize(
    "sheet, message",
    [
        ("1,10,missing.mp4,,\n", "is not in"),
        ("1,10,v1.txt,,\n", "is not a video file"),
        ("1,10,,v1.mp4,\n", "is not a photo file"),
        ("1,10,v1.mp4,,\n1,11,,,\n", "listed twice"),
        ("0,10,,,\n", "start at 1"),
        ("1,-2,,,\n", "cannot be negative"),
        ("x,10,,,\n", "invalid literal"),
        ("", "has no sets"),
    ],
)
def test_a_bad_sheet_is_rejected_with_its_line_number(tmp_path: Path, sheet: str, message: str) -> None:
    folder = _folder(tmp_path, sheet, "v1.mp4", "v1.txt")
    with pytest.raises(ValueError, match=message):
        pi.read_sheet(folder)


def test_a_sheet_missing_a_column_is_rejected(tmp_path: Path) -> None:
    folder = tmp_path / "t"
    folder.mkdir()
    (folder / "sheet.csv").write_text("set,hand\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="needs the columns"):
        pi.read_sheet(folder)


def test_a_truck_goes_through_the_real_api_set_by_set(tmp_path: Path) -> None:
    cfg = _build_test_config(tmp_path)
    app = create_app(config=cfg, detector=_StubApiDetector())  # type: ignore[arg-type]
    folder = _folder(tmp_path, "1,4,set1.mp4,set1.jpg,board on top\n2,2,,set2.jpg,\n3,3,,,no photo this time\n")
    (folder / "set1.mp4").write_bytes(_encode_dummy_mp4_bytes(tmp_path, num_frames=3))
    (folder / "set1.jpg").write_bytes(_encode_dummy_jpg_bytes())
    (folder / "set2.jpg").write_bytes(_encode_dummy_jpg_bytes(shade=90))
    messages: list[str] = []

    with TestClient(app) as client:
        outcome = pi.run_intake(client, folder, "TN01AB1234", party="A", grade="K", say=messages.append)

        data = client.get(f"/loads/{outcome['load_id']}").json()
        assert [s["index"] for s in data["sets"]] == [1, 2, 3]
        assert data["sets"][0]["video"]["count"] == 2 and data["sets"][0]["photo"]["count"] == 4
        assert data["sets"][1]["photo"] is not None and data["sets"][2]["photo"] is None

    first, second, third = outcome["sets"]
    assert (first["hand"], first["video"], first["photo_total"], first["new_by"]) == (4, 2, 4, None)
    # The stub finds the same four logs in both photos, so they match one to one and nothing is new.
    assert second["photo_total"] == 4 and second["new_by"] == "match" and second["photo_new"] == 0
    assert second["match_confident"] is True
    assert third["photo_total"] is None and third["status"] == "empty" and third["note"] == "no photo this time"
    assert not any(s["problems"] for s in outcome["sets"])
    assert any("set1.mp4" in m for m in messages) and any("Started load" in m for m in messages)

    summary = pi.format_summary(outcome)
    assert "TN01AB1234" in summary and "match" in summary


def test_a_file_the_server_refuses_is_reported_and_the_rest_carry_on(tmp_path: Path) -> None:
    cfg = _build_test_config(tmp_path)
    app = create_app(config=cfg, detector=_StubApiDetector())  # type: ignore[arg-type]
    folder = _folder(tmp_path, "1,4,,empty.jpg,\n2,4,,set2.jpg,\n")
    (folder / "empty.jpg").write_bytes(b"")  # the server rejects an empty upload
    (folder / "set2.jpg").write_bytes(_encode_dummy_jpg_bytes())

    with TestClient(app) as client:
        outcome = pi.run_intake(client, folder, "TN01AB1234", party="A", grade="K", say=lambda *_: None)

    assert "HTTP 400" in outcome["sets"][0]["problems"][0]
    assert outcome["sets"][1]["photo_total"] == 4 and outcome["sets"][1]["problems"] == []
    assert any("problem" in line for line in pi.pilot_checks(outcome))


def test_an_existing_load_can_be_continued_and_an_unknown_one_is_an_error(tmp_path: Path) -> None:
    cfg = _build_test_config(tmp_path)
    app = create_app(config=cfg, detector=_StubApiDetector())  # type: ignore[arg-type]
    folder = _folder(tmp_path, "1,4,,set1.jpg,\n2,4,,set2.jpg,\n")
    for name, shade in (("set1.jpg", 60), ("set2.jpg", 90)):
        (folder / name).write_bytes(_encode_dummy_jpg_bytes(shade=shade))

    with TestClient(app) as client:
        first = pi.run_intake(client, folder, "TN01AB1234", party="A", grade="K", say=lambda *_: None)
        again = pi.run_intake(client, folder, "TN01AB1234", load_id=first["load_id"], say=lambda *_: None)
        assert again["load_id"] == first["load_id"]
        assert len(client.get(f"/loads/{first['load_id']}").json()["sets"]) == 2  # no extra sets
        with pytest.raises(RuntimeError, match="No load nothing_here"):
            pi.run_intake(client, folder, "X", load_id="nothing_here", say=lambda *_: None)


def _outcome(**overrides) -> dict:
    base = {"set": 1, "hand": 24, "video": 24, "photo_total": 24, "photo_new": 24, "new_by": None, "scale": "reference_board",
            "match_confident": None, "match_method": None, "status": "ok", "problems": [], "note": ""}
    sets = [
        base,
        {**base, "set": 2, "hand": 20, "video": 20, "photo_total": 44, "photo_new": 20, "new_by": "match", "match_confident": True,
         "match_method": "features"},
        {**base, "set": 3, "hand": 18, "video": 12, "photo_total": 62, "photo_new": 18, "new_by": "subtraction", "scale": None,
         "match_confident": False, "match_method": "pattern"},
    ]
    return {"load_id": "L1", "plate": "TN01", "load_status": "needs_review", "sets": sets, **overrides}


def test_the_pilot_checks_answer_the_pilot_questions() -> None:
    lines = pi.pilot_checks(_outcome())

    assert "Reference board found in 2 of 3 photos." in lines
    assert any("set 3: no board found" in line for line in lines)
    assert "Photos matched with the photo before in 1 of 2 pairs." in lines
    assert any("set 3: could not be matched reliably" in line for line in lines)
    assert "Bay camera within tolerance of the hand count in 2 of 3 sets." in lines
    assert any("set 3: camera 12, hand 18 (-6)" in line for line in lines)


def test_the_hand_counts_are_written_in_the_layout_the_study_report_reads(tmp_path: Path) -> None:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    import study_report

    outcome = _outcome()
    outcome["sets"][2]["hand"] = None  # one set was not counted
    path = pi.write_truth(tmp_path, outcome, tape_cft=1210.5)
    truth = study_report.read_truth_csv(path)

    assert truth.sets == {("L1", 1): 24, ("L1", 2): 20}
    assert truth.tape_cft == {"L1": 1210.5} and truth.total_logs == {}  # no total when a set was not counted

    full = _outcome()
    truth = study_report.read_truth_csv(pi.write_truth(tmp_path, full, tape_cft=1210.5))
    assert truth.total_logs == {"L1": 62}
    assert (tmp_path / "pilot_truth.csv").read_text(encoding="utf-8").splitlines()[0] == "load_id,set,true_logs,tape_cft,note"


@pytest.mark.login
def test_the_intake_signs_in_with_an_office_account(tmp_path: Path, monkeypatch) -> None:
    app = create_app(config=_build_test_config(tmp_path), detector=_StubApiDetector())  # type: ignore[arg-type]
    office = TestClient(app, base_url="http://localhost:8000", client=("127.0.0.1", 50000))
    assert office.post("/setup", json={"name": "Asha", "password": "teak-and-rope"}).status_code == 200
    assert office.post("/people", json={"name": "Ravi", "password": "nine-tall-pines", "role": "yard"}).status_code == 200
    folder = _folder(tmp_path, "1,4,,set1.jpg,\n")
    (folder / "set1.jpg").write_bytes(_encode_dummy_jpg_bytes())

    for name, password, message in (("", "", "--name"), ("Asha", "wrong", "Could not sign in"), ("Ravi", "nine-tall-pines", "office account")):
        monkeypatch.setenv("TIMBER_PASSWORD", password or "x")
        with pytest.raises(RuntimeError, match=message):
            pi.sign_in(TestClient(app, base_url="http://localhost:8000"), name)

    monkeypatch.setenv("TIMBER_PASSWORD", "teak-and-rope")
    client = TestClient(app, base_url="http://localhost:8000")
    pi.sign_in(client, "Asha")
    outcome = pi.run_intake(client, folder, "TN01AB1234", party="A", grade="K", say=lambda _text: None)
    assert outcome["sets"][0]["photo_total"] == 4 and not outcome["sets"][0]["problems"]


def test_the_command_prints_a_template_rejects_a_bad_folder_and_writes_its_files(tmp_path: Path, capsys, monkeypatch) -> None:
    assert pi.main(["--template"]) == 0
    assert capsys.readouterr().out.startswith("set,hand_count,video_file,photo_file,note")

    assert pi.main([str(tmp_path / "nowhere"), "--party", "SAMPLE", "--grade", "K"]) == 2
    assert "Cannot read the pilot folder" in capsys.readouterr().out

    cfg = _build_test_config(tmp_path)
    app = create_app(config=cfg, detector=_StubApiDetector())  # type: ignore[arg-type]
    folder = _folder(tmp_path, "1,4,,set1.jpg,\n")
    (folder / "set1.jpg").write_bytes(_encode_dummy_jpg_bytes())

    with TestClient(app) as test_client:
        class _Wrapper:
            """Stands in for httpx.Client(base_url=...) with the test app."""

            def __init__(self, *args, **kwargs) -> None:
                pass

            def __enter__(self):
                return test_client

            def __exit__(self, *exc) -> None:
                return None

        monkeypatch.setattr(pi.httpx, "Client", _Wrapper)
        with pytest.raises(SystemExit):  # a load needs its party and grade
            pi.main([str(folder), "--party", "SAMPLE"])
        assert pi.main([str(folder), "--party", "SAMPLE", "--grade", "K", "--tape-cft", "300"]) == 0

    out = capsys.readouterr().out
    assert "Started load TN01AB1234_" in out and "Reference board found in 0 of 1 photos." in out and "Next: open" in out
    result = json.loads((folder / "pilot_result.json").read_text(encoding="utf-8"))
    assert result["plate"] == "TN01AB1234" and result["sets"][0]["hand"] == 4
    assert (folder / "pilot_truth.csv").is_file()
