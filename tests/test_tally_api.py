"""Tests for POST /compare/tally: the page sends the photo's log sizes and the team's tally sheet."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.export_xlsx import SheetLog, build_log_sheet
from src.schemas import AppConfig

DIAMETERS_CM = [24.0, 26.5, 28.5, 29.0, 30.5, 27.0, 31.2, 25.4]


def _app(tmp_path: Path, **rear_audit: float):
    cfg = AppConfig()
    cfg.paths.outputs_dir = str(tmp_path / "outputs")
    cfg.paths.snapshots_dir = str(tmp_path / "outputs" / "snapshots")
    cfg.paths.reports_dir = str(tmp_path / "outputs" / "reports")
    for key, value in rear_audit.items():
        setattr(cfg.rear_audit, key, value)
    return create_app(config=cfg, detector=SimpleNamespace(device="cpu", is_fp16=False))  # type: ignore[arg-type]


def _sheet_bytes(diameters_cm: list[float] = DIAMETERS_CM) -> tuple[bytes, str]:
    built = build_log_sheet([SheetLog(d) for d in diameters_cm], 3.8, vehicle="TN01AB1234", party="SAMPLE TIMBER", date_text="15.01.2026")
    return built.content, built.filename


def _post(client: TestClient, *, content: bytes, name: str = "tally.xlsx", sizes=None, **form: object):
    sizes = [d / 0.4 for d in DIAMETERS_CM] if sizes is None else sizes
    data = {"diameters_px": json.dumps(sizes), **{k: str(v) for k, v in form.items()}}
    return client.post("/compare/tally", data=data, files={"file": (name, content, "application/octet-stream")})


def test_the_sheet_and_the_photo_are_compared_and_the_answer_names_both(tmp_path: Path) -> None:
    content, name = _sheet_bytes()
    with TestClient(_app(tmp_path)) as client:
        resp = _post(client, content=content, name=name, cm_per_px=0.4)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["sheet"]["filename"] == "1234._15.01.2026.xlsx"  # the upload's name, made safe
    assert body["sheet"]["logs"] == 8 and "SAMPLE TIMBER" in body["sheet"]["heading"]
    comparison = body["comparison"]
    assert (comparison["photo_count"], comparison["tally_count"], comparison["count_difference"]) == (8, 8, 0)
    assert comparison["scale"]["cm_per_px"] == 0.4
    assert abs(comparison["scale"]["cft_difference_pct"]) < 3  # girths are rounded to whole cm on the sheet
    assert comparison["notes"] and "matches the sheet (8)" in comparison["notes"][0]


def test_without_a_scale_only_the_count_and_shape_come_back(tmp_path: Path) -> None:
    content, name = _sheet_bytes()
    with TestClient(_app(tmp_path)) as client:
        resp = _post(client, content=content, name=name)
    assert resp.status_code == 200, resp.text
    assert resp.json()["comparison"]["scale"] is None


def test_a_log_length_sent_with_the_request_replaces_the_sheets(tmp_path: Path) -> None:
    content, name = _sheet_bytes()
    with TestClient(_app(tmp_path)) as client:
        plain = _post(client, content=content, name=name, cm_per_px=0.4).json()["comparison"]["scale"]["photo_cft"]
        longer = _post(client, content=content, name=name, cm_per_px=0.4, log_length_m=7.6).json()["comparison"]
    assert longer["length_m"] == pytest.approx(7.6)
    assert longer["scale"]["photo_cft"] == pytest.approx(plain * 2, rel=1e-3)


def test_the_configured_correction_factor_is_applied_like_on_the_page(tmp_path: Path) -> None:
    content, name = _sheet_bytes()
    with TestClient(_app(tmp_path)) as plain_client:
        plain = _post(plain_client, content=content, name=name, cm_per_px=0.4).json()["comparison"]
    with TestClient(_app(tmp_path, volume_correction_factor=1.1)) as client:
        corrected = _post(client, content=content, name=name, cm_per_px=0.4).json()["comparison"]
    assert corrected["scale"]["photo_cft"] == pytest.approx(plain["scale"]["photo_cft"] * 1.1, rel=1e-3)
    assert "correction factor 1.1" in " ".join(corrected["notes"])


def test_the_configured_thin_limit_decides_which_photo_logs_count_as_thin(tmp_path: Path) -> None:
    content, name = _sheet_bytes()
    sizes = [d / 0.4 for d in DIAMETERS_CM]
    sizes[0] = sizes[3] * 0.6  # one log far smaller than the rest
    with TestClient(_app(tmp_path, thin_diameter_ratio=0.75)) as client:
        strict = _post(client, content=content, name=name, sizes=sizes).json()["comparison"]["thin"]
    with TestClient(_app(tmp_path, thin_diameter_ratio=0.5)) as client:
        loose = _post(client, content=content, name=name, sizes=sizes).json()["comparison"]["thin"]
    assert strict["photo_below_limit"] == 1 and loose["photo_below_limit"] == 0


def test_the_file_name_in_the_answer_cannot_carry_a_path(tmp_path: Path) -> None:
    content, _ = _sheet_bytes()
    with TestClient(_app(tmp_path)) as client:
        for name in ("..\\..\\secret folder\\tally sheet.xlsx", "../../secret folder/tally sheet.xlsx", "C:\\secret/tally sheet.xlsx"):
            resp = _post(client, content=content, name=name)
            assert resp.status_code == 200
            assert resp.json()["sheet"]["filename"] == "tally_sheet.xlsx", name


def test_problems_in_the_sheet_are_passed_on_as_warnings(tmp_path: Path) -> None:
    csv_text = "LOG NO,LEN,GIRTH\n1,3.8,88\n1,3.8,90\n2,3.8,oops\n3,3.8,91\n"
    with TestClient(_app(tmp_path)) as client:
        resp = _post(client, content=csv_text.encode(), name="t.csv", sizes=[70.0, 71.0, 72.0])
    assert resp.status_code == 200, resp.text
    warnings = resp.json()["sheet"]["warnings"]
    assert any("more than one row" in w for w in warnings) and any("Row 4" in w for w in warnings)
    assert resp.json()["sheet"]["logs"] == 3


@pytest.mark.parametrize(
    "sizes",
    ["not json", "[]", "{}", "[0]", "[-3]", '[true]', '["70"]', "[NaN]", json.dumps([70.0] * 2001)],
)
def test_a_photo_size_list_that_is_not_a_list_of_positive_numbers_is_refused(tmp_path: Path, sizes: str) -> None:
    content, name = _sheet_bytes()
    with TestClient(_app(tmp_path)) as client:
        resp = client.post("/compare/tally", data={"diameters_px": sizes}, files={"file": (name, content, "application/octet-stream")})
    assert resp.status_code == 400, resp.text
    assert "diameters_px" in resp.json()["detail"]


@pytest.mark.parametrize(
    ("content", "name", "message"),
    [
        (b"", "t.xlsx", "empty"),
        (b"hello there", "t.csv", "GIRTH"),
        (b"\xd0\xcf\x11\xe0" + b"\x00" * 32, "old.xls", "xls"),
        (b"PK\x03\x04 broken", "t.xlsx", "not an Excel"),
    ],
)
def test_a_file_that_is_not_a_tally_sheet_gets_a_plain_message(tmp_path: Path, content: bytes, name: str, message: str) -> None:
    with TestClient(_app(tmp_path)) as client:
        resp = _post(client, content=content, name=name)
    assert resp.status_code == 400, resp.text
    assert message in resp.json()["detail"]


def test_a_file_over_the_size_limit_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.api.TALLY_MAX_BYTES", 100)
    monkeypatch.setattr("src.tally_compare.MAX_FILE_BYTES", 100)
    with TestClient(_app(tmp_path)) as client:
        resp = _post(client, content=b"x" * 5000, name="t.csv")
    assert resp.status_code == 400 and "too large" in resp.json()["detail"]


@pytest.mark.parametrize("extra", [{"cm_per_px": 0}, {"cm_per_px": -1}, {"log_length_m": 0}, {"log_length_m": 31}])
def test_a_scale_or_length_that_is_not_positive_is_refused(tmp_path: Path, extra: dict) -> None:
    content, name = _sheet_bytes()
    with TestClient(_app(tmp_path)) as client:
        assert _post(client, content=content, name=name, **extra).status_code == 422


def test_the_request_needs_both_the_file_and_the_sizes(tmp_path: Path) -> None:
    content, name = _sheet_bytes()
    with TestClient(_app(tmp_path)) as client:
        assert client.post("/compare/tally", data={"diameters_px": "[70]"}).status_code == 422
        assert client.post("/compare/tally", files={"file": (name, content, "application/octet-stream")}).status_code == 422
    assert math.isfinite(sum(DIAMETERS_CM))  # the fixtures themselves are sound


def test_a_photo_count_larger_than_the_sizes_sent_counts_the_logs_without_an_outline(tmp_path: Path) -> None:
    content, name = _sheet_bytes()
    sizes = [d / 0.4 for d in DIAMETERS_CM][:6]  # two of the eight logs have no outline
    with TestClient(_app(tmp_path)) as client:
        resp = _post(client, content=content, name=name, sizes=sizes, cm_per_px=0.4, photo_count=8)
        too_few = _post(client, content=content, name=name, sizes=sizes, photo_count=3)
        zero = _post(client, content=content, name=name, sizes=sizes, photo_count=0)
    comparison = resp.json()["comparison"]
    assert resp.status_code == 200, resp.text
    assert (comparison["photo_count"], comparison["photo_sized"], comparison["count_difference"]) == (8, 6, 0)
    assert "2 of the photo's logs have no outline" in " ".join(comparison["notes"])
    assert too_few.status_code == 400 and "photo_count" in too_few.json()["detail"]
    assert zero.status_code == 422


def test_a_photo_chosen_as_the_sheet_gets_a_plain_400_not_a_server_error(tmp_path: Path) -> None:
    """Found by driving the real page: the photo itself picked as the tally sheet used to be a 500."""
    photo_like = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01" + bytes(range(256)) * 400
    with TestClient(_app(tmp_path), raise_server_exceptions=False) as client:
        for name in ("PHOTO-2026-01-20-10-00-00.jpg.jpeg", "photo.csv"):
            resp = _post(client, content=photo_like, name=name)
            assert resp.status_code == 400, (name, resp.text)
            assert resp.json()["detail"].startswith("That file")
