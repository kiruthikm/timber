"""The yard over HTTP: who may do what, what is refused and how, and the files that come out."""

from __future__ import annotations

import csv
import io
from pathlib import Path
import re
import time

from fastapi.testclient import TestClient
import pytest

from src.api import create_app
from src.schemas import load_settings
from src.yard.app import Yard
from tests.yard_kit import end_jpg, find_patches, new_key, read_xlsx, truck_jpg
from tests.yard_scenes import ColourSam

SETTINGS = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"


class Phone:
    """What a phone does, over HTTP."""

    def __init__(self, folder: Path, login: bool = False) -> None:
        config = load_settings(SETTINGS)
        config.paths.outputs_dir = str(folder / "outputs")
        config.login.required = login
        self.app = create_app(config, ColourSam())
        self.yard: Yard = self.app.state.yard
        self.yard.dispatch._find_ends = find_patches
        self.http = TestClient(self.app, base_url="http://localhost:8000", client=("127.0.0.1", 50000))

    def ask(self, method: str, path: str, status: int = 200, **more):
        answer = self.http.request(method, f"/yard{path}", **more)
        assert answer.status_code == status, (answer.status_code, answer.text[:300])
        return answer.json() if "json" in answer.headers["content-type"] else answer

    def photo(self, path: str, jpg: bytes, status: int = 202, work: bool = True, **form):
        form = {"client_key": new_key("photo"), **form}
        answer = self.ask("POST", path, status, files={"file": ("IMG 1.jpg", jpg, "image/jpeg")}, data=form)
        if work and status == 202:
            self.yard.jobs.run_waiting()
        return answer

    def log(self, face: int, **more) -> dict:
        log = self.ask("POST", "/logs", 201, json={"client_key": new_key("log"), "length_m": 3.8, "species": "SAMPLE", **more})
        self.photo(f"/logs/{log['id']}/ends/A/photo", end_jpg(face))
        self.photo(f"/logs/{log['id']}/ends/B/photo", end_jpg(face + 500, 38, 34))
        return self.ask("POST", f"/logs/{log['id']}/register", json={})


@pytest.fixture
def phone(tmp_path) -> Phone:
    return Phone(tmp_path)


def test_the_whole_way_over_http(phone):
    zone = phone.ask("POST", "/zones", 201, json={"name": "North"})[0]["id"]
    logs = [phone.log(face, zone_id=zone) for face in (1, 2, 3)]
    assert [log["status"] for log in logs] == ["available"] * 3 and logs[0]["ends"]["A"]["accepted"]["diameter_cm"] == pytest.approx(37.95, rel=0.02)
    home = phone.ask("GET", "/home")
    assert home["yard_logs"] == 3 and home["today"]["registered"] == 3 and home["activity"][0]["text"] == "TL-000003 registered"

    loading = phone.ask("POST", "/loadings", 201, json={"client_key": new_key("load"), "truck": "tn 01 ab 1234", "zone_id": zone, "party": "Sample Traders"})
    path = f"/loadings/{loading['id']}"
    phone.photo(f"/scans/{loading['truck_scan']['id']}/photos", truck_jpg((1, 2)), view="rear")
    scan = phone.ask("POST", f"{path}/ground-scan", 201)
    assert phone.ask("POST", f"/scans/{scan['id']}/finish", 422, json={"complete": True})["code"] == "count_needed"
    assert phone.ask("POST", f"/scans/{scan['id']}/finish", json={"complete": True, "counted": 0})["counted"] == 0
    view = phone.ask("GET", path)
    assert [line["standing"] for line in view["result"]["lines"]] == ["verified", "verified", "inferred"]
    assert phone.ask("POST", f"{path}/approve", 422, json={"version": view["version"], "name": "Owner"})["code"] == "reason_needed"
    assert phone.ask("POST", f"{path}/approve", 422, json={"version": view["version"], "reason": "Fine"})["code"] == "name_needed"
    done = phone.ask("POST", f"{path}/approve", json={"version": view["version"], "name": "Owner", "reason": "Third log is inside"})
    assert done["status"] == "approved" and done["manifest"] == "DM-00001"
    assert phone.ask("GET", "/home")["today"]["trucks"] == 1 and phone.ask("GET", "/logs")["total"] == 0
    assert phone.ask("GET", "/logs", params={"status": "dispatched"})["total"] == 3


def test_a_photo_is_answered_at_once_and_measured_later(phone):
    log = phone.ask("POST", "/logs", 201, json={"client_key": "phone-0001"})
    sent = phone.photo(f"/logs/{log['id']}/ends/A/photo", end_jpg(1), work=False)
    assert sent["ends"]["A"]["latest"]["state"] == "waiting" and sent["ends"]["A"]["accepted"] is None
    phone.yard.jobs.run_waiting()
    end = phone.ask("GET", f"/logs/{log['id']}")["ends"]["A"]
    assert end["accepted"]["outline"] and phone.http.get(end["face"]["picture"]).headers["content-type"] == "image/jpeg"
    photo = phone.http.get(f"/yard/photos/{end['accepted']['photo_id']}?width=320")
    assert photo.status_code == 200 and "immutable" in photo.headers["cache-control"]
    assert phone.http.get(f"/yard/photos/{end['accepted']['photo_id']}/original").content == end_jpg(1)


def test_the_background_work_runs_with_the_app(phone):
    with phone.http:
        log = phone.ask("POST", "/logs", 201, json={"client_key": "phone-0001"})
        phone.photo(f"/logs/{log['id']}/ends/A/photo", end_jpg(1), work=False)
        for _ in range(100):
            if phone.ask("GET", f"/logs/{log['id']}")["ends"]["A"]["accepted"]:
                break
            time.sleep(0.1)
        else:
            pytest.fail("The photo was never measured.")
    assert phone.yard.jobs._threads == []


def test_refusals_carry_words_and_a_code(phone):
    first = phone.log(1)
    twin = phone.ask("POST", "/logs", 201, json={"client_key": "phone-0002", "length_m": 3.8})
    phone.photo(f"/logs/{twin['id']}/ends/A/photo", end_jpg(1, roll=30.0))
    phone.photo(f"/logs/{twin['id']}/ends/B/photo", end_jpg(900))
    refused = phone.ask("POST", f"/logs/{twin['id']}/register", 409, json={})
    assert refused["code"] == "twin" and first["code"] in refused["detail"]
    assert phone.ask("GET", "/logs/99", 404) == {"detail": "The log was not found.", "code": "not_found"}
    assert phone.photo(f"/logs/{twin['id']}/ends/A/photo", b"not a photo", 422)["code"] == "not_a_photo"
    assert phone.ask("PATCH", f"/logs/{first['id']}", 422, json={"version": first["version"], "length_m": 4})["code"] == "reason_needed"
    assert phone.ask("PATCH", f"/logs/{first['id']}", 409, json={"version": 1, "note": "x"})["code"] == "changed_meanwhile"


@pytest.mark.parametrize("method, path, body", [
    ("POST", "/logs", {"client_key": "x"}), ("POST", "/logs", {"client_key": "../../../etc"}), ("POST", "/loadings", {"client_key": "phone-0001"}),
    ("POST", "/logs/1/ends/C/tape", {"client_key": "phone-0001", "girth_cm": 100, "reason": "x"}), ("GET", "/logs?limit=5000", None), ("GET", "/logs?status=lost", None),
    ("GET", "/logs?sort=id;DROP%20TABLE%20logs", None), ("GET", "/reports/movements.xlsx?since=yesterday", None), ("POST", "/movements", {"log_ids": [], "zone_id": 1}),
])
def test_wrong_requests_are_refused(phone, method, path, body):
    phone.ask(method, path, 422, json=body)


@pytest.mark.parametrize("path", ["/files/pictures/ab/../../../timber.db", "/files/pictures/ab/%2e%2e%2f%2e%2e%2ftimber.db", "/files/pictures/ab/passwd", "/files/photos/ab/x.jpg", "/photos/77", "/photos/77/original"])
def test_only_our_own_pictures_are_handed_out(phone, path):
    assert phone.http.get(f"/yard{path}").status_code in (404, 422)


def test_a_photo_may_be_large_but_not_too_large(phone):
    phone.app.state.config.uploads.max_photo_mb = 11
    log = phone.ask("POST", "/logs", 201, json={"client_key": "phone-0001"})
    padded = end_jpg(1) + b"\0" * (10_500_000 - len(end_jpg(1)))
    phone.photo(f"/logs/{log['id']}/ends/A/photo", padded)  # over the 10 MB that other requests may have
    for path in (f"/logs/{log['id']}/ends/A/photo", "/identify", "/scans/1/photos", f"/logs/{log['id']}/views", f"/logs/{log['id']}/sides"):
        assert phone.http.post(f"/yard{path}", files={"file": ("a.jpg", b"\0" * 12_000_000)}).status_code == 413


def test_which_log_is_this(phone):
    log = phone.log(1)
    known = phone.photo("/identify", end_jpg(501, 38, 34, roll=50.0), 200)
    assert (known["state"], known["log"]["code"], known["end"]) == ("accepted", log["code"], "B") and "points agree" in known["reason"]
    stranger = phone.photo("/identify", end_jpg(9), 200)
    assert stranger["state"] == "unknown" and stranger["log"] is None and stranger["outline"]
    assert "%" not in known["reason"] + stranger["reason"]


def test_more_pictures_and_pictures_of_the_bark(phone):
    log = phone.log(1)
    phone.photo(f"/logs/{log['id']}/views", end_jpg(1, roll=20.0, light=0.8), 201, end="A")
    side = phone.photo(f"/logs/{log['id']}/sides", end_jpg(33), 201)
    assert [face["surface"] for face in side["more_faces"]] == ["side", "end"]
    assert phone.photo("/identify", end_jpg(33), 200)["state"] == "unknown"  # the bark never decides


# --- files -------------------------------------------------------------------------------------------------------


@pytest.fixture
def loaded(phone) -> dict:
    """Two logs on an approved truck, one with a species that tries to be a formula."""
    phone.log(1, species="=1+1")
    phone.log(2)
    loading = phone.ask("POST", "/loadings", 201, json={"client_key": new_key("load"), "truck": "TN01AB1234", "party": "+Sample"})
    phone.photo(f"/scans/{loading['truck_scan']['id']}/photos", truck_jpg((1, 2)))
    version = phone.ask("GET", f"/loadings/{loading['id']}")["version"]
    return phone.ask("POST", f"/loadings/{loading['id']}/approve", json={"version": version, "name": "Owner", "reason": "Two logs only"})


def test_the_manifest_as_excel_can_be_checked(phone, loaded):
    answer = phone.ask("GET", f"/loadings/{loaded['id']}/manifest.xlsx")
    assert "DM-00001_TN01AB1234.xlsx" in answer.headers["content-disposition"]
    page = read_xlsx(answer.content)
    top = next(int(ref[1:]) for ref, (value, _) in page.items() if value == "No")
    row = top + 1
    assert page[f"B{row}"][0] == "TL-000001" and page[f"J{row}"][1] == f"H{row}*H{row}*I{row}/160000" and page[f"K{row}"][1] == f"J{row}*35.315"
    lines = phone.ask("GET", f"/loadings/{loaded['id']}/manifest")["lines"]
    assert page[f"K{row}"][0] == pytest.approx(lines[0]["girth_cm"] ** 2 * lines[0]["length_m"] / 160000 * 35.315)
    assert sum(line["cft"] for line in lines) == pytest.approx(loaded["result"]["totals"]["confirmed_cft"])
    assert page[f"C{row}"] == ("=1+1", None)  # a text, not a formula
    total = next(int(ref[1:]) for ref, (value, _) in page.items() if str(value).startswith("Confirmed CFT"))
    assert page[f"K{total}"][0] == pytest.approx(loaded["result"]["totals"]["confirmed_cft"]) and page[f"K{total}"][1] == f"K{total - 3}+K{total - 2}"
    assert page[f"A{total - 3}"] == (2.0, f'COUNTIF(L{row}:L{row + 1},"Verified by the wood")')
    text = " ".join(str(value) for value, _ in page.values())
    assert "Two logs only" in text and "not confirmed yet" in text
    assert "not load from one zone" in " ".join(str(value) for value, _ in read_xlsx(answer.content, 2).values())


def test_the_manifest_as_csv_and_as_a_tally(phone, loaded):
    rows = list(csv.DictReader(io.StringIO(phone.ask("GET", f"/loadings/{loaded['id']}/manifest.csv").content.decode("utf-8-sig"))))
    assert len(rows) == 2 and rows[0]["Species"] == "'=1+1" and rows[0]["Formula"] == "hoppus-whole-girth/1" and rows[0]["Approved by"] == "Owner"
    page = read_xlsx(phone.ask("GET", f"/loadings/{loaded['id']}/tally.xlsx").content)
    assert [page[ref][0] for ref in ("B3", "C3", "D3")] == [1, 3.8, int(rows[0]["Girth cm"])]


def test_every_report_comes_out(phone, loaded):
    names = phone.ask("GET", "/reports")
    assert len(names) == 7
    for name in names:
        page = read_xlsx(phone.ask("GET", f"/reports/{name}.xlsx").content)
        rows = list(csv.reader(io.StringIO(phone.ask("GET", f"/reports/{name}.csv").content.decode("utf-8-sig"))))
        assert page["A1"][0] == rows[0][0] and max(int(re.sub("[A-Z]", "", ref)) for ref in page) == len(rows)
    movements = phone.ask("GET", "/reports/movements.json")["rows"]
    assert [row[2] for row in movements].count("Dispatched") == 2 and phone.ask("GET", "/reports/movements.json?since=2099-01-01")["rows"] == []
    recognition = phone.ask("GET", "/reports/recognition.json")["rows"]
    assert {row[6] for row in recognition} == {"Accepted match"} and all(row[9] >= 25 for row in recognition)
    phone.ask("GET", "/reports/everything.xlsx", 404)


# --- who may do what ---------------------------------------------------------------------------------------------


@pytest.mark.login
def test_the_yard_registers_and_the_office_releases(tmp_path):
    phone = Phone(tmp_path, login=True)
    assert phone.http.get("/yard/home").status_code == 401 and phone.http.post("/yard/logs", json={"client_key": "phone-0001"}).status_code == 401
    phone.http.post("/setup", json={"name": "Owner", "password": "a-long-password"})
    assert phone.http.post("/people", json={"name": "Ravi", "password": "another-password", "role": "yard"}).status_code in (200, 201)
    log = phone.log(1)
    assert phone.ask("GET", f"/logs/{log['id']}")["created_by"] == "Owner" and phone.ask("GET", "/settings")["office"]

    phone.http.post("/session", json={"name": "Ravi", "password": "another-password"})
    second = phone.log(2)
    assert second["created_by"] == "Ravi" and not phone.ask("GET", "/settings")["office"]
    loading = phone.ask("POST", "/loadings", 201, json={"client_key": new_key("load"), "truck": "TN01AB1234"})
    phone.photo(f"/scans/{loading['truck_scan']['id']}/photos", truck_jpg((1, 2)))
    version = phone.ask("GET", f"/loadings/{loading['id']}")["version"]
    for method, path in (("POST", f"/loadings/{loading['id']}/approve"), ("POST", f"/loadings/{loading['id']}/reopen"), ("POST", f"/logs/{second['id']}/void"), ("GET", "/reports"), ("GET", "/reports/inventory.xlsx"), ("DELETE", "/zones/1")):
        assert phone.ask(method, path, 403, json={"version": version, "reason": "I want to"})["code"] == "office_only"
    unfinished = phone.ask("POST", "/logs", 201, json={"client_key": "phone-0009"})
    assert phone.ask("POST", f"/logs/{unfinished['id']}/void", json={"reason": "Wrong log"})["status"] == "void"

    phone.http.post("/session", json={"name": "Owner", "password": "a-long-password"})
    done = phone.ask("POST", f"/loadings/{loading['id']}/approve", json={"version": version, "reason": "No zone was set", "name": "Somebody else"})
    assert done["ended_by"] == "Owner"  # the account, not a name that was typed
