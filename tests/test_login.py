"""The login: what is closed, who may do what, and that guessing and tricks do not get in."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from src.accounts import AccountError, Accounts
from src.api import create_app
from src.login import COOKIE
from src.schemas import load_settings
from tests.stores import POSTGRES_URL, records_in

pytestmark = pytest.mark.login
GOOD, OTHER = "teak-and-rope", "nine-tall-pines"
HERE = ("127.0.0.1", 50000)


@pytest.fixture()
def app(tmp_path: Path):
    settings = yaml.safe_load(Path("config/settings.yaml").read_text(encoding="utf-8"))
    settings["paths"].update(outputs_dir=str(tmp_path / "out"), snapshots_dir=str(tmp_path / "out/s"), reports_dir=str(tmp_path / "out/r"))
    settings["database"]["sqlite_file"] = str(tmp_path / "private/timber.db")
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    return create_app(load_settings(path))


def _phone(app, address: str = "192.168.0.50") -> TestClient:
    return TestClient(app, base_url="http://192.168.0.199:8000", client=(address, 50000))


@pytest.fixture()
def office(app) -> TestClient:
    client = TestClient(app, base_url="http://localhost:8000", client=HERE)
    assert client.post("/setup", json={"name": "Asha", "password": GOOD}).status_code == 200
    return client


@pytest.fixture()
def yard(app, office: TestClient) -> TestClient:
    assert office.post("/people", json={"name": "Ravi K", "password": OTHER, "role": "yard"}).status_code == 200
    client = _phone(app)
    assert client.post("/session", json={"name": "ravi  k", "password": OTHER}).json()["person"] == {"name": "Ravi K", "role": "yard"}
    return client


def test_every_address_is_closed_without_a_sign_in(app, office: TestClient) -> None:
    stranger = _phone(app)
    opened = set()
    addresses = {(getattr(route, "path", ""), method) for route in app.routes for method in getattr(route, "methods", None) or {"GET"}}
    addresses |= {(path, method.upper()) for path, methods in app.openapi()["paths"].items() for method in methods}
    assert {("/people", "POST"), ("/people/{name}", "PATCH"), ("/account/password", "PUT"), ("/loads", "GET"), ("/outputs", "GET")} <= addresses
    for path, method in sorted(addresses):
        path = re.sub(r"\{[^}]*\}", "1", path)
        if path:
            answer = stranger.request(method, path, follow_redirects=False)
            if answer.status_code not in (401, 303):
                opened.add(path)
    assert opened <= {"/", "/session", "/setup", "/health", "/phone/1", "/sw.js"}
    for path in ("/outputs/x.jpg", "/loads", "/docs", "/openapi.json", "/phone/../loads", "/phone/%2e%2e/loads", "/nothing"):
        assert stranger.get(path, follow_redirects=False).status_code in (401, 404), path


def test_the_first_account_is_only_made_on_this_computer_and_once(app) -> None:
    body = {"name": "Mallory", "password": GOOD}
    phone = _phone(app)
    assert phone.get("/session").json() == {"login": True, "person": None, "setup": "elsewhere"}
    assert phone.post("/setup", json=body).status_code == 403
    # A page elsewhere that points its own name at this computer
    assert TestClient(app, base_url="http://evil.example:8000", client=HERE).post("/setup", json=body).status_code == 403
    here = TestClient(app, base_url="http://localhost:8000", client=HERE)
    assert here.get("/session").json()["setup"] == "here"
    assert here.post("/setup", json=body).status_code == 200
    assert here.post("/setup", json={"name": "Second", "password": GOOD}).status_code == 400


def test_yard_and_office_may_do_different_things(office: TestClient, yard: TestClient) -> None:
    load = {"plate": "TN 1", "party": "SAMPLE", "grade": "K", "stacks": 1, "photo_scope": "set_only"}
    assert yard.post("/loads", json=load).status_code == 200
    assert yard.get("/loads").status_code == yard.get("/size-board.pdf").status_code == 200
    for method, path in (("GET", "/people"), ("POST", "/people"), ("DELETE", "/people/Asha"), ("GET", "/live"), ("POST", "/analyze/stream"),
                         ("POST", "/live/stream"), ("DELETE", "/loads/x/sign-off"), ("GET", "/docs"), ("GET", "/phone-address")):
        assert yard.request(method, path).status_code == 403, path
    assert yard.get("/tools", follow_redirects=False).status_code == 303
    assert office.get("/tools").status_code == office.get("/people").status_code == office.get("/phone-address").status_code == 200


def test_the_name_on_a_sign_off_is_the_one_signed_in(yard: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.loads import LoadStore

    names = []
    real = LoadStore.sign_off
    monkeypatch.setattr(LoadStore, "sign_off", lambda self, load_id, name, sheet: (names.append(name), real(self, load_id, name, sheet))[1])
    load = yard.post("/loads", json={"plate": "TN 1", "party": "C", "grade": "K", "stacks": 1, "photo_scope": "set_only"}).json()
    load_id = load.get("load_id") or load["load"]["load_id"]
    yard.put(f"/loads/{load_id}/sign-off", json={"name": "Asha"})
    assert names == ["Ravi K"]


def test_other_sites_cannot_use_somebodys_sign_in(yard: TestClient) -> None:
    body = {"plate": "TN 1", "party": "A", "grade": "K"}
    for headers in ({"origin": "http://evil.example"}, {"origin": "null"}, {"origin": "http://192.168.0.199:9000"}, {"sec-fetch-site": "cross-site"}):
        assert yard.post("/loads", json=body, headers=headers).status_code == 403
    assert yard.post("/loads", json=body, headers={"origin": "http://192.168.0.199:8000"}).status_code == 200
    answer = yard.get("/")
    assert answer.headers["x-frame-options"] == "DENY"


def test_the_cookie_is_hidden_from_pages_and_ends_with_the_sign_out(app, yard: TestClient) -> None:
    fresh = _phone(app, "192.168.0.51").post("/session", json={"name": "Ravi K", "password": OTHER})
    cookie = fresh.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    token = yard.cookies[COOKIE]
    assert yard.delete("/session").status_code == 200
    copied = _phone(app)
    assert copied.get("/loads", headers={"cookie": f"{COOKIE}={token}"}).status_code == 401
    assert copied.get("/loads", headers={"cookie": f"{COOKIE}=guess"}).status_code == 401


def test_behind_https_the_cookie_is_secure_and_phones_get_the_https_address(app, office: TestClient) -> None:
    """As uvicorn passes it on from a trusted HTTPS proxy: https, and the visitor's own address."""
    client = TestClient(app, base_url="https://timber.example.com", client=("203.0.113.7", 50000))
    assert client.post("/setup", json={"name": "Eve", "password": "a long password"}).status_code == 403
    signed_in = client.post("/session", json={"name": "Asha", "password": GOOD})
    assert signed_in.status_code == 200 and "secure" in signed_in.headers["set-cookie"].lower()
    link = client.get("/phone-address").json()
    assert link["url"] == "https://timber.example.com/" and link["open"] and link["qr"]


def test_guessing_is_slowed_down(app, office: TestClient) -> None:
    phone = _phone(app)
    wrong = {"name": "Asha", "password": "not-this-one"}
    assert [phone.post("/session", json=wrong).status_code for _ in range(11)] == [400] * 10 + [429]
    assert phone.post("/session", json={"name": "Asha", "password": GOOD}).status_code == 429
    second = _phone(app, "192.168.0.51")
    assert second.post("/session", json={"name": "Asha", "password": GOOD}).status_code == 200


def test_a_wrong_name_and_a_wrong_password_look_the_same(app, office: TestClient) -> None:
    phone = _phone(app)
    answers = [phone.post("/session", json={"name": name, "password": "not-this-one"}).json() for name in ("Asha", "Nobody")]
    assert answers[0] == answers[1]


def test_changing_removing_and_resetting_end_sign_ins(app, office: TestClient, yard: TestClient) -> None:
    second = _phone(app, "192.168.0.51")
    second.post("/session", json={"name": "Ravi K", "password": OTHER})
    assert yard.put("/account/password", json={"old": "wrong-one", "new": "seven-oak-logs"}).status_code == 400
    assert yard.put("/account/password", json={"old": OTHER, "new": "seven-oak-logs"}).status_code == 200
    assert (yard.get("/loads").status_code, second.get("/loads").status_code) == (200, 401)
    assert office.patch("/people/Ravi K", json={"password": "eight-oak-logs"}).status_code == 200
    assert yard.get("/loads").status_code == 401
    assert yard.post("/session", json={"name": "Ravi K", "password": "eight-oak-logs"}).status_code == 200
    assert office.delete("/people/Ravi K").json() == {"people": [{"name": "Asha", "role": "office"}]}
    assert yard.get("/loads").status_code == 401
    assert office.delete("/people/Asha").status_code == office.patch("/people/Asha", json={"role": "yard"}).status_code == 400


def test_the_record_holds_no_password_or_token(tmp_path: Path) -> None:
    records = records_in(tmp_path)
    accounts = Accounts(records, days=1)
    token = accounts.sign_in(accounts.add("Asha", GOOD, "office"))
    text = records.get("accounts", "all")
    assert GOOD not in text and token not in text
    assert accounts.who(token).name == "Asha"
    data = json.loads(text)
    next(iter(data["sign_ins"].values()))["until"] = 0
    records.put("accounts", "all", json.dumps(data))
    assert accounts.who(token) is None, "an old sign-in ends"
    records.put("accounts", "all", "{")
    with pytest.raises(ValueError):
        accounts.people()


@pytest.mark.parametrize("name, password", [("Asha", "short"), ("Asha", "password1"), ("Asha", "asha2026"), ("Asha", "aaaaaaaaaa"), ("", GOOD), ("..", GOOD), ("a/b", GOOD)])
def test_weak_passwords_and_odd_names_are_refused(tmp_path: Path, name: str, password: str) -> None:
    with pytest.raises(AccountError):
        Accounts(records_in(tmp_path), days=1).add(name, password, "office")


@pytest.mark.skipif(bool(POSTGRES_URL), reason="about the SQLite file")
def test_the_database_file_may_not_be_handed_out(tmp_path: Path) -> None:
    settings = yaml.safe_load(Path("config/settings.yaml").read_text(encoding="utf-8"))
    settings["paths"]["outputs_dir"] = str(tmp_path)
    settings["database"]["sqlite_file"] = str(tmp_path / "timber.db")
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    with pytest.raises(ValueError, match="sqlite_file"):
        create_app(load_settings(path))
