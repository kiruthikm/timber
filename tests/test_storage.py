"""The database layer: every test here runs on SQLite, and on Postgres when TIMBER_TEST_POSTGRES_URL is set."""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from scripts.copy_records import copy, main, read_files
from src.accounts import Accounts
from src.api import create_app
from src.loads import LoadStore
from src.schemas import DatabaseConfig
from src.storage import PostgresRecords, SqliteRecords, StorageError, open_records
from tests.stores import POSTGRES_URL, postgres_for
from test_api import _build_test_config, _StubApiDetector


@pytest.fixture(params=["sqlite", "postgres"])
def make(request: pytest.FixtureRequest, tmp_path: Path):
    """Opens the database of this name; opening it twice gives two copies of the app on the same records."""
    if request.param == "sqlite":
        return lambda name="a": SqliteRecords(tmp_path / f"{name}.db")
    if not POSTGRES_URL:
        pytest.skip("TIMBER_TEST_POSTGRES_URL is not set")
    return lambda name="a": postgres_for(tmp_path / name)


def test_records_are_kept_apart_by_kind_and_replaced_by_key(make) -> None:
    records = make()
    assert records.get("loads", "x") is None and records.all("loads") == {}
    body = '{"party": "தேக்கு ? %s \' \\u0000"}'
    records.put("loads", "x", "old")
    records.put("loads", "x", body)
    records.put("loads", "a", "2")
    records.put("accounts", "x", "3")
    assert make().get("loads", "x") == body
    assert list(make().all("loads").items()) == [("a", "2"), ("x", body)]


def test_a_change_is_saved_whole_or_not_at_all(make) -> None:
    records = make()
    records.put("loads", "x", "1")
    with pytest.raises(KeyError):
        with records.change("loads"):
            records.put("loads", "x", "2")
            records.put("loads", "y", "2")
            assert records.get("loads", "x") == "2"
            raise KeyError
    assert records.all("loads") == {"x": "1"}
    with records.change("loads"), records.change("loads"):
        records.put("loads", "x", "3")
    assert records.all("loads") == {"x": "3"}


def test_people_changing_a_load_at_once_do_not_lose_each_others_work(make) -> None:
    first = LoadStore(make())
    load = first.create("TN 1")

    def add() -> None:
        store = LoadStore(make())
        for _ in range(5):
            store.add_set(load.load_id)

    threads = [threading.Thread(target=add) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert [s.index for s in first.get(load.load_id).sets] == list(range(1, 31))


def test_only_one_first_account_can_be_made(make) -> None:
    made = []

    def add(name: str) -> None:
        try:
            made.append(Accounts(make(), 1).add(name, "teak-and-rope", "office", first_only=True).name)
        except ValueError:
            pass

    threads = [threading.Thread(target=add, args=(f"Asha {n}",)) for n in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(made) == 1 and [p.name for p in Accounts(make(), 1).people()] == made


def test_copying_moves_every_record_and_replaces_nothing(make, tmp_path: Path) -> None:
    old = SqliteRecords(tmp_path / "old.db")
    load = LoadStore(old).create("TN 1", party="SAMPLE", grade="K", sets=2)
    token = Accounts(old, 1).sign_in(Accounts(old, 1).add("Asha", "teak-and-rope", "office"))
    records = {kind: old.all(kind) for kind in ("loads", "accounts")}
    target = make("new")
    copy(records, target)
    copy(records, target)  # again does no harm
    assert LoadStore(target).get(load.load_id) == load
    assert Accounts(target, 1).who(token).name == "Asha"

    LoadStore(target).add_set(load.load_id)
    with pytest.raises(ValueError, match="already has other loads"):
        copy(records, target)
    assert len(LoadStore(target).get(load.load_id).sets) == 3
    with pytest.raises(ValueError, match="damaged"):
        copy({"loads": {"x": "{"}, "accounts": {}}, make("other"))
    assert make("other").all("loads") == {}


def test_the_files_of_older_versions_can_be_read(tmp_path: Path) -> None:
    store = SqliteRecords(tmp_path / "a.db")
    load = LoadStore(store).create("TN 1")
    (tmp_path / "loads").mkdir()
    (tmp_path / "loads" / f"{load.load_id}.json").write_text(load.model_dump_json(indent=2), encoding="utf-8")
    found = read_files(tmp_path / "loads", tmp_path / "none.json")
    assert list(found["loads"]) == [load.load_id] and found["accounts"] == {}


def test_the_setting_chooses_the_database(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("src.storage.PROJECT_ROOT", tmp_path)
    assert isinstance(open_records(DatabaseConfig()), SqliteRecords)
    with pytest.raises(ValueError, match="TIMBER_DATABASE_URL"):
        open_records(DatabaseConfig(use="postgres"))
    pytest.importorskip("psycopg")
    (tmp_path / ".env").write_text("TIMBER_DATABASE_URL=postgresql://me:secret@db.example.com/timber\n", encoding="utf-8")
    remote = open_records(DatabaseConfig(use="postgres"))
    assert isinstance(remote, PostgresRecords) and "sslmode=require" in remote._address
    assert "sslmode" not in PostgresRecords("postgresql://me@localhost/timber")._address
    assert "sslmode=verify-full" in PostgresRecords("postgresql://me@h.example/t?sslmode=verify-full")._address
    with pytest.raises(ValueError) as error:
        PostgresRecords("postgresql://me:secret@[bad")
    assert "secret" not in str(error.value)


def test_a_damaged_database_is_an_error_and_not_an_empty_app(tmp_path: Path) -> None:
    (tmp_path / "a.db").write_bytes(b"not a database " * 100)
    with pytest.raises(StorageError):
        Accounts(SqliteRecords(tmp_path / "a.db"), 1).people()


@pytest.mark.login
def test_the_page_is_told_when_the_database_cannot_be_reached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    broken = SqliteRecords(tmp_path / "a.db")
    broken.path.write_bytes(b"not a database " * 100)
    monkeypatch.setattr("src.api.open_records", lambda _config: broken)
    with TestClient(create_app(config=_build_test_config(tmp_path), detector=_StubApiDetector())) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/session").status_code == 503
        answer = client.get("/loads", headers={"cookie": "timber_session=x"})
    assert answer.status_code == 503 and "database" in answer.json()["detail"]


def test_the_copy_command_reports_and_does_not_write_over(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setattr("src.storage.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("scripts.copy_records.PROJECT_ROOT", tmp_path)
    load = LoadStore(SqliteRecords(tmp_path / "x.db")).create("TN 1")
    folder = tmp_path / "data/outputs/loads"
    folder.mkdir(parents=True)
    (folder / f"{load.load_id}.json").write_text(load.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["copy_records.py", "--from", "files", "--to", "sqlite", "--accounts-file", str(tmp_path / "none"),
                                      "--config", str(Path(__file__).parent.parent / "config/settings.yaml")])
    assert main() == 0 and "1 load(s) and 0 account(s)" in capsys.readouterr().out
    assert LoadStore(SqliteRecords(tmp_path / "data/private/timber.db")).get(load.load_id) == load
    LoadStore(SqliteRecords(tmp_path / "data/private/timber.db")).add_set(load.load_id)
    assert main() == 1 and "Nothing was copied" in capsys.readouterr().err
