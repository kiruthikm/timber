"""What the database itself refuses, whatever the code above it does."""

from __future__ import annotations

import threading

import pytest

from src.storage import StorageError
from src.yard.database import MIGRATIONS, Clash, Tables, YardDatabase, now
from tests.stores import records_in


@pytest.fixture
def db(tmp_path) -> YardDatabase:
    return YardDatabase(records_in(tmp_path))


def add_log(q: Tables, code: str, status: str = "incomplete", **more) -> int:
    if status not in ("incomplete", "void"):
        more = {"cft": 5.0, "registered_at": now(), **more}
    return q.insert("logs", code=code, client_key=f"key-{code}", status=status, created_at=now(), created_by="Ravi", **more)


def add_session(q: Tables, code: str, truck: int, status: str = "open") -> int:
    return q.insert("sessions", code=code, client_key=f"key-{code}", truck_id=truck, status=status, started_at=now(), started_by="Ravi")


def add_truck(q: Tables, plate: str = "TN01AB1234") -> int:
    return q.insert("trucks", plate=plate, created_at=now())


def test_the_tables_are_made_once_and_kept(db, tmp_path):
    with db.change() as q:
        add_log(q, "TL-1")
    with YardDatabase(db.store).read() as q:
        assert q.value("SELECT code FROM logs") == "TL-1"
        assert q.value("SELECT MAX(version) FROM schema_version") == len(MIGRATIONS)


def test_a_database_of_an_older_version_is_brought_up_to_date(db, monkeypatch):
    with monkeypatch.context() as older:
        older.setattr("src.yard.database.MIGRATIONS", MIGRATIONS[:1])
        with YardDatabase(db.store).change() as q:
            add_log(q, "TL-1")
            zone = q.insert("zones", name="North", created_at=now(), created_by="Ravi")
            q.insert("scans", kind="ground", zone_id=zone, started_at=now(), started_by="Ravi")
        assert YardDatabase(db.store).version() == 1
    with YardDatabase(db.store).read() as q:
        assert q.value("SELECT code FROM logs") == "TL-1" and q.one("SELECT complete, counted FROM scans") == {"complete": 0, "counted": None}
    assert YardDatabase(db.store).version() == len(MIGRATIONS)


def test_a_newer_database_is_not_touched(db):
    with db.change() as q:
        q.add("schema_version", version=999, applied_at=now())
    with pytest.raises(RuntimeError, match="newer"):
        with YardDatabase(db.store).read():
            pass


def test_the_old_records_are_left_alone(db):
    db.store.put("loads", "a", "{}")
    with db.change() as q:
        add_log(q, "TL-1")
    assert db.store.all("loads") == {"a": "{}"}


def test_a_failed_change_saves_nothing(db):
    with pytest.raises(ZeroDivisionError):
        with db.change() as q:
            assert q.next_number("log") == 1
            add_log(q, "TL-1")
            1 / 0
    with db.change() as q:
        assert q.value("SELECT COUNT(*) FROM logs") == 0
        assert q.next_number("log") == 1  # the number was not used up


@pytest.mark.parametrize("second", [
    lambda q: add_log(q, "TL-1"),
    lambda q: q.insert("logs", code="TL-2", client_key="key-TL-1", status="incomplete", created_at=now(), created_by="x"),
    lambda q: add_log(q, "TL-2", status="lost"),
    lambda q: add_log(q, "TL-2", zone_id=77),
    lambda q: q.insert("logs", code="TL-2", client_key="k2", status="available", created_at=now(), created_by="x"),  # no volume
    lambda q: q.insert("measurements", log_id=1, log_end="C", revision=1, client_key="m", source="tape", state="accepted", created_at=now(), created_by="x"),
    lambda q: q.insert("measurements", log_id=1, log_end="A", revision=1, client_key="m", source="photo", state="accepted", created_at=now(), created_by="x"),  # no photo
])
def test_wrong_rows_are_refused(db, second):
    with db.change() as q:
        add_log(q, "TL-1")
    with pytest.raises(Clash):
        with db.change() as q:
            second(q)


def test_an_end_has_one_measurement_that_counts(db):
    def measure(q, revision, state="accepted"):
        q.insert("measurements", log_id=1, log_end="A", revision=revision, client_key=f"m{revision}", source="tape", state=state, area_cm=30.0, created_at=now(), created_by="x")

    with db.change() as q:
        add_log(q, "TL-1")
        measure(q, 1, "replaced")
        measure(q, 2)
    with pytest.raises(Clash):
        with db.change() as q:
            measure(q, 3)


def test_a_log_cannot_be_on_two_trucks(db):
    with db.change() as q:
        add_log(q, "TL-1", "available")
        for number, plate in enumerate(("TN01AB1234", "TN01AB9999"), start=1):
            session = add_session(q, f"LS-{number}", add_truck(q, plate))
            q.insert("manifests", number=f"M-{number}", session_id=session, revision=1, state="issued", body="{}", issued_at=now(), issued_by="x")
        q.add("manifest_items", manifest_id=1, log_id=1, standing="verified", active=1)
    with pytest.raises(Clash):
        with db.change() as q:
            q.add("manifest_items", manifest_id=2, log_id=1, standing="verified", active=1)
    with db.change() as q:  # once the first manifest no longer holds it, it may go on another truck
        q.rows("UPDATE manifest_items SET active = 0 WHERE manifest_id = 1")
        q.add("manifest_items", manifest_id=2, log_id=1, standing="verified", active=1)


def test_a_truck_has_one_open_session(db):
    with db.change() as q:
        truck = add_truck(q)
        add_session(q, "LS-1", truck, "approved")
        add_session(q, "LS-2", truck)
    with pytest.raises(Clash):
        with db.change() as q:
            add_session(q, "LS-3", 1, "held")


def test_numbers_are_not_given_twice(db):
    """Several people registering at once: every log gets a number of its own, and none is left out."""
    taken: list[int] = []

    def register() -> None:
        for _ in range(5):
            with db.change() as q:
                taken.append(q.next_number("log"))

    threads = [threading.Thread(target=register) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(taken) == list(range(1, 21))


def test_what_is_read_together_belongs_together(db):
    def write() -> None:
        with db.change() as q:
            add_log(q, "TL-2")

    with db.change() as q:
        add_log(q, "TL-1")
    writer = threading.Thread(target=write)
    with db.read() as q:
        assert q.value("SELECT COUNT(*) FROM logs") == 1
        writer.start()
        writer.join(0.5)  # SQLite lets it wait, Postgres lets it save
        assert q.value("SELECT COUNT(*) FROM logs") == 1
    writer.join(20)
    with db.read() as q:
        assert q.value("SELECT COUNT(*) FROM logs") == 2


def test_a_mistake_in_a_statement_is_a_storage_error(db):
    with pytest.raises(StorageError):
        with db.read() as q:
            q.rows("SELECT nothing FROM nowhere")
