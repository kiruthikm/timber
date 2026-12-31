"""The tables of the yard, and the few helpers used to read and write them.

They are in the same database as the loads and accounts. What must never happen is refused by the database itself,
not only by the code: two logs with one number, two current measurements of one end, or one log on two trucks.
Rows are not deleted: a measurement, a decision or a manifest is replaced by a new row that says why.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import threading
from typing import Any, Iterator, Optional

from src.storage import Clash, RecordStore, Run

__all__ = ["Clash", "Tables", "YardDatabase", "now"]

Row = dict[str, Any]

# Each step is applied once, in order, and never edited afterwards: a change is a new step at the end.
# {id} and {blob} are written differently in SQLite and Postgres. Times are UTC texts, so they sort as they are.
MIGRATIONS: tuple[tuple[str, ...], ...] = (
    (
        "CREATE TABLE counters (name TEXT PRIMARY KEY, value INTEGER NOT NULL)",
        """CREATE TABLE zones (
            id {id}, name TEXT NOT NULL UNIQUE, created_at TEXT NOT NULL, created_by TEXT NOT NULL, closed_at TEXT)""",
        """CREATE TABLE trucks (id {id}, plate TEXT NOT NULL UNIQUE, note TEXT, created_at TEXT NOT NULL)""",
        """CREATE TABLE photos (
            id {id}, sha256 TEXT NOT NULL UNIQUE, file TEXT NOT NULL, name TEXT NOT NULL, bytes INTEGER NOT NULL,
            width INTEGER NOT NULL, height INTEGER NOT NULL, taken_at TEXT, camera TEXT, focal_35mm DOUBLE PRECISION,
            received_at TEXT NOT NULL, received_by TEXT NOT NULL)""",
        """CREATE TABLE sessions (
            id {id}, code TEXT NOT NULL UNIQUE, client_key TEXT NOT NULL UNIQUE, truck_id INTEGER NOT NULL REFERENCES trucks (id),
            status TEXT NOT NULL CHECK (status IN ('open', 'held', 'approved', 'delivered', 'cancelled')),
            zone_id INTEGER REFERENCES zones (id), party TEXT, note TEXT, reason TEXT,
            started_at TEXT NOT NULL, started_by TEXT NOT NULL, loaded_at TEXT, ended_at TEXT, ended_by TEXT,
            version INTEGER NOT NULL DEFAULT 1)""",
        "CREATE UNIQUE INDEX one_session_per_truck ON sessions (truck_id) WHERE status IN ('open', 'held')",
        """CREATE TABLE logs (
            id {id}, code TEXT NOT NULL UNIQUE, client_key TEXT NOT NULL UNIQUE,
            status TEXT NOT NULL CHECK (status IN ('incomplete', 'available', 'allocated', 'loading_observed',
                'loaded_inferred', 'verified', 'review', 'dispatched', 'delivered', 'void')),
            species TEXT, tag TEXT UNIQUE, note TEXT, zone_id INTEGER REFERENCES zones (id),
            length_m DOUBLE PRECISION CHECK (length_m > 0),
            diameter_cm DOUBLE PRECISION, chosen_end TEXT, girth_cm INTEGER, icbm DOUBLE PRECISION, cft DOUBLE PRECISION,
            formula TEXT, factor DOUBLE PRECISION, rule TEXT,
            created_at TEXT NOT NULL, created_by TEXT NOT NULL, registered_at TEXT, registered_by TEXT,
            same_as INTEGER REFERENCES logs (id), session_id INTEGER REFERENCES sessions (id), version INTEGER NOT NULL DEFAULT 1,
            CHECK (status IN ('incomplete', 'void') OR (cft IS NOT NULL AND registered_at IS NOT NULL)))""",
        "CREATE INDEX logs_by_status ON logs (status, id)",
        "CREATE INDEX logs_by_zone ON logs (zone_id, status)",
        "CREATE INDEX logs_by_session ON logs (session_id)",
        """CREATE TABLE measurements (
            id {id}, log_id INTEGER NOT NULL REFERENCES logs (id), log_end TEXT NOT NULL CHECK (log_end IN ('A', 'B')),
            revision INTEGER NOT NULL, client_key TEXT NOT NULL UNIQUE,
            source TEXT NOT NULL CHECK (source IN ('photo', 'tape')), photo_id INTEGER REFERENCES photos (id),
            state TEXT NOT NULL CHECK (state IN ('waiting', 'refused', 'accepted', 'replaced', 'failed')),
            area_cm DOUBLE PRECISION, tape_cm DOUBLE PRECISION, narrowest_cm DOUBLE PRECISION, widest_cm DOUBLE PRECISION,
            error_cm DOUBLE PRECISION, reading TEXT, asked TEXT, twin TEXT, reason TEXT, created_at TEXT NOT NULL, created_by TEXT NOT NULL,
            UNIQUE (log_id, log_end, revision), CHECK (source = 'tape' OR photo_id IS NOT NULL))""",
        "CREATE UNIQUE INDEX one_measurement_per_end ON measurements (log_id, log_end) WHERE state = 'accepted'",
        "CREATE INDEX measurements_by_photo ON measurements (photo_id)",
        """CREATE TABLE fingerprints (
            id {id}, log_id INTEGER NOT NULL REFERENCES logs (id), surface TEXT NOT NULL CHECK (surface IN ('end', 'side')),
            log_end TEXT CHECK (log_end IN ('A', 'B')), photo_id INTEGER NOT NULL REFERENCES photos (id),
            measurement_id INTEGER REFERENCES measurements (id), outline TEXT NOT NULL, extractor TEXT NOT NULL,
            spots INTEGER NOT NULL, data {blob} NOT NULL, picture TEXT NOT NULL, quality TEXT NOT NULL, origin TEXT NOT NULL,
            created_at TEXT NOT NULL, retired_at TEXT)""",
        "CREATE INDEX fingerprints_by_log ON fingerprints (log_id)",
        """CREATE TABLE session_before (
            session_id INTEGER NOT NULL REFERENCES sessions (id), log_id INTEGER NOT NULL REFERENCES logs (id),
            PRIMARY KEY (session_id, log_id))""",
        """CREATE TABLE session_counts (
            session_id INTEGER NOT NULL REFERENCES sessions (id), source TEXT NOT NULL CHECK (source IN ('video', 'hand')),
            value INTEGER NOT NULL CHECK (value >= 0), made_at TEXT NOT NULL, made_by TEXT NOT NULL, PRIMARY KEY (session_id, source))""",
        """CREATE TABLE claims (
            session_id INTEGER NOT NULL REFERENCES sessions (id), log_id INTEGER NOT NULL REFERENCES logs (id),
            claim TEXT NOT NULL CHECK (claim IN ('expected', 'loading_seen', 'on_truck', 'not_on_truck')),
            reason TEXT, made_at TEXT NOT NULL, made_by TEXT NOT NULL, PRIMARY KEY (session_id, log_id))""",
        """CREATE TABLE scans (
            id {id}, kind TEXT NOT NULL CHECK (kind IN ('truck', 'ground')), session_id INTEGER REFERENCES sessions (id),
            zone_id INTEGER REFERENCES zones (id), complete INTEGER NOT NULL DEFAULT 0 CHECK (complete IN (0, 1)),
            started_at TEXT NOT NULL, started_by TEXT NOT NULL, finished_at TEXT, finished_by TEXT,
            CHECK (session_id IS NOT NULL OR zone_id IS NOT NULL))""",
        "CREATE UNIQUE INDEX one_truck_scan ON scans (session_id) WHERE kind = 'truck'",
        """CREATE TABLE scan_photos (
            id {id}, scan_id INTEGER NOT NULL REFERENCES scans (id), photo_id INTEGER NOT NULL REFERENCES photos (id),
            client_key TEXT NOT NULL UNIQUE, view TEXT NOT NULL, state TEXT NOT NULL CHECK (state IN ('waiting', 'read', 'failed', 'removed')),
            counted INTEGER, problem TEXT, checks TEXT, added_at TEXT NOT NULL, added_by TEXT NOT NULL, UNIQUE (scan_id, photo_id))""",
        """CREATE TABLE faces (
            id {id}, scan_photo_id INTEGER NOT NULL REFERENCES scan_photos (id), place TEXT NOT NULL,
            outline TEXT NOT NULL, picture TEXT NOT NULL, extractor TEXT NOT NULL, spots INTEGER NOT NULL, data {blob} NOT NULL,
            state TEXT NOT NULL CHECK (state IN ('accepted', 'ambiguous', 'review', 'unknown', 'insufficient', 'low_quality')),
            reason TEXT NOT NULL, candidates TEXT NOT NULL, log_id INTEGER REFERENCES logs (id), same_as INTEGER REFERENCES faces (id),
            decision TEXT NOT NULL DEFAULT 'none' CHECK (decision IN ('none', 'confirmed', 'rejected', 'left_open')),
            decided_at TEXT, decided_by TEXT, decision_note TEXT, UNIQUE (scan_photo_id, place))""",
        "CREATE INDEX faces_by_log ON faces (log_id)",
        """CREATE TABLE movements (
            id {id}, log_id INTEGER NOT NULL REFERENCES logs (id), kind TEXT NOT NULL,
            basis TEXT NOT NULL CHECK (basis IN ('recorded', 'observed', 'inferred')),
            from_zone_id INTEGER REFERENCES zones (id), to_zone_id INTEGER REFERENCES zones (id),
            session_id INTEGER REFERENCES sessions (id), at TEXT NOT NULL, by_name TEXT NOT NULL, note TEXT)""",
        "CREATE INDEX movements_by_log ON movements (log_id, id)",
        "CREATE INDEX movements_by_time ON movements (at)",
        """CREATE TABLE manifests (
            id {id}, number TEXT NOT NULL UNIQUE, session_id INTEGER NOT NULL REFERENCES sessions (id), revision INTEGER NOT NULL,
            state TEXT NOT NULL CHECK (state IN ('issued', 'void')), body TEXT NOT NULL, issued_at TEXT NOT NULL, issued_by TEXT NOT NULL,
            reason TEXT, voided_at TEXT, voided_by TEXT, void_reason TEXT, UNIQUE (session_id, revision))""",
        "CREATE UNIQUE INDEX one_manifest_per_session ON manifests (session_id) WHERE state = 'issued'",
        """CREATE TABLE manifest_items (
            manifest_id INTEGER NOT NULL REFERENCES manifests (id), log_id INTEGER NOT NULL REFERENCES logs (id),
            standing TEXT NOT NULL CHECK (standing IN ('verified', 'confirmed', 'inferred')),
            active INTEGER NOT NULL CHECK (active IN (0, 1)), PRIMARY KEY (manifest_id, log_id))""",
        "CREATE UNIQUE INDEX one_dispatch_per_log ON manifest_items (log_id) WHERE active = 1",
        """CREATE TABLE jobs (
            id {id}, kind TEXT NOT NULL, subject INTEGER NOT NULL, lane TEXT NOT NULL,
            state TEXT NOT NULL CHECK (state IN ('waiting', 'running', 'done', 'failed')), tries INTEGER NOT NULL DEFAULT 0,
            problem TEXT, not_before TEXT NOT NULL, created_at TEXT NOT NULL, changed_at TEXT NOT NULL)""",
        "CREATE UNIQUE INDEX one_open_job ON jobs (kind, subject) WHERE state IN ('waiting', 'running')",
        "CREATE INDEX jobs_waiting ON jobs (state, lane, id)",
        """CREATE TABLE audit (
            id {id}, at TEXT NOT NULL, by_name TEXT NOT NULL, action TEXT NOT NULL, subject TEXT NOT NULL, subject_id INTEGER NOT NULL,
            reason TEXT, before TEXT, after TEXT)""",
        "CREATE INDEX audit_by_subject ON audit (subject, subject_id)",
        """CREATE TABLE study_truth (
            log_id INTEGER PRIMARY KEY REFERENCES logs (id), girth_a_cm DOUBLE PRECISION, girth_b_cm DOUBLE PRECISION,
            length_m DOUBLE PRECISION, note TEXT, saved_at TEXT NOT NULL, saved_by TEXT NOT NULL)""",
        """CREATE TABLE study_photos (
            id {id}, client_key TEXT NOT NULL UNIQUE, photo_id INTEGER NOT NULL REFERENCES photos (id), log_id INTEGER REFERENCES logs (id),
            log_end TEXT NOT NULL CHECK (log_end IN ('A', 'B', 'side')), conditions TEXT NOT NULL, added_at TEXT NOT NULL, added_by TEXT NOT NULL)""",
    ),
    (
        # How many logs a person counted on the ground when a scan was finished. The photos must show as many.
        "ALTER TABLE scans ADD COLUMN counted INTEGER CHECK (counted >= 0)",
        # A stored photo that is older than what it should show, for example one of the ground from before loading.
        "ALTER TABLE scan_photos ADD COLUMN too_old INTEGER NOT NULL DEFAULT 0 CHECK (too_old IN (0, 1))",
    ),
)
_VERSIONS = "CREATE TABLE IF NOT EXISTS schema_version (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
_IS_THERE = {
    "sqlite": "SELECT COUNT(*) AS found FROM sqlite_master WHERE type = 'table' AND name = 'schema_version'",
    "postgres": "SELECT COUNT(*) AS found FROM information_schema.tables WHERE table_schema = current_schema() AND table_name = 'schema_version'",
}
_WORDS = {
    "sqlite": {"{id}": "INTEGER PRIMARY KEY AUTOINCREMENT", "{blob}": "BLOB"},
    "postgres": {"{id}": "BIGSERIAL PRIMARY KEY", "{blob}": "BYTEA"},
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def local_time(moment: Optional[str]) -> str:
    """A saved time as the clock of this computer shows it."""
    if not moment:
        return ""
    return datetime.fromisoformat(moment.replace("Z", "+00:00")).astimezone().strftime("%Y-%m-%d %H:%M")


def _saved(value: Any) -> Any:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")) if isinstance(value, (dict, list, tuple)) else value


class Tables:
    """The tables, inside one block of reading or changing. Table and column names come from the code only."""

    def __init__(self, run: Run) -> None:
        self._run = run

    def rows(self, sql: str, *values: Any) -> list[Row]:
        return self._run(sql, tuple(values))

    def one(self, sql: str, *values: Any) -> Optional[Row]:
        rows = self._run(sql, tuple(values))
        return rows[0] if rows else None

    def value(self, sql: str, *values: Any) -> Any:
        row = self.one(sql, *values)
        return next(iter(row.values())) if row else None

    def insert(self, table: str, **columns: Any) -> int:
        """Add a row and return its id. Dicts and lists are saved as JSON."""
        sql = f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))}) RETURNING id"
        return int(self.value(sql, *map(_saved, columns.values())))

    def add(self, table: str, **columns: Any) -> None:
        """Add a row to a table without an id of its own."""
        self.rows(f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})", *map(_saved, columns.values()))

    def update(self, table: str, row_id: int, **columns: Any) -> None:
        sets = ", ".join(f"{name} = ?" for name in columns)
        self.rows(f"UPDATE {table} SET {sets} WHERE id = ?", *map(_saved, columns.values()), row_id)

    def next_number(self, name: str) -> int:
        """1, 2, 3 and so on for each name. A number taken by a change that fails is given again."""
        sql = "INSERT INTO counters (name, value) VALUES (?, 1) ON CONFLICT (name) DO UPDATE SET value = counters.value + 1 RETURNING value"
        return int(self.value(sql, name))

    def note(self, by: str, action: str, subject: str, subject_id: int, *, reason: Optional[str] = None, before: Any = None, after: Any = None) -> None:
        """Write a line of the history that nobody can edit."""
        self.insert("audit", at=now(), by_name=by, action=action, subject=subject, subject_id=subject_id, reason=reason, before=before, after=after)


class YardDatabase:
    """The yard's tables in the app's database. They are made the first time they are needed."""

    def __init__(self, store: RecordStore) -> None:
        self.store = store
        self._ready = False
        self._making = threading.Lock()

    def _prepare(self) -> None:
        with self._making:
            if self._ready:
                return
            with self.store.tables(writing=True) as run:
                run(_VERSIONS, ())
                done = run("SELECT MAX(version) AS version FROM schema_version", ())[0]["version"] or 0
                if done > len(MIGRATIONS):
                    raise RuntimeError(f"The database is at version {done}, newer than this app ({len(MIGRATIONS)}). Update the app.")
                for version, step in enumerate(MIGRATIONS[done:], start=done + 1):
                    for sql in step:
                        for word, meaning in _WORDS[self.store.name].items():
                            sql = sql.replace(word, meaning)
                        run(sql, ())
                    run("INSERT INTO schema_version (version, applied_at) VALUES (?, ?)", (version, now()))
            self._ready = True

    def version(self) -> int:
        """How many steps of ``MIGRATIONS`` this database has had, without making anything. 0: it has no tables of the yard."""
        with self.store.tables(writing=False) as run:
            if not run(_IS_THERE[self.store.name], ())[0]["found"]:
                return 0
            return run("SELECT MAX(version) AS version FROM schema_version", ())[0]["version"] or 0

    @contextmanager
    def change(self) -> Iterator[Tables]:
        """Change the tables: all of it is saved, or nothing. Keep photo work outside, others are waiting."""
        if not self._ready:
            self._prepare()
        with self.store.tables(writing=True) as run:
            yield Tables(run)

    @contextmanager
    def read(self) -> Iterator[Tables]:
        if not self._ready:
            self._prepare()
        with self.store.tables(writing=False) as run:
            yield Tables(run)
