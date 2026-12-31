"""Moving the yard's tables from one database to another, for example from SQLite to Postgres or into a backup.

Every row keeps its number. The copy is compared with the original before it is saved, so it is all there or nothing is.
"""

from __future__ import annotations

import hashlib
from typing import Iterator

from src.storage import RecordStore
from src.yard.database import MIGRATIONS, Row, Tables, YardDatabase

# Every table, each after the ones it points to.
TABLES = ("counters", "zones", "trucks", "photos", "sessions", "logs", "measurements", "fingerprints", "session_before", "session_counts", "claims",
          "scans", "scan_photos", "faces", "movements", "manifests", "manifest_items", "jobs", "audit", "study_truth", "study_photos")
_WITHOUT_ID = {"counters", "session_before", "session_counts", "claims", "manifest_items", "study_truth"}
_AT_ONCE = 200  # a fingerprint is about 95 KB


def _pages(q: Tables, table: str) -> Iterator[list[Row]]:
    if table in _WITHOUT_ID:
        yield q.rows(f"SELECT * FROM {table}")
        return
    last = 0
    while rows := q.rows(f"SELECT * FROM {table} WHERE id > ? ORDER BY id LIMIT {_AT_ONCE}", last):
        yield rows
        last = rows[-1]["id"]


def _sum(row: Row) -> int:
    values = [(name, hashlib.sha256(value).hexdigest() if isinstance(value, (bytes, memoryview)) else value) for name, value in sorted(row.items())]
    return int.from_bytes(hashlib.sha256(repr(values).encode()).digest(), "big")


def _contents(q: Tables) -> dict[str, tuple[int, int]]:
    """How many rows each table has and a checksum of them that does not depend on their order."""
    found = {}
    for table in TABLES:
        count = total = 0
        for rows in _pages(q, table):
            count += len(rows)
            total = (total + sum(map(_sum, rows))) % 2**256
        found[table] = (count, total)
    return found


def copy_yard(source: RecordStore, target: RecordStore) -> dict[str, int]:
    """Copy the yard's tables and return how many rows each has. ``source`` is only read, ``target`` must have none of its own."""
    old, new = YardDatabase(source), YardDatabase(target)
    step = old.version()
    if step == 0:
        return {}
    if step != len(MIGRATIONS):
        raise ValueError(f"The yard's tables are at step {step} and this app works with step {len(MIGRATIONS)}. Start the app with that database once, then copy.")
    with old.read() as q, new.change() as out:
        wanted = _contents(q)
        there = _contents(out)
        if there != wanted:
            if any(count for count, _ in there.values()):
                raise ValueError("The target already has logs, trucks or photos of its own. Nothing was copied.")
            _fill(q, out, target.name)
            if _contents(out) != wanted:
                raise ValueError("The copy was not the same as the original, so it was not saved.")
    return {table: count for table, (count, _) in wanted.items()}


def _fill(q: Tables, out: Tables, database: str) -> None:
    later: list[tuple[str, int, int]] = []  # a row may point to a later one of the same table
    for table in TABLES:
        for rows in _pages(q, table):
            for row in rows:
                if row.get("same_as") is not None:
                    later.append((table, row["id"], row["same_as"]))
                    row = {**row, "same_as": None}
                out.add(table, **row)
        if database == "postgres" and table not in _WITHOUT_ID:  # SQLite goes on after the highest number by itself
            out.rows(f"SELECT setval(pg_get_serial_sequence('{table}', 'id'), COALESCE(MAX(id), 1), MAX(id) IS NOT NULL) FROM {table}")
    for table, row_id, same_as in later:
        out.update(table, row_id, same_as=same_as)
