"""Databases for the tests: SQLite files, or with TIMBER_TEST_POSTGRES_URL set, schemas in that Postgres."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from src import storage
from src.loads import LoadStore

POSTGRES_URL = os.environ.get("TIMBER_TEST_POSTGRES_URL")
_opened: dict[str, storage.PostgresRecords] = {}


def postgres_for(path: Path) -> storage.PostgresRecords:
    """A schema of its own for what would be this file in SQLite."""
    schema = "test_" + hashlib.sha256(str(path).encode()).hexdigest()[:16]
    if schema not in _opened:
        _opened[schema] = storage.PostgresRecords(POSTGRES_URL, schema)
    return _opened[schema]


def drop_postgres() -> None:
    for schema, records in _opened.items():
        with records._connection(None) as connection:
            connection.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        records.close()
    _opened.clear()


def records_in(folder: Path) -> storage.RecordStore:
    path = Path(folder) / "records.db"
    return postgres_for(path) if POSTGRES_URL else storage.SqliteRecords(path)


def load_store(folder: Path) -> LoadStore:
    return LoadStore(records_in(folder))
