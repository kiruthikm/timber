"""Where the app keeps its records (loads and accounts): one small interface, one class for each database.

The rest of the app sees only ``RecordStore``: texts saved under a kind and a key, and ``tables`` for the real
tables of ``src/yard``. ``database.use`` in the settings chooses the class. To support another database, write
its class and add it to ``open_records``.
Photos, videos and their reports are files and are not kept here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
import errno
import os
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any, Callable, ContextManager, Iterator, Optional

from dotenv import dotenv_values

from src.schemas import DatabaseConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOADS, ACCOUNTS = KINDS = ("loads", "accounts")
TABLES = "tables"  # who writes to the tables of src/yard waits for the others under this name
_WAIT_S = 15.0  # for another writer, or for a connection


class StorageError(OSError):
    """The database cannot be reached or used. Nothing of the change was saved."""


class Clash(ValueError):
    """The database refused a change that would break one of its rules, such as the same key twice."""


Run = Callable[[str, tuple], list[dict[str, Any]]]


class RecordStore(ABC):
    """Texts by kind and key. Safe to use from several threads and several copies of the app."""

    name: str

    def __init__(self) -> None:
        self._mine = threading.local()  # the connection of the change this thread is making

    @abstractmethod
    def _connection(self, writing: Optional[str]) -> Any:
        """Context manager with a connection. With ``writing`` it holds the only right to change that kind
        and saves everything at the end, or nothing after an error."""

    @abstractmethod
    def _run(self, connection: Any, sql: str, values: tuple = ()) -> list[tuple]:
        """Run one statement written with ``?`` for each value and return its rows."""

    @abstractmethod
    def tables(self, writing: bool) -> ContextManager[Run]:
        """A function that runs one statement (``?`` for each value) and returns its rows by column name.

        All statements of the block see the same state. With ``writing`` nobody else changes these tables
        meanwhile, and everything is saved at the end, or nothing after an error.
        """

    def close(self) -> None:
        """Let go of open connections. The store can still be used afterwards."""

    @contextmanager
    def change(self, kind: str) -> Iterator[None]:
        """Read and save records of one kind without anybody else changing that kind in between.

        All of it is saved, or nothing when an error leaves the block. Inside another ``change`` it joins it.
        """
        if getattr(self._mine, "connection", None) is not None:
            yield
            return
        with self._connection(kind) as connection:
            self._mine.connection = connection
            try:
                yield
            finally:
                self._mine.connection = None

    def _ask(self, sql: str, values: tuple) -> list[tuple]:
        open_one = getattr(self._mine, "connection", None)
        if open_one is not None:
            return self._run(open_one, sql, values)
        with self._connection(None) as connection:
            return self._run(connection, sql, values)

    def get(self, kind: str, key: str) -> Optional[str]:
        rows = self._ask("SELECT body FROM records WHERE kind = ? AND key = ?", (kind, key))
        return rows[0][0] if rows else None

    def all(self, kind: str) -> dict[str, str]:
        return dict(self._ask("SELECT key, body FROM records WHERE kind = ? ORDER BY key", (kind,)))

    def put(self, kind: str, key: str, body: str) -> None:
        with self.change(kind):
            self._ask(
                "INSERT INTO records (kind, key, body) VALUES (?, ?, ?) "
                "ON CONFLICT (kind, key) DO UPDATE SET body = excluded.body, saved_at = CURRENT_TIMESTAMP",
                (kind, key, body),
            )


class SqliteRecords(RecordStore):
    """One file on this computer; nothing to install. Keep it on a local disk, not on a network drive."""

    name = "sqlite"

    def __init__(self, path: Path) -> None:
        super().__init__()
        self.path = Path(path)

    @contextmanager
    def _connection(self, writing: Optional[str]) -> Iterator[sqlite3.Connection]:
        connection = None
        try:
            if not self.path.exists():
                self.path.parent.mkdir(parents=True, exist_ok=True)
                os.close(os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600))  # readable by its owner only
            connection = sqlite3.connect(self.path, timeout=_WAIT_S, isolation_level=None)
            connection.execute("PRAGMA foreign_keys = ON")  # SQLite checks them only when asked
            connection.execute(
                "CREATE TABLE IF NOT EXISTS records (kind TEXT NOT NULL, key TEXT NOT NULL, body TEXT NOT NULL, "
                "saved_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY (kind, key))"
            )
            if writing is not None:
                connection.execute("BEGIN IMMEDIATE")
            yield connection
            if writing is not None:
                connection.execute("COMMIT")
        except sqlite3.Error as exc:
            full = getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_FULL
            raise StorageError(errno.ENOSPC if full else errno.EIO, f"The database file {self.path} failed: {exc}") from exc
        finally:
            if connection is not None:
                connection.close()  # without a COMMIT this takes the change back

    def _run(self, connection: sqlite3.Connection, sql: str, values: tuple = ()) -> list[tuple]:
        return connection.execute(sql, values).fetchall()

    @contextmanager
    def tables(self, writing: bool) -> Iterator[Run]:
        with self._connection(TABLES if writing else None) as connection:
            if not writing:
                connection.execute("BEGIN")  # one view of the data for the whole block

            def run(sql: str, values: tuple = ()) -> list[dict[str, Any]]:
                try:
                    answer = connection.execute(sql, values)
                except sqlite3.IntegrityError as exc:
                    raise Clash(str(exc)) from exc
                names = [column[0] for column in answer.description or ()]
                return [dict(zip(names, row)) for row in answer.fetchall()]

            yield run


class PostgresRecords(RecordStore):
    """Any Postgres by its address: Neon, Supabase, Amazon RDS or Aurora, or one of your own.

    The table is in a schema of its own. Supabase publishes the tables of the ``public`` schema on the web.
    """

    name = "postgres"

    def __init__(self, url: str, schema: str = "timber") -> None:
        super().__init__()
        from psycopg import Error, ProgrammingError
        from psycopg.conninfo import conninfo_to_dict, make_conninfo

        if not re.fullmatch(r"[a-z_][a-z0-9_]*", schema):
            raise ValueError("The schema's name may have small letters, digits and _ only.")
        try:
            parts = conninfo_to_dict(url)
        except ProgrammingError:
            raise ValueError("The Postgres address cannot be read. Copy it again from the provider.") from None
        host = str(parts.get("host") or parts.get("hostaddr") or "")
        if host and not host.startswith("/") and host not in ("localhost", "127.0.0.1", "::1"):
            if parts.get("sslmode") in (None, "disable", "allow", "prefer"):
                parts["sslmode"] = "require"  # passwords and records do not cross a network in the open
        parts.setdefault("connect_timeout", 10)
        self._address = make_conninfo(**parts)
        self._schema, self._errors = schema, Error
        self._setup = threading.Lock()
        self._pool: Any = None
        self._table_made = False

    def _open_pool(self) -> Any:
        from psycopg_pool import ConnectionPool

        with self._setup:
            if self._pool is None:
                # Hosted databases drop idle connections, so each is checked before use. Prepared statements
                # do not work through the shared connections (PgBouncer) that Neon and Supabase offer.
                self._pool = ConnectionPool(
                    self._address, min_size=0, max_size=5, timeout=_WAIT_S, open=True,
                    check=ConnectionPool.check_connection, kwargs={"prepare_threshold": None},
                )
            return self._pool

    @contextmanager
    def _connection(self, writing: Optional[str]) -> Iterator[Any]:
        try:
            with self._open_pool().connection() as connection:
                if not self._table_made:
                    self._make_table(connection)
                if writing is not None:
                    # Held until the change is saved, so changes of one kind wait for each other.
                    connection.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (f"{self._schema}.{writing}",))
                yield connection
        except self._errors as exc:
            raise StorageError(errno.EIO, f"The Postgres database failed: {exc}") from exc

    def _make_table(self, connection: Any) -> None:
        table = f"{self._schema}.records"
        if connection.execute("SELECT to_regclass(%s)", (table,)).fetchone()[0] is None:
            connection.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (table,))
            connection.execute(f"CREATE SCHEMA IF NOT EXISTS {self._schema}")
            connection.execute(
                f"CREATE TABLE IF NOT EXISTS {table} (kind TEXT NOT NULL, key TEXT NOT NULL, body TEXT NOT NULL, "
                "saved_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY (kind, key))"
            )
        connection.commit()
        self._table_made = True

    def _run(self, connection: Any, sql: str, values: tuple = ()) -> list[tuple]:
        sql = sql.replace("records", f"{self._schema}.records", 1).replace("?", "%s")
        answer = connection.execute(sql, values)
        return answer.fetchall() if answer.description else []

    @contextmanager
    def tables(self, writing: bool) -> Iterator[Run]:
        from psycopg.errors import IntegrityError

        with self._connection(TABLES if writing else None) as connection:
            if not writing:  # one view of the data for the whole block, where Postgres would take a new one for each statement
                connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            connection.execute(f"SET LOCAL search_path TO {self._schema}")

            def run(sql: str, values: tuple = ()) -> list[dict[str, Any]]:
                try:
                    answer = connection.execute(sql.replace("?", "%s"), values)
                except IntegrityError as exc:
                    raise Clash(str(exc)) from exc
                names = [column.name for column in answer.description or ()]
                return [dict(zip(names, row)) for row in answer.fetchall()] if names else []

            yield run

    def close(self) -> None:
        with self._setup:
            if self._pool is not None:
                self._pool.close()
                self._pool = None


def open_records(config: DatabaseConfig, use: Optional[str] = None) -> RecordStore:
    """The database the settings ask for, or the one named by ``use``. It is not contacted yet."""
    if (use or config.use) == "sqlite":
        return SqliteRecords(PROJECT_ROOT / config.sqlite_file)
    name = config.postgres_url_env
    url = os.environ.get(name) or dotenv_values(PROJECT_ROOT / ".env").get(name)
    if not url:
        raise ValueError(f"database.use is postgres, but its address is missing. Put {name}=postgresql://... in the .env file.")
    return PostgresRecords(url)
