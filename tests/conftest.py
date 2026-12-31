"""Shared pytest configuration and fixtures for D:\\timber verification tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(autouse=True)
def _own_database(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch):
    """No test touches the real database. With TIMBER_TEST_POSTGRES_URL set, the tests run on that Postgres."""
    from tests import stores

    project = tmp_path_factory.mktemp("project")
    monkeypatch.setattr("src.storage.PROJECT_ROOT", project)
    monkeypatch.setattr("src.server_log.PROJECT_ROOT", project)
    monkeypatch.delenv("TIMBER_DATABASE_URL", raising=False)
    if stores.POSTGRES_URL:
        real = stores.storage.open_records
        monkeypatch.setattr("src.api.open_records", lambda config: stores.postgres_for(real(config, "sqlite").path))
    yield
    stores.drop_postgres()


@pytest.fixture(autouse=True)
def _login_off(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """The login has its own tests (marked ``login``); the others are about what comes after it."""
    if request.node.get_closest_marker("login") is None:
        monkeypatch.setattr("src.login.login_needed", lambda _config: False)
