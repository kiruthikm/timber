"""The server log is there for the day something goes wrong. It stays small and holds no secrets."""

from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from src import server_log
from src.api import create_app
from src.schemas import AppConfig, ServerLogConfig
from src.yard.jobs import Handler
from tests.yard_kit import Kit

FILE = "data/private/logs/timber.log"


@pytest.fixture
def written(tmp_path, monkeypatch):
    """Everything in the log so far."""
    monkeypatch.setattr(server_log, "PROJECT_ROOT", tmp_path)
    return lambda: [json.loads(line) for line in (tmp_path / FILE).read_text(encoding="utf-8").splitlines()]


def app_in(tmp_path, **more) -> FastAPI:
    config = AppConfig.model_validate({"paths": {"outputs_dir": str(tmp_path / "outputs")}, "login": {"required": True}, **more})
    return create_app(config, SimpleNamespace(device="cpu", is_fp16=False))


def test_a_failure_is_one_line_with_its_time_and_its_cause(written, capsys):
    stop = server_log.start(ServerLogConfig())
    try:
        1 / 0
    except ZeroDivisionError:
        logging.getLogger("src.yard.jobs").warning("Photo %s failed", 7, exc_info=True, extra={"tries": 2})
    stop()
    logging.getLogger("src.yard.jobs").warning("after the end")
    (line,) = written()
    assert (line["level"], line["part"], line["what"], line["tries"]) == ("warning", "src.yard.jobs", "Photo 7 failed", 2)
    assert line["at"].endswith("Z") and "ZeroDivisionError" in line["error"]
    assert "WARNING src.yard.jobs: Photo 7 failed" in capsys.readouterr().err  # the window has it too, with the time
    assert not any(isinstance(handler, RotatingFileHandler) for handler in logging.getLogger().handlers)


@pytest.mark.login
def test_requests_that_matter_are_written_down_without_what_was_sent(written, tmp_path):
    with TestClient(app_in(tmp_path)) as client:
        assert client.get("/health").status_code == 200
        client.post("/session?name=Asha", json={"name": "Asha", "password": "not a good secret"})
        client.get("/yard/home")
    lines = [line for line in written() if line["part"] == "src.server_log"]
    assert [(line["what"], line["status"]) for line in lines] == [("POST /session", 400), ("GET /yard/home", 401)]  # /health went well and was quick
    assert all(line["device"] == "testclient" and line["seconds"] >= 0 for line in lines)
    text = (tmp_path / FILE).read_text(encoding="utf-8")
    assert "secret" not in text and "Asha" not in text


def test_an_unexpected_error_leaves_its_cause(written, tmp_path):
    app = app_in(tmp_path)

    @app.get("/broken")
    def broken() -> None:
        raise RuntimeError("the cause")

    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.get("/broken").json() == {"detail": "Server error. See the server log."}
    line = next(line for line in written() if line["what"] == "GET /broken")
    assert (line["level"], line["status"]) == ("error", 500) and "RuntimeError: the cause" in line["error"]
    assert [line["what"] for line in written() if line["part"] == "src.api"] == ["The app has started", "The app has stopped"]


def test_the_log_stays_small(written, tmp_path, monkeypatch):
    monkeypatch.setattr(server_log, "MAX_BYTES", 2000)
    monkeypatch.setattr(server_log, "KEPT", 2)
    stop = server_log.start(ServerLogConfig())
    for number in range(100):
        logging.getLogger("src.yard").info("Line %d", number)
    stop()
    files = sorted((tmp_path / FILE).parent.iterdir())
    assert [file.name for file in files] == ["timber.log", "timber.log.1", "timber.log.2"] and all(file.stat().st_size <= 2000 for file in files)
    assert written()[-1]["what"] == "Line 99"


def test_a_log_that_cannot_be_written_does_not_stop_the_app(written, tmp_path, capsys):
    (tmp_path / "data").write_text("a file where the folder should be", encoding="utf-8")
    with TestClient(app_in(tmp_path)) as client:
        assert client.get("/health").status_code == 200
    assert "The server log cannot be written" in capsys.readouterr().err


def test_it_can_be_switched_off(written, tmp_path):
    server_log.start(ServerLogConfig(file=None))()
    assert not (tmp_path / FILE).exists()


def test_it_is_never_in_the_folder_that_is_handed_out(tmp_path):
    with pytest.raises(ValueError, match="server_log.file"):
        app_in(tmp_path, server_log={"file": str(tmp_path / "outputs" / "timber.log")})


def test_background_work_is_written_down(written, tmp_path):
    kit = Kit(tmp_path)
    done, failed = [], []
    kit.yard.jobs.handle("good", Handler(done.append, lambda *_: None))
    kit.yard.jobs.handle("bad", Handler(lambda _: 1 / 0, lambda subject, problem: failed.append(problem)))
    stop = server_log.start(ServerLogConfig())
    with kit.db.change() as q:
        kit.yard.jobs.put(q, "good", 5, "quick")
        kit.yard.jobs.put(q, "bad", 6, "quick")
    kit.work()
    stop()
    good, bad = (line for line in written() if line["part"] == "src.yard.jobs")
    assert (good["level"], good["job"], good["subject"]) == ("info", "good", 5) and good["seconds"] >= 0 and done == [5]
    assert (bad["level"], bad["job"], bad["subject"]) == ("warning", "bad", 6) and "ZeroDivisionError" in bad["error"]
