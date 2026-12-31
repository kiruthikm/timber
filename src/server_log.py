"""The server log: what the app did, one line of JSON for each event, for the day something goes wrong.

The app often runs without a window, so what it prints is lost. This file stays, and cannot grow without end. It holds the
requests that changed something, were refused or took long, the background work, and every failure with its cause. Who
decided what about a log or a truck is not here but in the history of each, in the database.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import time
from typing import Any, Callable, Optional

from src.schemas import ServerLogConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MAX_BYTES, KEPT = 5_000_000, 5  # the file in use, and so many older ones beside it
SLOW_S = 2.0
_USUAL = {*vars(logging.makeLogRecord({})), "message", "asctime"}  # what every record has; the rest was added on purpose

logger = logging.getLogger(__name__)


class _JsonLine(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        moment = datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        line = {"at": moment, "level": record.levelname.lower(), "part": record.name, "what": record.getMessage()}
        line |= {name: value for name, value in vars(record).items() if name not in _USUAL}
        if record.exc_info:
            line["error"] = self.formatException(record.exc_info)
        return json.dumps(line, ensure_ascii=False, default=str)


def start(config: ServerLogConfig) -> Callable[[], None]:
    """Begin to write, and return what ends it. Warnings also go to the window, with the time."""
    root, own = logging.getLogger(), logging.getLogger("src")
    window = logging.StreamHandler()
    window.setLevel(logging.WARNING)
    window.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    window.addFilter(lambda record: record.name != __name__)  # uvicorn prints the requests itself
    handlers: list[logging.Handler] = [window]
    problem = None
    if config.file:
        path = PROJECT_ROOT / config.file
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            file = RotatingFileHandler(path, maxBytes=MAX_BYTES, backupCount=KEPT, encoding="utf-8")
            file.setFormatter(_JsonLine())
            handlers.append(file)
        except OSError as exc:  # no reason to keep the yard waiting
            problem = exc
    level = own.level
    own.setLevel(logging.INFO)
    for handler in handlers:
        root.addHandler(handler)
    if problem:
        logging.getLogger("src").warning("The server log cannot be written: %s", problem)

    def stop() -> None:
        own.setLevel(level)
        for handler in handlers:
            root.removeHandler(handler)
            handler.close()

    return stop


class RequestLog:
    """Writes down requests that changed something, were refused, failed or took long. Never what was sent, nor what follows a ``?``."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        began = time.monotonic()
        status = 0
        failure: Optional[Exception] = None

        async def answer(event: dict) -> None:
            nonlocal status
            if event["type"] == "http.response.start":
                status = event["status"]
            await send(event)

        try:
            await self.app(scope, receive, answer)
        except Exception as exc:
            failure = exc
            raise
        finally:
            seconds = time.monotonic() - began
            if failure or status >= 400 or seconds >= SLOW_S or scope["method"] not in ("GET", "HEAD"):
                logger.log(logging.ERROR if failure or status >= 500 else logging.INFO, "%s %s", scope["method"], scope["path"], exc_info=failure,
                           extra={"status": 500 if failure else status, "seconds": round(seconds, 2), "device": (scope.get("client") or ("",))[0]})
