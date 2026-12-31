"""Slow work done in the background: outlining a face takes seconds, reading a truck photo takes minutes.

Jobs are rows in the database, written in the same change as the photo they are about. So nothing is lost when the
app stops: at the next start the work goes on. There are two lanes with a worker each, so that a person measuring
a log does not wait behind the photos of a truck.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
import threading
import time
from typing import Callable, NamedTuple, Optional

from src.detector import is_disk_full, is_out_of_memory
from src.storage import Clash, StorageError
from src.yard.database import Tables, YardDatabase, now
from src.yard.errors import YardError

logger = logging.getLogger(__name__)

LANES = ("quick", "slow")
MAX_TRIES = 3
_IDLE_S = 5.0


class Handler(NamedTuple):
    """What to do with a job of one kind, and what to tell the person when it cannot be done."""

    run: Callable[[int], None]
    failed: Callable[[int, str], None]


def explain(exc: BaseException) -> str:
    if isinstance(exc, YardError):
        return exc.message
    if is_out_of_memory(exc):
        return "The computer ran out of memory. Close other programs and try again."
    if is_disk_full(exc):
        return "The disk is full, so the results could not be saved."
    if isinstance(exc, ValueError) and not isinstance(exc, Clash) and str(exc):
        return str(exc)
    return "The photo could not be processed. Try again, or take a new photo."


class Jobs:
    def __init__(self, db: YardDatabase, before: Callable[[], object] = lambda: None) -> None:
        self._db, self._before = db, before  # ``before`` makes ready what the jobs need; it is called every time
        self._handlers: dict[str, Handler] = {}
        self._wake = threading.Condition()
        self._stopping = False
        self._threads: list[threading.Thread] = []

    def handle(self, kind: str, handler: Handler) -> None:
        self._handlers[kind] = handler

    @staticmethod
    def put(q: Tables, kind: str, subject: int, lane: str) -> None:
        """Ask for a piece of work, in the same change as what it is about. Asking twice gives one job."""
        moment = now()
        q.rows("INSERT INTO jobs (kind, subject, lane, state, not_before, created_at, changed_at) VALUES (?, ?, ?, 'waiting', ?, ?, ?) "
               "ON CONFLICT DO NOTHING", kind, subject, lane, moment, moment, moment)

    def wake(self) -> None:
        """Tell the workers that a job was saved."""
        with self._wake:
            self._wake.notify_all()

    def start(self) -> None:
        """Start the workers. Jobs that were running when the app stopped are done again."""
        if self._threads:
            return
        self._stopping = False
        for lane in LANES:
            thread = threading.Thread(target=self._work, args=(lane,), name=f"yard-{lane}", daemon=True)
            self._threads.append(thread)
            thread.start()

    def stop(self, wait_s: float = 5.0) -> None:
        self._stopping = True
        self.wake()
        for thread in self._threads:
            thread.join(wait_s)
        self._threads = []

    def _take(self, lane: Optional[str]) -> Optional[dict]:
        with self._db.read() as q:  # look first: this happens every few seconds and must not hold up others
            where, values = ("AND lane = ?", (lane,)) if lane else ("", ())
            job = q.one(f"SELECT * FROM jobs WHERE state = 'waiting' AND not_before <= ? {where} ORDER BY id LIMIT 1", now(), *values)
        if job is None:
            return None
        with self._db.change() as q:
            taken = q.one("UPDATE jobs SET state = 'running', tries = tries + 1, changed_at = ? WHERE id = ? AND state = 'waiting' RETURNING *", now(), job["id"])
        return taken

    def _do(self, job: dict) -> None:
        handler = self._handlers.get(job["kind"])
        about, began = {"job": job["kind"], "subject": job["subject"]}, time.monotonic()
        try:
            if handler is None:
                raise YardError(f"Nobody handles {job['kind']}.")
            self._before()
            handler.run(job["subject"])
        except Exception as exc:  # noqa: BLE001 - a failed job must never stop the worker
            problem = explain(exc)
            again = job["tries"] < MAX_TRIES and not isinstance(exc, (YardError, ValueError))
            logger.warning("Job %s for %s failed (try %s): %s", job["kind"], job["subject"], job["tries"], exc, exc_info=not isinstance(exc, YardError), extra=about)
            later = (datetime.now(timezone.utc) + timedelta(seconds=10 * job["tries"])).isoformat(timespec="milliseconds").replace("+00:00", "Z")
            with self._db.change() as q:
                q.update("jobs", job["id"], state="waiting" if again else "failed", problem=problem, not_before=later, changed_at=now())
            if not again and handler is not None:
                handler.failed(job["subject"], problem)
            return
        with self._db.change() as q:
            q.update("jobs", job["id"], state="done", problem=None, changed_at=now())
        logger.info("Job done", extra={**about, "seconds": round(time.monotonic() - began, 1)})

    def run_waiting(self, lane: Optional[str] = None) -> int:
        """Do all jobs that are due, in this thread. Returns how many. For tests and scripts."""
        count = 0
        while job := self._take(lane):
            self._do(job)
            count += 1
        return count

    def _work(self, lane: str) -> None:
        resumed = False
        while not self._stopping:
            try:
                if not resumed:
                    with self._db.change() as q:
                        q.rows("UPDATE jobs SET state = 'waiting', changed_at = ? WHERE state = 'running' AND lane = ?", now(), lane)
                    resumed = True
                job = self._take(lane)
                if job is not None:
                    self._do(job)
                    continue
            except StorageError as exc:
                logger.error("The database cannot be reached, so background work waits: %s", exc)
            except Exception:  # noqa: BLE001
                logger.exception("Background work failed and goes on")
            with self._wake:
                if not self._stopping:
                    self._wake.wait(_IDLE_S)
