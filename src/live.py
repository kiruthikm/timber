"""Background analysis session that the demo page can watch frame by frame."""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Optional

import cv2
import numpy as np

from src.detector import (
    DISK_FULL_MESSAGE,
    OUT_OF_MEMORY_MESSAGE,
    is_disk_full,
    is_out_of_memory,
)

logger = logging.getLogger(__name__)

_PREVIEW_MAX_WIDTH = 960


class LiveSession:
    """Run one video or stream analysis on a thread and keep its latest annotated frame."""

    def __init__(self, source_label: str) -> None:
        self.source_label = source_label
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._jpeg: Optional[bytes] = None
        self._status: dict[str, Any] = {
            "status": "starting",
            "source": source_label,
            "state": "IDLE",
            "timestamp_sec": 0.0,
            "count": 0,
            "frames": 0,
            "error": None,
            "report": None,
        }

    def start(self, run: Callable[[LiveSession], dict[str, Any]]) -> None:
        """Start ``run(session)``, which returns the final report payload."""

        def _worker() -> None:
            try:
                report = run(self)
            except Exception as exc:  # surfaced to the page instead of dying silently
                logger.exception("Live analysis failed")
                message = str(exc) or type(exc).__name__
                if is_out_of_memory(exc):
                    message = OUT_OF_MEMORY_MESSAGE
                elif is_disk_full(exc):
                    message = DISK_FULL_MESSAGE
                self._update(status="error", error=message)
                return
            self._update(status="done", report=report, count=report["total_count"])

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def on_frame(self, frame_bgr: np.ndarray, state: str, timestamp_sec: float, count: int) -> bool:
        """Store the newest annotated frame; return False once a stop was requested."""
        height, width = frame_bgr.shape[:2]
        if width > _PREVIEW_MAX_WIDTH:
            scale = _PREVIEW_MAX_WIDTH / float(width)
            frame_bgr = cv2.resize(
                frame_bgr,
                (_PREVIEW_MAX_WIDTH, max(1, int(round(height * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        ok, buffer = cv2.imencode(".jpg", frame_bgr)
        with self._lock:
            if ok:
                self._jpeg = buffer.tobytes()
            self._status.update(
                status="running",
                state=state,
                timestamp_sec=round(float(timestamp_sec), 1),
                count=count,
                frames=self._status["frames"] + 1,
            )
        return not self._stop.is_set()

    def _update(self, **fields: Any) -> None:
        with self._lock:
            self._status.update(fields)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._status)

    @property
    def jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._jpeg

    @property
    def active(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def stop(self, timeout: Optional[float] = None) -> None:
        """Ask the run to stop after its current frame, optionally waiting for it."""
        self._stop.set()
        if timeout is not None and self._thread is not None:
            self._thread.join(timeout=timeout)
