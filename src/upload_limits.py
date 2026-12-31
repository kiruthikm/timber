"""Refuse a request body that is too large while it arrives, before it fills the disk."""

from __future__ import annotations

import json
from typing import Any, Callable

from fastapi import HTTPException

_MB = 1024 * 1024
_FORM_OVERHEAD = 64 * 1024  # the form fields and separators around the file


class UploadLimitMiddleware:
    """Answer 413 when a body is larger than ``limit_mb(path)``, whether or not its size is declared."""

    def __init__(self, app: Any, limit_mb: Callable[[str], int]) -> None:
        self.app = app
        self.limit_mb = limit_mb

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        megabytes = self.limit_mb(scope["path"])
        limit = megabytes * _MB + _FORM_OVERHEAD
        message = f"This upload is too large. The limit is {megabytes} MB."

        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > limit:
            body = json.dumps({"detail": message}).encode("utf-8")
            headers = [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
                (b"connection", b"close"),
            ]
            await send({"type": "http.response.start", "status": 413, "headers": headers})
            await send({"type": "http.response.body", "body": body})
            return

        received = 0

        async def counted_receive() -> dict:
            nonlocal received
            event = await receive()
            if event["type"] == "http.request":
                received += len(event.get("body", b""))
                if received > limit:
                    raise HTTPException(status_code=413, detail=message)
            return event

        await self.app(scope, counted_receive, send)
