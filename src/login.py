"""The login: nothing but the sign-in page is answered until somebody signs in.

Every request passes ``LoginGuard`` first, so a new address is closed unless it is opened here.
"""

from __future__ import annotations

import logging
import socket
import threading
import time
from http.cookies import CookieError, SimpleCookie
from typing import Any, Callable, Optional
from urllib.parse import urlsplit

import cv2
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from src.accounts import MAX_NAME, MAX_PASSWORD, AccountError, Accounts, Person, Role
from src.schemas import AppConfig
from src.storage import StorageError

logger = logging.getLogger(__name__)

COOKIE = "timber_session"
DATABASE_DOWN = "The app cannot reach its database, so nothing was saved. Try again in a minute."
OPEN = {"/", "/session", "/setup", "/health", "/favicon.ico", "/sw.js"}  # and the page's own files, under /phone/
# For the office only: the camera and video tools reach other addresses and use the computer for long.
OFFICE_ONLY = ("/tools", "/live", "/analyze/video", "/analyze/stream", "/analyze/tags", "/export", "/compare",
               "/docs", "/redoc", "/openapi.json", "/people", "/phone-address")
LOCAL = {"localhost", "127.0.0.1", "::1"}
HEADERS = ((b"x-frame-options", b"DENY"), (b"x-content-type-options", b"nosniff"), (b"referrer-policy", b"same-origin"))
WINDOW_S, TRIES_PER_DEVICE, TRIES_PER_NAME = 300, 10, 20


def login_needed(config: AppConfig) -> bool:
    return config.login.required


def _header(scope: dict, name: bytes) -> str:
    return next((value.decode("latin-1") for key, value in scope["headers"] if key == name), "")


def _token(scope: dict) -> Optional[str]:
    try:
        found = SimpleCookie(_header(scope, b"cookie")).get(COOKIE)
    except CookieError:
        return None
    return found.value if found else None


def _hostname(host: str) -> str:
    try:
        return urlsplit(f"//{host}").hostname or ""
    except ValueError:
        return ""


def _on_this_computer(scope: dict) -> bool:
    """The browser runs on the server itself, and was not sent here under another name."""
    client = scope.get("client")
    return bool(client) and client[0] in LOCAL and _hostname(_header(scope, b"host")) in LOCAL


def _from_another_site(scope: dict) -> bool:
    if scope["method"] in ("GET", "HEAD", "OPTIONS"):
        return False
    origin = _header(scope, b"origin")
    if origin:
        return origin == "null" or urlsplit(origin).netloc.lower() != _header(scope, b"host").lower()
    return _header(scope, b"sec-fetch-site") in ("cross-site", "same-site")


def _is_under(path: str, start: str) -> bool:
    return path == start or path.startswith(start + "/")


class LoginGuard:
    """Refuses every request that the person asking may not make."""

    def __init__(self, app: Any, accounts: Accounts, needed: Callable[[], bool]) -> None:
        self.app, self.accounts, self.needed = app, accounts, needed

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:
        if scope["type"] == "lifespan":
            return await self.app(scope, receive, send)
        if scope["type"] != "http":
            return None  # the app has no websockets

        async def send_with_headers(event: dict) -> None:
            if event["type"] == "http.response.start":
                event = {**event, "headers": [*event.get("headers", []), *HEADERS]}
            await send(event)

        try:
            refusal = await run_in_threadpool(self._refusal, scope)  # an online database takes a moment to answer
        except StorageError as exc:
            logger.error("%s", exc)
            refusal = JSONResponse({"detail": DATABASE_DOWN}, 503)
        await (refusal or self.app)(scope, receive, send_with_headers)

    def _refusal(self, scope: dict) -> Optional[Response]:
        path = scope["path"]
        scope["person"] = None
        if _from_another_site(scope):
            return JSONResponse({"detail": "This request came from another site."}, 403)
        if not self.needed() or path == "/health" or path.startswith("/phone/"):
            return None
        person = scope["person"] = self.accounts.who(_token(scope))
        if path in OPEN:
            return None
        if person is None:
            return RedirectResponse("/", 303) if path == "/tools" else JSONResponse({"detail": "Sign in first."}, 401)
        reopening = scope["method"] == "DELETE" and path.endswith("/sign-off")
        if person.role != "office" and (reopening or any(_is_under(path, start) for start in OFFICE_ONLY)):
            return RedirectResponse("/", 303) if path == "/tools" else JSONResponse({"detail": "Only the office can do this."}, 403)
        return None


class _Tries:
    """Slows down guessing: only so many wrong passwords per device and per name in five minutes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._wrong: dict[str, list[float]] = {}

    def check(self, limits: dict[str, int]) -> None:
        now = time.monotonic()
        with self._lock:
            self._wrong = {k: kept for k, times in self._wrong.items() if (kept := [t for t in times if now - t < WINDOW_S])}
            if any(len(self._wrong.get(key, ())) >= limit for key, limit in limits.items()):
                raise HTTPException(429, "Too many wrong passwords. Wait five minutes, then try again.")
            for key in limits:  # counted before the password is checked, so many tries at once do not slip through
                self._wrong.setdefault(key, []).append(now)

    def right(self, limits: dict[str, int]) -> None:
        with self._lock:
            for key in limits:
                self._wrong.pop(key, None)


class SignInRequest(BaseModel):
    name: str = Field(max_length=MAX_NAME)
    password: str = Field(max_length=MAX_PASSWORD)


class PasswordRequest(BaseModel):
    old: str = Field(max_length=MAX_PASSWORD)
    new: str = Field(max_length=MAX_PASSWORD)


class PersonRequest(SignInRequest):
    role: Role


class PersonChange(BaseModel):
    password: Optional[str] = Field(default=None, max_length=MAX_PASSWORD)
    role: Optional[Role] = None


def _shown(person: Optional[Person]) -> Optional[dict[str, str]]:
    return {"name": person.name, "role": person.role} if person else None


def network_address() -> Optional[str]:
    """This computer's address on its network. Nothing is sent: it only asks which way out would be used."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 9))
            address = probe.getsockname()[0]
        except OSError:
            return None
    return None if address.startswith("127.") else address


def _phone_link(url: str, is_open: bool) -> dict[str, Any]:
    code = cv2.QRCodeEncoder.create().encode(url)
    return {"url": url, "open": is_open, "qr": ["".join("1" if cell < 128 else "0" for cell in row) for row in code]}


def login_routes(accounts: Accounts, needed: Callable[[], bool]) -> APIRouter:
    router = APIRouter()
    tries = _Tries()

    def attempt(work: Callable[[], Any]) -> Any:
        try:
            return work()
        except AccountError as exc:
            raise HTTPException(400, str(exc)) from exc

    def limits(request: Request, name: str) -> dict[str, int]:
        device = request.client.host if request.client else ""
        return {f"device {device}": TRIES_PER_DEVICE, f"name {' '.join(name.split()).casefold()}": TRIES_PER_NAME}

    def start(request: Request, response: Response, person: Person) -> dict[str, Any]:
        response.set_cookie(COOKIE, accounts.sign_in(person), max_age=int(accounts.seconds), httponly=True, samesite="strict",
                            secure=request.url.scheme == "https")
        return {"login": True, "person": _shown(person), "setup": None}

    @router.get("/session")
    def session(request: Request, response: Response) -> dict[str, Any]:
        """Who is signed in, or what is needed first."""
        response.headers["Cache-Control"] = "no-store"
        setup = None
        if needed() and not accounts.people():
            setup = "here" if _on_this_computer(request.scope) else "elsewhere"
        return {"login": needed(), "person": _shown(request.scope["person"]), "setup": setup}

    @router.post("/setup")
    def first_account(body: SignInRequest, request: Request, response: Response) -> dict[str, Any]:
        """Make the first account, for the office. Only on the computer that runs the app."""
        if not _on_this_computer(request.scope):
            raise HTTPException(403, "Make the first account on the computer that runs the app.")
        return start(request, response, attempt(lambda: accounts.add(body.name, body.password, "office", first_only=True)))

    @router.post("/session")
    def sign_in(body: SignInRequest, request: Request, response: Response) -> dict[str, Any]:
        keys = limits(request, body.name)
        tries.check(keys)
        person = accounts.password_is(body.name, body.password)
        if person is None:
            raise HTTPException(400, "The name or the password is wrong.")
        tries.right(keys)
        return start(request, response, person)

    @router.delete("/session")
    def sign_out(request: Request, response: Response) -> dict[str, Any]:
        accounts.sign_out(_token(request.scope))
        response.delete_cookie(COOKIE)
        return {"login": needed(), "person": None, "setup": None}

    @router.put("/account/password")
    def change_password(body: PasswordRequest, request: Request) -> dict[str, bool]:
        """Change your own password. Other phones where you are signed in are signed out."""
        person = request.scope["person"]
        if person is None:
            raise HTTPException(400, "The login is switched off.")
        keys = limits(request, person.name)
        tries.check(keys)
        if accounts.password_is(person.name, body.old) is None:
            raise HTTPException(400, "Your present password is wrong.")
        tries.right(keys)
        attempt(lambda: accounts.set_password(person.name, body.new, keep=_token(request.scope)))
        return {"changed": True}

    def listed() -> dict[str, Any]:
        return {"people": [_shown(person) for person in accounts.people()]}

    @router.get("/people")
    def people() -> dict[str, Any]:
        return listed()

    @router.post("/people")
    def add_person(body: PersonRequest) -> dict[str, Any]:
        attempt(lambda: accounts.add(body.name, body.password, body.role))
        return listed()

    @router.patch("/people/{name}")
    def change_person(name: str, body: PersonChange) -> dict[str, Any]:
        """Give somebody a new password or another role."""
        if body.role is not None:
            attempt(lambda: accounts.set_role(name, body.role))
        if body.password is not None:
            attempt(lambda: accounts.set_password(name, body.password))
        return listed()

    @router.delete("/people/{name}")
    def remove_person(name: str, request: Request) -> dict[str, Any]:
        own = request.scope["person"]
        if own is not None and own.name.casefold() == name.casefold():
            raise HTTPException(400, "You cannot remove your own account.")
        attempt(lambda: accounts.remove(name))
        return listed()

    @router.get("/phone-address")
    def phone_address(request: Request) -> dict[str, Any]:
        """The address for phones on the same network, with its QR code as rows of 0 and 1."""
        host = _header(request.scope, b"host")
        if request.url.scheme == "https" and _hostname(host) not in LOCAL:  # phones use the same secure address
            return _phone_link(f"https://{host}/", True)
        address = network_address()
        port = (request.scope.get("server") or ("", 8000))[1] or 80
        if address is None:
            return {"url": None, "open": False, "qr": []}
        url = f"http://{address}:{port}/"
        try:
            socket.create_connection((address, port), timeout=1.0).close()
            is_open = True
        except OSError:
            is_open = False  # the server listens on this computer only
        return _phone_link(url, is_open)

    return router
