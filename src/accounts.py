"""The people who may use the app, their passwords and their sign-ins, kept as one record in the database.

Passwords are stored as salted scrypt hashes and sign-ins as hashes of their tokens, so the record does not
let anybody in.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import time
from typing import Literal, Optional

from pydantic import BaseModel, Field

from src.storage import ACCOUNTS, RecordStore

Role = Literal["office", "yard"]
MIN_PASSWORD, MAX_PASSWORD, MAX_NAME = 8, 128, 60
_COMMON = {"password", "password1", "12345678", "123456789", "1234567890", "11111111", "00000000", "87654321", "qwertyui", "qwerty123", "iloveyou"}


class AccountError(ValueError):
    """Why an account could not be made or changed, in words for the person."""


class Person(BaseModel):
    name: str
    role: Role
    salt: str
    password_hash: str


class SignIn(BaseModel):
    name: str
    until: float


class AccountsData(BaseModel):
    people: list[Person] = Field(default_factory=list)
    sign_ins: dict[str, SignIn] = Field(default_factory=dict)  # by the hash of the token


def _key(name: str) -> str:
    return " ".join(name.split()).casefold()


def _hash(password: str, salt: str) -> str:
    return hashlib.scrypt(password.encode("utf-8"), salt=bytes.fromhex(salt), n=2**14, r=8, p=1).hex()


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _checked_password(name: str, password: str) -> str:
    if len(password) < MIN_PASSWORD:
        raise AccountError(f"The password must have at least {MIN_PASSWORD} characters.")
    if len(password) > MAX_PASSWORD:
        raise AccountError(f"The password can have at most {MAX_PASSWORD} characters.")
    plain = password.casefold()
    if plain in _COMMON or len(set(plain)) < 4 or plain.strip("0123456789 .!@#-_") == _key(name):
        raise AccountError("This password is too easy to guess. Choose another.")
    return password


def _find(data: AccountsData, name: str) -> Optional[Person]:
    return next((p for p in data.people if _key(p.name) == _key(name)), None)


def _require(data: AccountsData, name: str) -> Person:
    person = _find(data, name)
    if person is None:
        raise AccountError("There is no account with this name.")
    return person


def _end(data: AccountsData, person: Person, keep: Optional[str] = None) -> None:
    kept = _token_hash(keep) if keep else None
    data.sign_ins = {k: s for k, s in data.sign_ins.items() if _key(s.name) != _key(person.name) or k == kept}


def _not_last_office(data: AccountsData, person: Person) -> None:
    if person.role == "office" and sum(p.role == "office" for p in data.people) == 1:
        raise AccountError("This is the only office account, so it must stay.")


class Accounts:
    """Reads and changes the accounts. Safe to use from several threads and several copies of the app."""

    def __init__(self, records: RecordStore, days: float) -> None:
        self._records = records
        self.seconds = days * 86400

    def _read(self) -> AccountsData:
        body = self._records.get(ACCOUNTS, "all")
        # A damaged record must stop the app, not open it for a new first account.
        return AccountsData() if body is None else AccountsData.model_validate_json(body)

    def _write(self, data: AccountsData) -> None:
        self._records.put(ACCOUNTS, "all", data.model_dump_json())

    def people(self) -> list[Person]:
        return sorted(self._read().people, key=lambda p: _key(p.name))

    def add(self, name: str, password: str, role: Role, first_only: bool = False) -> Person:
        name = " ".join(name.split())
        if not name or len(name) > MAX_NAME or not re.fullmatch(r"[^\x00-\x1f<>/\\]*\w[^\x00-\x1f<>/\\]*", name):
            raise AccountError("Enter the person's name.")
        salt = secrets.token_hex(16)
        person = Person(name=name, role=role, salt=salt, password_hash=_hash(_checked_password(name, password), salt))
        with self._records.change(ACCOUNTS):
            data = self._read()
            if first_only and data.people:
                raise AccountError("The first account already exists. Sign in with it.")
            if _find(data, name) is not None:
                raise AccountError("There is already an account with this name.")
            data.people.append(person)
            self._write(data)
        return person

    def set_password(self, name: str, password: str, keep: Optional[str] = None) -> None:
        """Change a password. It ends that person's sign-ins, except the one with the token ``keep``."""
        salt = secrets.token_hex(16)
        hashed = _hash(_checked_password(name, password), salt)
        with self._records.change(ACCOUNTS):
            data = self._read()
            person = _require(data, name)
            person.salt, person.password_hash = salt, hashed
            _end(data, person, keep)
            self._write(data)

    def set_role(self, name: str, role: Role) -> None:
        with self._records.change(ACCOUNTS):
            data = self._read()
            person = _require(data, name)
            if role != person.role:
                _not_last_office(data, person)
                person.role = role
                self._write(data)

    def remove(self, name: str) -> None:
        with self._records.change(ACCOUNTS):
            data = self._read()
            person = _require(data, name)
            _not_last_office(data, person)
            _end(data, person)
            data.people.remove(person)
            self._write(data)

    def password_is(self, name: str, password: str) -> Optional[Person]:
        """The person, if the password is right. A name that does not exist takes just as long."""
        person = _find(self._read(), name)
        salt = person.salt if person else "00" * 16
        right = hmac.compare_digest(_hash(password[:MAX_PASSWORD + 1], salt), person.password_hash if person else "0" * 128)
        return person if person is not None and right else None

    def sign_in(self, person: Person) -> str:
        """A new token for this person."""
        token = secrets.token_urlsafe(32)
        with self._records.change(ACCOUNTS):
            now = time.time()
            data = self._read()
            data.sign_ins = {k: s for k, s in data.sign_ins.items() if s.until > now}
            data.sign_ins[_token_hash(token)] = SignIn(name=person.name, until=now + self.seconds)
            self._write(data)
        return token

    def who(self, token: Optional[str]) -> Optional[Person]:
        if not token:
            return None
        data = self._read()
        found = data.sign_ins.get(_token_hash(token))
        return _find(data, found.name) if found is not None and found.until > time.time() else None

    def sign_out(self, token: Optional[str]) -> None:
        if not token:
            return
        with self._records.change(ACCOUNTS):
            data = self._read()
            if data.sign_ins.pop(_token_hash(token), None) is not None:
                self._write(data)
