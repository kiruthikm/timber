"""One kind of error for everything the yard refuses, with words for the person and a code for the screen."""

from __future__ import annotations


class YardError(Exception):
    """Something that cannot be done. ``status`` is the HTTP answer, ``code`` tells the screen what to offer."""

    status = 422

    def __init__(self, message: str, code: str = "refused") -> None:
        super().__init__(message)
        self.message, self.code = message, code


class NotThere(YardError):
    status = 404

    def __init__(self, what: str) -> None:
        super().__init__(f"{what} was not found.", "not_found")


class Conflict(YardError):
    """It fits no longer: something else happened first."""

    status = 409


def reason_given(reason: str | None, what: str) -> str:
    """A reason of at least a few letters, for changes that must be explained."""
    words = (reason or "").strip()
    if len(words) < 3:
        raise YardError(f"Write why {what}.", "reason_needed")
    return words[:500]
