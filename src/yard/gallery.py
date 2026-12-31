"""Finding the few enrolled faces that could be the one in a picture, among thousands.

Every enrolled face keeps its strongest spots in memory. The spots of a new face vote for the faces that own their
nearest neighbours; only the faces with most votes are then compared closely (``timberid.compare``). A plain search
through all of them is fast enough for the logs of a yard, so no vector database is needed.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import threading
from typing import Callable, Container, Iterable, Optional

import numpy as np

from src.yard.timberid import EXTRACTOR, Candidate, Comparison, Fingerprint, compare, unit

_KEPT = 120  # strongest spots of each enrolled face held in memory: 15 KB a face
_ASKING = 200  # strongest spots of the new face that vote
_NEIGHBOURS = 6
_COMPARE_ALL = 24  # with so few faces, a vote saves nothing
_BLOCK = 500  # faces compared at a time, to keep memory flat
_CACHED = 256  # full fingerprints kept in memory, 95 KB each


@dataclass(frozen=True)
class Enrolled:
    """An enrolled face."""

    fingerprint_id: int
    log_id: str
    end: Optional[str]


@dataclass(frozen=True)
class Found:
    candidate: Candidate
    comparison: Comparison


class Gallery:
    """The enrolled faces. ``load`` fetches the full fingerprint of one of them."""

    def __init__(self, load: Callable[[int], Fingerprint]) -> None:
        self._load = load
        self._lock = threading.RLock()
        self._cache: OrderedDict[int, Fingerprint] = OrderedDict()
        self._faces: list[Enrolled] = []
        self._spots: list[np.ndarray] = []
        self._packed: Optional[tuple[np.ndarray, np.ndarray]] = None  # all spots, and where each face's spots start

    def __len__(self) -> int:
        return len(self._faces)

    def replace(self, faces: Iterable[tuple[Enrolled, Fingerprint]]) -> None:
        kept = [(face, print_.strongest(_KEPT).copy()) for face, print_ in faces if print_.extractor == EXTRACTOR and len(print_)]
        with self._lock:
            self._faces, self._spots = [face for face, _ in kept], [spots for _, spots in kept]
            self._packed = None
            self._cache.clear()

    def add(self, face: Enrolled, print_: Fingerprint) -> None:
        if print_.extractor != EXTRACTOR or not len(print_):
            return
        with self._lock:
            if any(known.fingerprint_id == face.fingerprint_id for known in self._faces):
                return
            self._faces.append(face)
            self._spots.append(print_.strongest(_KEPT).copy())
            self._packed = None

    def remove(self, fingerprint_ids: Container[int]) -> None:
        with self._lock:
            left = [(f, s) for f, s in zip(self._faces, self._spots) if f.fingerprint_id not in fingerprint_ids]
            self._faces, self._spots = [f for f, _ in left], [s for _, s in left]
            self._packed = None

    def _full(self, fingerprint_id: int) -> Fingerprint:
        with self._lock:
            known = self._cache.get(fingerprint_id)
            if known is not None:
                self._cache.move_to_end(fingerprint_id)
                return known
        print_ = self._load(fingerprint_id)
        with self._lock:
            self._cache[fingerprint_id] = print_
            while len(self._cache) > _CACHED:
                self._cache.popitem(last=False)
        return print_

    def shortlist(self, query: Fingerprint, count: int, leave_out: Container[str] = ()) -> list[Enrolled]:
        """The faces of up to ``count`` logs that could be this one, most votes first."""
        with self._lock:
            faces = self._faces
            if self._packed is None and faces:
                starts = np.concatenate([[0], np.cumsum([len(s) for s in self._spots])])
                self._packed = (np.concatenate(self._spots), starts)
            packed = self._packed
        usable = np.array([face.log_id not in leave_out for face in faces], dtype=bool)
        if usable.sum() <= _COMPARE_ALL or packed is None or not len(query):
            return [face for face, use in zip(faces, usable) if use]
        spots, starts = packed
        asking = unit(query.strongest(_ASKING))
        nearest = np.full((len(asking), len(faces)), -1.0, np.float32)  # for each spot, its nearest one on every face
        for first in range(0, len(faces), _BLOCK):
            last = min(len(faces), first + _BLOCK)
            block = spots[starts[first] : starts[last]].astype(np.float32) / 512.0  # RootSIFT has length one
            nearest[:, first:last] = np.maximum.reduceat(asking @ block.T, starts[first:last] - starts[first], axis=1)
        nearest[:, ~usable] = -1.0
        top = np.argpartition(-nearest, _NEIGHBOURS - 1, axis=1)[:, :_NEIGHBOURS]
        top = np.take_along_axis(top, np.argsort(-np.take_along_axis(nearest, top, axis=1), axis=1), axis=1)
        # A spot votes by how much nearer a face is than the last one kept, which stands for "anything".
        away = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * np.take_along_axis(nearest, top, axis=1)))
        weight = np.maximum(0.0, away[:, -1:] - away[:, :-1])
        votes = np.bincount(top[:, :-1].reshape(-1), weights=weight.reshape(-1), minlength=len(faces))
        chosen: list[Enrolled] = []
        logs: set[str] = set()
        for index in np.argsort(-votes, kind="stable"):
            face = faces[index]
            if votes[index] <= 0.0 or (len(logs) >= count and face.log_id not in logs) or len(chosen) >= 2 * count:
                break
            if usable[index]:
                logs.add(face.log_id)
                chosen.append(face)
        return chosen

    def search(self, query: Fingerprint, count: int = 5, leave_out: Container[str] = ()) -> list[Found]:
        """The likeliest enrolled faces, compared closely, best first."""
        found = []
        for face in self.shortlist(query, count, leave_out):
            comparison = compare(query, self._full(face.fingerprint_id))
            found.append(Found(Candidate(log_id=face.log_id, end=face.end, fingerprint_id=face.fingerprint_id, points=comparison.points, spread=comparison.spread), comparison))
        return sorted(found, key=lambda f: -f.candidate.points)
