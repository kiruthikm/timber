"""Scores the app on photos whose right answers are known, and writes down the errors, not only the averages.

A folder to score holds ``photos.csv``, ``logs.csv`` and, for truck loads, ``trucks.csv`` (columns in ``study.py``). It
comes from the field study in the app or is made by hand. Four questions, each on its own:

* **measurement**: how far the sizes are from the tape, end by end and log by log, and how often a photo is refused.
* **timberid**: how often a log is recognised again, how often a wrong one is accepted, and what logs that are not
  enrolled are taken for.
* **trucks**: a loading is replayed through the app itself, and what it says is on the truck is compared with the truth.
* **altered**: the same photos made harder on purpose.

Limits are only ever tuned on some of the logs and scored on the others. Shares come with their 95% range: 20 of 20
right means "somewhere above 84%", not "100%".
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import tempfile
import time
from typing import Any, Callable, Literal, Optional, Sequence

import cv2
import numpy as np
from pydantic import BaseModel, ValidationError

from src.rear_audit import load_image_bgr
from src.schemas import AppConfig, TimberIdConfig
from src.storage import SqliteRecords
from src.yard.altered import ALTERATIONS, cut_out
from src.yard.calibration import load_lens
from src.yard.closeup import SIDE, Closeup, closeup, disc, side_picture
from src.yard.commercial import EndSize, Rule, choose_diameter, volume
from src.yard.errors import YardError
from src.yard.gallery import Enrolled, Gallery
from src.yard.measure import VERSION, EndReading, camera_of, read_end
from src.yard.study import LOG_COLUMNS, PHOTO_COLUMNS
from src.yard.timberid import EXTRACTOR, STATE_NAMES, WEAK_FEATURES, Candidate, Fingerprint, best_of_each_log, decide, fingerprint

TUNE_SHARE = 0.3  # of the logs; the limits may be tuned on these and are scored on the others
MOST_FAILURES = 40  # pictures of failures kept
Say = Callable[[str], None]
EASY_HOURS = 1.0  # a reference and a query closer in time than this are nearly the same picture


class LogTruth(BaseModel):
    log: str
    girth_a_cm: Optional[float] = None
    girth_b_cm: Optional[float] = None
    length_m: Optional[float] = None
    species: Optional[str] = None
    note: Optional[str] = None
    app_a_cm: Optional[float] = None
    app_b_cm: Optional[float] = None
    app_length_m: Optional[float] = None
    app_cft: Optional[float] = None
    minutes: Optional[float] = None


class Shot(BaseModel):
    """One cut face in one photo."""

    file: str
    log: str
    end: Literal["A", "B", "side"]
    role: Literal["reference", "query"]
    x: Optional[float] = None
    y: Optional[float] = None
    diameter_px: Optional[float] = None
    place: Optional[str] = None
    light: Optional[str] = None
    state: Optional[str] = None
    distance_m: Optional[float] = None
    slant_deg: Optional[float] = None
    group: Optional[str] = None
    device: Optional[str] = None
    taken_at: Optional[str] = None
    note: Optional[str] = None
    drawn: Optional[str] = None

    def outline(self) -> Optional[list[list[float]]]:
        return [[float(v) for v in pair.split(",")] for pair in self.drawn.split()] if self.drawn else None


def _table(path: Path, columns: Sequence[str]) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = [{key.strip(): value.strip() or None for key, value in row.items() if key and value is not None} for row in csv.DictReader(handle)]
    unknown = set().union(*rows) - set(columns) if rows else set()
    if unknown:
        raise YardError(f"{path.name} has columns that are not known: {', '.join(sorted(unknown))}. Known are {', '.join(columns)}.", "bad_dataset")
    return [row for row in rows if any(row.values())]


def _parse(model: Any, rows: list[dict[str, Any]], name: str) -> list[Any]:
    found = []
    for number, row in enumerate(rows, start=2):
        try:
            found.append(model(**row))
        except ValidationError as exc:
            first = exc.errors()[0]
            raise YardError(f"{name}, line {number}, column {first['loc'][0]}: {first['msg']}.", "bad_dataset") from None
    return found


@dataclass
class Dataset:
    folder: Path
    logs: dict[str, LogTruth]
    shots: list[Shot]
    trucks: dict[str, dict[str, bool]] = field(default_factory=dict)  # truck -> log -> it went on that truck

    @classmethod
    def load(cls, folder: Path) -> "Dataset":
        folder = Path(folder)
        shots = _parse(Shot, _table(folder / "photos.csv", PHOTO_COLUMNS), "photos.csv")
        if not shots:
            raise YardError(f"There is no photos.csv with photos in {folder}.", "bad_dataset")
        missing = sorted({shot.file for shot in shots if not (folder / shot.file).is_file()})
        if missing:
            raise YardError(f"{len(missing)} photos are not in the folder, such as {missing[0]}.", "bad_dataset")
        logs = {truth.log: truth for truth in _parse(LogTruth, _table(folder / "logs.csv", LOG_COLUMNS), "logs.csv")}
        trucks: dict[str, dict[str, bool]] = {}
        for row in _table(folder / "trucks.csv", ("truck", "log", "loaded")):
            trucks.setdefault(row["truck"], {})[row["log"]] = (row.get("loaded") or "").lower() in ("yes", "y", "1", "true")
        return cls(folder, logs, shots, trucks)

    def of(self, role: str, *, side: bool = False) -> list[Shot]:
        return [shot for shot in self.shots if shot.role == role and (shot.end == "side") == side]

    @property
    def enrolled(self) -> set[str]:
        return {shot.log for shot in self.of("reference")}


def is_tuning(log: str) -> bool:
    """Whether a log belongs to the part that limits may be tuned on. By its name, so it never changes sides."""
    return int(hashlib.sha256(log.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < TUNE_SHARE


def share(count: int, of: int) -> dict[str, Any]:
    """A share with its 95% range (Wilson)."""
    if not of:
        return {"count": 0, "of": 0, "pct": None, "low": None, "high": None}
    p, z = count / of, 1.96
    middle, reach = (p + z * z / (2 * of)) / (1 + z * z / of), z * math.sqrt(p * (1 - p) / of + z * z / (4 * of * of)) / (1 + z * z / of)
    return {"count": count, "of": of, "pct": round(100 * p, 1), "low": round(100 * max(0.0, middle - reach), 1), "high": round(100 * min(1.0, middle + reach), 1)}


@dataclass(frozen=True)
class Seen:
    """What is kept of one face: enough to look it up, to check its size and to show it, but not the photo."""

    reading: Optional[EndReading] = None  # only when the app outlined the face
    ring: Optional[tuple[float, float, float]] = None  # middle and width in the photo
    print_: Optional[Fingerprint] = None
    readable: bool = False
    picture: Optional[bytes] = None


class Faces:
    """Cuts the faces out of the photos the way the app does, once each, and notes how long that takes."""

    def __init__(self, data: Dataset, config: AppConfig, detector: Callable[[], Any], root: Path = Path(".")) -> None:
        self.data, self.config, self._detector = data, config, detector
        self._lenses = Path(root) / config.measurement.lenses_dir
        board, own = config.rear_audit, config.measurement
        self.marker = {"marker_cm": own.marker_cm or board.reference_marker_cm or 15.0, "dictionary": board.reference_marker_dictionary, "marker_ids": own.marker_ids if own.marker_ids is not None else board.reference_marker_ids}
        self.seconds: list[float] = []
        self._image: tuple[str, Any] = ("", None)
        self._seen: dict[int, Seen] = {}

    def image(self, shot: Shot) -> np.ndarray:
        if self._image[0] != shot.file:
            self._image = (shot.file, load_image_bgr(self.data.folder / shot.file))
        return self._image[1]

    def see(self, shot: Shot) -> Seen:
        if id(shot) not in self._seen:
            self._seen[id(shot)] = self._look(shot)
        return self._seen[id(shot)]

    def _look(self, shot: Shot) -> Seen:
        reading, tap = None, (shot.x, shot.y) if shot.x is not None and shot.y is not None else None
        if tap and shot.diameter_px:
            ring: Optional[tuple[float, float, float]] = (*tap, shot.diameter_px)
            face: Optional[Closeup] = closeup(self.image(shot), disc(*tap, shot.diameter_px))
        else:
            image, started = self.image(shot), time.perf_counter()
            camera = camera_of(self.data.folder / shot.file)
            lens = load_lens(self._lenses, camera.lens, (image.shape[1], image.shape[0]))
            result = read_end(image, self._detector(), **self.marker, camera=camera, lens=lens, tap=None if shot.drawn else tap, drawn=shot.outline(), min_face_px=self.config.timberid.min_face_px)
            self.seconds.append(time.perf_counter() - started)
            reading, face, ring = result.reading, result.closeup, None
            if reading.outline and reading.face_px:
                x, y = np.mean(reading.outline, axis=0)
                ring = (float(x), float(y), reading.face_px)
        if face is None:
            return Seen(reading, ring)
        print_, picture = fingerprint(face), cv2.imencode(".jpg", face.picture, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
        return Seen(reading, ring, print_, readable(face, print_, self.config.timberid), picture)


def readable(face: Closeup, print_: Fingerprint, limits: TimberIdConfig) -> bool:
    """The same test as ``Inventory.readable``."""
    return len(print_) >= WEAK_FEATURES and not any(check.severity == "retake" for check in face.checks(limits.min_face_px))


# --- measurement -------------------------------------------------------------------------------------------------


def errors(pairs: Sequence[tuple[float, float]]) -> dict[str, Any]:
    """How far measured values are from true ones. ``bias`` is the mean with its sign, the rest is without."""
    if not pairs:
        return {"n": 0}
    measured, true = np.array(pairs, dtype=float).T
    off = measured - true
    return {"n": len(pairs), "bias": round(float(off.mean()), 3), "mean": round(float(np.abs(off).mean()), 3), "median": round(float(np.median(np.abs(off))), 3), "p90": round(float(np.quantile(np.abs(off), 0.9)), 3),
            "max": round(float(np.abs(off).max()), 3), "mean_pct": round(float(100 * np.abs(off / true).mean()), 2)}


def score_measurement(data: Dataset, faces: Faces, rule: Rule) -> dict[str, Any]:
    """The sizes against the tape. A tape gives a girth, so it is compared with the girth of the outline."""
    again: list[tuple[float, float]] = []
    kept: list[tuple[float, float]] = []
    worst: list[dict[str, Any]] = []
    refused: Counter[str] = Counter()
    photos = by_hand = accepted = 0
    for shot in data.of("reference"):
        truth = data.logs.get(shot.log)
        girth = getattr(truth, f"girth_{shot.end.lower()}_cm") if truth else None
        if not girth or shot.diameter_px:
            continue
        reading = faces.see(shot).reading
        photos, by_hand = photos + 1, by_hand + bool(shot.drawn)
        if reading is None or not reading.accepted or reading.size is None:
            refused.update(check.code for check in (reading.checks if reading else []) if check.severity == "retake")
            continue
        accepted += 1
        again.append((reading.size.tape_cm, girth / math.pi))
        worst.append({"log": shot.log, "end": shot.end, "file": shot.file, "app_cm": round(reading.size.tape_cm, 2), "tape_cm": round(girth / math.pi, 2), "off_cm": round(reading.size.tape_cm - girth / math.pi, 2), "expected_error_cm": reading.error_cm})
    volumes: list[tuple[float, float]] = []
    lengths: list[tuple[float, float]] = []
    for truth in data.logs.values():
        for app, girth in ((truth.app_a_cm, truth.girth_a_cm), (truth.app_b_cm, truth.girth_b_cm)):
            if app and girth:
                kept.append((app, girth / math.pi))
        if truth.app_length_m and truth.length_m:
            lengths.append((truth.app_length_m, truth.length_m))
        if truth.app_cft and truth.girth_a_cm and truth.girth_b_cm and truth.length_m:
            chosen = choose_diameter({"A": EndSize.round(truth.girth_a_cm / math.pi), "B": EndSize.round(truth.girth_b_cm / math.pi)}, rule)
            assert chosen is not None
            volumes.append((truth.app_cft, volume(chosen.diameter_cm, truth.length_m).cft))
    totals = [sum(side) for side in zip(*volumes)] if volumes else [0.0, 0.0]
    minutes = [truth.minutes for truth in data.logs.values() if truth.minutes]
    return {
        "photos": photos, "accepted": share(accepted, photos), "outlined_by_hand": by_hand, "refused_because": dict(refused.most_common()),
        "diameter_cm": errors(again), "within_1_cm": share(sum(abs(a - b) <= 1.0 for a, b in again), len(again)),
        "as_registered_cm": errors(kept), "length_m": errors(lengths), "cft_per_log": errors(volumes),
        "cft_total": {"app": round(totals[0], 2), "tape": round(totals[1], 2), "off_pct": round(100 * (totals[0] / totals[1] - 1), 2) if totals[1] else None},
        "minutes_per_log": round(float(np.median(minutes)), 1) if minutes else None, "worst": sorted(worst, key=lambda row: -abs(row["off_cm"]))[:10],
    }


# --- recognition -------------------------------------------------------------------------------------------------


@dataclass
class Trial:
    """One face that was looked up, and whether the answer was right."""

    shot: Shot
    enrolled: bool
    spots: int
    readable: bool
    found: list[Candidate]  # against everything that is enrolled
    without: list[Candidate]  # as if this log had never been enrolled

    def state(self, limits: TimberIdConfig, *, left_out: bool = False) -> str:
        """accepted, wrong, or why there was no answer."""
        answer = decide(self.without if left_out else self.found, limits, readable=self.readable, spots=self.spots)
        if answer.state != "accepted":
            return answer.state
        return "accepted" if answer.log_id == self.shot.log and not left_out else "wrong"

    @property
    def own(self) -> int:
        return max((c.points for c in self.found if c.log_id == self.shot.log), default=0)

    @property
    def other(self) -> int:
        return max((c.points for c in (*self.found, *self.without) if c.log_id != self.shot.log), default=0)

    @property
    def place(self) -> Optional[int]:
        """1 when its own log came first; None when it was not even among the ones compared closely."""
        names = [c.log_id for c in best_of_each_log(self.found) if c.points > 0]
        return names.index(self.shot.log) + 1 if self.shot.log in names else None


def enrol(shots: Sequence[Shot], faces: Faces) -> Gallery:
    prints = {number: seen.print_ for number, shot in enumerate(shots) if (seen := faces.see(shot)).print_ is not None}
    gallery = Gallery(prints.__getitem__)
    gallery.replace((Enrolled(number, shot.log, shot.end), prints[number]) for number, shot in enumerate(shots) if number in prints)
    return gallery


def look_up(shot: Shot, print_: Optional[Fingerprint], is_readable: bool, gallery: Gallery, limits: TimberIdConfig, enrolled: bool) -> Trial:
    if print_ is None:
        return Trial(shot, enrolled, 0, False, [], [])
    found = [f.candidate for f in gallery.search(print_, limits.shortlist)]
    # The nearest logs without its own: what the app would say had this log never been registered.
    without = [f.candidate for f in gallery.search(print_, limits.shortlist, leave_out={shot.log})] if enrolled else found
    return Trial(shot, enrolled, len(print_), is_readable, found, without)


def summary(trials: Sequence[Trial], limits: TimberIdConfig) -> dict[str, Any]:
    """Shares over some trials. Logs that are enrolled and logs that are not are counted apart."""
    known, strangers = [t for t in trials if t.enrolled], [t for t in trials if not t.enrolled]
    states = Counter(t.state(limits) for t in known)
    alone = [t.state(limits, left_out=True) for t in known]
    unknown = Counter(t.state(limits) for t in strangers)
    return {
        "faces": len(known), "logs": len({t.shot.log for t in known}),
        "accepted_right": share(states["accepted"], len(known)), "accepted_wrong": share(states["wrong"], len(known)),
        "left_to_a_person": share(sum(states[s] for s in ("review", "ambiguous")), len(known)), "called_unknown": share(states["unknown"], len(known)),
        "photo_refused": share(sum(states[s] for s in ("low_quality", "insufficient")), len(known)),
        "right_first": share(sum(t.place == 1 for t in known), len(known)), "right_in_shortlist": share(sum(t.place is not None for t in known), len(known)),
        "strangers": len(strangers), "strangers_accepted": share(unknown["wrong"], len(strangers)),
        "strangers_left_to_a_person": share(sum(unknown[s] for s in ("review", "ambiguous")), len(strangers)),
        "left_out_accepted": share(alone.count("wrong"), len(alone)), "left_out_left_to_a_person": share(sum(alone.count(s) for s in ("review", "ambiguous")), len(alone)),
        "points_right": _spread([t.own for t in known]), "points_wrong": _spread([t.other for t in trials]),
    }


def _spread(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {}
    low, tenth, middle, ninetieth, high = np.quantile(np.asarray(values, dtype=float), [0, 0.1, 0.5, 0.9, 1])
    return {"min": round(float(low), 1), "p10": round(float(tenth), 1), "median": round(float(middle), 1), "p90": round(float(ninetieth), 1), "max": round(float(high), 1)}


def tune(trials: Sequence[Trial], limits: TimberIdConfig) -> dict[str, Any]:
    """The lowest limit that accepts no wrong log on the tuning part. A proposal to look at, never applied by itself."""
    highest = max((t.other for t in trials), default=0)
    proposed = max(8, highest + 1)
    table = []
    for points in sorted({12, 16, 20, limits.accept_points, 30, 40, proposed}):
        tried = limits.model_copy(update={"accept_points": points, "review_points": min(points, limits.review_points)})
        s = summary(trials, tried)
        table.append({"accept_points": points, "accepted_right_pct": s["accepted_right"]["pct"], "accepted_wrong": s["accepted_wrong"]["count"] + s["strangers_accepted"]["count"] + s["left_out_accepted"]["count"]})
    return {"faces": len(trials), "highest_wrong": highest, "proposed_accept_points": proposed, "table": table}


def _band(value: Optional[float], edges: Sequence[float], unit: str) -> Optional[str]:
    if value is None:
        return None
    low = 0.0
    for edge in edges:
        if value <= edge:
            return f"{low:g} to {edge:g} {unit}"
        low = edge
    return f"over {low:g} {unit}"


def _conditions(shot: Shot, face_px: Optional[float]) -> dict[str, Optional[str]]:
    return {"place": shot.place, "light": shot.light, "state": shot.state, "distance": _band(shot.distance_m, (2, 4, 8), "m"), "slant": _band(shot.slant_deg, (10, 25, 40), "degrees"),
            "width of the face": _band(face_px, (90, 150, 300), "px"), "phone": shot.device, "end": shot.end}


def _hours_apart(data: Dataset) -> list[float]:
    """Time between the photo a log was registered with and each later one."""

    def when(shot: Shot) -> Optional[datetime]:
        try:
            moment = datetime.fromisoformat((shot.taken_at or "").replace("Z", "+00:00"))
        except ValueError:
            return None
        return moment.replace(tzinfo=None)

    first = {(shot.log, shot.end): when(shot) for shot in data.of("reference")}
    pairs = [(first.get((shot.log, shot.end)), when(shot)) for shot in data.of("query")]
    return [abs((b - a).total_seconds()) / 3600.0 for a, b in pairs if a and b]


def score_timberid(data: Dataset, faces: Faces, gallery: Gallery, limits: TimberIdConfig, failures: Optional[Path] = None) -> dict[str, Any]:
    """Recognition of the ends. Every known log is also looked up as if it had never been enrolled."""
    seconds, trials = [], []
    for shot in sorted(data.of("query"), key=lambda s: s.file):
        seen, enrolled = faces.see(shot), shot.log in data.enrolled
        started = time.perf_counter()
        trials.append(look_up(shot, seen.print_, seen.readable, gallery, limits, enrolled))
        seconds.append((time.perf_counter() - started) / (2 if enrolled else 1))  # an enrolled log is looked up twice
    tuning, testing = [t for t in trials if is_tuning(t.shot.log)], [t for t in trials if not is_tuning(t.shot.log)]
    proposal = tune(tuning, limits)
    proposed = limits.model_copy(update={"accept_points": proposal["proposed_accept_points"], "review_points": min(limits.review_points, proposal["proposed_accept_points"])})
    groups: dict[str, dict[str, list[Trial]]] = {}
    for trial in trials:
        ring = faces.see(trial.shot).ring
        for name, value in _conditions(trial.shot, ring[2] if ring else None).items():
            if value:
                groups.setdefault(name, {}).setdefault(value, []).append(trial)
    lost = [t for t in trials if (t.enrolled and t.state(limits) != "accepted") or (not t.enrolled and t.state(limits) in ("wrong", "review", "ambiguous"))]
    lost.sort(key=lambda t: (t.state(limits) != "wrong", t.own))
    hours = _hours_apart(data)
    easy = not hours or float(np.median(hours)) < EASY_HOURS
    return {
        "enrolled_faces": len(gallery), "enrolled_logs": len(data.enrolled), "hours_apart": _spread(hours), "easy": easy,
        "limits": limits.model_dump(), "test": summary(testing, limits), "all": summary(trials, limits), "tuning": proposal, "test_with_proposal": summary(testing, proposed),
        "by_condition": {name: {value: summary(some, limits) for value, some in sorted(values.items())} for name, values in groups.items() if len(values) > 1 or name != "end"},
        "failures": [_failure(t, data, faces, limits, failures, number) for number, t in enumerate(lost[:MOST_FAILURES])], "failure_count": len(lost),
        "seconds_per_search": round(float(np.median(seconds)), 3) if seconds else None,
    }


def _failure(trial: Trial, data: Dataset, faces: Faces, limits: TimberIdConfig, folder: Optional[Path], number: int) -> dict[str, Any]:
    """One failure in words, and as a picture: the face, its own reference, and the nearest other log."""
    nearest = next((c for c in best_of_each_log(trial.found) if c.log_id != trial.shot.log), None)
    row = {"log": trial.shot.log, "end": trial.shot.end, "file": trial.shot.file, "enrolled": trial.enrolled, "answer": trial.state(limits), "points_right": trial.own, "nearest_other": nearest.log_id if nearest else None, "points_other": nearest.points if nearest else 0}
    if folder is not None:
        def picture(shot: Optional[Shot]) -> np.ndarray:
            saved = faces.see(shot).picture if shot else None
            return cv2.imdecode(np.frombuffer(saved, np.uint8), cv2.IMREAD_COLOR) if saved else np.full((SIDE, SIDE, 3), 225, np.uint8)

        own = next((s for s in data.of("reference") if (s.log, s.end) == (trial.shot.log, trial.shot.end)), None)
        other = next((s for s in data.of("reference") if nearest and (s.log, s.end) == (nearest.log_id, nearest.end)), None)
        folder.mkdir(parents=True, exist_ok=True)
        row["picture"] = f"{number + 1:03d}_{re.sub(r'[^A-Za-z0-9_-]+', '-', trial.shot.log)}_{row['answer']}.jpg"
        cv2.imwrite(str(folder / row["picture"]), np.hstack([picture(trial.shot), picture(own), picture(other)]))
    return row


def score_altered(data: Dataset, faces: Faces, gallery: Gallery, limits: TimberIdConfig, most: int = 24) -> dict[str, Any]:
    """The later photos again, each made harder in one way."""
    queries = [shot for shot in data.of("query") if shot.log in data.enrolled]
    queries = queries[:: max(1, math.ceil(len(queries) / most))]
    pieces = [(shot, cut_out(faces.image(shot), *ring)) for shot in sorted(queries, key=lambda s: s.file) if (ring := faces.see(shot).ring)]

    def score(alteration: Callable[..., Any]) -> dict[str, Any]:
        trials = []
        for number, (shot, piece) in enumerate(pieces):
            face = alteration(piece, np.random.default_rng(number)).closeup()
            print_ = fingerprint(face)
            trials.append(look_up(shot, print_, readable(face, print_, limits), gallery, limits, True))
        return summary(trials, limits)

    names = {"as taken": lambda face, _: face, **ALTERATIONS}
    with ThreadPoolExecutor(max_workers=max(1, min(4, (os.cpu_count() or 2) - 2))) as pool:
        return {"faces": len(pieces), "rows": dict(zip(names, pool.map(score, names.values())))}


def score_sides(data: Dataset, faces: Faces) -> Optional[dict[str, Any]]:
    """The bark, for itself. On trial: it never decides anything in the app."""
    references, queries = data.of("reference", side=True), data.of("query", side=True)
    if not references or not queries:
        return None
    prints = {number: fingerprint(side_picture(faces.image(shot))) for number, shot in enumerate(references)}
    gallery = Gallery(prints.__getitem__)
    gallery.replace((Enrolled(number, shot.log, None), prints[number]) for number, shot in enumerate(references))
    right, wrong = [], []
    for shot in queries:
        found = best_of_each_log([f.candidate for f in gallery.search(fingerprint(side_picture(faces.image(shot))), 5)])
        right.append(next((c.points for c in found if c.log_id == shot.log), 0))
        wrong.append(next((c.points for c in found if c.log_id != shot.log), 0))
    return {"photos": len(queries), "right_first": share(sum(a > b for a, b in zip(right, wrong)), len(queries)), "points_right": _spread(right), "points_wrong": _spread(wrong)}


# --- whole trucks ------------------------------------------------------------------------------------------------


def score_trucks(data: Dataset, config: AppConfig, detector: Callable[[], Any], say: Say) -> dict[str, Any]:
    """Replay each loading through the app itself, in a yard of its own that is thrown away afterwards."""
    with tempfile.TemporaryDirectory(prefix="timber-replay-", ignore_cleanup_errors=True) as folder:
        replay = _Replay(data, config, detector, Path(folder), say)
        skipped = replay.register()
        trucks = [replay.load(truck, f"REPLAY{number:03d}") for number, truck in enumerate(sorted(data.trucks), start=1)]
    total = {name: sum(truck[name] for truck in trucks) for name in ("loaded", "verified_right", "verified_wrong", "inferred_right", "inferred_wrong", "missed")}
    return {"trucks": trucks, "not_registered": skipped, "recognised": share(total["verified_right"], total["loaded"]), **total}


class _Replay:
    """A yard in a temporary folder. The logs of the study are registered in it, then the trucks are loaded one by one."""

    BY = "evaluation"

    def __init__(self, data: Dataset, config: AppConfig, detector: Callable[[], Any], folder: Path, say: Say) -> None:
        from src.yard.app import Yard

        self.data, self.say, self.ids = data, say, {}
        self.yard = Yard(config, SqliteRecords(folder / "replay.db"), detector, folder).ready()

    def _keep(self, file: str) -> Any:
        part = self.yard.photos.incoming()
        part.write_bytes((self.data.folder / file).read_bytes())
        return self.yard.photos.keep(part, Path(file).name)

    def register(self) -> list[str]:
        """Register every log with a reference photo, by the tape where the photo cannot be measured. Returns the rest."""
        inventory, skipped = self.yard.inventory, []
        names = sorted(self.data.enrolled)
        for place, name in enumerate(names):
            truth, key = self.data.logs.get(name, LogTruth(log=name)), f"replay-{place:06d}"
            log_id = inventory.start(key, self.BY, length_m=truth.length_m or truth.app_length_m or 3.0)
            for shot in self.data.of("reference"):
                if shot.log == name:
                    tap = (shot.x, shot.y) if shot.x is not None and shot.y is not None else None
                    inventory.add_photo(log_id, shot.end, self._keep(shot.file), f"{key}-{shot.end}", self.BY, tap=tap)
                    self.yard.jobs.run_waiting()
            ends = inventory.view(log_id).ends
            for end in ("A", "B"):
                girth = getattr(truth, f"girth_{end.lower()}_cm") or math.pi * (getattr(truth, f"app_{end.lower()}_cm") or 0.0)
                if ends[end].accepted is None and girth:
                    inventory.add_tape(log_id, end, girth, "from the tables of the study", f"{key}-{end}-tape", self.BY)
            try:
                inventory.register(log_id, self.BY, twin_reason="the study says these are two logs", ends_reason="the study says these are its ends")
                self.ids[name] = log_id
            except YardError as exc:
                skipped.append(f"{name}: {exc.message}")
            if (place + 1) % 10 == 0:
                self.say(f"{place + 1} of {len(names)} logs registered")
        return skipped

    def _photos(self, scan_id: int, truck: str, place: str, view: str) -> int:
        files = sorted({shot.file for shot in self.data.shots if shot.group == truck and shot.place == place})
        for number, file in enumerate(files):
            self.yard.dispatch.add_photo(scan_id, self._keep(file), f"replay-{scan_id}-{place}-{number}", view, self.BY)
            self.yard.jobs.run_waiting()
        return len(files)

    def load(self, truck: str, plate: str) -> dict[str, Any]:
        """One loading: the logs that lay there, the photos of the truck, and those of what it left."""
        self.say(f"Replaying {truck}")
        inventory, dispatch, truth = self.yard.inventory, self.yard.dispatch, self.data.trucks[truck]
        zone = inventory.add_zone(f"Zone {plate}", self.BY)
        inventory.move([self.ids[log] for log in truth if log in self.ids], zone, self.BY)
        session = dispatch.start(f"replay-{plate}", plate, self.BY, zone_id=zone)
        photos = self._photos(dispatch.view(session).truck_scan.id, truck, "truck", "rear")
        if any(shot.group == truck and shot.place == "left" for shot in self.data.shots):
            ground = dispatch.start_ground_scan(self.BY, session_id=session)
            self._photos(ground, truck, "left", "ground")
            dispatch.finish_ground_scan(ground, True, self.BY, sum(not loaded for loaded in truth.values()))  # the person who counts is right
        view = dispatch.view(session)
        names = {number: log for log, number in self.ids.items()}
        said = {names[line.log_id]: line.standing for line in view.result.lines}
        went = {log for log, loaded in truth.items() if loaded}
        known = went & set(self.ids)

        def count(standing: str, right: bool) -> int:
            return sum(s == standing and (log in went) == right for log, s in said.items())

        totals = view.result.totals
        result = {
            "truck": truck, "photos": photos, "loaded": len(went), "not_registered_on_purpose": len(went - known), "faces_found": sum(len(p.faces) for p in view.truck_scan.photos),
            "verified_right": count("verified", True), "verified_wrong": count("verified", False), "inferred_right": count("inferred", True), "inferred_wrong": count("inferred", False),
            "unresolved": sum(s == "unresolved" for s in said.values()), "missed": sum(said.get(log, "unresolved") == "unresolved" for log in known), "open_faces": totals.open_faces,
            "confirmed_cft": round(totals.confirmed_cft, 2), "provisional_cft": round(totals.provisional_cft, 2),
            "true_cft": round(sum(inventory.view(self.ids[log]).cft or 0.0 for log in known), 2),  # by the app's own sizes: this part is about which logs, not how big
            "wrong_logs": sorted(log for log, standing in said.items() if standing in ("verified", "inferred") and log not in went),
        }
        dispatch.cancel(session, self.BY, "end of the replay")  # its logs may lie in the next truck's zone
        return result


# --- the report --------------------------------------------------------------------------------------------------


def _of(value: Optional[dict[str, Any]]) -> str:
    if not value or not value["of"]:
        return "none to count"
    return f"{value['count']} of {value['of']} ({value['pct']:.0f}%, 95% range {value['low']:.0f} to {value['high']:.0f}%)"


def _row(*cells: Any) -> str:
    return "| " + " | ".join("" if cell is None else str(cell) for cell in cells) + " |"


def _heading(*names: str) -> list[str]:
    return [_row(*names), "|" + "---|" * len(names)]


def markdown(report: dict[str, Any]) -> str:
    """The report for people. Figures that rest on nothing are left out, and what is weak about the rest is said first."""
    out = [f"# Evaluation of {report['name']}", "", f"Made on {report['made_at'][:16].replace('T', ' ')} UTC with {report['versions']}.", ""]
    t = report.get("timberid")
    if t:
        warnings = []
        if t["easy"]:
            apart = f"about {60 * t['hours_apart']['median']:.0f} minutes apart" if t["hours_apart"] else "with no known time between them"
            warnings.append(f"The two photos of each log were taken {apart}. That is an easy case. It says nothing about logs seen days later, dried, or by another phone.")
        if t["test"]["logs"] < 50:
            warnings.append(f"Only {t['test']['logs']} logs were scored. The ranges below are wide for that reason.")
        out += [f"> **Note.** {text}" for text in warnings] + ([""] if warnings else [])
        s, tuned = t["test"], t["test_with_proposal"]
        out += ["## Recognising a log by its cut face", "", f"{t['enrolled_faces']} faces of {t['enrolled_logs']} logs are enrolled. Scored on {s['faces']} photos of {s['logs']} logs that had no part in setting limits.", ""]
        out += [f"- Accepted, and right: {_of(s['accepted_right'])}", f"- Accepted, but **wrong**: {_of(s['accepted_wrong'])}", f"- Left to a person: {_of(s['left_to_a_person'])}", f"- Called unknown although it is enrolled: {_of(s['called_unknown'])}",
                f"- Photo not good enough: {_of(s['photo_refused'])}", f"- The right log came first: {_of(s['right_first'])}; it was among those compared closely: {_of(s['right_in_shortlist'])}",
                f"- Logs that are not enrolled, taken for one that is: {_of(s['strangers_accepted'])}", f"- The same test with every enrolled log left out once: {_of(s['left_out_accepted'])}", ""]
        out += [f"Points for the right log: {_words(s['points_right'])}. Points for the best wrong log: {_words(s['points_wrong'])}.", ""]
        tuning = t["tuning"]
        out += [f"The limit in use is {t['limits']['accept_points']} points. On the {tuning['faces']} photos kept for tuning, no wrong log had more than {tuning['highest_wrong']}, so {tuning['proposed_accept_points']} would have been enough there. "
                f"With that limit the scored photos give: right {_of(tuned['accepted_right'])}, wrong {_of(tuned['accepted_wrong'])}.", ""]
        if t["by_condition"]:
            out += ["### By how the photo was taken", "", *_heading("", "", "photos", "accepted right", "accepted wrong", "points, median")]
            for name, values in t["by_condition"].items():
                out += [_row(name, value, v["faces"], v["accepted_right"]["count"], v["accepted_wrong"]["count"], v["points_right"].get("median")) for value, v in values.items() if v["faces"]]
            out.append("")
        if t["failures"]:
            out += [f"### Failures ({t['failure_count']}, the first {len(t['failures'])} are listed)", "", *_heading("Log", "End", "Photo", "Answer", "Points for the right log", "Nearest other", "Its points", "Picture")]
            out += [_row(f["log"], f["end"], f["file"], STATE_NAMES.get(f["answer"], "**Wrong log**"), f["points_right"], f["nearest_other"], f["points_other"], f.get("picture")) for f in t["failures"]] + [""]
    if altered := report.get("altered"):
        out += ["## The same photos made harder", "", f"{altered['faces']} photos, each changed by the computer. This shows trends, not field accuracy.", "", *_heading("Change", "accepted right", "accepted wrong", "to a person", "unknown", "refused", "points lowest", "points median")]
        out += [_row(name, *(r[k]["count"] for k in ("accepted_right", "accepted_wrong", "left_to_a_person", "called_unknown", "photo_refused")), r["points_right"].get("min"), r["points_right"].get("median")) for name, r in altered["rows"].items()] + [""]
    if sides := report.get("sides"):
        out += ["## The bark (on trial)", "", f"{sides['photos']} photos of the side. The right log came first: {_of(sides['right_first'])}. Points for the right log: {_words(sides['points_right'])}; for the best wrong one: {_words(sides['points_wrong'])}.", ""]
    if m := report.get("measurement"):
        out += ["## Measuring against a tape", ""]
        if not m["photos"] and not m["as_registered_cm"]["n"]:
            out += ["There is no log with a tape measurement in this folder, so nothing is known about the accuracy.", ""]
        else:
            out += [f"- Photos accepted for measuring: {_of(m['accepted'])}, {m['outlined_by_hand']} of them outlined by hand", f"- Refused because of: {', '.join(f'{k} ({v})' for k, v in m['refused_because'].items()) or 'nothing'}",
                    f"- Within 1 cm of the tape: {_of(m['within_1_cm'])}", *([f"- Median time to register a log: {m['minutes_per_log']} minutes"] if m["minutes_per_log"] else []), "",
                    *_heading("", "count", "mean error", "median", "90% below", "largest", "lean (+ is too large)", "mean error in %")]
            for name, key in (("Diameter in cm, from the photos", "diameter_cm"), ("Diameter in cm, as registered", "as_registered_cm"), ("Length in m", "length_m"), ("CFT of a log", "cft_per_log")):
                e = m[key]
                if e["n"]:
                    out.append(_row(name, e["n"], e["mean"], e["median"], e["p90"], e["max"], f"{e['bias']:+}", e["mean_pct"]))
            total = m["cft_total"]
            if total["off_pct"] is not None:
                out += ["", f"All logs together: {total['app']} CFT by the app, {total['tape']} by the tape ({total['off_pct']:+}%). Errors of single logs cancel out in this total, so look at the line for one log as well."]
            out.append("")
            if m["worst"]:
                out += ["### Furthest from the tape", "", *_heading("Log", "End", "App cm", "Tape cm", "Off by cm", "Error the app expected", "Photo")] + [_row(w["log"], w["end"], w["app_cm"], w["tape_cm"], w["off_cm"], w["expected_error_cm"], w["file"]) for w in m["worst"]] + [""]
    if trucks := report.get("trucks"):
        out += ["## Whole trucks", "", f"- Logs on the trucks that were recognised in a photo: {_of(trucks['recognised'])}. Logs inside a load cannot be seen, so this never reaches 100%.", f"- Recognised on a truck they were **not** on: {trucks['verified_wrong']}",
                f"- Inferred from the ground, right: {trucks['inferred_right']}, **wrong**: {trucks['inferred_wrong']}", f"- Registered logs that went and were not accounted for: {trucks['missed']}", "",
                *_heading("Truck", "photos", "loaded", "of these not registered", "ends found", "verified right", "verified wrong", "inferred right", "inferred wrong", "missed", "ends without a log", "CFT confirmed", "CFT provisional", "CFT true")]
        out += [_row(*(r[k] for k in ("truck", "photos", "loaded", "not_registered_on_purpose", "faces_found", "verified_right", "verified_wrong", "inferred_right", "inferred_wrong", "missed", "open_faces", "confirmed_cft", "provisional_cft", "true_cft"))) for r in trucks["trucks"]] + [""]
        out += [f"Could not be registered: {text}" for text in trucks["not_registered"]]
    if speed := report.get("speed"):
        out += ["## Speed on this computer", "", *(f"- {name}: {value}" for name, value in speed.items() if value is not None), ""]
    return "\n".join(out).rstrip() + "\n"


def _words(spread: dict[str, float]) -> str:
    return f"lowest {spread['min']:g}, one in ten below {spread['p10']:g}, middle {spread['median']:g}, highest {spread['max']:g}" if spread else "none"


PARTS = ("measurement", "timberid", "sides", "altered", "trucks")


def evaluate(folder: Path, config: AppConfig, detector: Callable[[], Any], out: Path, *, parts: Sequence[str] = PARTS, root: Path = Path("."), say: Say = lambda text: None) -> dict[str, Any]:
    """Score a folder and write ``report.json``, ``report.md`` and pictures of the failures into ``out``."""
    import psutil

    data, out, limits = Dataset.load(folder), Path(out), config.timberid
    faces = Faces(data, config, detector, root)
    rule = Rule(basis=config.measurement.basis, end=config.measurement.end, confirmed=config.measurement.rule_confirmed)
    matching = bool(data.of("reference") and data.of("query"))
    gallery: list[Gallery] = []

    def enrolled() -> Gallery:
        if not gallery:
            gallery.append(enrol(data.of("reference"), faces))
        return gallery[0]

    makers: dict[str, Callable[[], Any]] = {
        "measurement": lambda: score_measurement(data, faces, rule),
        "timberid": lambda: score_timberid(data, faces, enrolled(), limits, out / "failures") if matching else None,
        "sides": lambda: score_sides(data, faces),
        "altered": lambda: score_altered(data, faces, enrolled(), limits) if matching else None,
        "trucks": lambda: score_trucks(data, config, detector, say) if data.trucks else None,
    }
    report: dict[str, Any] = {"name": Path(folder).name, "made_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "versions": f"measuring {VERSION}, fingerprints {EXTRACTOR}"}
    took = {}
    for part in parts:
        say(f"Scoring: {part}")
        started = time.perf_counter()
        report[part] = makers[part]()
        took[part] = round(time.perf_counter() - started, 1)
    search = (report.get("timberid") or {}).get("seconds_per_search")
    report["speed"] = {
        "Computer": f"{platform.processor()}, {psutil.cpu_count(logical=False)} cores, {psutil.virtual_memory().total / 2**30:.0f} GB",
        "Outlining and measuring one photo, middle": f"{np.median(faces.seconds):.1f} s" if faces.seconds else None,
        "Looking up one face": f"{1000 * search:.0f} ms among {report['timberid']['enrolled_faces']} faces" if search else None,
        "Memory in use at the end": f"{psutil.Process().memory_info().rss / 2**20:.0f} MB",
        "Time for each part": ", ".join(f"{name} {seconds} s" for name, seconds in took.items()),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "report.md").write_text(markdown(report), encoding="utf-8")
    return report
