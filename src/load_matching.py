"""Match the logs of each set's photo with the photo before it, and keep the result on the load.

``src/photo_match.py`` does the matching of two sets of circles. This module finds the circles
of a saved rear-photo session (the checked marks if a person saved them, else the audit's
draft), runs the matcher for every neighbouring pair of photos in a load, stores the result on
the set (``SetMatch``), and draws the photo with its new logs marked so a person can check it.

A pair is only matched again when the logs of one of its two photos changed, so adding a photo
or saving a correction costs one or two matches, not the whole load.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.corrections import source_image_path
from src.loads import Load, LoadStore, SetMatch, SetPhoto, read_json
from src.photo_match import Circle, find_markers, match_logs
from src.schemas import RearAuditConfig

logger = logging.getLogger(__name__)

_GREEN = (60, 200, 60)
_RED = (40, 40, 230)
_GREY = (210, 210, 210)


def session_circles(outputs_root: Path, session_id: str, expected_count: int) -> Optional[list[Circle]]:
    """The logs of a rear photo session as ``(x, y, diameter)``, or ``None`` if they are not usable.

    The checked marks are used when a person saved them, otherwise the audit's own logs. The list
    must have ``expected_count`` logs, the count the load holds for that photo; a floor log that
    the count leaves out is dropped when that is what makes the numbers agree.
    """
    saved = read_json(outputs_root / "corrections" / f"{session_id}.json")
    rows: list[tuple[float, float, Optional[float], str]] = []
    if saved is not None and isinstance(saved.get("marks"), list):
        for mark in saved["marks"]:
            try:
                rows.append((float(mark["x"]), float(mark["y"]), mark.get("diameter_px"), str(mark.get("location", "stack"))))
            except (KeyError, TypeError, ValueError):
                return None
    else:
        report = read_json(outputs_root / "reports" / f"{session_id}_rear_report.json")
        if report is None or not isinstance(report.get("logs"), list):
            return None
        for log in report["logs"]:
            try:
                x, y = log["center_xy"]
                rows.append((float(x), float(y), log.get("diameter_px"), str(log.get("location", "stack"))))
            except (KeyError, TypeError, ValueError):
                return None

    for subset in (rows, [r for r in rows if r[3] != "floor"]):
        if len(subset) == expected_count and subset:
            sizes = [float(d) for _, _, d, _ in subset if isinstance(d, (int, float)) and d > 0]
            if not sizes:
                return None
            fill = float(np.median(sizes))  # a log with no size gets the typical one
            return [(x, y, float(d) if isinstance(d, (int, float)) and d > 0 else fill) for x, y, d, _ in subset]
    return None


def _signature(a: list[Circle], b: list[Circle], session_a: str, session_b: str) -> str:
    payload = json.dumps(
        [session_a, session_b, [[round(v, 1) for v in c] for c in a], [[round(v, 1) for v in c] for c in b]]
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _read_image(outputs_root: Path, session_id: str) -> Optional[np.ndarray]:
    path = source_image_path(outputs_root, session_id)
    if not path.is_file():
        return None
    return cv2.imread(str(path), cv2.IMREAD_COLOR)


def _draw_overlay(image: np.ndarray, circles: list[Circle], new_indices: list[int], lost: list[Circle]) -> np.ndarray:
    """The photo with the new logs in green, the logs seen before in grey, and the missing ones in red."""
    out = image.copy()
    thickness = max(2, int(round(max(out.shape[:2]) / 700)))
    new = set(new_indices)
    for i, (x, y, d) in enumerate(circles):
        centre = (int(round(x)), int(round(y)))
        if i in new:
            cv2.circle(out, centre, int(round(d / 2)), _GREEN, thickness * 2)
        else:
            cv2.circle(out, centre, int(round(d / 2)), _GREY, thickness)
    for x, y, d in lost:
        cv2.circle(out, (int(round(x)), int(round(y))), int(round(d / 2)), _RED, thickness * 2)
    return out


def _overlay_name(session_id: str, previous_session_id: str) -> str:
    return f"snapshots/{session_id}_new_vs_{previous_session_id}.jpg"


def _match_pair(
    outputs_root: Path,
    rear_cfg: RearAuditConfig,
    previous: SetPhoto,
    photo: SetPhoto,
    existing: Optional[SetMatch],
) -> Optional[SetMatch]:
    """The match of ``photo`` against ``previous``; ``existing`` is reused when nothing changed."""
    circles_a = session_circles(outputs_root, previous.session_id, previous.count)
    circles_b = session_circles(outputs_root, photo.session_id, photo.count)
    if circles_a is None or circles_b is None:
        return None
    signature = _signature(circles_a, circles_b, previous.session_id, photo.session_id)
    if existing is not None and existing.signature == signature and existing.applies_to(photo, previous.session_id, previous.count):
        return existing

    image_a = _read_image(outputs_root, previous.session_id)
    image_b = _read_image(outputs_root, photo.session_id)
    markers_a = markers_b = None
    if rear_cfg.reference_marker_cm is not None and image_a is not None and image_b is not None:
        try:
            markers_a = find_markers(image_a, rear_cfg.reference_marker_dictionary, rear_cfg.reference_marker_ids)
            markers_b = find_markers(image_b, rear_cfg.reference_marker_dictionary, rear_cfg.reference_marker_ids)
        except (ValueError, cv2.error):
            markers_a = markers_b = None
    result = match_logs(circles_a, circles_b, image_a, image_b, markers_a, markers_b)

    overlay: Optional[str] = None
    if image_b is not None:
        name = _overlay_name(photo.session_id, previous.session_id)
        target = outputs_root / name
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            marked = _draw_overlay(image_b, circles_b, result.new_indices, result.lost_positions)
            if cv2.imwrite(str(target), marked, [cv2.IMWRITE_JPEG_QUALITY, 85]):
                overlay = name
        except OSError:
            logger.warning("Could not save the new-logs picture for %s", photo.session_id, exc_info=True)

    return SetMatch(
        session_id=photo.session_id,
        previous_session_id=previous.session_id,
        count=photo.count,
        previous_count=previous.count,
        signature=signature,
        method=result.method,
        confident=result.confident,
        matched=result.matched,
        new=result.new,
        lost=result.lost,
        median_offset=result.median_offset,
        notes=result.notes,
        new_logs=[circles_b[j] for j in result.new_indices],
        lost_logs=result.lost_positions,
        overlay=overlay,
    )


def refresh_load_matches(
    store: LoadStore, load_id: str, outputs_root: Path, rear_cfg: RearAuditConfig, enabled: bool = True
) -> Load:
    """Bring the stored match of every set of a cumulative load up to date; returns the load.

    A set whose photo or whose earlier photo changed is matched again (slow: a second or two); the
    others keep their stored match. Never raises for a photo that cannot be matched: that set
    simply has no match, and its count is found by subtraction.
    """
    load = store.get(load_id)
    if load.photo_scope != "cumulative":
        return load
    previous: Optional[SetPhoto] = None
    for item in sorted(load.sets, key=lambda s: s.index):
        if item.photo is None:
            continue
        wanted: Optional[SetMatch] = None
        if enabled and previous is not None:
            try:
                wanted = _match_pair(outputs_root, rear_cfg, previous, item.photo, item.match)
            except Exception:  # a photo that breaks the matcher must not break the load
                logger.warning("Could not match the logs of set %s of load %s", item.index, load_id, exc_info=True)
        if wanted != item.match:
            store.set_match(load_id, item.index, wanted)
        previous = item.photo
    return store.get(load_id)
