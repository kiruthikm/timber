"""Match the logs of each set's photo with the photo before it, and keep the result on the load.

``src/photo_match.py`` does the matching of two sets of circles. This module finds the circles
of a saved rear-photo session (the checked marks if a person saved them, else the audit's
draft), runs the matcher for every neighbouring pair of photos in a load, stores the result on
the set (``SetMatch``), and draws the photo with its new logs marked so a person can check it.

A pair is only matched again when the logs of one of its two photos changed, so adding a photo
or saving a correction costs one or two matches, not the whole load.

The matched pairs are also followed through the photos to check the size of each log against the
same log in the other photos (``src/size_consensus.py``); the result is stored on each set as a
``SizeCheck``, with a picture of the logs that were corrected or that the photos disagree about.
For a log the photos disagree about, a person can choose which reading is right (``choose_size``);
that choice is kept on the load and decides the log in every photo. Nothing here changes a
photo's own count, sizes or saved volume.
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
from src.loads import Load, LoadStore, SetMatch, SetNotFound, SetPhoto, SizeCheck, SizePick, read_json
from src.photo_match import Circle, find_markers, match_logs
from src.schemas import RearAuditConfig
from src.size_consensus import PhotoSizes, SizeFix, find_tracks, locate_log, reconcile_sizes

logger = logging.getLogger(__name__)

_GREEN = (60, 200, 60)
_RED = (40, 40, 230)
_GREY = (210, 210, 210)
_BLUE = (230, 120, 30)
_ORANGE = (0, 140, 255)
_CHOICE = (70, 190, 70)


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
    if (
        existing is not None
        and existing.signature == signature
        and existing.applies_to(photo, previous.session_id, previous.count)
        and (existing.pairs or not existing.matched)
    ):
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
        pairs=[(int(i), int(j)) for i, j in result.pairs],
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
    return _refresh_size_checks(store, load_id, outputs_root)


def _draw_size_overlay(image: np.ndarray, circles: list[Circle], result: PhotoSizes) -> np.ndarray:
    """The photo with the corrected logs in blue (the old size in red), the disputed logs in orange and chosen ones in green."""
    out = image.copy()
    thickness = max(2, int(round(max(out.shape[:2]) / 700)))
    marked = {fix.index for fix in result.corrected + result.disagree + result.picked}
    for i, (x, y, d) in enumerate(circles):
        if i not in marked:
            cv2.circle(out, (int(round(x)), int(round(y))), int(round(d / 2)), _GREY, thickness)
    for fix in result.corrected:
        centre = (int(round(fix.x)), int(round(fix.y)))
        cv2.circle(out, centre, int(round(fix.diameter_px / 2)), _RED, thickness)
        cv2.circle(out, centre, int(round((fix.fixed_px or fix.diameter_px) / 2)), _BLUE, thickness * 2)
    for fix in result.picked:
        cv2.circle(out, (int(round(fix.x)), int(round(fix.y))), int(round((fix.fixed_px or fix.diameter_px) / 2)),
                   _CHOICE, thickness * 2)
    for fix in result.disagree:
        cv2.circle(out, (int(round(fix.x)), int(round(fix.y))), int(round(fix.diameter_px / 2)), _ORANGE, thickness * 2)
    scale = max(out.shape[:2]) / 1600.0
    # The logs with a size to choose are numbered in the order the page lists them (by log number).
    for number, fix in enumerate(sorted(result.disagree + result.picked, key=lambda f: f.index), start=1):
        origin = (int(round(fix.x)) - int(18 * scale), int(round(fix.y)) + int(14 * scale))
        cv2.putText(out, str(number), origin, cv2.FONT_HERSHEY_SIMPLEX, 1.8 * scale, (255, 255, 255), int(9 * scale) + 1)
        cv2.putText(out, str(number), origin, cv2.FONT_HERSHEY_SIMPLEX, 1.8 * scale, (0, 0, 0), int(4 * scale) + 1)
    legend = [
        ("blue: size corrected from the other photos (old size in red)", _BLUE),
        ("orange: the photos disagree about this size, choose the right one", _ORANGE),
        ("green: a size you chose", _CHOICE),
    ]
    for row, (line, colour) in enumerate(legend):
        origin = (int(24 * scale), int((48 + 44 * row) * scale))
        cv2.putText(out, line, origin, cv2.FONT_HERSHEY_SIMPLEX, 1.1 * scale, (255, 255, 255), int(6 * scale) + 1)
        cv2.putText(out, line, origin, cv2.FONT_HERSHEY_SIMPLEX, 1.1 * scale, colour, int(3 * scale) + 1)
    return out


def _put_label(tile: np.ndarray, text: str, colour: tuple[int, int, int], row: int = 0) -> None:
    origin = (10, 30 + 30 * row)
    cv2.putText(tile, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 5)
    cv2.putText(tile, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)


def _draw_size_strip(image: np.ndarray, fix: SizeFix, this_set: int) -> np.ndarray:
    """One log with each photo's reading of its size drawn on it, side by side, so a person can see which fits."""
    side = 300
    half = max(8, int(0.78 * max(fix.readings_px)))
    x, y = int(round(fix.x)), int(round(fix.y))
    top, left = max(0, y - half), max(0, x - half)
    crop = image[top : y + half, left : x + half]
    crop = cv2.copyMakeBorder(
        crop, max(0, half - y), max(0, y + half - image.shape[0]), max(0, half - x), max(0, x + half - image.shape[1]),
        cv2.BORDER_CONSTANT, value=(40, 40, 40),
    )
    thickness = max(2, half // 45)
    tiles = []
    for position, reading in enumerate(fix.readings_px):
        tile = crop.copy()
        picked = fix.chosen == position
        cv2.circle(tile, (half, half), int(round(reading / 2)), _CHOICE if picked else _ORANGE, thickness * (2 if picked else 1))
        tile = cv2.resize(tile, (side, side), interpolation=cv2.INTER_AREA)
        owner = fix.sets[position] if position < len(fix.sets) else position + 1
        _put_label(tile, f"set {owner}" + (" (this photo)" if owner == this_set else ""), (0, 0, 0))
        if picked:
            _put_label(tile, "chosen", _CHOICE, row=1)
        tiles.append(tile)
        tiles.append(np.full((side, 6, 3), 255, dtype=np.uint8))
    return np.hstack(tiles[:-1])


def _size_overlay_name(session_id: str) -> str:
    return f"snapshots/{session_id}_sizes.jpg"


def _size_strip_name(session_id: str, index: int) -> str:
    return f"snapshots/{session_id}_size_{index}.jpg"


def _size_inputs(load: Load, outputs_root: Path):
    """The photos of a cumulative load that can be compared, and how neighbouring ones were matched."""
    usable = []
    for item in sorted(load.sets, key=lambda s: s.index):
        if item.photo is None:
            continue
        circles = session_circles(outputs_root, item.photo.session_id, item.photo.count)
        if circles:
            usable.append((item, circles))
    pairs = []
    for (earlier, _), (later, _) in zip(usable, usable[1:]):
        found = later.match
        linked = (
            found is not None
            and found.confident
            and bool(found.pairs)
            and found.applies_to(later.photo, earlier.photo.session_id, earlier.photo.count)
        )
        pairs.append(list(found.pairs) if linked else None)
    return usable, pairs


def _without_pictures(check: SizeCheck) -> SizeCheck:
    """The check as it was worked out, leaving out the names of the pictures drawn for it."""
    bare = lambda fixes: [fix.model_copy(update={"picture": None}) for fix in fixes]  # noqa: E731
    return check.model_copy(
        update={"overlay": None, "corrected": bare(check.corrected), "disagree": bare(check.disagree), "picked": bare(check.picked)}
    )


def _pictures_exist(check: SizeCheck, outputs_root: Path) -> bool:
    needed = [fix.picture for fix in check.disagree + check.picked]
    wanted_overlay = bool(check.corrected or check.disagree or check.picked)
    if wanted_overlay and not (check.overlay and (outputs_root / check.overlay).is_file()):
        return False
    return all(name and (outputs_root / name).is_file() for name in needed)


def _refresh_size_checks(store: LoadStore, load_id: str, outputs_root: Path) -> Load:
    """Check each photo's log sizes against the other photos of the load and store the result.

    The matched pairs of neighbouring photos are followed through the photos, so a log seen in
    three photos has three readings. A photo with no usable match to a neighbour is checked only
    against the photos it is linked to; a set with nothing to compare with has no check. The sizes
    a person chose (``Load.size_picks``) decide their logs in every photo.
    """
    load = store.get(load_id)
    if load.photo_scope != "cumulative":
        return load
    usable, pairs = _size_inputs(load, outputs_root)

    wanted: dict[int, Optional[SizeCheck]] = {item.index: None for item in load.sets}
    if len(usable) >= 2:
        position = {item.photo.session_id: k for k, (item, _) in enumerate(usable)}
        picks = [(position[p.session_id], p.x, p.y, p.diameter_px) for p in load.size_picks if p.session_id in position]
        results = reconcile_sizes(
            [circles for _, circles in usable], pairs, picks=picks, labels=[item.index for item, _ in usable]
        )
        for (item, circles), result in zip(usable, results):
            if not result.compared:
                continue
            check = SizeCheck(
                session_id=item.photo.session_id,
                count=item.photo.count,
                photos=len(usable),
                compared=result.compared,
                corrected=result.corrected,
                disagree=result.disagree,
                picked=result.picked,
                volume_ratio=result.volume_ratio,
            )
            stored = item.sizes
            needs_pictures = bool(check.corrected or check.disagree or check.picked)
            if stored is not None and _without_pictures(stored) == check and (
                not needs_pictures or _pictures_exist(stored, outputs_root)
            ):
                check = stored  # nothing changed: keep the stored check and its pictures
            elif needs_pictures:
                check = _draw_size_pictures(outputs_root, item, circles, check, result)
            wanted[item.index] = check

    for item in load.sets:
        if wanted[item.index] != item.sizes:
            store.set_sizes(load_id, item.index, wanted[item.index])
    return store.get(load_id)


def _draw_size_pictures(
    outputs_root: Path, item, circles: list[Circle], check: SizeCheck, result: PhotoSizes
) -> SizeCheck:
    """Draw the picture of the checked logs and one strip for each log that has a size to choose; returns the check with their names."""
    session_id = item.photo.session_id
    image = _read_image(outputs_root, session_id)
    if image is None:
        return check
    directory = outputs_root / "snapshots"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        for old in directory.glob(f"{session_id}_size_*.jpg"):
            old.unlink(missing_ok=True)  # strips of logs that are no longer in question
        name = _size_overlay_name(session_id)
        if cv2.imwrite(str(outputs_root / name), _draw_size_overlay(image, circles, result), [cv2.IMWRITE_JPEG_QUALITY, 85]):
            check = check.model_copy(update={"overlay": name})

        def with_strips(fixes: list[SizeFix]) -> list[SizeFix]:
            named = []
            for fix in fixes:
                strip = _size_strip_name(session_id, fix.index)
                ok = cv2.imwrite(str(outputs_root / strip), _draw_size_strip(image, fix, item.index), [cv2.IMWRITE_JPEG_QUALITY, 85])
                named.append(fix.model_copy(update={"picture": strip if ok else None}))
            return named

        return check.model_copy(update={"disagree": with_strips(check.disagree), "picked": with_strips(check.picked)})
    except OSError:
        logger.warning("Could not save the size-check pictures for %s", session_id, exc_info=True)
        return check


def choose_size(
    store: LoadStore, load_id: str, outputs_root: Path, set_index: int, log_index: int, reading: Optional[int]
) -> Load:
    """Record which reading of a log the photos disagree about is right, or take the choice back.

    ``log_index`` is the log's number in the set's photo, as listed in its size check; ``reading``
    is the position of the chosen size in that log's readings (one per photo it was seen in), or
    ``None`` to undo an earlier choice. The choice decides the log in every photo of the load, and
    replaces an earlier choice made for it on any of them. Raises ``ValueError`` for a log that has
    no size to choose, and ``SetNotFound`` for a set that is not in the load.
    """
    load = store.get(load_id)
    item = next((s for s in load.sets if s.index == set_index), None)
    if item is None:
        raise SetNotFound(f"{load_id} set {set_index}")
    sizes = item.sizes
    if item.photo is None or sizes is None or not sizes.applies_to(item.photo):
        raise ValueError("The sizes of this set's photo have not been checked against other photos.")
    entry = next((fix for fix in sizes.disagree + sizes.picked if fix.index == log_index), None)
    if entry is None:
        raise ValueError("That log has no size to choose: its photos agree.")
    if reading is not None and not 0 <= reading < len(entry.readings_px):
        raise ValueError("That log has no such reading.")

    usable, pairs = _size_inputs(load, outputs_root)
    position = {it.photo.session_id: k for k, (it, _) in enumerate(usable)}
    circles = [photo_circles for _, photo_circles in usable]
    _, tracks = find_tracks(circles, pairs)
    here = (position[item.photo.session_id], log_index)
    track = next((nodes for nodes in tracks if here in nodes), None)
    if track is None:
        raise ValueError("That log is not matched with the other photos any more.")
    on_log = set(track)
    kept = []
    for pick in load.size_picks:  # drop earlier choices for this log, made on any of its photos
        k = position.get(pick.session_id)
        found = None if k is None else locate_log(circles[k], pick.x, pick.y, pick.diameter_px)
        if found is None or (k, found) not in on_log:
            kept.append(pick)
    if reading is not None:
        kept.append(
            SizePick(session_id=item.photo.session_id, x=entry.x, y=entry.y, diameter_px=entry.readings_px[reading])
        )
    store.set_size_picks(load_id, kept)
    return _refresh_size_checks(store, load_id, outputs_root)
