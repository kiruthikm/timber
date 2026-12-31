"""Score the system against a tape-measure study: how far off are the counts and the cft?

A study load is loaded the normal way (bay camera counting each set, a phone photo after each
set, saved as a truck load in the demo page) *and* tallied by hand: a person counts the logs
of every set as they go on, and after loading the whole load is measured with a tape. This
script reads those hand tallies, the saved loads and the saved photo results, and prints:

* the bay camera's count of each set against the hand tally,
* each photo's total as the audit first drew it (draft) and after a person checked it,
  against the hand-tallied logs on the truck so far,
* the new-log count of each set as the page shows it (matched or subtracted) against the tally,
* whether the camera/photo cross-check caught the errors: when the two counts agreed, were both
  right? when they disagreed, which one was?
* the cft against the tape volume, with the correction factor and error range to put in
  ``config/settings.yaml`` (the fit of ``scripts/calibrate_volume.py``),
* optionally, the mean log diameter of the photo against tape-measured diameters.

Hand tally file (``--truth``), one row per line::

    load_id,set,true_logs,tape_cft,note

* ``load_id``   - the id of the saved load (shown in the address of the load's page).
* ``set``       - the set number, with ``true_logs`` the logs *loaded in that set*, counted by
                  hand. Leave ``set`` empty for a row about the whole load: ``tape_cft`` is the
                  tape-measured volume of the whole load (same quarter-girth rule every time) and
                  ``true_logs`` the logs on the finished truck (optional).
* ``note``      - anything worth remembering.

Diameter file (``--diameters``, optional): ``load_id,diameter_cm`` with one row per tape-measured
log end. Measure all the logs of a load or a spread sample; the photo's mean is compared with it.

Example::

    python scripts/study_report.py --template > study_truth.csv
    python scripts/study_report.py --truth study_truth.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _path in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import calibrate_volume  # noqa: E402  (a sibling script)
from src.loads import Load, LoadNotFound, LoadStore, SetResult, read_json, summarize_load  # noqa: E402
from src.storage import open_records  # noqa: E402
from src.schemas import AppConfig, load_settings  # noqa: E402

TARGET_LOADS = 30
TEMPLATE = (
    "load_id,set,true_logs,tape_cft,note\n"
    "TN-01-AB-1234_20261219_ab12,1,24,,counted by hand while loading\n"
    "TN-01-AB-1234_20261219_ab12,2,23,,\n"
    "TN-01-AB-1234_20261219_ab12,,47,1210.5,whole load: logs on the finished truck and the tape volume\n"
)
# Scales that come from a real length in the photo; "typical_diameter" is a guess from the logs themselves.
MEASURED_SCALES = {"reference_board", "camera", "reference"}


@dataclass
class Truth:
    """The hand tallies of a study."""

    sets: dict[tuple[str, int], int] = field(default_factory=dict)
    tape_cft: dict[str, float] = field(default_factory=dict)
    total_logs: dict[str, int] = field(default_factory=dict)

    def load_ids(self) -> list[str]:
        seen = {load for load, _ in self.sets} | set(self.tape_cft) | set(self.total_logs)
        return sorted(seen)


def read_truth_csv(path: Path) -> Truth:
    """Read and check the hand tally file."""
    truth = Truth()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = {"load_id", "set", "true_logs", "tape_cft"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} needs the columns load_id, set, true_logs, tape_cft (missing {sorted(missing)}).")
        for number, raw in enumerate(reader, start=2):
            row = {key: (value or "").strip() for key, value in raw.items() if key}
            if not any(row.values()):
                continue
            load_id = row["load_id"]
            if not load_id:
                raise ValueError(f"{path} line {number}: load_id is empty.")
            try:
                logs = int(row["true_logs"]) if row["true_logs"] else None
                tape = float(row["tape_cft"]) if row["tape_cft"] else None
                index = int(row["set"]) if row["set"] else None
            except ValueError as exc:
                raise ValueError(f"{path} line {number}: {exc}") from exc
            if logs is not None and logs < 0:
                raise ValueError(f"{path} line {number}: true_logs cannot be negative.")
            if tape is not None and tape <= 0:
                raise ValueError(f"{path} line {number}: tape_cft must be positive.")
            if index is not None:
                if index < 1:
                    raise ValueError(f"{path} line {number}: set numbers start at 1.")
                if logs is None:
                    raise ValueError(f"{path} line {number}: a set row needs true_logs.")
                if tape is not None:
                    raise ValueError(f"{path} line {number}: tape_cft belongs on the whole-load row (leave set empty).")
                if (load_id, index) in truth.sets:
                    raise ValueError(f"{path} line {number}: set {index} of {load_id} is listed twice.")
                truth.sets[(load_id, index)] = logs
            else:
                if logs is None and tape is None:
                    raise ValueError(f"{path} line {number}: a whole-load row needs true_logs or tape_cft.")
                if tape is not None:
                    truth.tape_cft[load_id] = tape
                if logs is not None:
                    truth.total_logs[load_id] = logs
    return truth


def read_diameters_csv(path: Path) -> dict[str, list[float]]:
    """Tape-measured log-end diameters (cm) by load."""
    out: dict[str, list[float]] = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if {"load_id", "diameter_cm"} - set(reader.fieldnames or []):
            raise ValueError(f"{path} needs the columns load_id, diameter_cm.")
        for number, raw in enumerate(reader, start=2):
            load_id = (raw.get("load_id") or "").strip()
            value = (raw.get("diameter_cm") or "").strip()
            if not load_id and not value:
                continue
            try:
                diameter = float(value)
            except ValueError as exc:
                raise ValueError(f"{path} line {number}: {exc}") from exc
            if not (diameter > 0.0):
                raise ValueError(f"{path} line {number}: diameter_cm must be positive.")
            out.setdefault(load_id, []).append(diameter)
    return out


def allowed(truth: int, tolerance_logs: int, tolerance_pct: float) -> int:
    """How far a count may be from the truth and still count as right (as on the page)."""
    return max(int(tolerance_logs), int(round(tolerance_pct / 100.0 * truth)))


def error_stats(pairs: Sequence[tuple[int, int]], tolerance_logs: int, tolerance_pct: float) -> dict[str, Any]:
    """How far ``(estimate, truth)`` pairs are off: bias, typical miss, share exact and within tolerance."""
    if not pairs:
        return {"n": 0}
    errors = [e - t for e, t in pairs]
    truth_total = sum(t for _, t in pairs)
    return {
        "n": len(pairs),
        "mean_error": round(statistics.fmean(errors), 2),
        "mean_abs_error": round(statistics.fmean(abs(v) for v in errors), 2),
        "bias_pct": round(100.0 * sum(errors) / truth_total, 2) if truth_total else None,
        "exact": sum(1 for v in errors if v == 0),
        "within_tolerance": sum(1 for (e, t) in pairs if abs(e - t) <= allowed(t, tolerance_logs, tolerance_pct)),
        "worst": max(errors, key=abs),
    }


def _draft_count(outputs: Path, session: str) -> Optional[int]:
    report = read_json(outputs / "reports" / f"{session}_rear_report.json")
    return int(report["total_count"]) if report and "total_count" in report else None


def _checked_record(outputs: Path, session: str) -> Optional[dict[str, Any]]:
    return read_json(outputs / "corrections" / f"{session}.json")


def _cumulative_truth(load: Load, truth: Truth) -> dict[int, int]:
    """Hand-tallied logs on the truck after each set, while every set so far has a tally."""
    running = 0
    out: dict[int, int] = {}
    for item in sorted(load.sets, key=lambda s: s.index):
        tally = truth.sets.get((load.load_id, item.index))
        if tally is None:
            break
        running += tally
        out[item.index] = running
    return out


def _cross_check_class(status: str, camera: int, photo: int, true: int, tol_logs: int, tol_pct: float) -> str:
    slack = allowed(true, tol_logs, tol_pct)
    camera_right = abs(camera - true) <= slack
    photo_right = abs(photo - true) <= slack
    if status == "ok":
        return "agreed_and_right" if camera_right and photo_right else "agreed_but_wrong"
    if camera_right and photo_right:
        return "flagged_both_right"
    if camera_right:
        return "flagged_camera_right"
    if photo_right:
        return "flagged_photo_right"
    return "flagged_both_wrong"


def _last_photo_volume(
    load: Load, outputs: Path, cfg: AppConfig
) -> tuple[Optional[float], Optional[str]]:
    """The system's raw (uncorrected) cft of a load, and why it could not be worked out."""
    photos = [s.photo for s in sorted(load.sets, key=lambda s: s.index) if s.photo is not None]
    if not photos:
        return None, "no photo"
    wanted = photos[-1:] if load.photo_scope == "cumulative" else photos
    factor = cfg.rear_audit.volume_correction_factor or 1.0
    total = 0.0
    for photo in wanted:
        record = _checked_record(outputs, photo.session_id)
        try:
            if record is not None:
                volume, _ = calibrate_volume.raw_volume_from_record(record, None, cfg.rear_audit.count_floor_logs)
            else:
                report = read_json(outputs / "reports" / f"{photo.session_id}_rear_report.json")
                if not report or report.get("total_volume_cft") is None:
                    return None, f"photo {photo.session_id} has no scale"
                volume = float(report["total_volume_cft"]) / factor  # undo the correction the report carried
        except ValueError as exc:
            return None, f"photo {photo.session_id}: {exc}"
        total += volume
    return total, None


def _photo_diameter_cm(load: Load, outputs: Path) -> tuple[Optional[list[float]], Optional[str]]:
    """Diameters (cm) of the logs of the load's last checked photo, if its scale is a measured one."""
    photos = [s.photo for s in sorted(load.sets, key=lambda s: s.index) if s.photo is not None]
    if not photos:
        return None, "no photo"
    record = _checked_record(outputs, photos[-1].session_id)
    if record is None:
        return None, "the last photo has not been checked"
    if record.get("scale_source") not in MEASURED_SCALES or not record.get("cm_per_px"):
        return None, "the photo's scale is a guess from the logs themselves, not a measured length"
    scale = float(record["cm_per_px"])
    sizes = [float(m["diameter_px"]) * scale for m in record.get("marks") or [] if m.get("diameter_px") and m.get("location") != "floor"]
    return (sizes, None) if sizes else (None, "no sized logs")


def evaluate(
    store: LoadStore,
    truth: Truth,
    outputs: Path,
    cfg: AppConfig,
    diameters: Optional[dict[str, list[float]]] = None,
) -> dict[str, Any]:
    """Compare everything the system produced with the hand tallies; returns a plain dict."""
    tol_logs, tol_pct = cfg.loads.count_tolerance_logs, cfg.loads.count_tolerance_pct
    camera_pairs: list[tuple[int, int]] = []
    draft_pairs: list[tuple[int, int]] = []
    checked_pairs: list[tuple[int, int]] = []
    new_pairs: dict[str, list[tuple[int, int]]] = {"match": [], "subtraction": [], "first_photo": []}
    cross: dict[str, int] = {}
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    volume_estimates: list[float] = []
    volume_tapes: list[float] = []
    volume_labels: list[str] = []
    volume_left_out: list[str] = []
    volume_flags: dict[str, str] = {}
    skipped: list[str] = []
    diameter_rows: list[dict[str, Any]] = []
    changed_by_check = 0
    checked_total = 0

    for load_id in truth.load_ids():
        try:
            load = store.get(load_id)
        except LoadNotFound:
            missing.append(load_id)
            continue
        report = summarize_load(load, tol_logs, tol_pct)
        results: dict[int, SetResult] = {r.index: r for r in report.sets}
        cumulative_truth = _cumulative_truth(load, truth)

        for item in sorted(load.sets, key=lambda s: s.index):
            tally = truth.sets.get((load_id, item.index))
            if tally is None:
                continue
            if item.video is not None:
                camera_pairs.append((item.video.count, tally))
            result = results[item.index]
            if item.photo is not None:
                draft = _draft_count(outputs, item.photo.session_id)
                record = _checked_record(outputs, item.photo.session_id)
                reference = cumulative_truth.get(item.index) if load.photo_scope == "cumulative" else tally
                if reference is not None:
                    if draft is not None:
                        draft_pairs.append((draft, reference))
                    if record is not None:
                        checked_pairs.append((int(record["total"]), reference))
                if draft is not None and record is not None:
                    checked_total += 1
                    changed_by_check += int(int(record["total"]) != draft)
            # The photo's new-log count covers this set and any earlier sets that had no photo.
            if result.photo_new_count is not None and result.covers:
                group = [truth.sets.get((load_id, s)) for s in result.covers]
                if all(v is not None for v in group):
                    group_truth = sum(v for v in group if v is not None)
                    kind = result.new_by or "first_photo"
                    new_pairs.setdefault(kind, []).append((result.photo_new_count, group_truth))
                    cameras = [s.video.count if s.video else None for s in load.sets if s.index in result.covers]
                    if result.status in ("ok", "mismatch") and all(c is not None for c in cameras):
                        label = _cross_check_class(
                            result.status, sum(c for c in cameras if c is not None), result.photo_new_count, group_truth,
                            tol_logs, tol_pct,
                        )
                        cross[label] = cross.get(label, 0) + 1
                    rows.append(
                        {
                            "load_id": load_id, "set": item.index, "true": group_truth, "camera": result.video_count,
                            "photo_new": result.photo_new_count, "new_by": kind, "status": result.status,
                            "checked": result.photo_checked,
                        }
                    )

        tape = truth.tape_cft.get(load_id)
        if tape is not None:
            estimate, why = _last_photo_volume(load, outputs, cfg)
            if estimate is None:
                skipped.append(f"{load_id}: no cft comparison ({why})")
            else:
                volume_labels.append(load_id)
                volume_estimates.append(estimate)
                volume_tapes.append(tape)
                # The factor is meant to absorb taper, bark and oval ends. A load whose photo count is wrong
                # would push the missing or extra logs into it, so such a load is shown but not fitted.
                known = truth.total_logs.get(load_id)
                if known is None and load.sets and all((load_id, s.index) in truth.sets for s in load.sets):
                    known = sum(truth.sets[(load_id, s.index)] for s in load.sets)
                if known is not None and report.photo_total != known:
                    volume_flags[load_id] = f"photo count {report.photo_total}, hand tally {known}"
                    volume_left_out.append(
                        f"{load_id}: left out of the correction because the photo count ({report.photo_total}) differs "
                        f"from the hand tally ({known}); fix the count first, or the factor would absorb the missing logs"
                    )
        if diameters and load_id in diameters:
            sizes, why = _photo_diameter_cm(load, outputs)
            if sizes is None:
                skipped.append(f"{load_id}: diameters not compared ({why})")
            else:
                tape_mean = statistics.fmean(diameters[load_id])
                photo_mean = statistics.fmean(sizes)
                diameter_rows.append(
                    {
                        "load_id": load_id, "tape_logs": len(diameters[load_id]), "photo_logs": len(sizes),
                        "tape_mean_cm": round(tape_mean, 2), "photo_mean_cm": round(photo_mean, 2),
                        "photo_over_tape": round(photo_mean / tape_mean, 4),
                    }
                )

    final_pairs: list[tuple[int, int]] = []
    for load_id, total in truth.total_logs.items():
        try:
            load = store.get(load_id)
        except LoadNotFound:
            continue
        last = [s.photo for s in sorted(load.sets, key=lambda s: s.index) if s.photo is not None]
        if last and load.photo_scope == "cumulative":
            final_pairs.append((last[-1].count, total))

    calibration = None
    calibration_error = None
    fit_pairs = [(e, t) for label, e, t in zip(volume_labels, volume_estimates, volume_tapes) if label not in volume_flags]
    if fit_pairs:
        try:
            calibration = calibrate_volume.fit_correction([e for e, _ in fit_pairs], [t for _, t in fit_pairs]).__dict__
        except ValueError as exc:
            calibration_error = str(exc)
    volume_rows = [
        {
            "load_id": label, "system_cft": round(est, 1), "tape_cft": tape,
            "error_pct": round(100.0 * (est - tape) / tape, 1), "count_differs": volume_flags.get(label),
        }
        for label, est, tape in zip(volume_labels, volume_estimates, volume_tapes)
    ]
    labelled = outputs / "corrections" / "labels"
    return {
        "loads_in_truth": len(truth.load_ids()),
        "loads_missing": missing,
        "tolerance": {"logs": tol_logs, "pct": tol_pct},
        "camera_vs_tally": error_stats(camera_pairs, tol_logs, tol_pct),
        "photo_draft_vs_tally": error_stats(draft_pairs, tol_logs, tol_pct),
        "photo_checked_vs_tally": error_stats(checked_pairs, tol_logs, tol_pct),
        "photos_changed_by_check": {"changed": changed_by_check, "of": checked_total},
        "new_logs_vs_tally": {kind: error_stats(pairs, tol_logs, tol_pct) for kind, pairs in new_pairs.items() if pairs},
        "final_total_vs_tally": error_stats(final_pairs, tol_logs, tol_pct),
        "cross_check": cross,
        "sets": rows,
        "volume": {"loads": volume_rows, "calibration": calibration, "problem": calibration_error, "left_out": volume_left_out},
        "diameters": diameter_rows,
        "skipped": skipped,
        "labelled_photos": len(list(labelled.glob("*.txt"))) if labelled.is_dir() else 0,
    }


def _stats_line(name: str, stats: dict[str, Any]) -> str:
    if not stats.get("n"):
        return f"  {name:34s} no data yet"
    bias = "" if stats["bias_pct"] is None else f", bias {stats['bias_pct']:+.1f}%"
    return (
        f"  {name:34s} n={stats['n']:<3d} exact {stats['exact']}/{stats['n']}, within tolerance "
        f"{stats['within_tolerance']}/{stats['n']}, typical miss {stats['mean_abs_error']:.1f} logs, "
        f"worst {stats['worst']:+d}{bias}"
    )


_CROSS_LABELS = {
    "agreed_and_right": "agreed, and both were right",
    "agreed_but_wrong": "agreed, but at least one was wrong (the check cannot see these)",
    "flagged_camera_right": "flagged; the camera was right (the photo was wrong)",
    "flagged_photo_right": "flagged; the photo was right (the camera was wrong)",
    "flagged_both_wrong": "flagged; both were wrong",
    "flagged_both_right": "flagged although both were within tolerance of the tally",
}


def format_report(result: dict[str, Any]) -> str:
    """The study result as text for a person."""
    tol = result["tolerance"]
    lines = [
        f"Tape-measure study: {result['loads_in_truth']} load(s) with hand tallies (aim: {TARGET_LOADS}).",
        f"'Within tolerance' means within the larger of {tol['logs']} log or {tol['pct']:g}% of the tally.",
    ]
    if result["loads_missing"]:
        lines.append(f"Not found among the saved loads: {', '.join(result['loads_missing'])}")
    lines += ["", "Counts against the hand tally (errors are system minus tally):"]
    lines.append(_stats_line("bay camera, per set", result["camera_vs_tally"]))
    lines.append(_stats_line("photo as drawn (draft), whole stack", result["photo_draft_vs_tally"]))
    lines.append(_stats_line("photo after a person checked it", result["photo_checked_vs_tally"]))
    check = result["photos_changed_by_check"]
    if check["of"]:
        lines.append(f"  a person changed the count of {check['changed']} of {check['of']} photos")
    lines.append(_stats_line("finished load, last photo", result["final_total_vs_tally"]))
    lines += ["", "New logs of each set, as the page shows them:"]
    if result["new_logs_vs_tally"]:
        names = {"match": "found by matching photos", "subtraction": "photo counts subtracted", "first_photo": "first photo of the load"}
        for kind, stats in result["new_logs_vs_tally"].items():
            lines.append(_stats_line(names.get(kind, kind), stats))
    else:
        lines.append("  no data yet")
    lines += ["", "Did the camera/photo cross-check catch the errors?"]
    if result["cross_check"]:
        for key, label in _CROSS_LABELS.items():
            if key in result["cross_check"]:
                lines.append(f"  {result['cross_check'][key]:3d}  {label}")
    else:
        lines.append("  no sets with a camera count, a photo and a tally yet")

    volume = result["volume"]
    lines += ["", "cft against the tape volume:"]
    if volume["loads"]:
        lines.append(f"  {'load':32s} {'system cft':>11s} {'tape cft':>10s} {'error':>8s}")
        for row in volume["loads"]:
            flag = "  <- count differs" if row["count_differs"] else ""
            lines.append(f"  {row['load_id']:32s} {row['system_cft']:11.1f} {row['tape_cft']:10.1f} {row['error_pct']:+7.1f}%{flag}")
    else:
        lines.append("  no load has both a tape volume and a usable photo yet")
    fit = volume["calibration"]
    if fit:
        lines.append(
            f"  {fit['loads']} loads: the system reads {fit['bias_before_pct']:+.1f}% on average. Best single factor "
            f"{fit['factor']}; typical miss {fit['held_out_mape_pct']:.1f}% with each load left out of the fit "
            f"(worst {fit['worst_held_out_pct']:.1f}%)."
        )
        lines += [f"  WARNING: {w}" for w in fit["warnings"]]
        lines += [
            "  Paste under rear_audit: in config/settings.yaml, then restart the server:",
            f"    volume_correction_factor: {fit['factor']}",
            f"    volume_error_pct: {fit['error_pct']}",
        ]
    elif volume["problem"]:
        lines.append(f"  no correction fitted: {volume['problem']}")
    lines += [f"  {text}" for text in volume["left_out"]]

    if result["diameters"]:
        lines += ["", "Mean log diameter, photo against tape (a ratio near 1 means the scale is right):"]
        for row in result["diameters"]:
            lines.append(
                f"  {row['load_id']:32s} tape {row['tape_mean_cm']:6.1f} cm ({row['tape_logs']} logs)  "
                f"photo {row['photo_mean_cm']:6.1f} cm ({row['photo_logs']} logs)  ratio {row['photo_over_tape']:.3f}"
            )
    if result["skipped"]:
        lines += ["", "Left out:"] + [f"  {text}" for text in result["skipped"]]
    lines += [
        "",
        f"{result['labelled_photos']} hand-checked photo(s) with every log outlined are saved as training data "
        "(data/outputs/corrections/labels).",
    ]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--truth", help="CSV of hand tallies (see above)")
    parser.add_argument("--diameters", help="optional CSV of tape-measured log diameters")
    parser.add_argument("--config", default="config/settings.yaml")
    parser.add_argument("--outputs", help="folder with the photo reports (default: paths.outputs_dir of the config)")
    parser.add_argument("--json", help="also write the result as JSON to this file")
    parser.add_argument("--template", action="store_true", help="Print an example tally CSV and exit")
    args = parser.parse_args(argv)

    if args.template:
        sys.stdout.write(TEMPLATE)
        return 0
    if not args.truth:
        parser.error("give --truth, or --template to see its columns")
    try:
        truth = read_truth_csv(Path(args.truth))
        diameters = read_diameters_csv(Path(args.diameters)) if args.diameters else None
    except (OSError, ValueError) as exc:
        print(f"Cannot read the study files: {exc}")
        return 2
    cfg = load_settings(PROJECT_ROOT / args.config)
    outputs = Path(args.outputs) if args.outputs else PROJECT_ROOT / cfg.paths.outputs_dir
    result = evaluate(LoadStore(open_records(cfg.database)), truth, outputs, cfg, diameters)
    print(format_report(result))
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
