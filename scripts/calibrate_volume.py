"""Fit the cft figures to tape-measured loads and measure how far off they still are.

The photo gives each log's end diameter, but a tape measure gives what the buyer pays on, and
the two differ by taper, bark, oval ends and a little of everything else. Measure a number of
loads by hand, list them in a CSV, and this script:

* works out the volume the system gives for each load (with no correction applied),
* finds one correction factor that brings those closest to the tape tallies,
* reports how far off the corrected volumes are, judged on loads left out of the fit,
* prints the two lines to paste into ``config/settings.yaml`` under ``rear_audit``.

CSV columns (one row per load)::

    load,tally_cft,photo,session,cm_per_px,tally_logs

* ``load``       - any label.
* ``tally_cft``  - the tape-measured volume, by the same quarter-girth rule, in cubic feet.
* ``photo``      - path to the rear photo; the audit is run on it. Or ...
* ``session``    - the id of a count saved from the demo page (``data/outputs/corrections``),
                   which uses the logs *you checked* rather than the audit's own draft.
* ``cm_per_px``  - optional scale for this load when the photo has no reference board and no
                   fixed camera setting.
* ``tally_logs`` - optional log count from the tally; mismatches are listed.

A correction fitted on a few loads is only a rough guide; ten or more give a usable range.

Example::

    python scripts/calibrate_volume.py --template > tallies.csv
    python scripts/calibrate_volume.py tallies.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MIN_LOADS = 3
RELIABLE_LOADS = 10
TEMPLATE = (
    "load,tally_cft,photo,session,cm_per_px,tally_logs\n"
    "example-load-1,1250.5,data/raw/example_photo.jpg,,,52\n"
    "example-load-2,1180.0,,20261212_133119_9632dcd6,,53\n"
)


@dataclass
class Calibration:
    """The fit of the system's volumes to tape-measured loads."""

    loads: int
    factor: float
    bias_before_pct: float  # mean signed error of the raw volumes (positive: the system reads high)
    mape_before_pct: float
    mape_after_pct: float  # on the loads the factor was fitted to, so a little too good
    held_out_mape_pct: float  # each load judged with a factor fitted on all the others
    error_pct: float  # 90th percentile of the held-out errors: the range to show around a total
    worst_held_out_pct: float
    ratio_spread_pct: float  # how much the loads disagree about the factor
    warnings: list[str] = field(default_factory=list)


def _percent_errors(estimates: Sequence[float], tallies: Sequence[float], factor: float) -> list[float]:
    return [100.0 * (e * factor - t) / t for e, t in zip(estimates, tallies)]


def fit_correction(estimates: Sequence[float], tallies: Sequence[float]) -> Calibration:
    """Find the factor that best brings ``estimates`` to ``tallies`` and how far off it leaves them.

    The factor is the median of tally / estimate, so one odd load does not pull it. The range
    is taken from leave-one-out errors: each load is judged with a factor fitted on the others,
    which is how a new load will be treated.
    """
    if len(estimates) != len(tallies):
        raise ValueError("estimates and tallies must be the same length.")
    if len(estimates) < MIN_LOADS:
        raise ValueError(f"Need at least {MIN_LOADS} loads to fit a correction, got {len(estimates)}.")
    if any(not (v > 0.0 and np.isfinite(v)) for v in list(estimates) + list(tallies)):
        raise ValueError("Every estimate and tally must be a positive number.")

    ratios = [t / e for e, t in zip(estimates, tallies)]
    factor = statistics.median(ratios)
    held_out: list[float] = []
    for index in range(len(ratios)):
        others = ratios[:index] + ratios[index + 1 :]
        f_other = statistics.median(others)
        held_out.append(100.0 * (estimates[index] * f_other - tallies[index]) / tallies[index])
    before = _percent_errors(estimates, tallies, 1.0)
    after = _percent_errors(estimates, tallies, factor)
    abs_held = [abs(v) for v in held_out]
    spread = 100.0 * statistics.pstdev(ratios) / statistics.fmean(ratios)

    warnings: list[str] = []
    if len(estimates) < RELIABLE_LOADS:
        warnings.append(
            f"Only {len(estimates)} loads: the factor and the range are rough. "
            f"Use {RELIABLE_LOADS} or more before relying on them."
        )
    if spread > 10.0:
        warnings.append(
            f"The loads disagree about the factor by {spread:.0f}%. One number cannot fix that: "
            "look for loads with a wrong count, a wrong scale or a different species."
        )
    return Calibration(
        loads=len(estimates),
        factor=round(factor, 4),
        bias_before_pct=round(statistics.fmean(before), 2),
        mape_before_pct=round(statistics.fmean(abs(v) for v in before), 2),
        mape_after_pct=round(statistics.fmean(abs(v) for v in after), 2),
        held_out_mape_pct=round(statistics.fmean(abs_held), 2),
        error_pct=round(float(np.percentile(abs_held, 90)), 1),
        worst_held_out_pct=round(max(abs_held), 2),
        ratio_spread_pct=round(spread, 2),
        warnings=warnings,
    )


def read_tally_csv(path: Path) -> list[dict[str, Any]]:
    """Read and check the tally file; a row needs a label, a tally and a photo or a session."""
    rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = {"load", "tally_cft"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} needs the columns: load, tally_cft (missing {sorted(missing)}).")
        for number, raw in enumerate(reader, start=2):
            row = {key: (value or "").strip() for key, value in raw.items() if key}
            if not row.get("load") and not row.get("tally_cft"):
                continue  # a blank line
            if bool(row.get("photo")) == bool(row.get("session")):
                raise ValueError(f"{path} line {number}: give either photo or session, not both or neither.")
            try:
                row["tally_cft"] = float(row["tally_cft"])
                row["cm_per_px"] = float(row["cm_per_px"]) if row.get("cm_per_px") else None
                row["tally_logs"] = int(row["tally_logs"]) if row.get("tally_logs") else None
            except ValueError as exc:
                raise ValueError(f"{path} line {number}: {exc}") from exc
            if row["tally_cft"] <= 0 or (row["cm_per_px"] is not None and row["cm_per_px"] <= 0):
                raise ValueError(f"{path} line {number}: tally_cft and cm_per_px must be positive.")
            rows.append(row)
    return rows


def raw_volume_from_record(
    record: dict[str, Any], cm_per_px: Optional[float] = None, include_floor: bool = False
) -> tuple[float, int]:
    """The system's volume for a saved count, with no correction, and its log count.

    Marks on the truck floor are left out unless ``include_floor``: they are not part of the
    load a tape tally measures, and an older saved count may still hold them.
    """
    from src.volume import estimate_load_volume

    scale = cm_per_px if cm_per_px is not None else record.get("cm_per_px")
    length = record.get("log_length_m")
    marks = [m for m in record.get("marks") or [] if include_floor or m.get("location") != "floor"]
    if not scale or not length or not marks:
        raise ValueError("the saved count has no scale or log length; give cm_per_px or save it with a scale")
    stack = [m["diameter_px"] for m in marks if m.get("location") == "stack" and m.get("diameter_px")]
    median = float(statistics.median(stack)) if stack else None
    volume = estimate_load_volume([m.get("diameter_px") for m in marks], median, float(scale), float(length))
    return volume.total_cft, len(marks)


def _run(rows: list[dict[str, Any]], config_path: Path, with_model: bool) -> list[dict[str, Any]]:
    """Work out the system's raw volume for every row; a row that fails keeps its reason."""
    from src.detector import DetectionOutput
    from src.rear_audit import RearAuditPipeline
    from src.schemas import load_settings

    cfg = load_settings(config_path)
    cfg.rear_audit.volume_correction_factor = 1.0  # the raw figure is what gets fitted
    cfg.rear_audit.volume_error_pct = None
    configured_scale = cfg.rear_audit.pixel_to_cm
    outputs = PROJECT_ROOT / cfg.paths.outputs_dir

    class _NoModel:
        def segment_rear_logs(self, image_bgr, conf=None):
            height, width = image_bgr.shape[:2]
            return DetectionOutput.empty(height, width)

    pipeline = RearAuditPipeline(cfg, detector=None if with_model else _NoModel())  # type: ignore[arg-type]
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as scratch:
        for row in rows:
            out = {"load": row["load"], "tally_cft": row["tally_cft"], "tally_logs": row["tally_logs"]}
            try:
                if row.get("session"):
                    out["source"] = f"session {row['session']}"
                    path = outputs / "corrections" / f"{row['session']}.json"
                    record = json.loads(path.read_text(encoding="utf-8"))
                    out["estimate_cft"], out["logs"] = raw_volume_from_record(
                        record, row["cm_per_px"], cfg.rear_audit.count_floor_logs
                    )
                else:
                    out["source"] = Path(row["photo"]).name
                    photo = Path(row["photo"])
                    if not photo.is_absolute():
                        photo = PROJECT_ROOT / photo
                    cfg.rear_audit.pixel_to_cm = row["cm_per_px"] if row["cm_per_px"] else configured_scale
                    report = pipeline.audit_image(photo, output_dir=scratch, session_id="calibration")
                    if report.total_volume_cft is None:
                        raise ValueError("no scale for this photo (no board found, no cm_per_px, no camera setting)")
                    out["estimate_cft"], out["logs"] = report.total_volume_cft, report.total_count
            except (OSError, ValueError, KeyError) as exc:
                out["error"] = str(exc)
            results.append(out)
    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tallies", nargs="?", help="CSV of tape-measured loads (see above)")
    parser.add_argument("--template", action="store_true", help="Print an example CSV and exit")
    parser.add_argument("--config", default="config/settings.yaml")
    parser.add_argument("--with-model", action="store_true", help="Load the AI model too (needs several GB of RAM)")
    args = parser.parse_args(argv)

    if args.template:
        sys.stdout.write(TEMPLATE)
        return 0
    if not args.tallies:
        parser.error("give the tally CSV, or --template to see its columns")

    try:
        rows = read_tally_csv(Path(args.tallies))
    except (OSError, ValueError) as exc:
        print(f"Cannot read the tallies: {exc}")
        return 2
    results = _run(rows, PROJECT_ROOT / args.config, args.with_model)

    print(f"{'load':20s} {'source':28s} {'logs':>9s} {'system cft':>11s} {'tape cft':>10s} {'error':>8s}")
    estimates: list[float] = []
    tallies: list[float] = []
    for item in results:
        if "error" in item:
            print(f"{item['load']:20s} {item['source'] if 'source' in item else '':28s} skipped: {item['error']}")
            continue
        estimates.append(item["estimate_cft"])
        tallies.append(item["tally_cft"])
        error = 100.0 * (item["estimate_cft"] - item["tally_cft"]) / item["tally_cft"]
        logs = f"{item['logs']}/{item['tally_logs']}" if item["tally_logs"] is not None else str(item["logs"])
        flag = "  <- count differs" if item["tally_logs"] is not None and item["tally_logs"] != item["logs"] else ""
        print(
            f"{item['load']:20s} {item['source'][:28]:28s} {logs:>9s} {item['estimate_cft']:11.1f} "
            f"{item['tally_cft']:10.1f} {error:+7.1f}%{flag}"
        )

    try:
        fit = fit_correction(estimates, tallies)
    except ValueError as exc:
        print(f"\nNo correction fitted: {exc}")
        return 1

    print(
        f"\n{fit.loads} loads. Before any correction the system reads {fit.bias_before_pct:+.1f}% "
        f"on average (typical miss {fit.mape_before_pct:.1f}%).\n"
        f"Best single factor: {fit.factor}. With it the typical miss is {fit.mape_after_pct:.1f}% on these loads, "
        f"and {fit.held_out_mape_pct:.1f}% when each load is left out of the fit "
        f"(worst {fit.worst_held_out_pct:.1f}%)."
    )
    for warning in fit.warnings:
        print(f"WARNING: {warning}")
    print("\nPaste under rear_audit: in config/settings.yaml, then restart the server:\n")
    print(f"  volume_correction_factor: {fit.factor}")
    print(f"  volume_error_pct: {fit.error_pct}   # 9 loads in 10 should fall within this of the tape tally")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
