"""Score the rear audit against real tally sheets: photos with a tape-measured truth to check, not tune.

Each scene in ``config/held_out.json`` is a rear photo of a truck plus that truck's hand tally sheet
(and, for the volume, the width of the truck body as a scale). The audit is run on the photo and
compared with the sheet by ``src/tally_compare.py``: the count, how the sizes are spread, the median
log and the cft. The result is held against a recorded baseline, so a change to the audit that makes
a scene clearly worse is seen at once.

The rules that keep this honest:

* Never choose a threshold, rule or constant in ``src/`` by looking at a scene's tally figures. The
  tally is for checking only. A rule fitted to it would pass this check and say nothing about the next truck.
* A scene whose *photo* was used while developing the audit says so (``photo_used_in_development``).
  For such a scene the size and volume figures are an honest check (the tally was never used), but the
  count is not a test on an unseen scene. Only a truck photographed and tallied after the work was
  finished is a full test; add those as new scenes.
* The baseline is "no worse than the day it was recorded", not a measure of accuracy.

Examples::

    python scripts/eval_held_out.py                       # run the full audit on every scene
    python scripts/eval_held_out.py --no-model            # shape-finding only (less memory, quicker)
    python scripts/eval_held_out.py --report saved.json   # score a saved report instead of running the audit
    python scripts/eval_held_out.py --write-baseline      # record this result as the bar to hold

Exit code: 0 when no scene is worse than its baseline, 1 when one is worse or the audit refuses a
photo, 2 when no scene could be scored (a file is missing).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tally_compare import TallyComparison, TallyError, TallySheet, compare_to_tally, parse_tally  # noqa: E402

DEFAULT_MANIFEST = "config/held_out.json"

# How much worse than the baseline a figure may be before the scene counts as worse. These absorb the
# run-to-run wobble of the shape finders (a re-saved photo moves a count by a log or two), not real change.
SLACK = {
    "count_error": 0.0,  # logs off the sheet's count: any more is worse
    "rank_mean_abs_diff_pct": 1.0,  # points
    "noise_pct": 1.5,  # points
    "cft_error_pct": 2.0,  # points, at the scale read off the photo
    "thin_unbacked": 0.0,  # THIN flags the sheet does not back: any more is worse
}
LABELS = {
    "count_error": "count error (logs)",
    "rank_mean_abs_diff_pct": "sorted sizes, mean difference %",
    "noise_pct": "extra size noise %",
    "cft_error_pct": "cft error % (at the measured scale)",
    "thin_unbacked": "THIN flags the sheet does not back",
}


@dataclass
class Scene:
    """One truck: its photo, its tally sheet and what is known about the scale."""

    name: str
    photo: Path
    tally: Path
    width_cm: Optional[float] = None
    width_px: list[float] = field(default_factory=list)
    cm_per_px: Optional[float] = None
    photo_used_in_development: bool = True
    note: str = ""
    baseline: Optional[dict[str, Any]] = None


def load_manifest(path: Path) -> tuple[dict[str, Any], list[Scene]]:
    """The manifest as written, and its scenes with their paths made absolute (relative to the project)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    scenes = []
    for entry in raw.get("scenes", []):
        scale = entry.get("scale") or {}
        scenes.append(
            Scene(
                name=str(entry["name"]),
                photo=_resolve(entry["photo"]),
                tally=_resolve(entry["tally"]),
                width_cm=scale.get("width_cm"),
                width_px=[float(v) for v in scale.get("width_px", [])],
                cm_per_px=scale.get("cm_per_px"),
                photo_used_in_development=bool(entry.get("photo_used_in_development", True)),
                note=str(entry.get("note", "")),
                baseline=entry.get("baseline"),
            )
        )
    return raw, scenes


def _resolve(text: str) -> Path:
    path = Path(text)
    return path if path.is_absolute() else PROJECT_ROOT / path


def scene_scale(scene: Scene) -> tuple[Optional[float], Optional[tuple[float, float]]]:
    """(cm per pixel, (low, high)) from the body width read off the photo at several heights, or a stated scale.

    The middle reading is the scale; the smallest and largest widths give the range the scale is good to.
    """
    if scene.cm_per_px:
        return float(scene.cm_per_px), None
    if scene.width_cm and scene.width_px:
        middle = statistics.median(scene.width_px)
        return scene.width_cm / middle, (scene.width_cm / max(scene.width_px), scene.width_cm / min(scene.width_px))
    return None, None


def sizes_from_report(path: Path) -> tuple[list[float], int]:
    """The stack logs' diameters in pixels, and how many stack logs there are, from a saved rear report or an API reply."""
    report = json.loads(path.read_text(encoding="utf-8"))
    stack = [log for log in report.get("logs", []) if log.get("location", "stack") == "stack"]
    return [float(log["diameter_px"]) for log in stack if log.get("diameter_px")], len(stack)


def metrics_of(comparison: TallyComparison) -> dict[str, Optional[float]]:
    """The figures the baseline holds: all are 'smaller is better'."""
    scale = comparison.scale
    unbacked = comparison.thin["photo_below_limit"] if comparison.thin["tally_below_limit"] == 0 else 0
    return {
        "count_error": float(abs(comparison.count_difference)),
        "rank_mean_abs_diff_pct": comparison.rank_mean_abs_diff_pct,
        "noise_pct": comparison.noise_pct or 0.0,
        "cft_error_pct": abs(scale["cft_difference_pct"]) if scale else None,
        "thin_unbacked": float(unbacked),
    }


def judge(metrics: dict[str, Optional[float]], baseline: Optional[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each figure against the baseline: better, same or worse (worse only beyond its slack)."""
    base = (baseline or {}).get("metrics", {})
    rows = []
    for key, now in metrics.items():
        then = base.get(key)
        if now is None or then is None:
            status = "no baseline" if now is not None else "no scale"
        else:
            change = now - then
            status = "worse" if change > SLACK[key] else "better" if change < -SLACK[key] else "same"
        rows.append({"metric": key, "now": now, "baseline": then, "status": status})
    return rows


def evaluate_scene(
    scene: Scene,
    sizes_px: Sequence[float],
    photo_count: int,
    *,
    thin_ratio: float,
    factor: float,
) -> tuple[TallyComparison, dict[str, Optional[float]], TallySheet]:
    tally = parse_tally(scene.tally.read_bytes(), scene.tally.name)
    cm_per_px, cm_range = scene_scale(scene)
    comparison = compare_to_tally(
        sizes_px, tally, cm_per_px=cm_per_px, cm_per_px_range=cm_range, factor=factor, thin_ratio=thin_ratio,
        photo_count=photo_count,
    )
    return comparison, metrics_of(comparison), tally


def _audit(scene: Scene, pipeline: Any, work_dir: Path) -> tuple[list[float], int, Optional[str]]:
    """Run the audit on the scene's photo; the sizes, the stack count, and why it was refused (if it was)."""
    report = pipeline.audit_image(scene.photo, work_dir, scene.name, False, source_name=scene.photo.name)
    if report.metadata.get("stack_rejected"):
        checks = [c.get("message", "") for c in report.metadata.get("photo_checks") or []]
        return [], 0, " ".join(checks) or "the audit did not take the photo for a log stack"
    stack = [log for log in report.logs if log.location == "stack"]
    return [float(log.diameter_px) for log in stack if log.diameter_px], len(stack), None


def _print_scene(scene: Scene, comparison: TallyComparison, rows: list[dict[str, Any]], tally: TallySheet) -> None:
    print(f"\n=== {scene.name}")
    print(f"photo  {scene.photo.relative_to(PROJECT_ROOT) if scene.photo.is_relative_to(PROJECT_ROOT) else scene.photo}")
    print(f"tally  {scene.tally.name}: {tally.count} logs, {tally.total_cft:.2f} cft")
    if scene.photo_used_in_development:
        print("note   this photo was used while the audit was developed: the size and volume figures are an honest\n"
              "       check (the tally was never used), the count is NOT a test on an unseen scene.")
    if scene.note:
        print(f"note   {scene.note}")
    for line in comparison.notes:
        print(f"  - {line}")
    print(f"\n  {'figure':42s} {'now':>8s} {'baseline':>9s}  verdict")
    for row in rows:
        now = "-" if row["now"] is None else f"{row['now']:.2f}"
        then = "-" if row["baseline"] is None else f"{row['baseline']:.2f}"
        print(f"  {LABELS[row['metric']]:42s} {now:>8s} {then:>9s}  {row['status']}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config/settings.yaml")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--scene", action="append", help="Only this scene (repeatable)")
    parser.add_argument("--report", help="Score this saved rear report (JSON) instead of running the audit; needs one --scene")
    parser.add_argument("--no-model", action="store_true", help="Shape-finding only: do not load the AI models")
    parser.add_argument("--write-baseline", action="store_true", help="Record this result as the baseline to hold")
    parser.add_argument("--json", help="Also write every scene's comparison to this file")
    args = parser.parse_args(argv)

    manifest_path = _resolve(args.manifest)
    raw, scenes = load_manifest(manifest_path)
    if args.scene:
        scenes = [s for s in scenes if s.name in set(args.scene)]
    if args.report and len(scenes) != 1:
        print("--report scores one scene: name it with --scene.")
        return 2

    from src.schemas import load_settings

    cfg = load_settings(PROJECT_ROOT / args.config)
    pipeline: Any = None
    results: dict[str, Any] = {}
    worse = scored = baselined = 0
    with tempfile.TemporaryDirectory(prefix="held_out_") as work:
        for scene in scenes:
            missing = [p for p in (scene.tally, scene.photo if not args.report else None) if p is not None and not p.is_file()]
            if missing:
                print(f"\n=== {scene.name}: skipped, missing {', '.join(str(p) for p in missing)}")
                continue
            refused: Optional[str] = None
            if args.report:
                sizes, count = sizes_from_report(Path(args.report))
            else:
                if pipeline is None:
                    pipeline = _make_pipeline(cfg, with_model=not args.no_model)
                sizes, count, refused = _audit(scene, pipeline, Path(work))
            if refused is not None or not sizes:
                print(f"\n=== {scene.name}: REFUSED. {refused or 'The audit found no logs with a size.'}")
                worse += 1
                scored += 1
                continue
            try:
                comparison, metrics, tally = evaluate_scene(
                    scene, sizes, count, thin_ratio=cfg.rear_audit.thin_diameter_ratio,
                    factor=cfg.rear_audit.volume_correction_factor)
            except TallyError as exc:
                print(f"\n=== {scene.name}: the tally sheet cannot be read: {exc}")
                worse += 1
                scored += 1
                continue
            rows = judge(metrics, scene.baseline)
            baselined += scene.baseline is not None
            _print_scene(scene, comparison, rows, tally)
            results[scene.name] = {"metrics": metrics, "verdicts": rows, "comparison": comparison.to_dict()}
            scored += 1
            worse += any(row["status"] == "worse" for row in rows)
            if args.write_baseline:
                for entry in raw["scenes"]:
                    if entry["name"] == scene.name:
                        entry["baseline"] = {
                            "recorded": date.today().isoformat(),
                            "source": f"report:{Path(args.report).name}" if args.report else ("audit, shape-finding only" if args.no_model else "audit"),
                            "metrics": metrics,
                        }

    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.write_baseline and results:
        manifest_path.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nBaseline recorded in {manifest_path.name} for: {', '.join(results)}")
    if not scored:
        print("\nNo scene could be scored: the photos and tally sheets listed in the manifest are not on this machine.")
        return 2
    if worse:
        print("\nWORSE than the baseline in at least one scene (or a photo or sheet could not be used).")
    elif not baselined and not (args.write_baseline and results):
        print("\nNo baseline is recorded yet, so nothing was held against anything: run with --write-baseline to record this result.")
    else:
        print("\nNo scene is worse than its baseline.")
    return 1 if worse else 0


def _make_pipeline(cfg: Any, *, with_model: bool) -> Any:
    from src.detector import DetectionOutput, TimberDetector
    from src.rear_audit import RearAuditPipeline

    if with_model:
        return RearAuditPipeline(config=cfg, detector=TimberDetector(cfg))

    class _NoModel:
        def segment_rear_logs(self, image_bgr, conf=None):
            height, width = image_bgr.shape[:2]
            return DetectionOutput.empty(height, width)

    return RearAuditPipeline(cfg, detector=_NoModel())  # type: ignore[arg-type]


if __name__ == "__main__":
    raise SystemExit(main())
