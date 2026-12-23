"""Tests for scripts/eval_held_out.py: scoring the audit against real tally sheets, held to a baseline."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.export_xlsx import SheetLog, build_log_sheet
from src.tally_compare import compare_to_tally, parse_tally

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_held_out.py"
_spec = importlib.util.spec_from_file_location("eval_held_out", SCRIPT)
heldout = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
sys.modules["eval_held_out"] = heldout  # a dataclass in the script looks its module up by name
_spec.loader.exec_module(heldout)  # type: ignore[union-attr]

DIAMETERS_CM = [24.0, 26.5, 28.5, 29.0, 30.5, 27.0, 31.2, 25.4, 28.0, 27.5]
SCALE = 0.4  # cm per pixel of the made-up photo


def _sizes(spread: float = 1.0) -> list[float]:
    """The sheet's own sizes in pixels, with their spread around the median stretched by ``spread``."""
    px = [d / SCALE for d in DIAMETERS_CM]
    centre = sorted(px)[len(px) // 2]
    return [centre + (p - centre) * spread for p in px]


def _report(path: Path, sizes: list[float], *, floor: int = 0) -> Path:
    logs = [{"log_id": i, "location": "stack", "diameter_px": s} for i, s in enumerate(sizes, start=1)]
    logs += [{"log_id": 900 + i, "location": "floor", "diameter_px": 40.0} for i in range(floor)]
    path.write_text(json.dumps({"logs": logs}), encoding="utf-8")
    return path


def _manifest(tmp_path: Path, *, developed: bool = True, baseline: dict | None = None, make_tally: bool = True) -> Path:
    tally = tmp_path / "tally.xlsx"
    if make_tally:
        tally.write_bytes(build_log_sheet([SheetLog(d) for d in DIAMETERS_CM], 3.8, vehicle="TN69BU8041").content)
    scene: dict = {
        "name": "truck_a",
        "photo": str(tmp_path / "photo.jpg"),  # not needed when a saved report is scored
        "tally": str(tally),
        "scale": {"width_cm": 240, "width_px": [590, 600, 610]},
        "photo_used_in_development": developed,
    }
    if baseline:
        scene["baseline"] = baseline
    path = tmp_path / "held_out.json"
    path.write_text(json.dumps({"about": "kept as written", "scenes": [scene]}), encoding="utf-8")
    return path


def _run(manifest: Path, report: Path, *extra: str) -> int:
    return heldout.main(["--manifest", str(manifest), "--scene", "truck_a", "--report", str(report), *extra])


# --- manifest and scale ------------------------------------------------------------------------


def test_the_manifest_is_read_with_paths_made_absolute_and_defaults_filled_in(tmp_path: Path) -> None:
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"scenes": [{"name": "a", "photo": "TEST/p.jpg", "tally": "TEST/t.xlsx"}]}), encoding="utf-8")
    _, scenes = heldout.load_manifest(path)
    (scene,) = scenes
    assert scene.photo == heldout.PROJECT_ROOT / "TEST" / "p.jpg" and scene.tally.is_absolute()
    assert scene.photo_used_in_development is True  # the cautious default: assume the photo was looked at
    assert scene.baseline is None and scene.width_px == []


def test_the_shipped_manifest_is_valid_and_its_scene_declares_how_it_was_used() -> None:
    raw, scenes = heldout.load_manifest(heldout.PROJECT_ROOT / heldout.DEFAULT_MANIFEST)
    assert raw["about"] and scenes
    for scene in scenes:
        cm_per_px, cm_range = heldout.scene_scale(scene)
        assert cm_per_px and cm_range and cm_range[0] < cm_per_px < cm_range[1]
        assert scene.photo_used_in_development is True  # the hazy photo was used while the audit was developed


def test_the_scale_is_the_middle_width_reading_and_the_range_its_extremes() -> None:
    scene = heldout.Scene("s", Path("p"), Path("t"), width_cm=245, width_px=[624, 637, 632])
    cm_per_px, cm_range = heldout.scene_scale(scene)
    assert cm_per_px == pytest.approx(245 / 632)
    assert cm_range == pytest.approx((245 / 637, 245 / 624))


def test_a_stated_scale_wins_and_no_scale_gives_none() -> None:
    assert heldout.scene_scale(heldout.Scene("s", Path("p"), Path("t"), cm_per_px=0.39, width_cm=245, width_px=[600])) == (0.39, None)
    assert heldout.scene_scale(heldout.Scene("s", Path("p"), Path("t"))) == (None, None)
    assert heldout.scene_scale(heldout.Scene("s", Path("p"), Path("t"), width_cm=245)) == (None, None)  # no pixel reading


def test_a_saved_report_gives_the_stack_sizes_and_the_stack_count(tmp_path: Path) -> None:
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"logs": [
        {"location": "stack", "diameter_px": 70.0}, {"location": "stack", "diameter_px": None},
        {"location": "floor", "diameter_px": 90.0}, {"location": "stack", "diameter_px": 74.5}]}), encoding="utf-8")
    assert heldout.sizes_from_report(path) == ([70.0, 74.5], 3)  # a dot with no outline counts, but has no size


# --- the verdicts ------------------------------------------------------------------------------


def _metrics(**changes: float | None) -> dict:
    return {"count_error": 0.0, "rank_mean_abs_diff_pct": 3.0, "noise_pct": 6.0, "cft_error_pct": 1.0, "thin_unbacked": 1.0, **changes}


def _verdicts(now: dict, then: dict) -> dict[str, str]:
    return {r["metric"]: r["status"] for r in heldout.judge(now, {"metrics": then})}


@pytest.mark.parametrize(
    ("metric", "worse_by", "within_by"),
    [("count_error", 1.0, 0.0), ("rank_mean_abs_diff_pct", 1.2, 0.8), ("noise_pct", 1.8, 1.2), ("cft_error_pct", 2.4, 1.6), ("thin_unbacked", 1.0, 0.0)],
)
def test_a_figure_is_worse_only_beyond_its_slack_and_better_beyond_it_the_other_way(metric: str, worse_by: float, within_by: float) -> None:
    base = _metrics(count_error=3.0, cft_error_pct=6.0)  # room to get better as well as worse
    assert _verdicts(_metrics(**{metric: base[metric] + worse_by}), base)[metric] == "worse"
    assert _verdicts(_metrics(**{metric: base[metric] + within_by}), base)[metric] == "same"
    assert _verdicts(_metrics(**{metric: base[metric] - worse_by}), base)[metric] == "better"


def test_a_figure_with_no_baseline_or_no_scale_is_labelled_not_judged() -> None:
    rows = {r["metric"]: r["status"] for r in heldout.judge(_metrics(cft_error_pct=None), {"metrics": {"count_error": 0.0}})}
    assert rows["count_error"] == "same" and rows["noise_pct"] == "no baseline" and rows["cft_error_pct"] == "no scale"
    assert {r["status"] for r in heldout.judge(_metrics(), None)} == {"no baseline"}


def test_the_figures_come_from_the_comparison() -> None:
    sheet = parse_tally(build_log_sheet([SheetLog(d) for d in DIAMETERS_CM], 3.8).content, "t.xlsx")
    comparison = compare_to_tally(_sizes(1.6)[:-1], sheet, cm_per_px=SCALE, photo_count=len(DIAMETERS_CM) - 1)
    figures = heldout.metrics_of(comparison)
    assert figures["count_error"] == 1.0
    assert figures["noise_pct"] == comparison.noise_pct and figures["noise_pct"] > 0
    assert figures["cft_error_pct"] == abs(comparison.scale["cft_difference_pct"])
    assert heldout.metrics_of(compare_to_tally(_sizes(), sheet))["cft_error_pct"] is None  # no scale, no volume figure


# --- running the audit -------------------------------------------------------------------------


def _fake_pipeline(report: SimpleNamespace):
    return SimpleNamespace(audit_image=lambda *args, **kwargs: report)


def test_a_photo_the_audit_refuses_is_reported_with_its_reason(tmp_path: Path) -> None:
    refused = SimpleNamespace(metadata={"stack_rejected": True, "photo_checks": [{"message": "This looks like a side view."}]}, logs=[])
    scene = heldout.Scene("s", tmp_path / "p.jpg", tmp_path / "t.xlsx")
    assert heldout._audit(scene, _fake_pipeline(refused), tmp_path) == ([], 0, "This looks like a side view.")


def test_an_accepted_photo_gives_the_stack_sizes_and_count(tmp_path: Path) -> None:
    logs = [SimpleNamespace(location="stack", diameter_px=70.0), SimpleNamespace(location="floor", diameter_px=60.0),
            SimpleNamespace(location="stack", diameter_px=None)]
    scene = heldout.Scene("s", tmp_path / "p.jpg", tmp_path / "t.xlsx")
    assert heldout._audit(scene, _fake_pipeline(SimpleNamespace(metadata={}, logs=logs)), tmp_path) == ([70.0], 2, None)


# --- the whole script --------------------------------------------------------------------------


def test_a_first_run_says_nothing_was_held_against_anything_and_writes_no_baseline(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    manifest = _manifest(tmp_path)
    before = manifest.read_text(encoding="utf-8")
    assert _run(manifest, _report(tmp_path / "r.json", _sizes())) == 0
    out = capsys.readouterr().out
    assert "No baseline is recorded yet" in out and "No scene is worse" not in out
    assert manifest.read_text(encoding="utf-8") == before


def test_the_baseline_is_recorded_in_the_manifest_and_the_next_run_is_held_to_it(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    manifest = _manifest(tmp_path)
    report = _report(tmp_path / "r.json", _sizes())
    assert _run(manifest, report, "--write-baseline") == 0
    written = json.loads(manifest.read_text(encoding="utf-8"))
    assert written["about"] == "kept as written"  # everything else in the manifest survives
    baseline = written["scenes"][0]["baseline"]
    assert baseline["metrics"]["count_error"] == 0.0 and baseline["source"] == "report:r.json" and baseline["recorded"]
    capsys.readouterr()

    assert _run(manifest, report) == 0
    out = capsys.readouterr().out
    assert "No scene is worse than its baseline." in out and "same" in out


def test_a_change_that_makes_the_scene_worse_fails_the_run(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    manifest = _manifest(tmp_path)
    assert _run(manifest, _report(tmp_path / "good.json", _sizes()), "--write-baseline") == 0
    capsys.readouterr()
    assert _run(manifest, _report(tmp_path / "bad.json", _sizes(2.2))) == 1  # sizes far more spread out
    out = capsys.readouterr().out
    assert "worse" in out and "WORSE than the baseline" in out
    assert _run(manifest, _report(tmp_path / "missing.json", _sizes()[:-3])) == 1  # three logs missing


def test_the_run_says_when_the_photo_was_used_in_development(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    report = _report(tmp_path / "r.json", _sizes())
    _run(_manifest(tmp_path, developed=True), report)
    assert "used while the audit was developed" in capsys.readouterr().out
    _run(_manifest(tmp_path, developed=False), report)
    assert "used while the audit was developed" not in capsys.readouterr().out


def test_a_scene_whose_files_are_not_here_is_skipped_and_the_run_does_not_pass_silently(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    manifest = _manifest(tmp_path, make_tally=False)
    assert _run(manifest, _report(tmp_path / "r.json", _sizes())) == 2
    out = capsys.readouterr().out
    assert "skipped, missing" in out and "No scene could be scored" in out


def test_a_saved_report_needs_one_named_scene(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    assert heldout.main(["--manifest", str(manifest), "--report", str(_report(tmp_path / "r.json", _sizes()))]) == 0  # one scene: fine
    raw = json.loads(manifest.read_text(encoding="utf-8"))
    raw["scenes"].append({**raw["scenes"][0], "name": "truck_b"})
    manifest.write_text(json.dumps(raw), encoding="utf-8")
    assert heldout.main(["--manifest", str(manifest), "--report", str(tmp_path / "r.json")]) == 2


def test_a_report_with_no_logs_fails_the_scene_rather_than_passing_it(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    assert _run(_manifest(tmp_path), _report(tmp_path / "empty.json", [])) == 1
    assert "REFUSED" in capsys.readouterr().out


def test_the_json_output_holds_each_scenes_comparison(tmp_path: Path) -> None:
    target = tmp_path / "out.json"
    assert _run(_manifest(tmp_path), _report(tmp_path / "r.json", _sizes()), "--json", str(target)) == 0
    saved = json.loads(target.read_text(encoding="utf-8"))
    assert saved["truck_a"]["comparison"]["tally_count"] == 10 and "count_error" in saved["truck_a"]["metrics"]


def test_thin_flags_the_sheet_does_back_are_not_counted_against_the_audit() -> None:
    girths = [90.0] * 20 + [60.0, 62.0]  # the sheet has two small logs, so two THIN flags are right
    rows = build_log_sheet([SheetLog(g / 3.14159) for g in girths], 3.8).content
    sheet = parse_tally(rows, "t.xlsx")
    comparison = compare_to_tally([g / 3.14159 / 0.4 for g in girths], sheet)
    assert comparison.thin["photo_below_limit"] == 2 and comparison.thin["tally_below_limit"] == 2
    assert heldout.metrics_of(comparison)["thin_unbacked"] == 0.0
