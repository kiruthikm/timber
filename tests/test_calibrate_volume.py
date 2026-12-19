"""Verification tests for scripts/calibrate_volume.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.reference_board import marker_image
from src.volume import estimate_load_volume

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("calibrate_volume", PROJECT_ROOT / "scripts" / "calibrate_volume.py")
cv = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
sys.modules["calibrate_volume"] = cv  # a dataclass looks its module up by name
_spec.loader.exec_module(cv)


def test_a_constant_bias_is_found_exactly_and_leaves_no_error() -> None:
    """If the system reads 8% low on every load, the factor is 1/0.92 and nothing is left over."""
    tallies = [900.0, 1100.0, 1250.0, 1500.0]
    estimates = [t * 0.92 for t in tallies]

    fit = cv.fit_correction(estimates, tallies)

    assert fit.factor == pytest.approx(1 / 0.92, abs=1e-3)
    assert fit.bias_before_pct == pytest.approx(-8.0, abs=0.01)
    assert fit.mape_before_pct == pytest.approx(8.0, abs=0.01)
    assert fit.mape_after_pct == pytest.approx(0.0, abs=0.05)
    assert fit.error_pct == pytest.approx(0.0, abs=0.1) and fit.ratio_spread_pct == pytest.approx(0.0, abs=0.01)


def test_the_range_comes_from_loads_left_out_of_the_fit() -> None:
    """Noisy loads: the held-out error is never smaller than the in-sample error."""
    rng = np.random.default_rng(7)
    tallies = list(rng.uniform(800, 1600, 14))
    estimates = [t * 0.95 * (1 + rng.normal(0, 0.04)) for t in tallies]

    fit = cv.fit_correction(estimates, tallies)

    assert fit.held_out_mape_pct >= fit.mape_after_pct
    assert fit.error_pct >= fit.held_out_mape_pct * 0.8
    assert 1.0 < fit.factor < 1.15  # ~1 / 0.95
    assert not fit.warnings


def test_one_odd_load_does_not_move_the_factor() -> None:
    tallies = [1000.0, 1100.0, 1200.0, 1300.0, 1400.0]
    estimates = [t * 0.9 for t in tallies]
    estimates[2] = tallies[2] * 0.5  # a load with a missed pile of logs

    fit = cv.fit_correction(estimates, tallies)

    assert fit.factor == pytest.approx(1 / 0.9, abs=1e-3)
    assert any("disagree" in w for w in fit.warnings)


def test_few_loads_warn_and_too_few_loads_refuse() -> None:
    fit = cv.fit_correction([100.0, 110.0, 120.0], [105.0, 115.0, 125.0])
    assert any("Only 3 loads" in w for w in fit.warnings)
    with pytest.raises(ValueError, match="at least 3"):
        cv.fit_correction([100.0, 110.0], [105.0, 115.0])
    with pytest.raises(ValueError, match="positive"):
        cv.fit_correction([100.0, 0.0, 120.0], [105.0, 115.0, 125.0])
    with pytest.raises(ValueError, match="same length"):
        cv.fit_correction([100.0, 110.0, 120.0], [105.0, 115.0])


def test_tally_csv_is_read_and_checked(tmp_path: Path) -> None:
    good = tmp_path / "good.csv"
    good.write_text(
        "load,tally_cft,photo,session,cm_per_px,tally_logs\n"
        "a,1250.5,data/raw/a.jpg,,0.18,52\n"
        "b,1180,,s_b,,\n"
        "\n",
        encoding="utf-8",
    )
    rows = cv.read_tally_csv(good)
    assert [r["load"] for r in rows] == ["a", "b"]
    assert rows[0]["tally_cft"] == 1250.5 and rows[0]["cm_per_px"] == 0.18 and rows[0]["tally_logs"] == 52
    assert rows[1]["session"] == "s_b" and rows[1]["cm_per_px"] is None

    for name, text, message in (
        ("none.csv", "load,tally_cft,photo,session\nx,10,,\n", "either photo or session"),
        ("both.csv", "load,tally_cft,photo,session\nx,10,a.jpg,s\n", "either photo or session"),
        ("neg.csv", "load,tally_cft,photo,session\nx,-5,a.jpg,\n", "positive"),
        ("nan.csv", "load,tally_cft,photo,session\nx,abc,a.jpg,\n", "line 2"),
        ("cols.csv", "name,volume\nx,10\n", "needs the columns"),
    ):
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            cv.read_tally_csv(path)


def test_a_saved_count_gives_its_raw_volume_without_the_correction() -> None:
    record = {
        "cm_per_px": 0.1,
        "log_length_m": 3.0,
        "marks": [
            {"location": "stack", "diameter_px": 100.0},
            {"location": "stack", "diameter_px": 200.0},
            {"location": "floor", "diameter_px": None},
        ],
        # The record may hold a corrected figure; the raw one is what gets fitted.
        "volume": {"total_cft": 999.0},
    }
    # Logs on the truck floor are not part of the load a tape tally measures, so they are left out.
    total, logs = cv.raw_volume_from_record(record)
    assert logs == 2
    assert total == pytest.approx(estimate_load_volume([100.0, 200.0], 150.0, 0.1, 3.0).total_cft, rel=1e-6)
    # Unless floor logs are being counted: then the floor log takes the median stack size.
    with_floor, logs_with_floor = cv.raw_volume_from_record(record, include_floor=True)
    assert logs_with_floor == 3
    assert with_floor == pytest.approx(estimate_load_volume([100.0, 200.0, None], 150.0, 0.1, 3.0).total_cft, rel=1e-6)
    # A scale typed in the CSV replaces the record's.
    doubled, _ = cv.raw_volume_from_record(record, cm_per_px=0.2)
    assert doubled == pytest.approx(total * 4, rel=1e-3)
    with pytest.raises(ValueError, match="no scale"):
        cv.raw_volume_from_record({"marks": record["marks"], "log_length_m": 3.0})


def _config(tmp_path: Path, extra: str = "") -> Path:
    outputs = tmp_path / "outputs"
    (outputs / "corrections").mkdir(parents=True)
    path = tmp_path / "settings.yaml"
    path.write_text(
        f"paths:\n  outputs_dir: {outputs.as_posix()}\nrear_audit:\n  log_length_m: 3.0\n{extra}",
        encoding="utf-8",
    )
    return path


def test_main_prints_the_fit_and_the_config_lines(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = _config(tmp_path)
    rows = ["load,tally_cft,session,tally_logs"]
    for index, factor in enumerate((1.06, 1.08, 1.10, 1.07, 1.09)):
        sizes = [90.0 + 10 * index, 120.0, 150.0, 110.0]
        record = {
            "cm_per_px": 0.2,
            "log_length_m": 3.0,
            "marks": [{"location": "stack", "diameter_px": d} for d in sizes],
        }
        (tmp_path / "outputs" / "corrections" / f"s{index}.json").write_text(json.dumps(record), encoding="utf-8")
        raw = estimate_load_volume(sizes, float(np.median(sizes)), 0.2, 3.0).total_cft
        rows.append(f"load{index},{raw * factor:.3f},s{index},4")
    tallies = tmp_path / "tallies.csv"
    tallies.write_text("\n".join(rows) + "\n", encoding="utf-8")

    code = cv.main([str(tallies), "--config", str(config)])
    out = capsys.readouterr().out

    assert code == 0
    assert "5 loads" in out and "volume_correction_factor: 1.08" in out
    assert "volume_error_pct:" in out and "WARNING: Only 5 loads" in out


def test_main_audits_a_photo_with_a_printed_board_for_its_scale(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The photo has a 20 cm board and no other scale; the volume comes from the board."""
    config = _config(tmp_path, "  reference_marker_cm: 20.0\n")
    image = np.full((700, 900, 3), 30, dtype=np.uint8)
    for cx, cy in ((200, 200), (400, 200), (600, 200), (200, 400), (400, 400), (600, 400)):
        cv2.circle(image, (cx, cy), 70, (120, 165, 205), -1)
        cv2.circle(image, (cx, cy), 70, (35, 50, 75), 3)
    tile = marker_image(2, 100)
    image[550:650, 700:800] = tile[:, :, None]
    cv2.rectangle(image, (690, 540), (810, 660), (255, 255, 255), 10)  # a quiet zone
    photo = tmp_path / "load.jpg"
    assert cv2.imwrite(str(photo), image, [cv2.IMWRITE_JPEG_QUALITY, 98])
    tallies = tmp_path / "tallies.csv"
    tallies.write_text(f"load,tally_cft,photo\nL1,100,{photo.as_posix()}\nL2,200,{photo.as_posix()}\n"
                       f"L3,150,{photo.as_posix()}\n", encoding="utf-8")

    code = cv.main([str(tallies), "--config", str(config)])
    out = capsys.readouterr().out

    assert code == 0, out
    assert "skipped" not in out
    # Each disc is drawn 140 px wide with a dark 3 px outline. The audit sizes a log at its strongest
    # edge, the lit face against the outline, so about 135 px: 27 cm at 0.2 cm per pixel, 2.9 cft each.
    line = next(l for l in out.splitlines() if l.startswith("L1"))
    system_cft = float(line.split()[-3])
    assert system_cft == pytest.approx(6 * estimate_load_volume([135.0], 135.0, 0.2, 3.0).total_cft, rel=0.08)


def test_main_reports_a_photo_with_no_scale_instead_of_guessing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _config(tmp_path)
    image = np.full((400, 500, 3), 30, dtype=np.uint8)
    for cx, cy in ((120, 180), (250, 180), (380, 180)):
        cv2.circle(image, (cx, cy), 35, (120, 165, 205), -1)
    photo = tmp_path / "noscale.jpg"
    assert cv2.imwrite(str(photo), image)
    tallies = tmp_path / "tallies.csv"
    tallies.write_text(f"load,tally_cft,photo\nL1,100,{photo.as_posix()}\n", encoding="utf-8")

    code = cv.main([str(tallies), "--config", str(config)])
    out = capsys.readouterr().out

    assert code == 1
    assert "no scale for this photo" in out and "No correction fitted" in out


def test_template_prints_the_columns(capsys: pytest.CaptureFixture[str]) -> None:
    assert cv.main(["--template"]) == 0
    assert capsys.readouterr().out.startswith("load,tally_cft,photo,session,cm_per_px,tally_logs")
