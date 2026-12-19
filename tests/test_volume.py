"""Verification tests for src.volume (quarter-girth cft)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from src.schemas import load_settings
from src.volume import (
    CUBIC_FEET_PER_CUBIC_METER,
    estimate_load_volume,
    quarter_girth_cft,
    scale_from_reference,
    scale_from_typical_diameter,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_quarter_girth_matches_a_hand_calculation() -> None:
    """20 cm across and 3 m long: quarter girth 15.708 cm, (0.15708 m)^2 * 3 m = 0.07402 m3."""
    assert quarter_girth_cft(20.0, 3.0) == pytest.approx(2.614, abs=0.002)
    # The same log in inches and feet: Q = 6.18 in, Q^2 * 9.843 ft / 144 = 2.614 cft.
    quarter_girth_in = math.pi * (20.0 / 2.54) / 4.0
    assert quarter_girth_in**2 * (3.0 * 3.280839895) / 144.0 == pytest.approx(
        quarter_girth_cft(20.0, 3.0), rel=1e-3
    )


def test_quarter_girth_is_pi_over_four_of_the_full_cylinder() -> None:
    """Quarter-girth gives 78.5% of the cylinder volume, so the two rules must not be mixed."""
    cylinder_cft = math.pi / 4.0 * 0.2**2 * 3.0 * CUBIC_FEET_PER_CUBIC_METER
    assert quarter_girth_cft(20.0, 3.0) == pytest.approx(cylinder_cft * math.pi / 4.0, rel=1e-9)


def test_diameter_error_is_doubled_in_the_volume() -> None:
    """Volume grows with the square of the diameter and linearly with the length."""
    base = quarter_girth_cft(20.0, 3.0)
    assert quarter_girth_cft(40.0, 3.0) == pytest.approx(4.0 * base)
    assert quarter_girth_cft(21.0, 3.0) == pytest.approx(base * 1.1025)
    assert quarter_girth_cft(20.0, 6.0) == pytest.approx(2.0 * base)


@pytest.mark.parametrize("diameter,length", [(0.0, 3.0), (-1.0, 3.0), (20.0, 0.0), (float("nan"), 3.0)])
def test_quarter_girth_rejects_bad_input(diameter: float, length: float) -> None:
    with pytest.raises(ValueError):
        quarter_girth_cft(diameter, length)


def test_scale_helpers() -> None:
    assert scale_from_reference(500.0, 100.0) == pytest.approx(0.2)
    assert scale_from_typical_diameter(250.0, 25.0) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        scale_from_reference(0.0, 100.0)
    with pytest.raises(ValueError):
        scale_from_reference(500.0, -1.0)


def test_load_volume_uses_own_diameters_and_the_median_for_logs_without_an_outline() -> None:
    volume = estimate_load_volume([100.0, 200.0, None], median_px=150.0, cm_per_px=0.1, length_m=3.0)

    own = [quarter_girth_cft(10.0, 3.0), quarter_girth_cft(20.0, 3.0)]
    median_log = quarter_girth_cft(15.0, 3.0)
    assert volume.measured_cft == pytest.approx(sum(own), abs=0.001)
    assert volume.estimated_cft == pytest.approx(median_log, abs=0.001)
    assert volume.total_cft == pytest.approx(sum(own) + median_log, abs=0.002)
    assert volume.estimated_log_count == 1
    assert volume.median_diameter_cm == pytest.approx(15.0)
    assert volume.per_log_cft == pytest.approx(own + [median_log], abs=0.0001)
    # Each log keeps the diameter it was worked out from, so the total can be checked by hand.
    assert volume.per_log_diameter_cm == pytest.approx([10.0, 20.0, 15.0])
    assert volume.total_cft == pytest.approx(sum(volume.per_log_cft), abs=0.002)


def test_every_log_gets_its_own_volume_when_the_diameters_differ() -> None:
    """No log is given the average: a bigger log must have a bigger volume, by the square law."""
    sizes_px = [180.0, 210.0, 247.0, 260.0, 305.0]
    volume = estimate_load_volume(sizes_px, median_px=247.0, cm_per_px=0.1, length_m=3.8)

    assert volume.per_log_cft == sorted(volume.per_log_cft)
    assert len(set(volume.per_log_cft)) == len(sizes_px)
    for size, cft in zip(sizes_px, volume.per_log_cft):
        assert cft == pytest.approx(quarter_girth_cft(size * 0.1, 3.8), abs=0.0001)
    # Not the same as counting every log at the median size.
    assert volume.total_cft != pytest.approx(len(sizes_px) * quarter_girth_cft(24.7, 3.8), rel=0.001)


def test_load_volume_rejects_missing_median_and_bad_scale() -> None:
    with pytest.raises(ValueError):
        estimate_load_volume([100.0, None], median_px=None, cm_per_px=0.1, length_m=3.0)
    with pytest.raises(ValueError):
        estimate_load_volume([100.0], median_px=100.0, cm_per_px=0.0, length_m=3.0)
    # With every log outlined no median is needed.
    assert estimate_load_volume([100.0], median_px=None, cm_per_px=0.1, length_m=3.0).estimated_log_count == 0


def test_default_settings_have_the_log_length_but_no_scale() -> None:
    """Every log is 3.8 m, but the scale depends on the camera, so it starts unset."""
    cfg = load_settings(PROJECT_ROOT / "config" / "settings.yaml")
    assert cfg.rear_audit.log_length_m == 3.8
    assert cfg.rear_audit.pixel_to_cm is None


def test_correction_factor_multiplies_every_log_and_the_total() -> None:
    raw = estimate_load_volume([100.0, 200.0, None], 150.0, 0.1, 3.0)
    fitted = estimate_load_volume([100.0, 200.0, None], 150.0, 0.1, 3.0, correction_factor=1.08)

    assert fitted.correction_factor == 1.08
    assert fitted.per_log_cft == pytest.approx([v * 1.08 for v in raw.per_log_cft], rel=1e-3)
    assert fitted.total_cft == pytest.approx(raw.total_cft * 1.08, rel=1e-3)
    assert fitted.estimated_cft == pytest.approx(raw.estimated_cft * 1.08, rel=1e-3)
    # The diameters are measurements; the correction acts on the volume only.
    assert fitted.per_log_diameter_cm == raw.per_log_diameter_cm


def test_error_pct_gives_a_range_around_the_total_and_is_empty_without_it() -> None:
    plain = estimate_load_volume([100.0, 200.0], 150.0, 0.1, 3.0)
    assert plain.error_pct is None and plain.total_low_cft is None and plain.total_high_cft is None

    ranged = estimate_load_volume([100.0, 200.0], 150.0, 0.1, 3.0, error_pct=5.0)
    assert ranged.total_low_cft == pytest.approx(ranged.total_cft * 0.95, abs=0.002)
    assert ranged.total_high_cft == pytest.approx(ranged.total_cft * 1.05, abs=0.002)


@pytest.mark.parametrize("factor, error", [(0.0, None), (-1.0, None), (float("nan"), None), (1.0, -2.0)])
def test_correction_factor_and_error_must_be_sensible(factor: float, error) -> None:
    with pytest.raises(ValueError):
        estimate_load_volume([100.0], 100.0, 0.1, 3.0, correction_factor=factor, error_pct=error)
