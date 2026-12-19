"""Quarter-girth (Hoppus) volume of logs from their measured end diameters.

A rear photo shows each log's cut end, so the diameter is measured and the length is
taken once per load. The quarter-girth rule uses a quarter of the circumference as the
side of a square: ``volume = (pi * d / 4) ** 2 * length``. It is about 78.5% of the
volume of a full cylinder, so figures from the two rules must not be mixed.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

from pydantic import BaseModel, Field

CUBIC_FEET_PER_CUBIC_METER = 35.3146667
FEET_PER_METER = 3.280839895


class LoadVolume(BaseModel):
    """Quarter-girth volume of a load, in cubic feet."""

    method: str = "quarter_girth"
    total_cft: float
    # Logs with an outline use their own diameter; the rest use the load's median.
    measured_cft: float
    estimated_cft: float
    estimated_log_count: int
    median_diameter_cm: float
    cm_per_px: float
    log_length_m: float
    # 1.0 means the raw quarter-girth figure; anything else is a fit to tape-measured loads.
    correction_factor: float = 1.0
    # Typical error of the total (percent) and the range it gives; only when it is known.
    error_pct: Optional[float] = None
    total_low_cft: Optional[float] = None
    total_high_cft: Optional[float] = None
    # One entry per log, in input order: the diameter used (own, or the median) and its volume.
    per_log_diameter_cm: list[float] = Field(default_factory=list)
    per_log_cft: list[float] = Field(default_factory=list)


def quarter_girth_cft(diameter_cm: float, length_m: float) -> float:
    """Volume of one log in cubic feet from its end diameter (cm) and length (m)."""
    if not (math.isfinite(diameter_cm) and diameter_cm > 0.0):
        raise ValueError(f"diameter_cm must be finite and positive, got {diameter_cm}")
    if not (math.isfinite(length_m) and length_m > 0.0):
        raise ValueError(f"length_m must be finite and positive, got {length_m}")
    quarter_girth_m = math.pi * (diameter_cm / 100.0) / 4.0
    return quarter_girth_m * quarter_girth_m * length_m * CUBIC_FEET_PER_CUBIC_METER


def scale_from_reference(reference_px: float, reference_cm: float) -> float:
    """Centimetres per pixel from an object of known length measured on the photo.

    The object must lie in the plane of the log ends, or the scale is wrong for the logs.
    """
    if not (math.isfinite(reference_px) and reference_px > 0.0):
        raise ValueError(f"reference_px must be finite and positive, got {reference_px}")
    if not (math.isfinite(reference_cm) and reference_cm > 0.0):
        raise ValueError(f"reference_cm must be finite and positive, got {reference_cm}")
    return reference_cm / reference_px


def scale_from_typical_diameter(median_px: float, typical_cm: float) -> float:
    """Centimetres per pixel when the load's median log is known to be ``typical_cm`` wide."""
    return scale_from_reference(median_px, typical_cm)


def estimate_load_volume(
    diameters_px: Sequence[Optional[float]],
    median_px: Optional[float],
    cm_per_px: float,
    length_m: float,
    correction_factor: float = 1.0,
    error_pct: Optional[float] = None,
) -> LoadVolume:
    """Sum the quarter-girth volume of every log in a load.

    Args:
        diameters_px: One entry per log, in pixels. ``None`` marks a log with no outline
            (for example a log on the floor), which is given the median diameter.
        median_px: Median stack-log diameter in pixels, used for logs with no outline.
        cm_per_px: Centimetres per pixel of the photo.
        length_m: Length of every log in metres.
        correction_factor: Multiplies every log's volume (from the fit to tape-measured loads).
        error_pct: Typical error of the total in percent, which gives ``total_low_cft`` and
            ``total_high_cft``. ``None`` when it has not been measured.

    Raises:
        ValueError: If the scale, length or correction factor is not positive, or a log has
            no diameter and there is no median to use.
    """
    if not (math.isfinite(cm_per_px) and cm_per_px > 0.0):
        raise ValueError(f"cm_per_px must be finite and positive, got {cm_per_px}")
    if not (math.isfinite(correction_factor) and correction_factor > 0.0):
        raise ValueError(f"correction_factor must be finite and positive, got {correction_factor}")
    if error_pct is not None and not (math.isfinite(error_pct) and error_pct >= 0.0):
        raise ValueError(f"error_pct must be finite and not negative, got {error_pct}")
    median_ok = median_px is not None and math.isfinite(median_px) and median_px > 0.0
    if any(d is None for d in diameters_px) and not median_ok:
        raise ValueError("A log has no outline and there is no median diameter to use for it.")

    per_log: list[float] = []
    per_diameter: list[float] = []
    measured = 0.0
    estimated = 0.0
    estimated_count = 0
    for diameter in diameters_px:
        used_px = float(median_px) if diameter is None else float(diameter)  # type: ignore[arg-type]
        value = quarter_girth_cft(used_px * cm_per_px, length_m) * correction_factor
        if diameter is None:
            estimated += value
            estimated_count += 1
        else:
            measured += value
        per_diameter.append(round(used_px * cm_per_px, 2))
        per_log.append(round(value, 4))

    total = measured + estimated
    spread = None if error_pct is None else total * error_pct / 100.0
    return LoadVolume(
        total_cft=round(total, 3),
        measured_cft=round(measured, 3),
        estimated_cft=round(estimated, 3),
        estimated_log_count=estimated_count,
        median_diameter_cm=round(float(median_px) * cm_per_px, 2) if median_ok else 0.0,
        cm_per_px=round(cm_per_px, 6),
        log_length_m=length_m,
        correction_factor=round(correction_factor, 4),
        error_pct=error_pct,
        total_low_cft=None if spread is None else round(total - spread, 3),
        total_high_cft=None if spread is None else round(total + spread, 3),
        per_log_diameter_cm=per_diameter,
        per_log_cft=per_log,
    )
