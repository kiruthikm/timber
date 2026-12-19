"""Store hand-checked rear counts and turn them into YOLO-seg training labels."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import statistics
from typing import Any, Literal, Optional

from PIL import Image
from pydantic import BaseModel, Field

from src.volume import LoadVolume, estimate_load_volume

REAR_LOG_END_CLASS_ID = 2  # matches data.yaml from scripts/prepare_dataset.py
_POLYGON_POINTS = 24


class CheckedMark(BaseModel):
    """One log the user confirmed or added, in pixels of the upright source photo."""

    x: float
    y: float
    diameter_px: Optional[float] = Field(default=None, gt=0.0)
    location: Literal["stack", "floor"]
    source: Literal["detected", "added"]


class RearCorrection(BaseModel):
    """The checked state of one rear-view result."""

    session_id: str = Field(..., pattern=r"^[A-Za-z0-9_.-]+$")
    marks: list[CheckedMark] = Field(..., max_length=2000)
    removed_log_ids: list[int] = Field(default_factory=list, max_length=2000)
    # With both set, the record also carries the quarter-girth volume of the checked logs.
    cm_per_px: Optional[float] = Field(default=None, gt=0.0)
    log_length_m: Optional[float] = Field(default=None, gt=0.0)
    scale_source: Optional[Literal["camera", "reference_board", "reference", "typical_diameter"]] = None


def source_image_path(outputs_dir: Path, session_id: str) -> Path:
    """Where the unmarked upright photo for a rear session is kept."""
    return outputs_dir / "snapshots" / f"{session_id}_source.jpg"


def _label_line(mark: CheckedMark, width: int, height: int) -> str:
    radius = 0.5 * float(mark.diameter_px or 0.0)
    coords: list[str] = []
    for idx in range(_POLYGON_POINTS):
        angle = 2.0 * math.pi * idx / _POLYGON_POINTS
        nx = min(1.0, max(0.0, (mark.x + radius * math.cos(angle)) / width))
        ny = min(1.0, max(0.0, (mark.y + radius * math.sin(angle)) / height))
        coords.append(f"{nx:.6f} {ny:.6f}")
    return f"{REAR_LOG_END_CLASS_ID} {' '.join(coords)}"


def _checked_volume(
    correction: RearCorrection,
    correction_factor: float = 1.0,
    error_pct: Optional[float] = None,
) -> Optional[LoadVolume]:
    """Quarter-girth volume of the checked logs, or ``None`` without a scale and a length."""
    if correction.cm_per_px is None or correction.log_length_m is None or not correction.marks:
        return None
    stack_sizes = [m.diameter_px for m in correction.marks if m.location == "stack" and m.diameter_px]
    median_px = float(statistics.median(stack_sizes)) if stack_sizes else None
    try:
        return estimate_load_volume(
            [m.diameter_px for m in correction.marks],
            median_px,
            correction.cm_per_px,
            correction.log_length_m,
            correction_factor=correction_factor,
            error_pct=error_pct,
        )
    except ValueError:  # a log with no outline and no stack log to take a size from
        return None


def save_rear_correction(
    correction: RearCorrection,
    outputs_dir: Path,
    correction_factor: float = 1.0,
    error_pct: Optional[float] = None,
) -> dict[str, Any]:
    """Write the checked count and, if every log has an outline, a training image and labels.

    ``correction_factor`` and ``error_pct`` are the volume fit to tape-measured loads, so the
    saved volume matches the one the page showed.
    """
    source = source_image_path(outputs_dir, correction.session_id)
    if not source.is_file():
        raise FileNotFoundError(f"No rear photo saved for session {correction.session_id}.")
    with Image.open(source) as img:
        width, height = img.size
    if any(not (0 <= m.x <= width and 0 <= m.y <= height) for m in correction.marks):
        raise ValueError("A mark lies outside the photo.")

    base = outputs_dir / "corrections"
    record_path = base / f"{correction.session_id}.json"
    image_path = base / "images" / f"{correction.session_id}.jpg"
    label_path = base / "labels" / f"{correction.session_id}.txt"
    base.mkdir(parents=True, exist_ok=True)

    unsized = sum(1 for m in correction.marks if m.diameter_px is None)
    # A photo with an unlabeled log would teach the model that the log is background.
    labels_ready = bool(correction.marks) and unsized == 0
    if labels_ready:
        image_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, image_path)
        lines = [_label_line(m, width, height) for m in correction.marks]
        label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        image_path.unlink(missing_ok=True)
        label_path.unlink(missing_ok=True)

    floor = sum(1 for m in correction.marks if m.location == "floor")
    volume = _checked_volume(correction, correction_factor, error_pct)
    summary = {
        "session_id": correction.session_id,
        "total": len(correction.marks),
        "stack": len(correction.marks) - floor,
        "floor": floor,
        "added": sum(1 for m in correction.marks if m.source == "added"),
        "removed": len(correction.removed_log_ids),
        "unsized": unsized,
        "volume": (
            volume.model_dump(exclude={"per_log_cft", "per_log_diameter_cm"}) if volume else None
        ),
    }
    record = {**summary, **correction.model_dump(exclude={"session_id"})}
    if volume:
        # Each checked log keeps its own diameter and volume, so the total can be audited.
        for mark, cm, cft in zip(record["marks"], volume.per_log_diameter_cm, volume.per_log_cft):
            mark["diameter_cm"] = cm
            mark["volume_cft"] = cft
            mark["volume_estimated"] = mark["diameter_px"] is None
    record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return {
        **summary,
        "saved_url": str(record_path),
        "labels_url": str(label_path) if labels_ready else None,
    }
