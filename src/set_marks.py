"""The marks of a set's photo as they stand now: found by the app, added or taken out by a person."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from src.corrections import source_image_path
from src.loads import read_json


def current_marks(outputs_dir: Path, session_id: str) -> Optional[dict[str, Any]]:
    """Photo size and marks; a removed mark is listed too, so it can be put back. None without a report."""
    report = read_json(outputs_dir / "reports" / f"{session_id}_rear_report.json")
    if report is None or not source_image_path(outputs_dir, session_id).is_file():
        return None
    found = [
        {
            "id": log["log_id"],
            "x": log["center_xy"][0],
            "y": log["center_xy"][1],
            "diameter_px": log["diameter_px"],
            "location": log.get("location", "stack"),
            "source": "detected",
            "removed": False,
        }
        for log in report.get("logs", [])
    ]
    record = read_json(outputs_dir / "corrections" / f"{session_id}.json")
    marks = found
    if record is not None:
        kept = {(m["x"], m["y"]) for m in record["marks"] if m["source"] == "detected"}
        marks = [{**mark, "removed": (mark["x"], mark["y"]) not in kept} for mark in found]
        marks += [
            {**{k: m[k] for k in ("x", "y", "diameter_px", "location", "source")}, "id": None, "removed": False}
            for m in record["marks"]
            if m["source"] == "added"
        ]
    size = report.get("metadata") or {}
    return {
        "session_id": session_id,
        "width": size.get("image_width"),
        "height": size.get("image_height"),
        "typical_diameter_px": report.get("median_diameter_px"),
        "checked": record is not None,
        "marks": marks,
    }
