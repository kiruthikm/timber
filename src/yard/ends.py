"""Finding the log ends in a photo of many: a loaded truck, or logs lying in the yard. The rear photo count does it."""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple, Optional

from src.photo_quality import PhotoCheck
from src.rear_audit import RearAuditPipeline
from src.schemas import AppConfig


class FoundEnds(NamedTuple):
    circles: list[tuple[float, float, float]]  # centre and diameter in photo pixels
    checks: list[PhotoCheck]


def find_log_ends(photo: Path, config: AppConfig, detector: Any, out_dir: Path, name: str) -> FoundEnds:
    """The cut faces in a photo. A photo that shows none, such as one from the side, gives an empty list and says why."""
    report = RearAuditPipeline(config=config, detector=detector).audit_image(photo, out_dir, name, source_name=photo.name)
    checks = [PhotoCheck(**check) for check in report.metadata.get("photo_checks", [])]
    circles = [(log.center_xy[0], log.center_xy[1], log.diameter_px) for log in report.logs if log.location == "stack" and log.diameter_px]
    # The marker is for sizes, which these photos are not used for.
    return FoundEnds(circles, [check for check in checks if not check.code.startswith("board")])


def drop_doubles(circles: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    """Two rings on one log would look like two sightings of it. The larger one stays."""
    kept: list[tuple[float, float, float]] = []
    for x, y, d in sorted(circles, key=lambda c: -c[2]):
        if all(((x - a) ** 2 + (y - b) ** 2) ** 0.5 > 0.45 * max(d, e) for a, b, e in kept):
            kept.append((x, y, d))
    return sorted(kept, key=lambda c: (c[1], c[0]))


def counted_behind(counts: list[tuple[str, Optional[int]]]) -> Optional[int]:
    """The most log ends counted in one photo from behind. Ends in other photos may be the same logs again."""
    behind = [count for view, count in counts if view == "rear" and count]
    return max(behind, default=None)
