"""A small picture of a stack for lists: the photo cropped to its logs, made once and kept."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Optional

from PIL import Image, UnidentifiedImageError

from src.corrections import source_image_path
from src.loads import read_json

LONGEST_SIDE_PX = 720


def stack_picture(outputs_dir: Path, session_id: str) -> Optional[Path]:
    """Path of the small picture, made if it is missing or older than the photo. None without a photo."""
    source = source_image_path(outputs_dir, session_id)
    if not source.is_file():
        return None
    small = outputs_dir / "stack_pictures" / f"{session_id}.jpg"
    if small.is_file() and small.stat().st_mtime >= source.stat().st_mtime:
        return small
    report = read_json(outputs_dir / "reports" / f"{session_id}_rear_report.json") or {}
    marks = [(*log["center_xy"], log["diameter_px"]) for log in report.get("logs", []) if log.get("location", "stack") == "stack"]
    try:
        with Image.open(source) as photo:
            box = (0, 0, photo.width, photo.height)
            if marks:  # half a log of room around the stack
                box = (
                    max(0, int(min(x - d for x, _, d in marks))),
                    max(0, int(min(y - d for _, y, d in marks))),
                    min(photo.width, int(max(x + d for x, _, d in marks))),
                    min(photo.height, int(max(y + d for _, y, d in marks))),
                )
            picture = photo.convert("RGB").crop(box)
    except (UnidentifiedImageError, OSError):
        return None
    picture.thumbnail((LONGEST_SIDE_PX, LONGEST_SIDE_PX))
    small.parent.mkdir(parents=True, exist_ok=True)
    # Two screens may ask at once: each writes its own file, and the last one to finish takes the place.
    draft = small.with_name(f"{session_id}.{os.getpid()}-{threading.get_ident()}.tmp")
    picture.save(draft, format="JPEG", quality=82)
    os.replace(draft, small)
    return small
