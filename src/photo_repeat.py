"""Tell whether two saved rear photos are the same picture, even when one was resaved or shrunk."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np

from src.corrections import source_image_path

_GRID = 64
# Largest grey-level difference in any cell of the shrunken photos. On six truck photos a copy resaved at
# down to a quarter of the size reached 13; moving the camera by 0.3% of the width gave at least 24, and
# changing one log of the stack at least 76.
_MAX_CELL_DIFFERENCE = 16.0
_MAX_SHAPE_DIFFERENCE = 0.02


def same_picture(first: np.ndarray, second: np.ndarray) -> bool:
    """True when two grey images are copies of one picture; a second shot of the same stack is not."""
    shapes = [image.shape[1] / image.shape[0] for image in (first, second)]
    if abs(shapes[0] / shapes[1] - 1.0) > _MAX_SHAPE_DIFFERENCE:
        return False
    a, b = (
        cv2.resize(image, (_GRID, _GRID), interpolation=cv2.INTER_AREA).astype(np.float32) for image in (first, second)
    )
    return float(np.abs(a - b).max()) <= _MAX_CELL_DIFFERENCE


def _saved_photo(outputs_dir: Path, session_id: str) -> Optional[np.ndarray]:
    path = source_image_path(outputs_dir, session_id)
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.is_file() else None


def find_repeat(outputs_dir: Path, session_id: str, others: Iterable[tuple[int, str]]) -> Optional[int]:
    """The set number, among ``others`` (set number, photo session), that already uses this photo."""
    photo = _saved_photo(outputs_dir, session_id)
    for index, other in others:
        if other == session_id:
            return index
        saved = _saved_photo(outputs_dir, other) if photo is not None else None
        if photo is not None and saved is not None and same_picture(photo, saved):
            return index
    return None
