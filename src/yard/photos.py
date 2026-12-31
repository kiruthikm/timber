"""The photos of the yard. Every photo is kept as it came from the phone, byte for byte, under its own checksum.

Outlines, sizes and matches are kept in the database and can be worked out again from these files.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from typing import Any, Optional
import uuid
import warnings

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.rear_audit import MAX_PHOTO_MEGAPIXELS
from src.yard.database import Tables, now
from src.yard.errors import YardError
from src.yard.measure import camera_of

_SUFFIX = {"JPEG": ".jpg", "MPO": ".jpg", "PNG": ".png", "WEBP": ".webp"}
MIN_SIDE_PX = 480
PREVIEW_WIDTHS = (320, 1280, 2560)  # a list, a screen, and one face of a truck looked at closely


@dataclass(frozen=True)
class Kept:
    """A photo that is safely on disk."""

    sha256: str
    file: str  # inside the photo folder
    name: str
    bytes: int
    width: int  # as seen upright
    height: int
    taken_at: Optional[str]
    camera: Optional[str]
    focal_35mm: Optional[float]


def _look(path: Path) -> tuple[str, int, int]:
    """Format and upright size of a photo that can be read to its end."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(path) as photo:
                if photo.format not in _SUFFIX:
                    raise YardError("This is not a JPG, PNG or WEBP photo.", "not_a_photo")
                if photo.width * photo.height > MAX_PHOTO_MEGAPIXELS * 1_000_000:
                    raise YardError(f"The photo has more than {MAX_PHOTO_MEGAPIXELS} megapixels.", "photo_too_large")
                turned = photo.getexif().get(0x0112, 1) in (5, 6, 7, 8)
                photo.load()  # an upload that was cut short fails here
                width, height = photo.size[::-1] if turned else photo.size
                return photo.format, width, height
    except Image.DecompressionBombError:
        raise YardError(f"The photo has more than {MAX_PHOTO_MEGAPIXELS} megapixels.", "photo_too_large") from None
    except (OSError, SyntaxError, ValueError) as exc:
        raise YardError("The photo could not be read. It may have been cut short; send it again.", "not_a_photo") from exc


class PhotoStore:
    """Files under one folder: ``photos`` as received, ``pictures`` cut out of them, ``previews`` for the screen."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def incoming(self) -> Path:
        """A name for a file that is still being received."""
        folder = self.root / "incoming"
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{uuid.uuid4().hex}.part"

    def path(self, file: str) -> Path:
        return self.root / file

    def keep(self, received: Path, name: str) -> Kept:
        """Check a received file and move it to its place. It is removed when it is no photo."""
        try:
            kind, width, height = _look(received)
            if min(width, height) < MIN_SIDE_PX:
                raise YardError(f"The photo is only {width} x {height} pixels. Send the original, not a copy from a chat.", "photo_too_small")
            digest = hashlib.sha256()
            with received.open("rb") as handle:
                while chunk := handle.read(1 << 20):
                    digest.update(chunk)
            sha = digest.hexdigest()
            file = f"photos/{sha[:2]}/{sha}{_SUFFIX[kind]}"
            place = self.path(file)
            if not place.is_file():
                place.parent.mkdir(parents=True, exist_ok=True)
                os.replace(received, place)
            camera = camera_of(place)
            return Kept(sha, file, name[:120], place.stat().st_size, width, height, camera.taken_at, camera.lens, camera.focal_35mm)
        finally:
            received.unlink(missing_ok=True)

    def record(self, q: Tables, kept: Kept, by: str) -> int:
        """The photo's number. The same picture keeps its number however often it is sent."""
        known = q.value("SELECT id FROM photos WHERE sha256 = ?", kept.sha256)
        if known is not None:
            return int(known)
        return q.insert("photos", **vars(kept), received_at=now(), received_by=by)

    def put_picture(self, picture_bgr: np.ndarray) -> str:
        """Save a picture cut out of a photo and return its file."""
        done, data = cv2.imencode(".jpg", picture_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not done:
            raise RuntimeError("The picture could not be encoded.")
        raw = data.tobytes()
        sha = hashlib.sha256(raw).hexdigest()[:32]
        file = f"pictures/{sha[:2]}/{sha}.jpg"
        self._write(self.path(file), raw)
        return file

    def _write(self, place: Path, raw: bytes) -> None:
        if place.is_file():
            return
        place.parent.mkdir(parents=True, exist_ok=True)
        part = place.with_name(f"{place.stem}.{uuid.uuid4().hex}.part")
        try:
            part.write_bytes(raw)
            os.replace(part, place)
        finally:
            part.unlink(missing_ok=True)

    def preview(self, file: str, width: int) -> Path:
        """A smaller, upright copy for the screen, made once."""
        width = min(PREVIEW_WIDTHS, key=lambda known: (known < width, abs(known - width)))
        source = self.path(file)
        place = self.root / "previews" / f"{source.stem}-{width}.jpg"
        if not place.is_file():
            with Image.open(source) as photo:
                photo.draft("RGB", (width, width))  # lets the JPEG reader skip detail nobody will see
                upright: Any = ImageOps.exif_transpose(photo).convert("RGB")
                upright.thumbnail((width, 4 * width))
                place.parent.mkdir(parents=True, exist_ok=True)
                part = place.with_name(f"{place.stem}.{uuid.uuid4().hex}.part")
                try:
                    upright.save(part, "JPEG", quality=82)
                    os.replace(part, place)
                finally:
                    part.unlink(missing_ok=True)
        return place
