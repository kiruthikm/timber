"""Measure how much the lens of one phone bends straight lines, so that a cut end near the edge of a photo reads right too.

    python scripts/calibrate_camera.py pattern                  a sheet to print on A4, or to show on a flat screen
    python scripts/calibrate_camera.py solve photos-of-it       reads the photos and saves the lens of that phone

This is optional. It matters most when the cut end or the marker is near the edge of the photo; ``solve`` says how
much it changes. Take 10 to 20 photos of the pattern with the phone's own camera, at the zoom used in the yard: fill
the photo with the pattern, tilt the phone a little another way each time, and let the pattern reach every corner of a
photo at least once. Copy the original files by cable: photos sent in a chat have lost what the phone wrote in them.

One file is saved for each phone, lens and zoom, in ``measurement.lenses_dir``. Photos from other phones are measured
as before.
"""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
import sys
from typing import Any, NamedTuple, Optional, Sequence

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rear_audit import load_image_bgr  # noqa: E402
from src.schemas import load_settings  # noqa: E402
from src.yard.calibration import Lens  # noqa: E402
from src.yard.measure import camera_of  # noqa: E402

SQUARES = (11, 8)
SQUARE_CM = 2.5  # A4 lying on its side; the size does not matter for the lens, only that the sheet is flat
MIN_PHOTOS, MIN_CORNERS = 8, 20
MIN_REACH = 0.8  # how far from the middle of the photo the pattern must have been, 1 is a corner
MAX_ERROR = 0.0005  # typical distance between a corner and where the solved lens puts it, as a share of the photo's long side
MAX_DOUBT = 0.02  # of the focal length, one standard deviation
_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


class Solved(NamedTuple):
    lens: Lens
    photos: int
    error_px: float


def pattern() -> Any:
    # Another family of markers than the size marker's, so the sheet is never taken for it.
    return cv2.aruco.CharucoBoard(SQUARES, SQUARE_CM, 0.75 * SQUARE_CM, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))


def pattern_sheet(dpi: int = 300) -> np.ndarray:
    """An A4 page lying on its side with the pattern in the middle."""
    page = np.full((round(21.0 / 2.54 * dpi), round(29.7 / 2.54 * dpi)), 255, np.uint8)
    width, height = (round(count * SQUARE_CM / 2.54 * dpi) for count in SQUARES)
    top, left = (page.shape[0] - height) // 2, (page.shape[1] - width) // 2
    page[top : top + height, left : left + width] = pattern().generateImage((width, height), marginSize=0, borderBits=1)
    return page


def solve(images: Sequence[np.ndarray], name: str = "lens") -> Solved:
    """The lens that took these photos of the pattern. Raises ValueError with what to do when they do not tell."""
    board = pattern()
    detector = cv2.aruco.CharucoDetector(board)
    flat: list[np.ndarray] = []
    seen: list[np.ndarray] = []
    size: Optional[tuple[int, int]] = None
    for image in images:
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if gray.shape[0] > gray.shape[1]:
            gray = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
        if size is None:
            size = (gray.shape[1], gray.shape[0])
        elif size != (gray.shape[1], gray.shape[0]):
            raise ValueError("The photos are not all of the same size. Take them all with the same phone, zoom and photo setting.")
        corners, ids, _, _ = detector.detectBoard(gray)
        if ids is not None and len(ids) >= MIN_CORNERS:
            on_board, in_photo = board.matchImagePoints(corners, ids)
            flat.append(on_board.astype(np.float32))
            seen.append(in_photo.astype(np.float32))
    if size is None or len(seen) < MIN_PHOTOS:
        raise ValueError(f"The pattern could be read in {len(seen)} of {len(images)} photo(s); {MIN_PHOTOS} are needed. Fill the photo with it, without glare.")
    middle = np.array(size, dtype=float) / 2
    reach = max(float(np.linalg.norm((points.reshape(-1, 2) - middle) / middle, axis=1).max()) for points in seen) / np.sqrt(2)
    if reach < MIN_REACH:
        raise ValueError("The pattern was always near the middle of the photo, where a lens hardly bends. Let it reach the corners too.")

    # The middle of the lens is taken as the middle of the photo: phones that steady the picture move it all the time.
    guess = np.array([[size[0], 0, middle[0]], [0, size[0], middle[1]], [0, 0, 1]], dtype=float)
    rules = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3

    def fit(chosen: Sequence[int]) -> tuple:
        return cv2.calibrateCameraExtended([flat[i] for i in chosen], [seen[i] for i in chosen], size, guess.copy(), np.zeros(5), flags=rules)

    chosen = list(range(len(seen)))
    result = fit(chosen)
    each = np.asarray(result[7]).reshape(-1)
    good = [i for i in chosen if each[i] <= 3.0 * float(np.median(each))]  # one shaken photo should not spoil the rest
    if MIN_PHOTOS <= len(good) < len(chosen):
        chosen, result = good, fit(good)
    error, matrix, bend, doubt = float(result[0]), result[1], np.asarray(result[2]).reshape(-1)[:5], float(np.asarray(result[5]).reshape(-1)[0])
    if error > MAX_ERROR * size[0]:
        raise ValueError(f"The corners are {error:.1f} pixels off on average. The sheet was not flat, or the photos are shaken. Glue it to a board and take them again.")
    if doubt > MAX_DOUBT * matrix[0, 0]:
        raise ValueError("The photos were all taken from the same side. Tilt the phone more, to the left, to the right, up and down.")
    return Solved(Lens(name, matrix, bend, size), len(chosen), error)


def changes(lens: Lens) -> dict[str, float]:
    """By how many percent the lens draws a small thing too large, at some places of the photo."""
    middle = np.array(lens.size, dtype=float) / 2
    ring = 0.01 * lens.size[1] * np.column_stack([np.cos(np.linspace(0, 2 * np.pi, 60, endpoint=False)), np.sin(np.linspace(0, 2 * np.pi, 60, endpoint=False))])

    def width(share: float) -> float:
        area = cv2.contourArea(lens.straighten(middle + share * middle + ring, lens.size).astype(np.float32))
        return float(np.sqrt(area))

    return {place: 100.0 * (width(0.0) / width(share) - 1.0) for place, share in (("half way to a corner", 0.5), ("near a corner", 0.9))}


def save(solved: Solved, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    place = folder / f"{solved.lens.name}.json"
    place.write_text(json.dumps({"matrix": solved.lens.matrix.tolist(), "bend": solved.lens.bend.tolist(), "size": list(solved.lens.size),
                                 "photos": solved.photos, "error_px": round(solved.error_px, 3), "made_on": date.today().isoformat()}, indent=2), encoding="utf-8")
    return place


def _photos(given: Sequence[str]) -> list[Path]:
    found: list[Path] = []
    for text in given:
        path = Path(text)
        found += sorted(p for p in path.iterdir() if p.suffix.lower() in _SUFFIXES) if path.is_dir() else sorted(path.parent.glob(path.name))
    return found


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("pattern").add_argument("--out", type=Path, default=PROJECT_ROOT / "data/outputs/reference_board/lens_pattern.pdf")
    solving = actions.add_parser("solve")
    solving.add_argument("photos", nargs="+", help="the photos, or the folder they are in")
    solving.add_argument("--out", type=Path, help="folder for the result (default: measurement.lenses_dir)")
    args = parser.parse_args(argv)
    if args.action == "pattern":
        from PIL import Image

        args.out.parent.mkdir(parents=True, exist_ok=True)
        page = Image.fromarray(pattern_sheet())
        page.save(args.out, resolution=300)
        page.save(args.out.with_suffix(".png"))
        print(f"{args.out}\nPrint it on A4 and glue it flat to a stiff board, or show {args.out.with_suffix('.png').name} on a flat screen.")
        return 0
    photos = _photos(args.photos)
    try:
        if not photos:
            raise ValueError("There are no photos at that place.")
        phones = {camera_of(path).lens for path in photos}
        if len(phones) > 1:
            raise ValueError(f"The photos come from more than one phone, lens or zoom: {', '.join(sorted(phones))}.")
        if (name := phones.pop()) == "unknown":
            raise ValueError("The photos do not say which phone took them. Copy the original files by cable.")
        solved = solve([load_image_bgr(path) for path in photos], name)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    config = load_settings(PROJECT_ROOT / "config" / "settings.yaml")
    print(f"{save(solved, args.out or PROJECT_ROOT / config.measurement.lenses_dir)}: from {solved.photos} photos, corners {solved.error_px:.2f} pixels off on average.")
    for place, percent in changes(solved.lens).items():
        print(f"Without this file, things {place} of a photo read {abs(percent):.1f}% too {'large' if percent > 0 else 'small'} beside the middle.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
