"""Collect and score a field study: how well does the app measure, and how well does it recognise a log again?

    python scripts/field_study.py export data/private/study-1          the study kept in the app, as a folder
    python scripts/field_study.py score data/private/study-1           score a folder; writes report.md beside it
    python scripts/field_study.py rear-photos data/private/truck-pair --pair first.jpg first.json --pair second.jpg second.json

``rear-photos`` makes a folder from two or more photos of the same stack whose rings were checked in the app. The
first one is what the logs are known by, the others are looked up. Logs of other trucks can be added with ``--others``:
half of them are enrolled too, the rest must come out as unknown.

Field photos and reports hold customers' data. Keep them in ``data/``, which is not in git.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.schemas import load_settings  # noqa: E402
from src.yard.errors import YardError  # noqa: E402


def _say(text: str) -> None:
    print(text, flush=True)


def _marks(path: Path) -> list[tuple[float, float, float]]:
    """The checked rings of the logs in the stack: middle and width."""
    saved = json.loads(path.read_text(encoding="utf-8"))
    return [(mark["x"], mark["y"], mark["diameter_px"]) for mark in saved["marks"] if mark.get("diameter_px") and mark.get("location", "stack") == "stack"]


def rear_photos(folder: Path, pairs: list[tuple[Path, Path]], others: list[tuple[Path, Path]]) -> dict[str, int]:
    """Make a folder to score from checked photos of one stack. Which log is which follows from where it lies in the stack."""
    from src.photo_match import match_logs
    from src.rear_audit import load_image_bgr
    from src.yard.measure import camera_of
    from src.yard.study import LOG_COLUMNS, PHOTO_COLUMNS, TRUCK_COLUMNS, write_table

    if len(pairs) < 2:
        raise YardError("Give at least two photos of the same stack.")
    if folder.exists() and any(folder.iterdir()):
        raise YardError(f"{folder} is not empty. Choose a new folder.")
    (folder / "photos").mkdir(parents=True, exist_ok=True)
    rows: list[list[object]] = []

    def add(photo: Path, number: int, log: str, role: str, ring: tuple[float, float, float]) -> None:
        name = f"photos/{number:02d}{photo.suffix.lower()}"
        if not (folder / name).is_file():
            shutil.copy2(photo, folder / name)
        x, y, d = (round(float(v), 1) for v in ring)
        rows.append([name, log, "A", role, x, y, d, "truck", None, None, None, None, f"photo {number}", camera_of(photo).lens, camera_of(photo).taken_at, None, None])

    first_photo, first = pairs[0][0], _marks(pairs[0][1])
    image = load_image_bgr(first_photo)
    for place, ring in enumerate(first):
        add(first_photo, 0, f"stack-{place + 1:03d}", "reference", ring)
    for number, (photo, marks) in enumerate(pairs[1:], start=1):
        later = _marks(marks)
        match = match_logs(first, later, image, load_image_bgr(photo))
        _say(f"{photo.name}: {match.matched} of {len(later)} logs found again in the first photo{'' if match.confident else ' (not reliable, left out)'}")
        if match.confident:
            for a, b in match.pairs:
                add(photo, number, f"stack-{a + 1:03d}", "query", later[b])
    for number, (photo, marks) in enumerate(others, start=len(pairs)):
        for place, ring in enumerate(_marks(marks)):
            add(photo, number, f"other-{number}-{place + 1:03d}", "reference" if place % 2 else "query", ring)
    write_table(folder / "photos.csv", PHOTO_COLUMNS, rows)
    write_table(folder / "logs.csv", LOG_COLUMNS, [])
    write_table(folder / "trucks.csv", TRUCK_COLUMNS, [])
    return {"photos": len(rows), "logs": len({row[1] for row in rows})}


def export(folder: Path) -> dict[str, int]:
    from src.storage import open_records
    from src.yard.app import Yard
    from src.yard.study import Study

    config = load_settings(PROJECT_ROOT / "config" / "settings.yaml")
    yard = Yard(config, open_records(config.database), lambda: None, PROJECT_ROOT)
    return Study(yard.inventory).export(folder)


def score(folder: Path, out: Path, parts: list[str]) -> None:
    from src.detector import TimberDetector
    from src.yard.evaluation import evaluate

    config = load_settings(PROJECT_ROOT / "config" / "settings.yaml")
    model: list[TimberDetector] = []

    def detector() -> TimberDetector:
        if not model:
            _say("Loading the models")
            model.append(TimberDetector(config))
        return model[0]

    evaluate(folder, config, detector, out, parts=parts, root=PROJECT_ROOT, say=_say)
    _say(f"Written: {out / 'report.md'}")


def main(arguments: list[str] | None = None) -> int:
    from src.yard.evaluation import PARTS

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("export", help="write the study kept in the app into a folder")
    one.add_argument("folder", type=Path)
    two = commands.add_parser("score", help="score a folder and write a report")
    two.add_argument("folder", type=Path)
    two.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    two.add_argument("--out", type=Path, help="where the report goes (default: a folder 'report' in it)")
    three = commands.add_parser("rear-photos", help="make a folder from checked photos of one stack")
    three.add_argument("folder", type=Path)
    three.add_argument("--pair", nargs=2, type=Path, action="append", required=True, metavar=("PHOTO", "MARKS"))
    three.add_argument("--others", nargs=2, type=Path, action="append", default=[], metavar=("PHOTO", "MARKS"))
    args = parser.parse_args(arguments)
    try:
        if args.command == "export":
            _say(str(export(args.folder)))
        elif args.command == "score":
            score(args.folder, args.out or args.folder / "report", args.parts)
        else:
            _say(str(rear_photos(args.folder, [tuple(p) for p in args.pair], [tuple(p) for p in args.others])))
    except YardError as exc:
        print(exc.message, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
