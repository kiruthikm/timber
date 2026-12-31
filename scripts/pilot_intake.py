"""Put one pilot truck's footage, photos and hand counts into the system in one go.

During the pilot (``docs/pilot_protocol.md``) each truck gets a folder with the video and the
phone photo of every set and a sheet of the hand counts. This script creates the truck load on
the running demo server, sends each set's video and photo to it, and prints how the three counts
of every set compare, plus the checks the pilot is meant to answer: was the reference board
found in each photo, could the photos of the truck be matched with each other, and how did the
bay camera do against the hand count.

Folder layout::

    data/pilot/TN01AB1234_20261220/
        sheet.csv                 set,hand_count,video_file,photo_file,note
        set1_video.mp4            (any names; they are listed in the sheet)
        set1_photo.jpg
        ...

``sheet.csv`` has one row per set. ``hand_count`` is the logs loaded in that set, counted by
hand; ``video_file`` and ``photo_file`` may be empty when that set has none.

The photo counts are *drafts*. Afterwards open the truck from the Consignments list, fix any
wrong marks and **Save checked count** for each set. A ``pilot_truth.csv`` is written next to the
sheet so that ``scripts/study_report.py`` can score the truck against the hand counts.

Example (the server must be running: ``uvicorn src.api:app``)::

    python scripts/pilot_intake.py data/pilot/TN01AB1234_20261220 --name Asha --party SAMPLE --grade K --tape-cft 1210.5
"""

from __future__ import annotations

import argparse
import csv
import getpass
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import httpx

VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png"}
TEMPLATE = (
    "set,hand_count,video_file,photo_file,note\n"
    "1,24,set1_video.mp4,set1_photo.jpg,board held against the top layer\n"
    "2,23,set2_video.mp4,set2_photo.jpg,\n"
)


@dataclass
class SheetRow:
    set: int
    hand_count: Optional[int]
    video_file: Optional[Path]
    photo_file: Optional[Path]
    note: str = ""


def read_sheet(folder: Path) -> list[SheetRow]:
    """Read and check ``sheet.csv``: set numbers, counts and that every listed file exists."""
    path = folder / "sheet.csv"
    rows: list[SheetRow] = []
    seen: set[int] = set()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = {"set", "hand_count", "video_file", "photo_file"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} needs the columns set, hand_count, video_file, photo_file (missing {sorted(missing)}).")
        for number, raw in enumerate(reader, start=2):
            row = {key: (value or "").strip() for key, value in raw.items() if key}
            if not any(row.values()):
                continue
            try:
                index = int(row["set"])
                hand = int(row["hand_count"]) if row["hand_count"] else None
            except ValueError as exc:
                raise ValueError(f"{path} line {number}: {exc}") from exc
            if index < 1:
                raise ValueError(f"{path} line {number}: set numbers start at 1.")
            if index in seen:
                raise ValueError(f"{path} line {number}: set {index} is listed twice.")
            if hand is not None and hand < 0:
                raise ValueError(f"{path} line {number}: hand_count cannot be negative.")
            seen.add(index)
            files: dict[str, Optional[Path]] = {}
            for column, suffixes in (("video_file", VIDEO_SUFFIXES), ("photo_file", PHOTO_SUFFIXES)):
                name = row[column]
                if not name:
                    files[column] = None
                    continue
                target = folder / name
                if target.suffix.lower() not in suffixes:
                    raise ValueError(f"{path} line {number}: {name} is not a {column.split('_')[0]} file ({sorted(suffixes)}).")
                if not target.is_file():
                    raise ValueError(f"{path} line {number}: {name} is not in {folder}.")
                files[column] = target
            rows.append(SheetRow(index, hand, files["video_file"], files["photo_file"], row.get("note", "")))
    if not rows:
        raise ValueError(f"{path} has no sets.")
    return sorted(rows, key=lambda r: r.set)


def _problem(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = None
    return f"HTTP {response.status_code}: {detail or response.text[:200]}"


def _upload(client: httpx.Client, url: str, path: Path, content_type: str) -> httpx.Response:
    with path.open("rb") as handle:
        return client.post(url, files={"file": (path.name, handle, content_type)})


def sign_in(client: httpx.Client, name: str) -> None:
    """Sign in when the server asks for it. The password comes from TIMBER_PASSWORD, or is typed."""
    state = client.get("/session")
    if state.status_code != 200:
        raise RuntimeError(f"Could not ask the server about the login: {_problem(state)}")
    if not state.json()["login"] or state.json()["person"]:
        return
    if not name:
        raise RuntimeError("The server asks for a sign-in. Give the name of an office account with --name.")
    password = os.environ.get("TIMBER_PASSWORD") or getpass.getpass(f"Password of {name}: ")
    answer = client.post("/session", json={"name": name, "password": password})
    if answer.status_code != 200:
        raise RuntimeError(f"Could not sign in: {_problem(answer)}")
    if answer.json()["person"]["role"] != "office":
        raise RuntimeError(f"{name} has a yard account. Counting videos needs an office account.")


def run_intake(
    client: httpx.Client,
    folder: Path,
    plate: str,
    scope: str = "cumulative",
    load_id: Optional[str] = None,
    say=print,
    party: str = "",
    grade: str = "",
) -> dict[str, Any]:
    """Create (or reuse) the load, send every set's files, and return what happened per set."""
    rows = read_sheet(folder)
    if load_id is None:
        created = client.post("/loads", json={"plate": plate, "photo_scope": scope, "party": party, "grade": grade})
        if created.status_code != 200:
            raise RuntimeError(f"Could not start the load: {_problem(created)}")
        load_id = created.json()["load_id"]
        say(f"Started load {load_id}")
    existing = client.get(f"/loads/{load_id}")
    if existing.status_code != 200:
        raise RuntimeError(f"No load {load_id} on the server: {_problem(existing)}")
    have = len(existing.json()["sets"])
    for _ in range(max(r.set for r in rows) - have):
        added = client.post(f"/loads/{load_id}/sets")
        if added.status_code != 200:
            raise RuntimeError(f"Could not add a set: {_problem(added)}")

    problems: dict[int, list[str]] = {}
    for row in rows:
        problems[row.set] = []
        query = f"load_id={load_id}&set_index={row.set}"
        if row.video_file:
            say(f"Set {row.set}: counting the video {row.video_file.name} ...")
            response = _upload(client, f"/analyze/video?{query}", row.video_file, "video/mp4")
            if response.status_code != 200:
                problems[row.set].append(f"video: {_problem(response)}")
            elif (response.json().get("load") or {}).get("attached") is False:
                problems[row.set].append(f"video: {response.json()['load'].get('message', 'the count was not used')}")
        if row.photo_file:
            say(f"Set {row.set}: counting the photo {row.photo_file.name} ...")
            response = _upload(client, f"/analyze/rear-image?{query}", row.photo_file, "image/jpeg")
            if response.status_code != 200:
                problems[row.set].append(f"photo: {_problem(response)}")
            elif not (response.json().get("load") or {}).get("attached"):
                message = (response.json().get("load") or {}).get("message")
                problems[row.set].append(f"photo: {message or 'does not look like a log stack, so it was not used'}")

    final = client.get(f"/loads/{load_id}")
    if final.status_code != 200:
        raise RuntimeError(f"Could not read the load back: {_problem(final)}")
    data = final.json()
    sets = {s["index"]: s for s in data["sets"]}
    results = {r["index"]: r for r in data["report"]["sets"]}
    summary: list[dict[str, Any]] = []
    for row in rows:
        item, result = sets[row.set], results[row.set]
        photo, match = item.get("photo"), item.get("match")
        summary.append(
            {
                "set": row.set,
                "hand": row.hand_count,
                "video": item["video"]["count"] if item.get("video") else None,
                "photo_total": photo["count"] if photo else None,
                "photo_new": result.get("photo_new_count") if photo else None,
                "new_by": result.get("new_by"),
                "scale": photo.get("scale_source") if photo else None,
                "match_confident": match["confident"] if match else None,
                "match_method": match["method"] if match else None,
                "status": result["status"],
                "problems": problems[row.set],
                "note": row.note,
            }
        )
    return {"load_id": load_id, "plate": plate, "load_status": data["report"]["status"], "sets": summary}


def write_truth(folder: Path, outcome: dict[str, Any], tape_cft: Optional[float]) -> Path:
    """``pilot_truth.csv`` in the layout ``scripts/study_report.py`` reads."""
    path = folder / "pilot_truth.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["load_id", "set", "true_logs", "tape_cft", "note"])
        hand = [s for s in outcome["sets"] if s["hand"] is not None]
        for item in hand:
            writer.writerow([outcome["load_id"], item["set"], item["hand"], "", item["note"]])
        if tape_cft is not None:
            total = sum(s["hand"] for s in hand) if len(hand) == len(outcome["sets"]) else ""
            writer.writerow([outcome["load_id"], "", total, tape_cft, "whole load"])
    return path


def pilot_checks(outcome: dict[str, Any], tolerance_logs: int = 1, tolerance_pct: float = 5.0) -> list[str]:
    """The pilot's questions answered from this truck."""
    sets = outcome["sets"]
    photos = [s for s in sets if s["photo_total"] is not None]
    lines: list[str] = []

    board = [s for s in photos if s["scale"] == "reference_board"]
    lines.append(f"Reference board found in {len(board)} of {len(photos)} photos.")
    for s in photos:
        if s["scale"] != "reference_board":
            lines.append(f"  set {s['set']}: no board found (scale: {s['scale'] or 'none'})")

    later = photos[1:]
    if later:
        matched = [s for s in later if s["match_confident"]]
        lines.append(f"Photos matched with the photo before in {len(matched)} of {len(later)} pairs.")
        for s in later:
            if not s["match_confident"]:
                lines.append(f"  set {s['set']}: could not be matched reliably; new logs found by subtracting counts")

    compared = [s for s in sets if s["video"] is not None and s["hand"] is not None]
    if compared:
        close = sum(
            1 for s in compared if abs(s["video"] - s["hand"]) <= max(tolerance_logs, round(tolerance_pct / 100.0 * s["hand"]))
        )
        lines.append(f"Bay camera within tolerance of the hand count in {close} of {len(compared)} sets.")
        for s in compared:
            lines.append(f"  set {s['set']}: camera {s['video']}, hand {s['hand']} ({s['video'] - s['hand']:+d})")
    else:
        lines.append("No set has both a video and a hand count, so the bay camera was not scored.")

    for s in sets:
        for text in s["problems"]:
            lines.append(f"Set {s['set']} problem: {text}")
    return lines


def format_summary(outcome: dict[str, Any]) -> str:
    cell = lambda value: "-" if value is None else str(value)  # noqa: E731
    lines = [
        f"Load {outcome['load_id']} ({outcome['plate']}): {outcome['load_status']}",
        f"{'set':>3s} {'hand':>5s} {'video':>6s} {'photo':>6s} {'new':>4s} {'by':>12s} {'scale':>16s} {'status':>12s}",
    ]
    for s in outcome["sets"]:
        lines.append(
            f"{s['set']:3d} {cell(s['hand']):>5s} {cell(s['video']):>6s} {cell(s['photo_total']):>6s} "
            f"{cell(s['photo_new']):>4s} {cell(s['new_by']):>12s} {cell(s['scale']):>16s} {s['status']:>12s}"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", help="the truck's folder, with sheet.csv in it")
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    parser.add_argument("--name", default="", help="your office account; the password is asked for (or set TIMBER_PASSWORD)")
    parser.add_argument("--plate", help="truck plate (default: the folder name)")
    parser.add_argument("--party", default="", help="whose logs they are; needed to start a load")
    parser.add_argument("--grade", default="", help="the grade of the logs; needed to start a load")
    parser.add_argument("--scope", choices=("cumulative", "set_only"), default="cumulative")
    parser.add_argument("--load-id", help="send into a load that already exists instead of starting one")
    parser.add_argument("--tape-cft", type=float, help="tape-measured cft of the finished load, for pilot_truth.csv")
    parser.add_argument("--template", action="store_true", help="print an example sheet.csv and exit")
    args = parser.parse_args(argv)

    if args.template:
        sys.stdout.write(TEMPLATE)
        return 0
    if not args.folder:
        parser.error("give the truck's folder, or --template to see sheet.csv")
    if not args.load_id and not (args.party.strip() and args.grade.strip()):
        parser.error("give --party and --grade to start a load, or --load-id for one that exists")
    folder = Path(args.folder)
    try:
        read_sheet(folder)
    except (OSError, ValueError) as exc:
        print(f"Cannot read the pilot folder: {exc}")
        return 2
    plate = args.plate or folder.name.split("_")[0] or "PILOT"
    try:
        with httpx.Client(base_url=args.server, timeout=None) as client:
            sign_in(client, args.name)
            outcome = run_intake(client, folder, plate, args.scope, args.load_id, party=args.party, grade=args.grade)
    except (httpx.HTTPError, RuntimeError) as exc:
        print(f"Intake failed: {exc}")
        return 1
    print()
    print(format_summary(outcome))
    print()
    print("\n".join(pilot_checks(outcome)))
    truth = write_truth(folder, outcome, args.tape_cft)
    (folder / "pilot_result.json").write_text(json.dumps(outcome, indent=2), encoding="utf-8")
    print(
        f"\nNext: open {outcome['load_id']} from the Consignments list, fix wrong marks and save the count of each photo."
        f"\nThen score it: python scripts/study_report.py --truth {truth}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
