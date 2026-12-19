"""Split the video-counter dataset by recording, so a validation score is not flattering.

Frames of one clip are near-identical, and clips filmed within a couple of minutes of each other
show the same scene (same truck, same pile, same light). A split that puts one such frame in
training and its neighbour in validation measures memory, not skill. This script

* audits the split the dataset already has and says where recordings leak across it, and
* builds cross-validation folds in which a whole *recording group* (clips whose start times are
  within ``--window-sec`` of each other, the rule ``prepare_dataset.py`` already uses) is held
  out, so each fold's model can be scored on scenes it has never seen.

    python scripts/split_video_dataset.py --audit
    python scripts/split_video_dataset.py                       # one fold per recording group
    python scripts/split_video_dataset.py --holdout 131838 --holdout 132807,132832

Each fold is written under ``--out-dir`` (``data/video_folds/fold_1`` ...) with its own
``data.yaml``, and the training and scoring commands for it are printed. Train every fold with
its own ``--output``: the default ``models/best.pt`` is the shipped video counter.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _path in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi"}
DEFAULT_WINDOW_SEC = 120.0
MANIFEST_NAME = "folds.json"
# Frame names carry the time of day only, so clips are placed on one made-up day when the raw
# clips (which carry the date) are not there to say otherwise.
PLACEHOLDER_DATE = "20000101"
_KEY_PATTERN = re.compile(r"(?<!\d)(\d{6})(?!\d)")


def clip_key(name: str) -> str:
    """The six-digit time of day (``HHMMSS``) that names a recording.

    ``131838_074.jpg``, ``20261212_131838.mp4`` and ``131838`` all give ``131838``.
    """
    match = _KEY_PATTERN.search(Path(str(name)).name)
    if not match:
        raise ValueError(f"No six-digit HHMMSS clip time in {name!r}.")
    return match.group(1)


@dataclass(frozen=True)
class Frame:
    """One labeled frame of the source dataset."""

    stem: str
    clip: str
    split: str  # "train" or "val" in the source dataset
    image: Path
    label: Optional[Path]


@dataclass
class Fold:
    """One cross-validation fold: which clips to train on and which to hold out."""

    name: str
    val_clips: list[str]
    train_clips: list[str]
    notes: list[str]


def read_source(dataset: Path) -> tuple[list[Frame], dict]:
    """Every frame of ``dataset`` (train and val together) and its class names."""
    yaml_path = dataset / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"{yaml_path} not found.")
    payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    names = payload.get("names") or {}
    frames: list[Frame] = []
    for split in ("train", "val"):
        image_dir = dataset / "images" / split
        if not image_dir.is_dir():
            continue
        for image in sorted(image_dir.iterdir()):
            if not image.is_file() or image.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            label = dataset / "labels" / split / f"{image.stem}.txt"
            frames.append(
                Frame(
                    stem=image.stem,
                    clip=clip_key(image.stem),
                    split=split,
                    image=image,
                    label=label if label.exists() else None,
                )
            )
    if not frames:
        raise ValueError(f"No images found under {dataset / 'images'}.")
    return frames, dict(names)


def label_instances(label: Optional[Path]) -> dict[int, int]:
    """Outlines per class id in one YOLO label file."""
    counts: dict[int, int] = {}
    if label is None:
        return counts
    for line in label.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts:
            counts[int(parts[0])] = counts.get(int(parts[0]), 0) + 1
    return counts


def raw_clip_keys(raw_dir: Optional[Path]) -> list[str]:
    """Clip times of the raw videos, including clips that have no labeled frames."""
    if raw_dir is None or not raw_dir.is_dir():
        return []
    keys = set()
    for path in raw_dir.iterdir():
        if path.suffix.lower() in VIDEO_EXTENSIONS and re.fullmatch(r"\d{8}_\d{6}", path.stem):
            keys.add(clip_key(path.stem))
    return sorted(keys)


def clip_start_stems(clips: Sequence[str], raw_dir: Optional[Path]) -> tuple[dict[str, str], str]:
    """A ``YYYYMMDD_HHMMSS`` stem per clip, from the raw videos when they all say so."""
    found: dict[str, str] = {}
    ambiguous: set[str] = set()
    if raw_dir is not None and raw_dir.is_dir():
        for path in raw_dir.iterdir():
            if path.suffix.lower() not in VIDEO_EXTENSIONS:
                continue
            match = re.fullmatch(r"(\d{8})_(\d{6})", path.stem)
            if not match:
                continue
            if match.group(2) in found and found[match.group(2)] != path.stem:
                ambiguous.add(match.group(2))
            found[match.group(2)] = path.stem
    if all(c in found and c not in ambiguous for c in clips):
        return {c: found[c] for c in clips}, "recording dates read from the raw clips"
    return (
        {c: f"{PLACEHOLDER_DATE}_{c}" for c in clips},
        "frame names carry only the time of day, so all clips are taken to be from one day",
    )


def group_clips(
    clips: Sequence[str], raw_dir: Optional[Path], window_sec: float
) -> tuple[list[list[str]], str]:
    """Recording groups in time order: clips that start within ``window_sec`` of the previous one."""
    from prepare_dataset import group_items_by_burst_window  # heavy import, only when grouping

    stems, note = clip_start_stems(clips, raw_dir)
    by_stem = {stem: clip for clip, stem in stems.items()}
    groups = group_items_by_burst_window([("clip", stems[c]) for c in clips], window_sec)
    return [[by_stem[stem] for _, stem in group] for group in groups], note


def orientation(frames: Sequence[Frame], clip: str) -> str:
    """``portrait`` or ``landscape`` from the first frame of a clip."""
    from PIL import Image

    image = next(f.image for f in frames if f.clip == clip)
    with Image.open(image) as handle:
        width, height = handle.size
    return "portrait" if height > width else "landscape"


def audit_source_split(frames: Sequence[Frame], groups: Sequence[Sequence[str]], window_sec: float) -> list[str]:
    """Where recordings of the same scene sit on both sides of the dataset's own split."""
    problems: list[str] = []
    for group in groups:
        sides = {f.split for f in frames if f.clip in group}
        if len(sides) < 2:
            continue
        parts = []
        for clip in group:
            train = sum(1 for f in frames if f.clip == clip and f.split == "train")
            val = sum(1 for f in frames if f.clip == clip and f.split == "val")
            if train or val:  # a clip with no labeled frames is on neither side
                parts.append(f"{clip}: {train} train / {val} val")
        what = "one recording" if len(group) == 1 else f"recordings made within {window_sec:.0f} s of each other"
        problems.append(f"{what} on both sides of the split ({'; '.join(parts)})")
    return problems


def plan_folds(
    groups: Sequence[Sequence[str]], holdouts: Optional[Sequence[Sequence[str]]] = None
) -> list[Fold]:
    """Leave-one-group-out folds, or one fold per ``--holdout`` request (widened to whole groups)."""
    known = {clip for group in groups for clip in group}
    requests: list[list[str]]
    if holdouts:
        requests = [list(h) for h in holdouts]
    else:
        if len(groups) < 2:
            raise ValueError("Need frames from at least two recording groups to hold one out.")
        requests = [list(group) for group in groups]

    folds: list[Fold] = []
    for number, request in enumerate(requests, start=1):
        unknown = sorted(set(request) - known)
        if unknown:
            raise ValueError(f"Not in the dataset: {', '.join(unknown)} (it has {', '.join(sorted(known))}).")
        val: list[str] = []
        notes: list[str] = []
        for group in groups:
            if set(group) & set(request):
                val.extend(group)
                extra = sorted(set(group) - set(request))
                if extra:
                    notes.append(
                        f"{', '.join(extra)} held out too: recorded within the window of {', '.join(sorted(set(group) & set(request)))}"
                    )
        train = [clip for group in groups for clip in group if clip not in val]
        if not train:
            raise ValueError(f"Holding out {', '.join(val)} leaves nothing to train on.")
        folds.append(Fold(name=f"fold_{number}", val_clips=sorted(val), train_clips=sorted(train), notes=notes))
    return folds


def _count_instances(frames: Sequence[Frame]) -> dict[int, int]:
    total: dict[int, int] = {}
    for frame in frames:
        for class_id, number in label_instances(frame.label).items():
            total[class_id] = total.get(class_id, 0) + number
    return total


def write_fold(fold: Fold, frames: Sequence[Frame], names: dict, out_dir: Path) -> dict:
    """Copy a fold's frames and labels under ``out_dir/<fold>`` and write its ``data.yaml``."""
    root = out_dir / fold.name
    chosen = {"train": [f for f in frames if f.clip in fold.train_clips], "val": [f for f in frames if f.clip in fold.val_clips]}
    for split, items in chosen.items():
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for frame in items:
            shutil.copy2(frame.image, root / "images" / split / frame.image.name)
            target = root / "labels" / split / f"{frame.stem}.txt"
            if frame.label is not None:
                shutil.copy2(frame.label, target)
            else:
                target.write_text("", encoding="utf-8")  # a frame with nothing to find
    (root / "data.yaml").write_text(
        yaml.safe_dump({"train": "images/train", "val": "images/val", "names": names}, sort_keys=False),
        encoding="utf-8",
    )
    with_frames = {f.clip for f in frames}
    return {
        "name": fold.name,
        "val_clips": [c for c in fold.val_clips if c in with_frames],
        "train_clips": [c for c in fold.train_clips if c in with_frames],
        # Every held-out clip, also those with no labeled frames: these are what the fold is scored on.
        "score_clips": fold.val_clips,
        "train_frames": len(chosen["train"]),
        "val_frames": len(chosen["val"]),
        "train_instances": {names.get(k, str(k)): v for k, v in sorted(_count_instances(chosen["train"]).items())},
        "val_instances": {names.get(k, str(k)): v for k, v in sorted(_count_instances(chosen["val"]).items())},
        "notes": fold.notes,
    }


def _clear_previous(out_dir: Path) -> None:
    """Remove folds this script made earlier (only when its manifest is there)."""
    if not out_dir.exists():
        return
    if not (out_dir / MANIFEST_NAME).exists():
        raise FileExistsError(f"{out_dir} exists and was not made by this script; choose another --out-dir.")
    shutil.rmtree(out_dir)


def build_report(
    frames: Sequence[Frame], names: dict, groups: Sequence[Sequence[str]], grouping_note: str, window_sec: float
) -> list[str]:
    """The text printed before any fold is built: what the dataset holds and where it leaks."""
    lines = [f"{len(frames)} frames from {len({f.clip for f in frames})} clips; grouping: {grouping_note}.", ""]
    lines.append("Recording groups (clips filmed within the window of each other show the same scene):")
    for number, group in enumerate(groups, start=1):
        for clip in group:
            mine = [f for f in frames if f.clip == clip]
            if not mine:
                lines.append(f"  group {number}  {clip}  no labeled frames (scored with its group, never trained on)")
                continue
            instances = _count_instances(mine)
            shown = ", ".join(f"{names.get(k, k)} {v}" for k, v in sorted(instances.items())) or "no outlines"
            lines.append(
                f"  group {number}  {clip}  {orientation(frames, clip):9s} {len(mine):3d} frames "
                f"(source split: {sum(1 for f in mine if f.split == 'train')} train / "
                f"{sum(1 for f in mine if f.split == 'val')} val)  {shown}"
            )
    problems = audit_source_split(frames, groups, window_sec)
    lines.append("")
    if problems:
        lines.append("The dataset's own train/val split leaks:")
        lines.extend(f"  - {p}" for p in problems)
        lines.append(
            "  Its validation score is therefore flattering. Judge a model on a fold that holds out a whole group."
        )
    else:
        lines.append("The dataset's own train/val split keeps every recording group on one side.")
    return lines


def next_steps(manifest: dict, truth: str, raw_dir: str) -> list[str]:
    lines = [
        "",
        "Next steps (each fold is a full training run; do not drop --output, its default overwrites models/best.pt):",
    ]
    for fold in manifest["folds"]:
        name = fold["name"]
        lines.append(f"  {name}: train on {', '.join(fold['train_clips'])}, hold out {', '.join(fold['val_clips'])}")
        lines.append(
            f"    python scripts/train_yolo_seg.py --data data/video_folds/{name}/data.yaml --model yolo11n-seg.pt "
            f"--epochs 80 --imgsz 800 --batch 4 --device cpu --workers 0 --patience 25 --name {name} "
            f"--output models/folds/{name}.pt"
        )
        lines.append(
            f"    python scripts/score_video_counts.py --truth {truth} --weights models/folds/{name}.pt "
            f"--clips {' '.join(fold['score_clips'])} --label {name}"
        )
    lines.append(
        "  When every fold is scored: python scripts/score_video_counts.py --combine "
        + " ".join(f["name"] for f in manifest["folds"])
    )
    return lines


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split the video-counter dataset by recording group.")
    parser.add_argument("--dataset", default="data/video_dataset", help="Source dataset (images/, labels/, data.yaml).")
    parser.add_argument("--out-dir", default="data/video_folds", help="Where the folds are written.")
    parser.add_argument("--raw-dir", default="data/raw", help="Raw clips, to read recording dates from.")
    parser.add_argument(
        "--window-sec",
        type=float,
        default=DEFAULT_WINDOW_SEC,
        help="Clips starting within this many seconds of the previous one are the same scene (default: 120; 0 = every clip alone).",
    )
    parser.add_argument(
        "--holdout",
        action="append",
        default=None,
        metavar="CLIPS",
        help="Clip times to hold out in one fold, comma-separated (repeat for more folds). Widened to whole groups.",
    )
    parser.add_argument("--audit", action="store_true", help="Only report where the existing split leaks; build nothing.")
    parser.add_argument("--force", action="store_true", help="Replace folds this script built earlier.")
    parser.add_argument("--truth", default="data/video_truth.csv", help="Truth sheet named in the printed scoring commands.")
    args = parser.parse_args(argv)
    if args.window_sec < 0:
        parser.error("--window-sec cannot be negative.")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    dataset = Path(args.dataset)
    out_dir = Path(args.out_dir)
    raw_dir = Path(args.raw_dir)
    try:
        frames, names = read_source(dataset)
        # Clips with no labeled frames still belong to a recording group (and are scored with it).
        clips = sorted({f.clip for f in frames} | set(raw_clip_keys(raw_dir)))
        groups, grouping_note = group_clips(clips, raw_dir, args.window_sec)
        print("\n".join(build_report(frames, names, groups, grouping_note, args.window_sec)))
        if args.audit:
            return 0

        holdouts = None
        if args.holdout:
            holdouts = [[clip_key(item) for item in spec.split(",") if item.strip()] for spec in args.holdout]
        folds = plan_folds(groups, holdouts)
        if out_dir.exists():
            if not args.force:
                raise FileExistsError(f"{out_dir} already exists; use --force to rebuild it.")
            _clear_previous(out_dir)
        out_dir.mkdir(parents=True)
        results = [write_fold(fold, frames, names, out_dir) for fold in folds]
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"Cannot split: {exc}", file=sys.stderr)
        return 1

    manifest = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": str(dataset),
        "window_sec": args.window_sec,
        "grouping": grouping_note,
        "groups": [list(g) for g in groups],
        "folds": results,
    }
    (out_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\nFolds written to", out_dir)
    for fold in results:
        print(
            f"  {fold['name']}: train {fold['train_frames']} frames ({', '.join(fold['train_clips'])}) | "
            f"hold out {fold['val_frames']} frames ({', '.join(fold['val_clips'])})"
        )
        print(f"      outlines in training {fold['train_instances']}, held out {fold['val_instances']}")
        unlabeled = [c for c in fold["score_clips"] if c not in fold["val_clips"]]
        if unlabeled:
            print(f"      also scored, with no labeled frames: {', '.join(unlabeled)}")
        for note in fold["notes"]:
            print(f"      note: {note}")
        classes = set(fold["train_instances"]) | set(names.values())
        missing = sorted(c for c in classes if not fold["val_instances"].get(c))
        if missing:
            print(f"      warning: nothing to score for {', '.join(missing)} in the held-out frames")
    for fold in results:
        held = {orientation(frames, c) for c in fold["val_clips"]}
        seen = {orientation(frames, c) for c in fold["train_clips"]}
        if held and not (held & seen):
            print(
                f"      warning: {fold['name']} holds out only {', '.join(sorted(held))} clips and trains on "
                f"{', '.join(sorted(seen))} only, so it also tests a different camera orientation"
            )
    print("\n".join(next_steps(manifest, args.truth, args.raw_dir)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
