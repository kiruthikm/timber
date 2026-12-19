"""Score the bay camera's counts against a hand-counted truth sheet.

Someone watches each clip and writes down every lift of the grapple that puts logs on the truck:
how many logs it let go of and, optionally, when. This script runs the video counter on those
clips (or reads the reports of an earlier run) and prints how far off it is, per clip and per
lift, and where the error comes from: wrong counts inside real lifts, lifts the camera invented,
or lifts it missed.

Truth sheet (``--truth``), one row per lift::

    clip,lift,logs,at_sec,note
    20261212_131838,1,6,12.5,
    20261212_131838,2,5,24.0,grapple dropped one log back on the pile - not counted
    20261212_132807,,0,,nothing is loaded in this clip

* ``clip``   - the clip's name or its time of day (``131838``).
* ``lift``   - 1, 2, 3 ... in the order they happen. Leave it empty for a row about the whole
               clip: ``logs`` is then the clip's total (use 0 for a clip with no loading). A total
               row next to lift rows must equal their sum.
* ``logs``   - logs the grapple let go of onto the truck in that lift.
* ``at_sec`` - seconds from the start of the clip (as a video player shows it) at which the
               grapple lets go. Optional, but give it for every lift of a clip or none: with it
               each lift is matched with the camera's, without it only the clip total is scored.

Examples::

    python scripts/score_video_counts.py --template data/video_truth.csv
    python scripts/score_video_counts.py --truth data/video_truth.csv
    python scripts/score_video_counts.py --truth data/video_truth.csv --weights models/folds/fold_1.pt \\
        --clips 131838 131916 --label fold_1
    python scripts/score_video_counts.py --combine fold_1 fold_2 fold_3

The shipped ``models/best.pt`` was trained on frames of the clips it is scored on, so its numbers
are a ceiling. For an honest number score each fold's model on the clips it did not train on
(``scripts/split_video_dataset.py``) and ``--combine`` the folds.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import statistics
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _path in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from split_video_dataset import VIDEO_EXTENSIONS, clip_key  # noqa: E402  (a sibling script)

COLUMNS = ["clip", "lift", "logs", "at_sec", "note"]
DEFAULT_TOLERANCE_SEC = 6.0
DEFAULT_OUT_ROOT = "data/outputs/video_scores"
SCORE_FILE = "score.json"


# --------------------------------------------------------------------------------------------
# The truth sheet
# --------------------------------------------------------------------------------------------
@dataclass
class LiftTruth:
    """One lift of the grapple, as counted by a person."""

    index: int
    logs: int
    at_sec: Optional[float] = None


@dataclass
class ClipTruth:
    """What a person counted in one clip."""

    clip: str
    name: str
    lifts: list[LiftTruth] = field(default_factory=list)
    total_logs: Optional[int] = None
    note: str = ""

    @property
    def true_total(self) -> Optional[int]:
        return sum(lift.logs for lift in self.lifts) if self.lifts else self.total_logs

    @property
    def true_lifts(self) -> Optional[int]:
        if self.lifts:
            return len(self.lifts)
        return 0 if self.total_logs == 0 else None

    @property
    def lift_level(self) -> bool:
        """True when each lift can be matched with the camera's (timed lifts, or none at all)."""
        if self.lifts:
            return all(lift.at_sec is not None for lift in self.lifts)
        return self.total_logs == 0


@dataclass
class Truth:
    """A whole truth sheet."""

    clips: dict[str, ClipTruth] = field(default_factory=dict)
    pending: list[str] = field(default_factory=list)  # clips listed but not counted yet


def read_truth_csv(path: Path) -> Truth:
    """Read and check a truth sheet; the error names the line that is wrong."""
    truth = Truth()
    pending: set[str] = set()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = {"clip", "lift", "logs"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} needs the columns clip, lift, logs (missing {sorted(missing)}).")
        for number, raw in enumerate(reader, start=2):
            row = {key: (value or "").strip() for key, value in raw.items() if key}
            if not any(row.values()):
                continue
            where = f"{path} line {number}"
            if not row.get("clip"):
                raise ValueError(f"{where}: clip is empty.")
            try:
                key = clip_key(row["clip"])
            except ValueError as exc:
                raise ValueError(f"{where}: {exc}") from exc
            try:
                lift = int(row["lift"]) if row.get("lift") else None
                logs = int(row["logs"]) if row.get("logs") else None
                at_sec = float(row["at_sec"]) if row.get("at_sec") else None
            except ValueError as exc:
                raise ValueError(f"{where}: {exc}") from exc

            if lift is None and logs is None:
                if at_sec is not None:
                    raise ValueError(f"{where}: at_sec needs a lift number and its logs.")
                pending.add(key)  # a clip nobody has counted yet
                continue
            clip = truth.clips.setdefault(key, ClipTruth(clip=key, name=row["clip"]))
            if row.get("note"):
                clip.note = (clip.note + "; " if clip.note else "") + row["note"]
            if logs is None or logs < 0:
                raise ValueError(f"{where}: logs must be a number, not negative.")
            if at_sec is not None and at_sec < 0:
                raise ValueError(f"{where}: at_sec cannot be negative.")
            if lift is None:
                if at_sec is not None:
                    raise ValueError(f"{where}: a clip-total row has no time (leave at_sec empty).")
                if clip.total_logs is not None:
                    raise ValueError(f"{where}: clip {key} has two total rows.")
                clip.total_logs = logs
            else:
                if lift < 1:
                    raise ValueError(f"{where}: lift numbers start at 1.")
                if logs < 1:
                    raise ValueError(f"{where}: a lift lets go of at least one log (write the clip total as 0 instead).")
                if any(existing.index == lift for existing in clip.lifts):
                    raise ValueError(f"{where}: lift {lift} of clip {key} is listed twice.")
                clip.lifts.append(LiftTruth(index=lift, logs=logs, at_sec=at_sec))

    for key, clip in truth.clips.items():
        clip.lifts.sort(key=lambda lift: lift.index)
        timed = [lift.at_sec is not None for lift in clip.lifts]
        if any(timed) and not all(timed):
            raise ValueError(f"Clip {key}: give at_sec for every lift or for none.")
        times = [lift.at_sec for lift in clip.lifts if lift.at_sec is not None]
        if times != sorted(times):
            raise ValueError(f"Clip {key}: at_sec must increase with the lift number.")
        if clip.lifts and clip.total_logs is not None and clip.total_logs != sum(l.logs for l in clip.lifts):
            raise ValueError(
                f"Clip {key}: the lifts add up to {sum(l.logs for l in clip.lifts)} logs "
                f"but the total row says {clip.total_logs}."
            )
    truth.pending = sorted(pending - set(truth.clips))
    return truth


def probe_clip(path: Path) -> tuple[float, int, int]:
    """Duration in seconds and upright width and height of a video."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
        frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        ok, frame = cap.read()
        height, width = (frame.shape[:2]) if ok and frame is not None else (
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
        )
        return frames / fps, int(width), int(height)
    finally:
        cap.release()


def list_videos(raw_dir: Path) -> list[Path]:
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw clip folder not found: {raw_dir}")
    return sorted(p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)


def template_text(raw_dir: Path) -> str:
    """A truth sheet with one empty row per clip, ready to be filled in."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    for video in list_videos(raw_dir):
        try:
            seconds, width, height = probe_clip(video)
            shape = "portrait" if height > width else "landscape"
            note = f"{seconds:.0f} s, {shape} {width}x{height}: replace this row with one row per lift"
        except Exception:  # an unreadable clip is still listed
            note = "could not read this clip: replace this row with one row per lift"
        writer.writerow([video.stem, "", "", "", note])
    return out.getvalue()


# --------------------------------------------------------------------------------------------
# What the camera counted
# --------------------------------------------------------------------------------------------
@dataclass
class CountedLift:
    at_sec: float
    logs: int


@dataclass
class CountedClip:
    total: int
    lifts: list[CountedLift]
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    pan_paused_frames: int = 0
    detector_mode: Optional[str] = None


def counted_from_report(report: dict[str, Any]) -> CountedClip:
    """The camera's lifts: its logs grouped by the moment they were counted."""
    groups: dict[float, int] = {}
    for log in report.get("logs") or []:
        moment = round(float(log["drop_timestamp"]), 3)
        groups[moment] = groups.get(moment, 0) + 1
    meta = report.get("metadata") or {}
    return CountedClip(
        total=int(report.get("total_count", sum(groups.values()))),
        lifts=[CountedLift(at_sec=moment, logs=number) for moment, number in sorted(groups.items())],
        fallback_used=bool(meta.get("fallback_used")),
        fallback_reason=meta.get("fallback_reason"),
        pan_paused_frames=int(meta.get("pan_paused_frames") or 0),
        detector_mode=meta.get("detector_mode"),
    )


# --------------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------------
def match_in_time(true_times: Sequence[float], counted_times: Sequence[float], tolerance: float) -> list[tuple[int, int]]:
    """Pair true and counted lifts one to one when they are within ``tolerance`` seconds.

    Both lists are in time order. Walking them together and pairing the earliest candidates gives
    the largest possible number of pairs. Returns ``(true index, counted index)`` pairs.
    """
    pairs: list[tuple[int, int]] = []
    i = j = 0
    while i < len(true_times) and j < len(counted_times):
        gap = counted_times[j] - true_times[i]
        if abs(gap) <= tolerance:
            pairs.append((i, j))
            i += 1
            j += 1
        elif gap < 0:  # counted before this true lift, and too early to belong to it
            j += 1
        else:
            i += 1
    return pairs


def score_clip(truth: ClipTruth, counted: CountedClip, tolerance_sec: float) -> dict[str, Any]:
    """How one clip's camera count compares with the hand count (a plain dict, ready for JSON)."""
    true_total = truth.true_total
    if true_total is None:
        raise ValueError(f"Clip {truth.clip} has no counts in the truth sheet.")
    row: dict[str, Any] = {
        "clip": truth.clip,
        "name": truth.name,
        "true_total": true_total,
        "counted_total": counted.total,
        "difference": counted.total - true_total,
        "true_lifts": truth.true_lifts,
        "counted_lifts": len(counted.lifts),
        "lift_level": truth.lift_level,
        "matched": [],
        "missed": [],
        "false_lifts": [],
        "from_log_counts": None,
        "from_missed_lifts": None,
        "from_false_lifts": None,
        "flags": [],
        "note": truth.note,
    }
    if counted.fallback_used:
        row["flags"].append(f"fallback count ({counted.fallback_reason or 'no completed lift'})")
    if counted.pan_paused_frames:
        row["flags"].append(f"camera panned ({counted.pan_paused_frames} frames paused)")
    if not truth.lift_level:
        row["flags"].append("no times in the sheet: total only")
        return row

    pairs = match_in_time(
        [float(lift.at_sec) for lift in truth.lifts if lift.at_sec is not None],
        [lift.at_sec for lift in counted.lifts],
        tolerance_sec,
    )
    matched_true = {i for i, _ in pairs}
    matched_counted = {j for _, j in pairs}
    row["matched"] = [
        {
            "lift": truth.lifts[i].index,
            "true_logs": truth.lifts[i].logs,
            "counted_logs": counted.lifts[j].logs,
            "true_at": truth.lifts[i].at_sec,
            "counted_at": counted.lifts[j].at_sec,
        }
        for i, j in pairs
    ]
    row["missed"] = [
        {"lift": lift.index, "true_logs": lift.logs, "true_at": lift.at_sec}
        for k, lift in enumerate(truth.lifts)
        if k not in matched_true
    ]
    row["false_lifts"] = [
        {"counted_at": lift.at_sec, "counted_logs": lift.logs}
        for k, lift in enumerate(counted.lifts)
        if k not in matched_counted
    ]
    row["from_log_counts"] = sum(m["counted_logs"] - m["true_logs"] for m in row["matched"])
    row["from_missed_lifts"] = -sum(m["true_logs"] for m in row["missed"])
    row["from_false_lifts"] = sum(f["counted_logs"] for f in row["false_lifts"])
    return row


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Totals over scored clips."""
    true_total = sum(r["true_total"] for r in rows)
    counted_total = sum(r["counted_total"] for r in rows)
    errors = [abs(r["difference"]) for r in rows]
    timed = [r for r in rows if r["lift_level"]]
    matched = [m for r in timed for m in r["matched"]]
    diffs = [abs(m["counted_logs"] - m["true_logs"]) for m in matched]
    return {
        "clips": len(rows),
        "true_total": true_total,
        "counted_total": counted_total,
        "difference": counted_total - true_total,
        "difference_pct": round(100.0 * (counted_total - true_total) / true_total, 1) if true_total else None,
        "mean_abs_error_logs": round(statistics.fmean(errors), 2) if errors else None,
        "clips_exact": sum(1 for e in errors if e == 0),
        "clips_within_one": sum(1 for e in errors if e <= 1),
        "lift_level_clips": len(timed),
        "true_lifts": sum(r["true_lifts"] for r in timed),
        "counted_lifts": sum(r["counted_lifts"] for r in timed),
        "matched_lifts": len(matched),
        "lifts_exact": sum(1 for d in diffs if d == 0),
        "lifts_within_one": sum(1 for d in diffs if d <= 1),
        "missed_lifts": sum(len(r["missed"]) for r in timed),
        "false_lifts": sum(len(r["false_lifts"]) for r in timed),
        "from_log_counts": sum(r["from_log_counts"] for r in timed),
        "from_missed_lifts": sum(r["from_missed_lifts"] for r in timed),
        "from_false_lifts": sum(r["from_false_lifts"] for r in timed),
    }


def format_report(rows: Sequence[dict[str, Any]], summary: dict[str, Any], tolerance_sec: float) -> list[str]:
    """The printed result: a table, the totals, and the lift-by-lift detail."""
    lines = [f"{'clip':<8} {'true':>5} {'camera':>7} {'diff':>5}   lifts true/camera   notes"]
    for r in rows:
        true_lifts = "?" if r["true_lifts"] is None else str(r["true_lifts"])
        lines.append(
            f"{r['clip']:<8} {r['true_total']:>5} {r['counted_total']:>7} {r['difference']:>+5}   "
            f"{true_lifts + ' / ' + str(r['counted_lifts']):<17}   {'; '.join(r['flags'])}"
        )
    s = summary
    pct = "" if s["difference_pct"] is None else f", {s['difference_pct']:+.1f}%"
    lines += [
        "",
        f"{s['clips']} clip(s): {s['true_total']} logs counted by hand, {s['counted_total']} by the camera "
        f"({s['difference']:+d}{pct}). Mean error {s['mean_abs_error_logs']} logs per clip; "
        f"exact on {s['clips_exact']}, within one log on {s['clips_within_one']}.",
    ]
    if s["lift_level_clips"]:
        lines += [
            f"Lifts in the {s['lift_level_clips']} timed clip(s): {s['true_lifts']} real, {s['counted_lifts']} counted "
            f"(matched within {tolerance_sec:g} s: {s['matched_lifts']}, of which exact {s['lifts_exact']}, "
            f"within one log {s['lifts_within_one']}; missed {s['missed_lifts']}; extra {s['false_lifts']}).",
            f"Where the error comes from: wrong counts inside real lifts {s['from_log_counts']:+d}, "
            f"lifts that were not there {s['from_false_lifts']:+d}, lifts the camera missed {s['from_missed_lifts']:+d}.",
        ]
    untimed = s["clips"] - s["lift_level_clips"]
    if untimed:
        lines.append(f"{untimed} clip(s) have no times in the sheet, so only their totals are scored.")
    for r in rows:
        if not r["lift_level"] or not (r["matched"] or r["missed"] or r["false_lifts"]):
            continue
        lines += ["", f"Clip {r['clip']}, lift by lift:"]
        events = (
            [(m["true_at"], f"  lift {m['lift']}: hand {m['true_logs']}, camera {m['counted_logs']} "
                            f"({m['counted_logs'] - m['true_logs']:+d})  at {m['true_at']:.1f} s / {m['counted_at']:.1f} s")
             for m in r["matched"]]
            + [(m["true_at"], f"  lift {m['lift']}: MISSED - {m['true_logs']} logs at {m['true_at']:.1f} s, "
                              "the camera counted nothing there")
               for m in r["missed"]]
            + [(f["counted_at"], f"  EXTRA lift at {f['counted_at']:.1f} s: the camera counted {f['counted_logs']} "
                                 "logs, none in the sheet")
               for f in r["false_lifts"]]
        )
        lines += [text for _, text in sorted(events, key=lambda e: e[0])]
    return lines


# --------------------------------------------------------------------------------------------
# Running the video counter
# --------------------------------------------------------------------------------------------
def find_video(raw_dir: Path, key: str) -> Path:
    for video in list_videos(raw_dir):
        try:
            if clip_key(video.stem) == key:
                return video
        except ValueError:
            continue
    raise FileNotFoundError(f"No video for clip {key} in {raw_dir}.")


def run_clips(
    config: Any,
    videos: dict[str, Path],
    label: str,
    out_dir: Path,
    roi_profile: str,
    reuse: bool,
) -> dict[str, dict[str, Any]]:
    """Run the video counter on each clip and return the report of each (by clip time)."""
    from run_eval import infer_video_metadata  # sibling script
    from src.detector import TimberDetector
    from src.video_pipeline import VideoLoadingPipeline

    pipeline: Optional[VideoLoadingPipeline] = None
    reports: dict[str, dict[str, Any]] = {}
    for key, video in videos.items():
        session = f"{label}_{video.stem}"
        report_file = out_dir / "reports" / f"{session}_video_report.json"
        if reuse and report_file.exists():
            print(f"[score] {video.name}: using {report_file}")
            reports[key] = json.loads(report_file.read_text(encoding="utf-8"))
            continue
        if pipeline is None:
            pipeline = VideoLoadingPipeline(config=config, detector=TimberDetector(config.for_video()))
        if roi_profile == "auto":
            profile: Optional[str] = str(infer_video_metadata(video)["roi_profile"])
        elif roi_profile == "configured":
            profile = None
        else:
            profile = roi_profile
        print(f"[score] {video.name}: counting (zone: {profile or 'configured'}) ...", flush=True)
        report = pipeline.process_video(
            video_path=video, output_dir=out_dir, session_id=session, roi_profile=profile
        )
        reports[key] = json.loads(report.model_dump_json())
    return reports


def combine(labels: Sequence[str], out_root: Path) -> int:
    rows: list[dict[str, Any]] = []
    tolerance = DEFAULT_TOLERANCE_SEC
    in_sample = []
    for label in labels:
        path = out_root / label / SCORE_FILE
        if not path.exists():
            print(f"No scores for {label!r}: {path} is missing (score that fold first).", file=sys.stderr)
            return 1
        data = json.loads(path.read_text(encoding="utf-8"))
        tolerance = data.get("tolerance_sec", tolerance)
        if data.get("in_sample"):
            in_sample.append(label)
        for row in data["clips"]:
            if any(row["clip"] == seen["clip"] for seen in rows):
                print(f"Clip {row['clip']} is in more than one fold ({label}); a combined score needs each clip once.", file=sys.stderr)
                return 1
            rows.append(row)
    if in_sample:
        print(f"Note: {', '.join(in_sample)} used a model trained on these clips, so those numbers are optimistic.\n")
    print("\n".join(format_report(rows, summarize(rows), tolerance)))
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score the bay camera's counts against a hand-counted truth sheet.")
    parser.add_argument("--template", nargs="?", const="-", metavar="PATH",
                        help="Print an empty truth sheet (one row per raw clip), or write it to PATH.")
    parser.add_argument("--truth", default="data/video_truth.csv", help="The truth sheet (default: data/video_truth.csv).")
    parser.add_argument("--raw-dir", default="data/raw", help="Where the clips are.")
    parser.add_argument("--config", default="config/settings.yaml")
    parser.add_argument("--weights", help="Score this trained model instead of the configured one.")
    parser.add_argument("--clips", nargs="+", help="Only these clips (by time of day, e.g. 131838).")
    parser.add_argument("--roi-profile", default="auto",
                        help="auto (by the clip's shape, for handheld clips), configured (the zone in the settings "
                             "file, for the fixed camera), or a profile name.")
    parser.add_argument("--label", help="Name of this run; its reports and score.json go under --out-root/<label>.")
    parser.add_argument("--tolerance-sec", type=float, default=DEFAULT_TOLERANCE_SEC,
                        help="A counted lift matches a real one this close in time (default: 6).")
    parser.add_argument("--reuse", action="store_true", help="Reuse reports of an earlier run of this label.")
    parser.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    parser.add_argument("--combine", nargs="+", metavar="LABEL", help="Pool the scores of earlier runs (the folds).")
    args = parser.parse_args(argv)
    if args.tolerance_sec <= 0:
        parser.error("--tolerance-sec must be positive.")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    out_root = Path(args.out_root)
    raw_dir = Path(args.raw_dir)
    try:
        if args.template is not None:
            text = template_text(raw_dir)
            if args.template == "-":
                print(text, end="")
                return 0
            target = Path(args.template)
            if target.exists():
                raise FileExistsError(f"{target} already exists; it is not overwritten.")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
            print(f"Wrote {target}. Replace each row with one row per lift (see the top of this script).")
            return 0
        if args.combine:
            return combine(args.combine, out_root)

        from src.schemas import load_settings

        truth = read_truth_csv(Path(args.truth))
        if truth.pending:
            print(f"Not counted yet, so skipped: {', '.join(truth.pending)}")
        wanted = [clip_key(c) for c in args.clips] if args.clips else sorted(truth.clips)
        absent = [c for c in wanted if c not in truth.clips]
        if absent:
            raise ValueError(f"No counts in {args.truth} for: {', '.join(absent)}.")
        if not wanted:
            raise ValueError(f"{args.truth} has no counted clips yet.")

        config = load_settings(args.config)
        shipped = Path(config.model.custom_weights_path).resolve()
        chosen = Path(args.weights) if args.weights else Path(config.model.custom_weights_path)
        if not chosen.exists() and args.reuse is False:
            raise FileNotFoundError(f"Weights not found: {chosen}")
        # The configured model was trained on frames of these clips; a fold model was not.
        in_sample = chosen.resolve() == shipped
        config.model.custom_weights_path = str(chosen)
        config.video.detector_mode = "custom"
        label = args.label or (chosen.stem if args.weights else "current")
        videos = {key: find_video(raw_dir, key) for key in wanted}
        out_dir = out_root / label
        if in_sample:
            print(f"Scoring the configured model ({chosen}). It was trained on frames of these clips, "
                  "so treat its numbers as a ceiling, not an accuracy.\n")

        reports = run_clips(config, videos, label, out_dir, args.roi_profile, args.reuse)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"Cannot score: {exc}", file=sys.stderr)
        return 1

    rows = [score_clip(truth.clips[k], counted_from_report(reports[k]), args.tolerance_sec) for k in wanted]
    summary = summarize(rows)
    print("\n".join(format_report(rows, summary, args.tolerance_sec)))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / SCORE_FILE).write_text(
        json.dumps(
            {
                "label": label,
                "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "weights": args.weights or config.model.custom_weights_path,
                "in_sample": in_sample,
                "truth": str(args.truth),
                "roi_profile": args.roi_profile,
                "tolerance_sec": args.tolerance_sec,
                "clips": rows,
                "summary": summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved {out_dir / SCORE_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
