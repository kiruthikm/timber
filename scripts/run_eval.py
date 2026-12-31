"""Run repeatable end-to-end evaluation across raw videos, rear images, and sweeps.

Outputs consolidated ``eval_summary.json`` and ``eval_summary.md`` under
``<output-dir>/reports/`` (default ``data/outputs/eval/reports/``).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402

from src.detector import TimberDetector  # noqa: E402
from src.rear_audit import RearAuditPipeline, load_image_bgr  # noqa: E402
from src.schemas import AppConfig, load_settings  # noqa: E402
from src.video_pipeline import VideoLoadingPipeline  # noqa: E402

DEFAULT_CONFIG_PATH = "config/settings.yaml"
DEFAULT_OUTPUT_DIR = "data/outputs/eval"
DEFAULT_DATASET_MANIFEST = "data/dataset/dataset_manifest.json"
DEFAULT_SWEEP_CONFS = [0.20, 0.10, 0.05]
SWEEP_ROLES = ("timber", "grapple", "rear_log_end")
DEFAULT_SWEEP_KEYFRAME_RELS = (
    "20261212_131838/frame_000001.jpg",
    "20261212_131838/frame_000031.jpg",
    "20261212_131916/frame_000065.jpg",
    "20261212_132318/frame_000078.jpg",
    "20261212_132807/frame_000001.jpg",
    "20261212_132832/frame_000012.jpg",
    "20261212_132901/frame_000087.jpg",
)
DEFAULT_SWEEP_RAW_NAMES = (
    "20261212_133121.jpg",
    "20261212_133406.jpg",
)


def _resolve_existing_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute() or path.exists():
        return path
    candidate = PROJECT_ROOT / path
    return candidate if candidate.exists() else path


def _resolve_output_dir(path_str: str, default_value: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    if path_str == default_value and Path.cwd() != PROJECT_ROOT and not Path("data").exists():
        return PROJECT_ROOT / path
    return path


def select_roi_profile(
    width: int,
    height: int,
    override: Optional[str] = None,
) -> str:
    """Choose the camera ROI profile from upright dimensions unless overridden."""
    if override:
        return override
    return "landscape_side" if width >= height else "portrait_side"


def infer_video_metadata(
    video_path: Path,
    roi_profile_override: Optional[str] = None,
) -> dict[str, Any]:
    """Inspect upright frame dimensions, FPS, duration, and mapped ROI profile."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for metadata inspection: {video_path}")

    try:
        if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)

        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = raw_fps if math.isfinite(raw_fps) and 0.0 < raw_fps <= 120.0 else 30.0
        frame_count = int(round(float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)))

        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            height, width = int(frame.shape[0]), int(frame.shape[1])
        else:
            width = int(round(float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0.0)))
            height = int(round(float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0.0)))

        duration_sec = round(frame_count / fps, 3) if frame_count > 0 and fps > 0.0 else 0.0
        profile = select_roi_profile(width, height, override=roi_profile_override)
        return {
            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "frame_count": frame_count,
            "duration_sec": duration_sec,
            "roi_profile": profile,
        }
    finally:
        cap.release()


def discover_rear_images(
    raw_dir: Path,
    explicit_images: Optional[list[str]] = None,
) -> list[Path]:
    """Resolve rear-view audit image paths from explicit args or ``20261212_1331*.jpg``."""
    if explicit_images:
        paths = [_resolve_existing_path(p) for p in explicit_images]
        for path in paths:
            if not path.exists():
                raise FileNotFoundError(f"Rear image not found: {path}")
        return paths

    if not raw_dir.exists() or not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw directory not found: {raw_dir}")
    return sorted(raw_dir.glob("20261212_1331*.jpg"), key=lambda p: p.name.lower())


def discover_videos(
    raw_dir: Path,
    video_filters: Optional[list[str]] = None,
) -> list[Path]:
    """Resolve ``.mp4`` videos in ``raw_dir`` optionally filtered by name, stem, or path."""
    if not raw_dir.exists() or not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw directory not found: {raw_dir}")

    all_videos = sorted(
        (p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() == ".mp4"),
        key=lambda p: p.name.lower(),
    )
    if not video_filters:
        return all_videos

    selected: list[Path] = []
    by_name = {p.name.lower(): p for p in all_videos}
    by_stem = {p.stem.lower(): p for p in all_videos}
    for token in video_filters:
        key = token.strip().lower()
        if key in by_name:
            cand = by_name[key]
        elif key in by_stem:
            cand = by_stem[key]
        else:
            cand = _resolve_existing_path(token)
            if not cand.exists():
                raise FileNotFoundError(f"Requested video not found: {token}")
        if cand not in selected:
            selected.append(cand)
    return selected


def discover_sweep_images(
    keyframes_dir: Path,
    raw_dir: Path,
    explicit_images: Optional[list[str]] = None,
) -> list[Path]:
    """Resolve representative keyframes and raw images for confidence sensitivity sweep."""
    if explicit_images:
        paths = [_resolve_existing_path(p) for p in explicit_images]
        for path in paths:
            if not path.exists():
                raise FileNotFoundError(f"Sweep image not found: {path}")
        return paths

    candidates = [keyframes_dir / rel for rel in DEFAULT_SWEEP_KEYFRAME_RELS] + [
        raw_dir / name for name in DEFAULT_SWEEP_RAW_NAMES
    ]
    return [p for p in candidates if p.exists()]


def evaluate_rear_images(
    config: AppConfig,
    detector: TimberDetector,
    image_paths: list[Path],
    output_dir: Path,
) -> list[dict[str, Any]]:
    """Run ``RearAuditPipeline`` on all target rear-view images."""
    pipeline = RearAuditPipeline(config=config, detector=detector)
    results: list[dict[str, Any]] = []
    for img_path in image_paths:
        t0 = time.perf_counter()
        report = pipeline.audit_image(
            image_path=img_path,
            output_dir=output_dir,
            session_id=f"eval_{img_path.stem}",
        )
        elapsed = round(time.perf_counter() - t0, 3)
        results.append(
            {
                "image_name": img_path.name,
                "session_id": report.session_id,
                "source_file": report.source_file,
                "total_count": report.total_count,
                "stack_logs_count": int(report.metadata.get("stack_logs_count", report.total_count)),
                "floor_poles_count": int(report.metadata.get("floor_poles_count", 0)),
                "median_diameter_px": report.median_diameter_px,
                "thin_count": report.thin_count,
                "detection_method": report.metadata.get("detection_method", {}),
                "hybrid_fallback_used": report.metadata.get("hybrid_fallback_used"),
                "annotated_image_path": report.annotated_image_path,
                "report_path": report.report_path,
                "elapsed_sec": elapsed,
            }
        )
        print(
            f"[eval:rear] {img_path.name}: count={report.total_count} "
            f"median={report.median_diameter_px:.1f}px thin={report.thin_count} "
            f"({elapsed:.2f}s)"
        )
    return results


def evaluate_videos(
    config: AppConfig,
    detector: TimberDetector,
    video_paths: list[Path],
    output_dir: Path,
    roi_profile_override: Optional[str] = None,
    max_seconds: Optional[float] = None,
) -> list[dict[str, Any]]:
    """Run ``VideoLoadingPipeline`` across each video with orientation-matched ROI."""
    pipeline = VideoLoadingPipeline(config=config, detector=detector)
    results: list[dict[str, Any]] = []

    for vp in video_paths:
        probe = infer_video_metadata(vp, roi_profile_override=roi_profile_override)
        profile = str(probe["roi_profile"])

        t0 = time.perf_counter()
        report = pipeline.process_video(
            video_path=vp,
            output_dir=output_dir,
            session_id=f"eval_{vp.stem}",
            max_seconds=max_seconds,
            roi_profile=profile,
        )
        elapsed = round(time.perf_counter() - t0, 3)
        meta = report.metadata
        duration_sec = probe["duration_sec"]
        if duration_sec <= 0.0 and meta.get("source_fps"):
            duration_sec = round(
                float(meta.get("total_frames_read", 0)) / float(meta["source_fps"]), 3
            )

        entry = {
            "video_name": vp.name,
            "session_id": report.session_id,
            "source_file": report.source_file,
            "duration_sec": duration_sec,
            "frame_size": meta.get("frame_size", [probe["width"], probe["height"]]),
            "roi_profile": meta.get("roi_profile", profile),
            "counting_mode": meta.get("counting_mode", config.video.counting_mode),
            "count_source": meta.get("count_source", "bed_delta"),
            "sampled_frames": int(meta.get("sampled_frames", 0)),
            "total_frames_read": int(meta.get("total_frames_read", 0)),
            "stopped_by_max_seconds": bool(meta.get("stopped_by_max_seconds", False)),
            "grapple_seen_frames": int(meta.get("grapple_seen_frames", 0)),
            "grapple_roi_frames": int(meta.get("grapple_roi_frames", 0)),
            "pan_paused_frames": int(meta.get("pan_paused_frames", 0)),
            "clear_events_count": int(meta.get("clear_events_count", 0)),
            "state_transitions": meta.get("state_transitions", []),
            "bed_delta_logged": int(meta.get("bed_delta_logged", 0)),
            "grapple_drop_logged": int(meta.get("grapple_drop_logged", 0)),
            "total_count": report.total_count,
            "median_length_m": report.median_length_m,
            "median_diameter_cm": report.median_diameter_cm,
            "smaller_than_batch_count": report.smaller_than_batch_count,
            "snapshot_paths": report.snapshot_paths,
            "report_path": report.report_path,
            "elapsed_sec": elapsed,
        }
        results.append(entry)
        print(
            f"[eval:video] {vp.name} ({profile}): sampled={entry['sampled_frames']} "
            f"grapple_roi={entry['grapple_roi_frames']} clear={entry['clear_events_count']} "
            f"count={entry['total_count']} ({elapsed:.2f}s)"
        )
    return results


def run_confidence_sweep(
    detector: TimberDetector,
    image_paths: list[Path],
    conf_thresholds: list[float],
) -> list[dict[str, Any]]:
    """Evaluate zero-shot role recall and max confidence across threshold values."""
    rows: list[dict[str, Any]] = []
    for img_path in image_paths:
        img_bgr = load_image_bgr(img_path)
        label = f"{img_path.parent.name}/{img_path.name}"
        thresholds_out: list[dict[str, Any]] = []
        for conf_val in conf_thresholds:
            t0 = time.perf_counter()
            det = detector.detect_frame(
                img_bgr,
                target_roles=SWEEP_ROLES,
                conf=float(conf_val),
            )
            elapsed = round(time.perf_counter() - t0, 3)

            role_stats: dict[str, dict[str, Any]] = {}
            for role in SWEEP_ROLES:
                confs = [
                    float(det.confidences[idx])
                    for idx, det_role in enumerate(det.roles)
                    if det_role == role
                ]
                role_stats[role] = {
                    "count": len(confs),
                    "max_conf": round(max(confs), 4) if confs else 0.0,
                }

            thresholds_out.append(
                {
                    "conf": float(conf_val),
                    "total_detections": len(det),
                    "roles": role_stats,
                    "elapsed_sec": elapsed,
                }
            )
        rows.append(
            {
                "image": label,
                "source_file": str(img_path),
                "image_size": [int(img_bgr.shape[1]), int(img_bgr.shape[0])],
                "thresholds": thresholds_out,
            }
        )
        summary_bits = ", ".join(
            f"@{t['conf']:.2f}:T={t['roles']['timber']['count']}/G={t['roles']['grapple']['count']}/R={t['roles']['rear_log_end']['count']}"
            for t in thresholds_out
        )
        print(f"[eval:sweep] {label} -> {summary_bits}")
    return rows


def summarize_dataset_and_keyframes(
    keyframes_dir: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    """Collect per-clip keyframe counts and prepared dataset manifest metrics."""
    per_clip: dict[str, int] = {}
    if keyframes_dir.exists() and keyframes_dir.is_dir():
        for subdir in sorted((p for p in keyframes_dir.iterdir() if p.is_dir()), key=lambda p: p.name.lower()):
            count = sum(
                1 for p in subdir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
            per_clip[subdir.name] = count

    manifest_summary: Optional[dict[str, Any]] = None
    if manifest_path.exists():
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_summary = {
            "manifest_path": str(manifest_path),
            "split_strategy": raw_manifest.get("split_strategy"),
            "grouping": raw_manifest.get("grouping"),
            "burst_window_sec": raw_manifest.get("burst_window_sec"),
            "train_groups": raw_manifest.get("train_groups"),
            "val_groups": raw_manifest.get("val_groups"),
            "counts": raw_manifest.get("counts"),
        }

    return {
        "keyframes_dir": str(keyframes_dir),
        "total_keyframes": sum(per_clip.values()),
        "keyframes_per_clip": per_clip,
        "dataset_manifest": manifest_summary,
    }


def render_eval_markdown(summary: dict[str, Any]) -> str:
    """Format consolidated evaluation metrics as a concise Markdown report."""
    lines: list[str] = [
        "# Timber Loading CV Evaluation Summary",
        "",
        f"- Generated (UTC): `{summary.get('generated_at_utc')}`",
        f"- Model mode: `{summary.get('model_mode')}` | Device: `{summary.get('device')}` | FP16: `{summary.get('fp16')}`",
        "",
    ]

    rear_rows = summary.get("rear_audit", [])
    lines.append("## Rear-View Log Stack Audit")
    if rear_rows:
        lines.extend(
            [
                "| Image | Total | Stack | Floor Poles | Median (px) | Thin | Method (P/H/C/R/O/F) | Elapsed (s) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
            ]
        )
        for row in rear_rows:
            dm = row.get("detection_method", {})
            method_str = (
                f"{dm.get('primary', 0)}/{dm.get('hough', 0)}/"
                f"{dm.get('contour', 0)}/{dm.get('rescue', 0)}/{dm.get('outline', 0)}/{dm.get('floor_pole', 0)}"
            )
            stack_cnt = row.get("stack_logs_count", row["total_count"])
            poles_cnt = row.get("floor_poles_count", 0)
            lines.append(
                f"| {row['image_name']} | {row['total_count']} | {stack_cnt} | {poles_cnt} | "
                f"{row['median_diameter_px']:.2f} | {row['thin_count']} | {method_str} | "
                f"{row['elapsed_sec']:.2f} |"
            )
    else:
        lines.append("_Skipped or no rear images evaluated._")
    lines.append("")

    video_rows = summary.get("video_loading", [])
    lines.append("## Video Loading Pipeline")
    if video_rows:
        lines.extend(
            [
                "| Video | Size | ROI Profile | Dur (s) | Sampled | Grapple ROI | Pan Paused | Clear Events | Source | Count | Elapsed (s) |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
            ]
        )
        for row in video_rows:
            sz = row.get("frame_size", [0, 0])
            lines.append(
                f"| {row['video_name']} | {sz[0]}x{sz[1]} | {row['roi_profile']} | "
                f"{row['duration_sec']:.2f} | {row['sampled_frames']} | {row['grapple_roi_frames']} | "
                f"{row.get('pan_paused_frames', 0)} | {row['clear_events_count']} | "
                f"{row['count_source']} | {row['total_count']} | {row['elapsed_sec']:.2f} |"
            )
    else:
        lines.append("_Skipped or no videos evaluated._")
    lines.append("")

    sweep_rows = summary.get("confidence_sweep", [])
    lines.append("## Zero-Shot Confidence Sensitivity Sweep")
    if sweep_rows:
        lines.extend(
            [
                "| Image | Conf | Timber (max) | Grapple (max) | Rear End (max) | Elapsed (s) |",
                "| --- | ---: | --- | --- | --- | ---: |",
            ]
        )
        for item in sweep_rows:
            for thr in item.get("thresholds", []):
                roles = thr["roles"]
                t_s = f"{roles['timber']['count']} ({roles['timber']['max_conf']:.3f})"
                g_s = f"{roles['grapple']['count']} ({roles['grapple']['max_conf']:.3f})"
                r_s = f"{roles['rear_log_end']['count']} ({roles['rear_log_end']['max_conf']:.3f})"
                lines.append(
                    f"| {item['image']} | {thr['conf']:.2f} | {t_s} | {g_s} | {r_s} | {thr['elapsed_sec']:.2f} |"
                )
    else:
        lines.append("_Skipped or no sweep images evaluated._")
    lines.append("")

    ds = summary.get("dataset_summary", {})
    lines.append("## Keyframes & Dataset Summary")
    lines.append(f"- Total keyframes: **{ds.get('total_keyframes', 0)}** (`{ds.get('keyframes_per_clip', {})}`)")
    manifest = ds.get("dataset_manifest")
    if manifest:
        lines.append(
            f"- Dataset manifest (`{manifest.get('grouping')}`): counts=`{manifest.get('counts')}`"
        )
    else:
        lines.append("- Dataset manifest: _not found_")
    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    config_path: Path,
    output_dir: Path,
    roi_profile: Optional[str] = None,
    video_filters: Optional[list[str]] = None,
    rear_images_override: Optional[list[str]] = None,
    sweep_images_override: Optional[list[str]] = None,
    sweep_confs: Optional[list[float]] = None,
    dataset_manifest_path: Optional[Path] = None,
    max_seconds: Optional[float] = None,
    skip_videos: bool = False,
    skip_rear: bool = False,
    skip_sweep: bool = False,
) -> dict[str, Any]:
    """Run requested evaluation suites and write JSON + Markdown summaries."""
    config = load_settings(config_path)
    raw_dir = _resolve_existing_path(config.paths.raw_dir)
    keyframes_dir = _resolve_existing_path(config.paths.keyframes_dir)
    manifest_path = (
        dataset_manifest_path
        if dataset_manifest_path is not None
        else _resolve_existing_path(DEFAULT_DATASET_MANIFEST)
    )

    reports_dir = output_dir / "reports"
    snapshots_dir = output_dir / "snapshots"
    reports_dir.mkdir(parents=True, exist_ok=True)
    snapshots_dir.mkdir(parents=True, exist_ok=True)

    rear_paths = [] if skip_rear else discover_rear_images(raw_dir, rear_images_override)
    video_paths = [] if skip_videos else discover_videos(raw_dir, video_filters)
    sweep_paths = [] if skip_sweep else discover_sweep_images(keyframes_dir, raw_dir, sweep_images_override)
    confs = list(sweep_confs) if sweep_confs else list(DEFAULT_SWEEP_CONFS)

    need_detector = bool(rear_paths or video_paths or sweep_paths)
    detector: Optional[TimberDetector] = TimberDetector(config) if need_detector else None

    rear_results = (
        evaluate_rear_images(config, detector, rear_paths, output_dir)
        if rear_paths and detector is not None
        else []
    )
    video_results = (
        evaluate_videos(
            config=config,
            detector=detector,
            video_paths=video_paths,
            output_dir=output_dir,
            roi_profile_override=roi_profile,
            max_seconds=max_seconds,
        )
        if video_paths and detector is not None
        else []
    )
    sweep_results = (
        run_confidence_sweep(detector=detector, image_paths=sweep_paths, conf_thresholds=confs)
        if sweep_paths and detector is not None
        else []
    )
    dataset_summary = summarize_dataset_and_keyframes(keyframes_dir, manifest_path)

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config_path": str(config_path),
        "output_dir": str(output_dir),
        "model_mode": config.model.mode,
        "device": detector.device if detector is not None else config.hardware.device,
        "fp16": detector.is_fp16 if detector is not None else False,
        "rear_audit": rear_results,
        "video_loading": video_results,
        "confidence_sweep": sweep_results,
        "dataset_summary": dataset_summary,
    }

    summary_json_path = reports_dir / "eval_summary.json"
    summary_md_path = reports_dir / "eval_summary.md"
    summary["summary_json_path"] = str(summary_json_path)
    summary["summary_md_path"] = str(summary_md_path)

    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_text = render_eval_markdown(summary)
    summary_md_path.write_text(md_text, encoding="utf-8")
    return summary


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for corpus evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate rear-audit, video-loading, and confidence sweep across the dataset."
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to YAML settings file (default: {DEFAULT_CONFIG_PATH}).",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Root directory for eval snapshots/reports (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--roi-profile",
        default=None,
        help="Override auto orientation ROI profile ('landscape_side', 'portrait_side', 'overhead').",
    )
    parser.add_argument(
        "--videos",
        nargs="+",
        default=None,
        help="Optional video filenames, stems, or paths to evaluate instead of all raw .mp4 files.",
    )
    parser.add_argument(
        "--rear-images",
        nargs="+",
        default=None,
        help="Optional rear-image paths (default: 20261212_1331*.jpg in raw_dir).",
    )
    parser.add_argument(
        "--sweep-images",
        nargs="+",
        default=None,
        help="Optional representative image paths for confidence sensitivity sweep.",
    )
    parser.add_argument(
        "--sweep-confs",
        nargs="+",
        type=float,
        default=None,
        help="Confidence thresholds for zero-shot sweep (default: 0.20 0.10 0.05).",
    )
    parser.add_argument(
        "--dataset-manifest",
        default=DEFAULT_DATASET_MANIFEST,
        help=f"Optional dataset manifest JSON path (default: {DEFAULT_DATASET_MANIFEST}).",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="Optional maximum seconds to process per video.",
    )
    parser.add_argument("--skip-videos", action="store_true", help="Skip video loading evaluation.")
    parser.add_argument("--skip-rear", action="store_true", help="Skip rear-view image evaluation.")
    parser.add_argument("--skip-sweep", action="store_true", help="Skip confidence sensitivity sweep.")
    args = parser.parse_args(argv)
    if args.max_seconds is not None and args.max_seconds <= 0.0:
        parser.error("--max-seconds must be positive.")
    return args


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for running full-corpus evaluation."""
    args = parse_args(argv)
    try:
        summary = run_evaluation(
            config_path=_resolve_existing_path(args.config),
            output_dir=_resolve_output_dir(args.output_dir, DEFAULT_OUTPUT_DIR),
            roi_profile=args.roi_profile,
            video_filters=args.videos,
            rear_images_override=args.rear_images,
            sweep_images_override=args.sweep_images,
            sweep_confs=args.sweep_confs,
            dataset_manifest_path=_resolve_existing_path(args.dataset_manifest),
            max_seconds=args.max_seconds,
            skip_videos=args.skip_videos,
            skip_rear=args.skip_rear,
            skip_sweep=args.skip_sweep,
        )
    except Exception as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1

    print("\n" + render_eval_markdown(summary))
    print(f"Saved JSON summary: {summary['summary_json_path']}")
    print(f"Saved MD summary  : {summary['summary_md_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
