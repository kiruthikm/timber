"""Run the end-to-end Timber CV prototype on rear-view image(s) and loading video(s)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detector import TimberDetector  # noqa: E402
from src.rear_audit import RearAuditPipeline  # noqa: E402
from src.schemas import RearAuditReport, TruckSessionReport, load_settings  # noqa: E402
from src.video_pipeline import VideoLoadingPipeline  # noqa: E402

DEFAULT_CONFIG_PATH = "config/settings.yaml"
DEFAULT_REAR_IMAGE = "data/raw/20261212_133121.jpg"
DEFAULT_VIDEO = "data/raw/20261212_132807.mp4"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi"}


def _resolve_existing_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute() or path.exists():
        return path
    candidate = PROJECT_ROOT / path
    return candidate if candidate.exists() else path


def _resolve_raw_dir(raw_dir_str: str) -> Path:
    path = Path(raw_dir_str)
    if path.is_absolute() or path.exists():
        return path
    candidate = PROJECT_ROOT / path
    return candidate if candidate.exists() else path


def _print_rear_summary(report: RearAuditReport) -> None:
    print("=== Rear-View Log Stack Audit ===")
    print(f"Session ID       : {report.session_id}")
    print(f"Source Image     : {report.source_file}")
    print(f"Total Count      : {report.total_count}")
    print(f"Median Diameter  : {report.median_diameter_px:.2f} px")
    print(f"Thin Count       : {report.thin_count}")
    print(f"Annotated Image  : {report.annotated_image_path}")
    print(f"JSON Report      : {report.report_path}")


def _print_video_summary(report: TruckSessionReport) -> None:
    print("=== Video Loading Session Audit ===")
    print(f"Session ID       : {report.session_id}")
    print(f"Source Video     : {report.source_file}")
    print(f"Total Count      : {report.total_count}")
    print(f"Median Length    : {report.median_length_m:.3f} m")
    print(f"Median Diameter  : {report.median_diameter_cm:.2f} cm")
    print(f"Smaller/Thin Cnt : {report.smaller_than_batch_count}")
    print(f"Snapshots        : {report.snapshot_paths}")
    if report.annotated_video_path:
        print(f"Annotated Video  : {report.annotated_video_path}")
    print(f"JSON Report      : {report.report_path}")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for running the prototype pipelines."""
    parser = argparse.ArgumentParser(
        description="Run Timber Loading CV prototype (rear audit + video loading)."
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to YAML settings file (default: {DEFAULT_CONFIG_PATH}).",
    )
    parser.add_argument(
        "--video",
        default=None,
        help=f"Video path to process (default when not skipped: {DEFAULT_VIDEO}).",
    )
    parser.add_argument(
        "--all-videos",
        action="store_true",
        help="Process all .mp4/.mov/.avi videos in configured paths.raw_dir.",
    )
    parser.add_argument(
        "--rear-image",
        default=None,
        help=f"Rear-view image path to audit (default when not skipped: {DEFAULT_REAR_IMAGE}).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional output root directory overriding config.paths.",
    )
    parser.add_argument(
        "--skip-video",
        action="store_true",
        help="Skip the video loading pipeline.",
    )
    parser.add_argument(
        "--skip-rear",
        action="store_true",
        help="Skip the rear-view stack audit pipeline.",
    )
    parser.add_argument(
        "--roi-profile",
        default=None,
        help="Optional named ROI profile from config.video.roi_profiles.",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="Optional maximum video duration (seconds) to process.",
    )
    args = parser.parse_args(argv)
    if args.video and args.all_videos:
        parser.error("--video and --all-videos cannot be used together.")
    if args.max_seconds is not None and args.max_seconds <= 0:
        parser.error("--max-seconds must be positive.")
    return args


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for running the prototype."""
    args = parse_args(argv)

    if args.skip_video and args.skip_rear:
        print("Nothing to run: both --skip-video and --skip-rear were set.")
        return 0

    try:
        config_path = _resolve_existing_path(args.config)
        config = load_settings(config_path)
        if args.output_dir:
            output_dir = Path(args.output_dir)
        elif Path.cwd() != PROJECT_ROOT and not Path("data").exists():
            output_dir = PROJECT_ROOT / config.paths.outputs_dir
        else:
            output_dir = None

        rear_path: Optional[Path] = None
        if not args.skip_rear:
            rear_path = _resolve_existing_path(args.rear_image or DEFAULT_REAR_IMAGE)
            if not rear_path.exists():
                raise FileNotFoundError(f"Rear-view image not found: {rear_path}")

        video_paths: list[Path] = []
        if not args.skip_video:
            if args.all_videos:
                raw_dir = _resolve_raw_dir(config.paths.raw_dir)
                if not raw_dir.exists() or not raw_dir.is_dir():
                    raise FileNotFoundError(f"Raw video directory not found: {raw_dir}")
                video_paths = sorted(
                    (
                        p
                        for p in raw_dir.iterdir()
                        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
                    ),
                    key=lambda p: p.name.lower(),
                )
                if not video_paths:
                    raise FileNotFoundError(f"No video files found in {raw_dir}")
            else:
                vp = _resolve_existing_path(args.video or DEFAULT_VIDEO)
                if not vp.exists():
                    raise FileNotFoundError(f"Video file not found: {vp}")
                video_paths = [vp]

        detector = TimberDetector(config)
        print(
            f"[detector] mode={detector.mode} device={detector.device} fp16={detector.is_fp16}"
        )

        if rear_path is not None:
            rear_pipeline = RearAuditPipeline(config=config, detector=detector)
            rear_report = rear_pipeline.audit_image(
                image_path=rear_path,
                output_dir=output_dir,
            )
            _print_rear_summary(rear_report)

        if video_paths:
            video_pipeline = VideoLoadingPipeline(config=config, detector=detector)
            extra_kwargs: dict[str, object] = {}
            if args.max_seconds is not None:
                extra_kwargs["max_seconds"] = args.max_seconds
            if args.roi_profile is not None:
                extra_kwargs["roi_profile"] = args.roi_profile
            for vp in video_paths:
                video_report = video_pipeline.process_video(
                    video_path=vp,
                    output_dir=output_dir,
                    **extra_kwargs,
                )
                _print_video_summary(video_report)

    except Exception as exc:
        print(f"Prototype execution failed: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
