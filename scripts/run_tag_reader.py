"""CLI runner for yard log yellow circular SUN tag & painted ID detection."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.schemas import load_settings  # noqa: E402
from src.tag_reader import TagReaderPipeline, TagReadReport  # noqa: E402

DEFAULT_CONFIG_PATH = "config/settings.yaml"
DEFAULT_YARD_IMAGE = "data/raw/20261212_133406.jpg"


def _resolve_existing_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute() or path.exists():
        return path
    candidate = PROJECT_ROOT / path
    return candidate if candidate.exists() else path


def _print_summary(report: TagReadReport) -> None:
    print("=== Yard Log Tag Reader Summary ===")
    print(f"Session ID        : {report.session_id}")
    print(f"Source Image      : {report.source_file}")
    print(f"Tagged Log Count  : {report.tagged_log_count}")
    print(f"OCR Backend       : {report.metadata.get('ocr_backend', 'none')}")
    print(f"Annotated Snapshot: {report.annotated_image_path}")
    print(f"Crops Directory   : {report.crops_dir}")
    print(f"JSON Report       : {report.report_path}")
    for tag in report.tags:
        print(
            f"  Tag #{tag.tag_id:02d}: center=({tag.center_xy[0]:.1f}, {tag.center_xy[1]:.1f}) "
            f"d={tag.diameter_px:.1f}px circ={tag.circularity:.2f} fit={tag.fit_method} "
            f"painted_id={'yes' if tag.painted_id_crop_path else 'no'}"
        )


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the yard log tag reader."""
    parser = argparse.ArgumentParser(
        description="Detect yellow circular SUN tags and parent log end-face IDs."
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to YAML settings file (default: {DEFAULT_CONFIG_PATH}).",
    )
    parser.add_argument(
        "--image",
        default=DEFAULT_YARD_IMAGE,
        help=f"Path to yard log image (default: {DEFAULT_YARD_IMAGE}).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional output directory overriding config.paths.",
    )
    parser.add_argument(
        "--session-id",
        default=None,
        help="Optional explicit session identifier.",
    )
    parser.add_argument(
        "--min-circularity",
        type=float,
        default=0.45,
        help="Minimum contour circularity threshold (default: 0.45).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """Run TagReaderPipeline on a yard image and print summary."""
    args = parse_args(argv)
    try:
        cfg_path = _resolve_existing_path(args.config)
        config = load_settings(cfg_path) if cfg_path.exists() else None
        image_path = _resolve_existing_path(args.image)
        if not image_path.exists():
            raise FileNotFoundError(f"Yard image not found: {image_path}")

        pipeline = TagReaderPipeline(
            config=config,
            min_circularity=args.min_circularity,
        )
        report = pipeline.process_image(
            image_path=image_path,
            output_dir=args.output_dir,
            session_id=args.session_id,
        )
        _print_summary(report)
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
