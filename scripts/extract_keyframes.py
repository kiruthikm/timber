"""Extract sampled keyframes from raw timber loading videos.

Reads ``.mp4``, ``.mov``, and ``.avi`` files from ``--raw-dir`` and writes
JPEG frames sampled at ``--fps`` to ``<out-dir>/<video_stem>/frame_000001.jpg``.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi"}


def _resolve_input_dir(path_str: str) -> Path:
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


def extract_keyframes_from_video(
    video_path: Path,
    video_out_dir: Path,
    fps: float = 1.0,
    max_frames: Optional[int] = None,
) -> int:
    """Sample frames from a single video at ``fps`` and save as JPEGs.

    Args:
        video_path: Path to the source video file.
        video_out_dir: Directory where ``frame_000001.jpg`` ... will be written.
        fps: Target sampling rate in frames per second (must be > 0).
        max_frames: Optional cap on saved frames for this video.

    Returns:
        Number of frames written.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if max_frames is not None and max_frames <= 0:
        raise ValueError(f"max_frames must be positive, got {max_frames}")

    video_out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    try:
        if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)

        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(src_fps) or src_fps <= 0.0:
            src_fps = 30.0

        frame_step = 1.0 if fps >= src_fps else src_fps / fps
        frame_idx = 0
        next_sample_idx = 0.0
        saved_count = 0

        while True:
            if max_frames is not None and saved_count >= max_frames:
                break
            if not cap.grab():
                break
            if frame_idx >= int(round(next_sample_idx)):
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    break
                saved_count += 1
                out_file = video_out_dir / f"frame_{saved_count:06d}.jpg"
                if not cv2.imwrite(str(out_file), frame):
                    raise RuntimeError(f"Failed to write keyframe image: {out_file}")
                while int(round(next_sample_idx)) <= frame_idx:
                    next_sample_idx += frame_step
            frame_idx += 1

        return saved_count
    finally:
        cap.release()


def extract_keyframes(
    raw_dir: Path,
    out_dir: Path,
    fps: float = 1.0,
    max_frames_per_video: Optional[int] = None,
) -> dict[str, int]:
    """Extract keyframes from all supported videos in ``raw_dir``.

    Args:
        raw_dir: Directory containing source videos.
        out_dir: Root directory where ``<video_stem>/frame_000001.jpg`` folders are created.
        fps: Target sampling rate in frames per second.
        max_frames_per_video: Optional maximum number of frames per video.

    Returns:
        Mapping of video stem to number of extracted frames.
    """
    if not raw_dir.exists() or not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw directory does not exist: {raw_dir}")

    videos = sorted(
        (p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS),
        key=lambda p: p.name.lower(),
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}
    for video_path in videos:
        target_dir = out_dir / video_path.stem
        saved = extract_keyframes_from_video(
            video_path=video_path,
            video_out_dir=target_dir,
            fps=fps,
            max_frames=max_frames_per_video,
        )
        counts[video_path.stem] = saved
        print(f"[keyframes] {video_path.name} -> {target_dir} ({saved} frames)")

    return counts


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for keyframe extraction."""
    parser = argparse.ArgumentParser(
        description="Sample keyframes from raw timber loading videos."
    )
    parser.add_argument(
        "--raw-dir",
        default="data/raw",
        help="Input directory containing .mp4/.mov/.avi videos (default: data/raw).",
    )
    parser.add_argument(
        "--out-dir",
        default="data/keyframes",
        help="Output directory for extracted keyframes (default: data/keyframes).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=1.0,
        help="Sampling rate in frames per second (default: 1.0).",
    )
    parser.add_argument(
        "--max-frames-per-video",
        type=int,
        default=None,
        help="Optional cap on extracted frames per video.",
    )
    args = parser.parse_args(argv)
    if args.fps <= 0:
        parser.error("--fps must be positive.")
    if args.max_frames_per_video is not None and args.max_frames_per_video <= 0:
        parser.error("--max-frames-per-video must be positive.")
    return args


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for extracting keyframes."""
    args = parse_args(argv)
    raw_dir = _resolve_input_dir(args.raw_dir)
    out_dir = _resolve_output_dir(args.out_dir, "data/keyframes")

    try:
        counts = extract_keyframes(
            raw_dir=raw_dir,
            out_dir=out_dir,
            fps=args.fps,
            max_frames_per_video=args.max_frames_per_video,
        )
    except Exception as exc:
        print(f"Error extracting keyframes: {exc}", file=sys.stderr)
        return 1

    total = sum(counts.values())
    print(f"Extracted {total} keyframes across {len(counts)} video(s) into {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
