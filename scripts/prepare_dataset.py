"""Build a session/burst-grouped YOLOv11-seg dataset (with optional prelabeling).

Dataset layout produced under ``--out-dir`` (default ``data/dataset``):
    images/train/
    images/val/
    labels/train/
    labels/val/
    data.yaml          # classes: 0=timber, 1=grapple, 2=rear_log_end
    dataset_manifest.json
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import random
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from src.detector import TimberDetector  # noqa: E402
from src.geometry import compute_mask_iou  # noqa: E402
from src.rear_audit import RearAuditPipeline, load_image_bgr  # noqa: E402
from src.schemas import load_settings  # noqa: E402

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
CLASS_NAMES: dict[int, str] = {
    0: "timber",
    1: "grapple",
    2: "rear_log_end",
}
ROLE_TO_CLASS_ID: dict[str, int] = {name: idx for idx, name in CLASS_NAMES.items()}
DEFAULT_REAR_STEMS = {"20261212_133119", "20261212_133120", "20261212_133121"}
_TIMESTAMP_RE = re.compile(r"(\d{8}_\d{6})")


def _resolve_input_path(path_str: str) -> Path:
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


def parse_stem_timestamp(stem: str) -> Optional[datetime]:
    """Extract a ``YYYYMMDD_HHMMSS`` timestamp from a clip or image stem."""
    match = _TIMESTAMP_RE.search(stem)
    if not match:
        return None
    try:
        return datetime.strptime(match.group(1), "%Y%m%d_%H%M%S")
    except ValueError:
        return None


def group_items_by_burst_window(
    items: list[tuple[str, str]],
    burst_window_sec: float = 120.0,
) -> list[list[tuple[str, str]]]:
    """Cluster ``(kind, stem)`` entries whose timestamps fall within ``burst_window_sec``.

    Adjacent timestamped entries separated by ``<= burst_window_sec`` are placed
    into the same session/burst group so near-identical burst photos or rapid
    consecutive clips are never split across ``train`` and ``val``. Items without
    a ``YYYYMMDD_HHMMSS`` timestamp stay in individual singleton groups.
    """
    if not items:
        return []

    timestamped: list[tuple[datetime, tuple[str, str]]] = []
    untimed: list[list[tuple[str, str]]] = []

    for entry in sorted(items, key=lambda it: (it[1].lower(), it[0])):
        ts = parse_stem_timestamp(entry[1])
        if ts is None:
            untimed.append([entry])
        else:
            timestamped.append((ts, entry))

    groups: list[list[tuple[str, str]]] = []
    if timestamped:
        timestamped.sort(key=lambda pair: (pair[0], pair[1][1].lower(), pair[1][0]))
        current_group: list[tuple[str, str]] = [timestamped[0][1]]
        prev_ts = timestamped[0][0]
        for ts, entry in timestamped[1:]:
            gap = (ts - prev_ts).total_seconds()
            if gap <= burst_window_sec:
                current_group.append(entry)
            else:
                groups.append(current_group)
                current_group = [entry]
            prev_ts = ts
        groups.append(current_group)

    groups.extend(untimed)
    return groups


def _split_explicit(
    items: list[str],
    explicit_val: list[str],
) -> tuple[list[str], list[str]]:
    val_set = set(explicit_val)
    unknown = sorted(val_set - set(items))
    if unknown:
        raise ValueError(f"Requested validation items not found: {unknown}")
    return [i for i in items if i not in val_set], [i for i in items if i in val_set]


def _split_by_burst_groups(
    clip_names: list[str],
    raw_names: list[str],
    val_videos: Optional[list[str]],
    val_raw_images: Optional[list[str]],
    val_ratio: float,
    seed: int,
    burst_window_sec: float,
) -> tuple[list[str], list[str], list[str], list[str], list[list[str]], list[list[str]]]:
    """Split clips and raw images into train/val keeping burst groups intact."""
    if val_videos is not None or val_raw_images is not None:
        if val_videos is not None:
            train_clips, val_clips = _split_explicit(clip_names, val_videos)
        else:
            train_clips, val_clips = list(clip_names), []

        if val_raw_images is not None:
            train_raw, val_raw = _split_explicit(raw_names, val_raw_images)
        else:
            train_raw, val_raw = list(raw_names), []

        tr_groups = [[f"clip:{c}" for c in train_clips] + [f"raw:{r}" for r in train_raw]] if (train_clips or train_raw) else []
        va_groups = [[f"clip:{c}" for c in val_clips] + [f"raw:{r}" for r in val_raw]] if (val_clips or val_raw) else []
        return train_clips, val_clips, train_raw, val_raw, tr_groups, va_groups

    all_entries = [("clip", c) for c in clip_names] + [("raw", r) for r in raw_names]
    groups = group_items_by_burst_window(all_entries, burst_window_sec=burst_window_sec)

    if len(groups) <= 1:
        only_grp = [f"{k}:{s}" for k, s in groups[0]] if groups else []
        return list(clip_names), [], list(raw_names), [], ([only_grp] if only_grp else []), []

    rng = random.Random(seed)
    val_group_count = max(1, min(len(groups) - 1, int(round(len(groups) * val_ratio))))
    clip_group_indices = [
        idx for idx, grp in enumerate(groups) if any(kind == "clip" for kind, _ in grp)
    ]

    val_indices: set[int]
    if len(clip_group_indices) >= 2:
        chosen = set(rng.sample(clip_group_indices, min(val_group_count, len(clip_group_indices) - 1)))
        remaining = [idx for idx in range(len(groups)) if idx not in chosen]
        while len(chosen) < val_group_count and len(remaining) > 1:
            pick = rng.choice(remaining)
            chosen.add(pick)
            remaining.remove(pick)
        val_indices = chosen
    else:
        val_indices = set(rng.sample(range(len(groups)), val_group_count))

    train_clips, val_clips = [], []
    train_raw, val_raw = [], []
    train_groups_meta: list[list[str]] = []
    val_groups_meta: list[list[str]] = []

    for idx, grp in enumerate(groups):
        labels = [f"{kind}:{stem}" for kind, stem in grp]
        is_val = idx in val_indices
        if is_val:
            val_groups_meta.append(labels)
        else:
            train_groups_meta.append(labels)
        for kind, stem in grp:
            if kind == "clip":
                (val_clips if is_val else train_clips).append(stem)
            else:
                (val_raw if is_val else train_raw).append(stem)

    return train_clips, val_clips, train_raw, val_raw, train_groups_meta, val_groups_meta


def is_occluded_or_blurry(
    image_bgr: np.ndarray,
    min_median_block_lap_var: float = 900.0,
) -> bool:
    """Detect heavy blur or foreground hand/body occlusion via 4x4 grid sharpness.

    Resizes the image to ``320x320`` grayscale and computes the Laplacian
    variance on each 4x4 spatial block. Smooth sky rows affect only a few blocks,
    whereas hand/arm occlusions or severe motion blur depress the median block
    Laplacian variance well below ``900.0``.
    """
    if image_bgr is None or image_bgr.size == 0:
        return True
    small = cv2.resize(image_bgr, (320, 320), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    gh, gw = gray.shape[0] // 4, gray.shape[1] // 4
    block_vars: list[float] = []
    for row in range(4):
        for col in range(4):
            blk = gray[row * gh : (row + 1) * gh, col * gw : (col + 1) * gw]
            block_vars.append(float(cv2.Laplacian(blk, cv2.CV_64F).var()))
    return float(np.median(block_vars)) < min_median_block_lap_var


def _mask_to_yolo_polygon(
    mask: np.ndarray,
    width: int,
    height: int,
    min_area_px: float = 16.0,
) -> Optional[list[tuple[float, float]]]:
    """Convert a binary (H, W) mask to normalized YOLO segmentation polygon points."""
    if width <= 0 or height <= 0 or mask.size == 0:
        return None

    mask_u8 = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    best_contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(best_contour))
    if area < min_area_px:
        return None

    perimeter = float(cv2.arcLength(best_contour, True))
    epsilon = max(1.0, 0.004 * perimeter)
    approx = cv2.approxPolyDP(best_contour, epsilon, True)
    pts = approx.reshape(-1, 2)

    if len(pts) < 3:
        x, y, w, h = cv2.boundingRect(best_contour)
        if w <= 0 or h <= 0:
            return None
        pts = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.int32)

    norm_pts: list[tuple[float, float]] = []
    for px, py in pts:
        nx = max(0.0, min(1.0, float(px) / float(width)))
        ny = max(0.0, min(1.0, float(py) / float(height)))
        if not norm_pts or abs(nx - norm_pts[-1][0]) > 1e-6 or abs(ny - norm_pts[-1][1]) > 1e-6:
            norm_pts.append((nx, ny))

    if (
        len(norm_pts) >= 2
        and abs(norm_pts[0][0] - norm_pts[-1][0]) <= 1e-6
        and abs(norm_pts[0][1] - norm_pts[-1][1]) <= 1e-6
    ):
        norm_pts.pop()

    return norm_pts if len(norm_pts) >= 3 else None


def _circle_to_yolo_polygon(
    center_xy: tuple[float, float],
    diameter_px: float,
    width: int,
    height: int,
    num_vertices: int = 24,
) -> Optional[list[tuple[float, float]]]:
    """Approximate a circular log cross-section as a normalized YOLO-seg polygon."""
    if width <= 0 or height <= 0 or diameter_px <= 2.0:
        return None
    radius = 0.5 * float(diameter_px)
    cx, cy = float(center_xy[0]), float(center_xy[1])
    pts: list[tuple[float, float]] = []
    for idx in range(num_vertices):
        angle = (2.0 * math.pi * idx) / float(num_vertices)
        nx = max(0.0, min(1.0, (cx + radius * math.cos(angle)) / float(width)))
        ny = max(0.0, min(1.0, (cy + radius * math.sin(angle)) / float(height)))
        pts.append((nx, ny))
    return pts


def _format_yolo_seg_line(class_id: int, polygon: list[tuple[float, float]]) -> str:
    coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in polygon)
    return f"{class_id} {coords}"


def _dedupe_role_detections(
    masks: np.ndarray,
    confidences: np.ndarray,
    image_area_px: int,
    iou_threshold: float = 0.65,
    min_area_px: int = 400,
    max_area_ratio: float = 0.75,
) -> list[int]:
    """Keep non-overlapping, reasonable-area masks sorted by confidence."""
    if len(masks) == 0:
        return []
    order = np.argsort(-confidences)
    kept: list[int] = []
    max_area_px = max_area_ratio * float(image_area_px)
    for idx in order:
        mask = masks[int(idx)]
        area = int(np.count_nonzero(mask))
        if area < min_area_px or area > max_area_px:
            continue
        if any(compute_mask_iou(mask, masks[k]) >= iou_threshold for k in kept):
            continue
        kept.append(int(idx))
    return kept


def _append_role_polygons(
    det: Any,
    allowed_roles: set[str],
    width: int,
    height: int,
    lines: list[str],
    dedupe_timber: bool = True,
) -> None:
    """Convert matching detections into normalized YOLO-seg polygon lines."""
    image_area = width * height
    kept_timber: set[int] = set()
    if "timber" in allowed_roles and dedupe_timber:
        timber_indices = [i for i, r in enumerate(det.roles) if r == "timber"]
        if timber_indices:
            sub_masks = det.masks[timber_indices]
            sub_confs = det.confidences[timber_indices]
            kept_local = _dedupe_role_detections(sub_masks, sub_confs, image_area_px=image_area)
            kept_timber = {timber_indices[k] for k in kept_local}

    for idx in range(len(det)):
        role = det.roles[idx]
        if role not in allowed_roles:
            continue
        if role == "timber" and dedupe_timber and idx not in kept_timber:
            continue
        class_id = ROLE_TO_CLASS_ID.get(role)
        if class_id is None:
            continue
        poly = _mask_to_yolo_polygon(det.masks[idx], width=width, height=height)
        if poly is not None:
            lines.append(_format_yolo_seg_line(class_id, poly))


def _prelabel_with_detector(
    image_bgr: np.ndarray,
    detector: TimberDetector,
    target_roles: tuple[str, ...],
    conf: Optional[float],
    timber_conf: Optional[float],
) -> list[str]:
    """Generate YOLO-seg label lines using TimberDetector with per-role thresholds."""
    height, width = image_bgr.shape[:2]
    lines: list[str] = []

    cfg_model = getattr(getattr(detector, "config", None), "model", None)
    mode = getattr(detector, "mode", getattr(cfg_model, "mode", "zero_shot"))
    effective_timber_conf = (
        timber_conf if (mode == "zero_shot" and timber_conf is not None) else conf
    )

    other_roles = tuple(r for r in target_roles if r != "timber")
    if other_roles:
        det_other = detector.detect_frame(image_bgr, target_roles=other_roles, conf=conf)
        _append_role_polygons(
            det_other, set(other_roles), width=width, height=height, lines=lines
        )

    if "timber" in target_roles:
        det_timber = detector.detect_frame(
            image_bgr,
            target_roles=("timber",),
            conf=effective_timber_conf,
        )
        _append_role_polygons(
            det_timber, {"timber"}, width=width, height=height, lines=lines
        )

    return lines


def _prelabel_rear_image(
    image_bgr: np.ndarray,
    rear_pipeline: RearAuditPipeline,
) -> list[str]:
    """Generate YOLO-seg polygon lines for rear-view log ends via RearAuditPipeline."""
    return rear_pipeline.export_yolo_seg_labels(
        image_bgr,
        class_id=ROLE_TO_CLASS_ID["rear_log_end"],
        num_points=24,
    )


def _clear_split_dirs(out_dir: Path) -> None:
    """Reset images/{train,val} and labels/{train,val} to avoid stale split files."""
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        target = out_dir / sub
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)


def prepare_dataset(
    keyframes_dir: Path,
    raw_dir: Path,
    out_dir: Path,
    config_path: Path,
    val_videos: Optional[list[str]] = None,
    val_raw_images: Optional[list[str]] = None,
    val_ratio: float = 0.2,
    seed: int = 42,
    burst_window_sec: float = 120.0,
    include_raw_images: bool = True,
    max_frames_per_clip: Optional[int] = None,
    skip_occluded: bool = False,
    min_sharpness: float = 900.0,
    prelabel: bool = False,
    prelabel_conf: Optional[float] = None,
    timber_prelabel_conf: Optional[float] = 0.06,
    rear_stems: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Assemble burst/session-grouped YOLOv11-seg dataset and optional draft prelabels."""
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in [0.0, 1.0), got {val_ratio}")
    if burst_window_sec < 0.0:
        raise ValueError(f"burst_window_sec must be non-negative, got {burst_window_sec}")

    clip_dirs: dict[str, list[Path]] = {}
    if keyframes_dir.exists() and keyframes_dir.is_dir():
        for subdir in sorted((p for p in keyframes_dir.iterdir() if p.is_dir()), key=lambda p: p.name.lower()):
            frames = sorted(
                (p for p in subdir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
                key=lambda p: p.name.lower(),
            )
            if max_frames_per_clip is not None:
                frames = frames[:max_frames_per_clip]
            if frames:
                clip_dirs[subdir.name] = frames

    raw_images: dict[str, Path] = {}
    if include_raw_images and raw_dir.exists() and raw_dir.is_dir():
        for img_path in sorted(
            (p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda p: p.name.lower(),
        ):
            raw_images[img_path.stem] = img_path

    if not clip_dirs and not raw_images:
        raise FileNotFoundError(
            f"No keyframes found in {keyframes_dir} and no raw images found in {raw_dir}."
        )

    clip_names = sorted(clip_dirs.keys())
    raw_names = sorted(raw_images.keys())
    train_clips, val_clips, train_raw, val_raw, train_groups, val_groups = _split_by_burst_groups(
        clip_names=clip_names,
        raw_names=raw_names,
        val_videos=val_videos,
        val_raw_images=val_raw_images,
        val_ratio=val_ratio,
        seed=seed,
        burst_window_sec=burst_window_sec,
    )

    active_rear_stems = rear_stems if rear_stems is not None else set(DEFAULT_REAR_STEMS)
    _clear_split_dirs(out_dir)

    detector: Optional[TimberDetector] = None
    rear_pipeline: Optional[RearAuditPipeline] = None
    if prelabel:
        cfg = load_settings(config_path)
        detector = TimberDetector(cfg)
        rear_pipeline = RearAuditPipeline(cfg, detector=detector)

    counts: dict[str, Any] = {
        "train_images": 0,
        "val_images": 0,
        "skipped_occluded": 0,
        "skipped_occluded_files": [],
        "train_labels_non_empty": 0,
        "val_labels_non_empty": 0,
        "total_annotations": 0,
        "class_annotations": {name: 0 for name in CLASS_NAMES.values()},
    }

    pending_entries: list[tuple[str, Path, Path, tuple[str, ...], list[str]]] = []

    def _record_label_stats(split: str, label_path: Path, lines: list[str]) -> None:
        label_path.write_text(
            "\n".join(lines) + ("\n" if lines else ""),
            encoding="utf-8",
        )
        if lines:
            counts[f"{split}_labels_non_empty"] += 1
            counts["total_annotations"] += len(lines)
            for line in lines:
                cls_id = int(line.split(" ", 1)[0])
                cls_name = CLASS_NAMES.get(cls_id)
                if cls_name:
                    counts["class_annotations"][cls_name] += 1

    def _process_entry(
        split: str,
        src_path: Path,
        dst_stem: str,
        is_raw_image: bool,
        is_rear_image: bool,
    ) -> None:
        img_bgr: Optional[np.ndarray] = None
        if is_raw_image:
            img_bgr = load_image_bgr(src_path)
        elif skip_occluded:
            img_bgr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise RuntimeError(f"Failed reading keyframe: {src_path}")

        if skip_occluded and img_bgr is not None and not is_rear_image:
            if is_occluded_or_blurry(img_bgr, min_median_block_lap_var=min_sharpness):
                counts["skipped_occluded"] += 1
                counts["skipped_occluded_files"].append(f"{src_path.parent.name}/{src_path.name}")
                return

        dst_img = out_dir / "images" / split / f"{dst_stem}.jpg"
        if is_raw_image:
            assert img_bgr is not None
            if not cv2.imwrite(str(dst_img), img_bgr):
                raise RuntimeError(f"Failed writing normalized image: {dst_img}")
        else:
            shutil.copy2(src_path, dst_img)

        counts[f"{split}_images"] += 1

        if not prelabel:
            return

        label_path = out_dir / "labels" / split / f"{dst_stem}.txt"
        if is_rear_image:
            assert rear_pipeline is not None
            if img_bgr is None:
                img_bgr = load_image_bgr(dst_img)
            lines = _prelabel_rear_image(
                image_bgr=img_bgr,
                rear_pipeline=rear_pipeline,
            )
            _record_label_stats(split, label_path, lines)
        else:
            other_roles: tuple[str, ...] = ("grapple", "rear_log_end") if is_raw_image else ("grapple",)
            pending_entries.append((split, dst_img, label_path, other_roles, []))

    for split_name, clip_list in (("train", train_clips), ("val", val_clips)):
        for clip_stem in clip_list:
            for frame_path in clip_dirs[clip_stem]:
                _process_entry(
                    split=split_name,
                    src_path=frame_path,
                    dst_stem=f"{clip_stem}_{frame_path.stem}",
                    is_raw_image=False,
                    is_rear_image=False,
                )

    for split_name, raw_list in (("train", train_raw), ("val", val_raw)):
        for raw_stem in raw_list:
            _process_entry(
                split=split_name,
                src_path=raw_images[raw_stem],
                dst_stem=raw_stem,
                is_raw_image=True,
                is_rear_image=(raw_stem in active_rear_stems),
            )

    if prelabel and pending_entries:
        assert detector is not None
        cfg_model = getattr(getattr(detector, "config", None), "model", None)
        mode = getattr(detector, "mode", getattr(cfg_model, "mode", "zero_shot"))
        eff_timber_conf = (
            timber_prelabel_conf
            if (mode == "zero_shot" and timber_prelabel_conf is not None)
            else prelabel_conf
        )

        # Group by target_roles so YOLOWorld.set_classes runs once per prompt set.
        for role_group in (("grapple",), ("grapple", "rear_log_end")):
            role_set = set(role_group)
            for _, dst_img, _, other_roles, lines in pending_entries:
                if other_roles != role_group:
                    continue
                img_bgr = cv2.imread(str(dst_img), cv2.IMREAD_COLOR)
                if img_bgr is None:
                    raise RuntimeError(f"Failed reading image for prelabel: {dst_img}")
                det_other = detector.detect_frame(
                    img_bgr, target_roles=role_group, conf=prelabel_conf
                )
                _append_role_polygons(
                    det_other,
                    role_set,
                    width=img_bgr.shape[1],
                    height=img_bgr.shape[0],
                    lines=lines,
                )

        for split, dst_img, label_path, _, lines in pending_entries:
            img_bgr = cv2.imread(str(dst_img), cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise RuntimeError(f"Failed reading image for timber prelabel: {dst_img}")
            det_timber = detector.detect_frame(
                img_bgr, target_roles=("timber",), conf=eff_timber_conf
            )
            _append_role_polygons(
                det_timber,
                {"timber"},
                width=img_bgr.shape[1],
                height=img_bgr.shape[0],
                lines=lines,
            )
            _record_label_stats(split, label_path, lines)

    data_yaml_payload = {
        "path": out_dir.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "names": CLASS_NAMES,
    }
    data_yaml_path = out_dir / "data.yaml"
    data_yaml_path.write_text(
        yaml.safe_dump(data_yaml_payload, sort_keys=False),
        encoding="utf-8",
    )

    manifest = {
        "dataset_dir": str(out_dir.resolve()),
        "data_yaml": str(data_yaml_path.resolve()),
        "classes": CLASS_NAMES,
        "split_strategy": "video_clip_level",
        "grouping": "burst_and_session_grouped",
        "burst_window_sec": burst_window_sec,
        "val_ratio": val_ratio,
        "seed": seed,
        "skip_occluded": skip_occluded,
        "prelabel": prelabel,
        "prelabel_conf": prelabel_conf,
        "timber_prelabel_conf": timber_prelabel_conf,
        "train_groups": train_groups,
        "val_groups": val_groups,
        "train_clips": train_clips,
        "val_clips": val_clips,
        "train_raw_images": train_raw,
        "val_raw_images": val_raw,
        "counts": counts,
    }
    (out_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return manifest


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for building the YOLO-seg dataset."""
    parser = argparse.ArgumentParser(
        description="Prepare burst/clip-split YOLOv11-seg dataset with optional draft prelabeling."
    )
    parser.add_argument(
        "--keyframes-dir",
        default="data/keyframes",
        help="Input directory containing per-video keyframe folders (default: data/keyframes).",
    )
    parser.add_argument(
        "--raw-dir",
        default="data/raw",
        help="Raw media directory containing rear/yard images (default: data/raw).",
    )
    parser.add_argument(
        "--out-dir",
        default="data/dataset",
        help="Output dataset root directory (default: data/dataset).",
    )
    parser.add_argument(
        "--config",
        default="config/settings.yaml",
        help="Config YAML path used when --prelabel is enabled (default: config/settings.yaml).",
    )
    parser.add_argument(
        "--val-videos",
        nargs="+",
        default=None,
        help="Explicit video stems to assign to validation split.",
    )
    parser.add_argument(
        "--val-raw-images",
        nargs="+",
        default=None,
        help="Explicit raw image stems to assign to validation split.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Validation group fraction when explicit val flags are omitted (default: 0.2).",
    )
    parser.add_argument(
        "--burst-window-sec",
        type=float,
        default=120.0,
        help="Timestamp window in seconds for clustering burst photos/sessions (default: 120.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic group-level split (default: 42).",
    )
    parser.add_argument(
        "--no-raw-images",
        action="store_true",
        help="Exclude raw images from data/raw and include only video keyframes.",
    )
    parser.add_argument(
        "--max-frames-per-clip",
        type=int,
        default=None,
        help="Optional cap on keyframes included per video clip.",
    )
    parser.add_argument(
        "--skip-occluded",
        action="store_true",
        help="Skip severely blurred or hand-occluded frames via 4x4 Laplacian sharpness check.",
    )
    parser.add_argument(
        "--min-sharpness",
        type=float,
        default=900.0,
        help="Minimum median 4x4 block Laplacian variance when --skip-occluded is set (default: 900.0).",
    )
    parser.add_argument(
        "--prelabel",
        action="store_true",
        help="Emit draft YOLO-seg polygon .txt labels via TimberDetector and RearAuditPipeline.",
    )
    parser.add_argument(
        "--prelabel-conf",
        type=float,
        default=None,
        help="Optional confidence override for grapple/other roles during --prelabel.",
    )
    parser.add_argument(
        "--timber-prelabel-conf",
        type=float,
        default=0.06,
        help="Confidence threshold for zero-shot timber draft polygons during --prelabel (default: 0.06).",
    )
    parser.add_argument(
        "--rear-stems",
        nargs="+",
        default=None,
        help="Raw image stems treated as rear-view log stacks during prelabeling.",
    )
    args = parser.parse_args(argv)
    if not 0.0 <= args.val_ratio < 1.0:
        parser.error("--val-ratio must be in [0.0, 1.0).")
    if args.burst_window_sec < 0.0:
        parser.error("--burst-window-sec must be non-negative.")
    if args.max_frames_per_clip is not None and args.max_frames_per_clip <= 0:
        parser.error("--max-frames-per-clip must be positive.")
    return args


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for dataset preparation."""
    args = parse_args(argv)
    try:
        manifest = prepare_dataset(
            keyframes_dir=_resolve_input_path(args.keyframes_dir),
            raw_dir=_resolve_input_path(args.raw_dir),
            out_dir=_resolve_output_dir(args.out_dir, "data/dataset"),
            config_path=_resolve_input_path(args.config),
            val_videos=args.val_videos,
            val_raw_images=args.val_raw_images,
            val_ratio=args.val_ratio,
            seed=args.seed,
            burst_window_sec=args.burst_window_sec,
            include_raw_images=not args.no_raw_images,
            max_frames_per_clip=args.max_frames_per_clip,
            skip_occluded=args.skip_occluded,
            min_sharpness=args.min_sharpness,
            prelabel=args.prelabel,
            prelabel_conf=args.prelabel_conf,
            timber_prelabel_conf=args.timber_prelabel_conf,
            rear_stems=set(args.rear_stems) if args.rear_stems else None,
        )
    except Exception as exc:
        print(f"Dataset preparation failed: {exc}", file=sys.stderr)
        return 1

    counts = manifest["counts"]
    print(f"[dataset] data.yaml : {manifest['data_yaml']}")
    print(f"[dataset] train     : {counts['train_images']} images (groups={manifest['train_groups']})")
    print(f"[dataset] val       : {counts['val_images']} images (groups={manifest['val_groups']})")
    if args.skip_occluded:
        print(f"[filter] skipped_occluded={counts['skipped_occluded']} ({counts['skipped_occluded_files']})")
    if args.prelabel:
        print(
            f"[prelabel] annotations={counts['total_annotations']} "
            f"(train_files={counts['train_labels_non_empty']}, val_files={counts['val_labels_non_empty']}) "
            f"per_class={counts['class_annotations']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
