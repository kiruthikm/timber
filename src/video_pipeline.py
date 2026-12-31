"""Event-triggered video loading pipeline for JCB timber truck loading analysis."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Optional
from urllib.parse import urlparse

import cv2
import numpy as np
import supervision as sv

try:
    from src.detector import DetectionOutput, TimberDetector
    from src.geometry import (
        TimberMeasurement,
        build_homography,
        classify_batch_sizes,
        compute_mask_iou_matrix,
        measure_timber_mask,
    )
    from src.schemas import AppConfig, TimberRecord, TruckSessionReport
except ImportError:  # pragma: no cover - supports running with src/ on sys.path
    from detector import DetectionOutput, TimberDetector
    from geometry import (
        TimberMeasurement,
        build_homography,
        classify_batch_sizes,
        compute_mask_iou_matrix,
        measure_timber_mask,
    )
    from schemas import AppConfig, TimberRecord, TruckSessionReport

logger = logging.getLogger(__name__)

_STREAM_SCHEMES = ("rtsp://", "rtsps://", "http://", "https://")
_DEFAULT_FALLBACK_FPS = 30.0
_MAX_VALID_STREAM_FPS = 120.0
ROI_PROFILE_AUTO = "auto"  # roi_profile value: landscape_side or portrait_side by frame shape
_MAX_GRAPPLE_BOX_AREA_RATIO = 0.25
_PAN_DOWNSCALE_WH = (160, 90)
_PAN_MIN_TEXTURE_STD = 15.0
_PAN_MIN_RESPONSE = 0.25
_PAN_SHIFT_WIDTH_RATIO = 0.08
_LIVE_READ_TIMEOUT_SEC = 15.0


def _detect_camera_pan(
    prev_gray_small: Optional[np.ndarray],
    curr_gray_small: np.ndarray,
    hann_window: np.ndarray,
    frame_width: int,
    frame_height: int,
) -> bool:
    """Detect sudden handheld camera pans via phase correlation on textured downscaled frames."""
    if prev_gray_small is None or frame_width <= 0 or frame_height <= 0:
        return False
    if float(np.std(prev_gray_small)) <= _PAN_MIN_TEXTURE_STD:
        return False
    if float(np.std(curr_gray_small)) <= _PAN_MIN_TEXTURE_STD:
        return False

    (dx, dy), response = cv2.phaseCorrelate(prev_gray_small, curr_gray_small, hann_window)
    if not math.isfinite(response) or response <= _PAN_MIN_RESPONSE:
        return False

    pan_w, pan_h = _PAN_DOWNSCALE_WH
    shift_x_px = abs(float(dx)) * (float(frame_width) / float(pan_w))
    shift_y_px = abs(float(dy)) * (float(frame_height) / float(pan_h))
    return max(shift_x_px, shift_y_px) > (_PAN_SHIFT_WIDTH_RATIO * float(frame_width))


class LoadingState(str, Enum):
    """State machine states for event-triggered grapple loading cycles."""

    IDLE = "IDLE"
    LOADING = "LOADING"
    CLEAR = "CLEAR"


@dataclass
class _FilteredTimbers:
    """Validated ROI timber masks and associated detector metadata for one frame."""

    masks: np.ndarray  # shape (N, H, W), dtype bool
    boxes_xyxy: np.ndarray  # shape (N, 4), dtype float32
    confidences: np.ndarray  # shape (N,), dtype float32
    class_ids: np.ndarray  # shape (N,), dtype int
    class_names: list[str]
    roles: list[str]

    @classmethod
    def empty(cls, height: int, width: int) -> _FilteredTimbers:
        return cls(
            masks=np.zeros((0, height, width), dtype=bool),
            boxes_xyxy=np.zeros((0, 4), dtype=np.float32),
            confidences=np.zeros((0,), dtype=np.float32),
            class_ids=np.zeros((0,), dtype=int),
            class_names=[],
            roles=[],
        )

    def __len__(self) -> int:
        return int(self.masks.shape[0])

    def to_supervision(self) -> sv.Detections:
        if len(self) == 0:
            return sv.Detections.empty()
        return sv.Detections(
            xyxy=self.boxes_xyxy,
            mask=self.masks,
            confidence=self.confidences,
            class_id=self.class_ids,
            data={
                "class_name": np.asarray(self.class_names, dtype=object),
                "role": np.asarray(self.roles, dtype=object),
            },
        )


@dataclass
class _HeldTimberCache:
    """Peak grapple-held timber detections captured during a LOADING cycle."""

    frame_bgr: np.ndarray
    frame_index: int
    timestamp_sec: float
    grapple_out: DetectionOutput
    held_timbers: _FilteredTimbers
    score: tuple[int, float]


@dataclass
class _SampledFrameCache:
    """Snapshot of a sampled frame retained for EOF fallback inspection."""

    frame_bgr: np.ndarray
    frame_index: int
    timestamp_sec: float
    grapple_out: DetectionOutput
    roi_timbers: _FilteredTimbers
    grapple_in_roi: bool


def _sanitize_session_id(raw_id: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in raw_id.strip())
    return cleaned or "session"


def _is_stream_url(video_path: str | Path) -> bool:
    """Return True when video_path is an RTSP/HTTP(S) stream URL."""
    if not isinstance(video_path, str):
        return False
    return video_path.strip().lower().startswith(_STREAM_SCHEMES)


def _default_session_id(video_path: str | Path, is_stream: bool) -> str:
    if is_stream:
        parsed = urlparse(str(video_path).strip())
        tail = Path(parsed.path).stem if parsed.path and parsed.path != "/" else ""
        return _sanitize_session_id(tail or parsed.hostname or "stream")
    return _sanitize_session_id(Path(video_path).stem)


def redact_url(url: str) -> str:
    """Hide any ``user:password@`` part of a stream URL before it is stored or shown."""
    return re.sub(r"(?<=://)[^/\s]*@", "***@", url)


class _LatestFrameCapture:
    """Drain a live source on a background thread so inference always sees the newest frame.

    Inference is slower than a camera, so reading frames one by one would fall
    further behind the longer the stream runs.
    """

    def __init__(self, source: str) -> None:
        self._cap = cv2.VideoCapture(source)
        self._cond = threading.Condition()
        self._frame: Optional[np.ndarray] = None
        self._ended = False
        self._stop = False
        self._fps = 0.0
        self._thread: Optional[threading.Thread] = None
        if self._cap.isOpened():
            self._fps = float(self._cap.get(cv2.CAP_PROP_FPS))
            self._thread = threading.Thread(target=self._drain, daemon=True)
            self._thread.start()

    def _drain(self) -> None:
        try:
            while not self._stop:
                ret, frame = self._cap.read()
                if not ret or frame is None:
                    break
                with self._cond:
                    self._frame = frame
                    self._cond.notify_all()
        finally:
            with self._cond:
                self._ended = True
                self._cond.notify_all()
            # Released here so it never races a read() still running on this thread.
            self._cap.release()

    def isOpened(self) -> bool:
        return self._thread is not None

    def get(self, prop_id: int) -> float:
        return self._fps if prop_id == cv2.CAP_PROP_FPS else 0.0

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        with self._cond:
            self._cond.wait_for(
                lambda: self._frame is not None or self._ended,
                timeout=_LIVE_READ_TIMEOUT_SEC,
            )
            frame, self._frame = self._frame, None
        return frame is not None, frame

    def release(self) -> None:
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        else:
            self._cap.release()


def _normalize_stream_fps(raw_fps: float) -> tuple[float, bool]:
    """Clamp/fallback degenerate FPS (<=0, non-finite, or >120) to a safe default."""
    if not math.isfinite(raw_fps) or raw_fps <= 0.0 or raw_fps > _MAX_VALID_STREAM_FPS:
        return _DEFAULT_FALLBACK_FPS, True
    return raw_fps, False


def _resolve_output_dirs(
    config: AppConfig,
    output_dir: Optional[str | Path],
) -> tuple[Path, Path, Path]:
    if output_dir is not None:
        base_dir = Path(output_dir)
        snapshots_dir = base_dir / "snapshots"
        reports_dir = base_dir / "reports"
    else:
        base_dir = Path(config.paths.outputs_dir)
        snapshots_dir = Path(config.paths.snapshots_dir)
        reports_dir = Path(config.paths.reports_dir)
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    return base_dir, snapshots_dir, reports_dir


def _resolve_roi_spec(
    config: AppConfig,
    roi_profile: Optional[str] = None,
) -> tuple[np.ndarray, bool, Optional[str]]:
    """Resolve ROI points, whether they are normalized, and the active profile name."""
    profiles = config.video.roi_profiles or {}
    if roi_profile is not None:
        if roi_profile not in profiles:
            available = ", ".join(sorted(profiles.keys())) or "<none>"
            raise ValueError(
                f"Unknown roi_profile '{roi_profile}'. Available profiles: {available}"
            )
        pts = np.asarray(profiles[roi_profile], dtype=np.float64)
        resolved_name: Optional[str] = roi_profile
        is_norm = True
    elif config.video.roi_polygon and len(config.video.roi_polygon) >= 3:
        pts = np.asarray(config.video.roi_polygon, dtype=np.float64)
        resolved_name = None
        is_norm = False
    elif config.video.active_roi_profile is not None:
        active = config.video.active_roi_profile
        if active not in profiles:
            available = ", ".join(sorted(profiles.keys())) or "<none>"
            raise ValueError(
                f"Unknown active_roi_profile '{active}'. Available profiles: {available}"
            )
        pts = np.asarray(profiles[active], dtype=np.float64)
        resolved_name = active
        is_norm = True
    elif config.video.roi_polygon_norm and len(config.video.roi_polygon_norm) >= 3:
        pts = np.asarray(config.video.roi_polygon_norm, dtype=np.float64)
        resolved_name = None
        is_norm = True
    else:
        pts = np.array(
            [
                [0.0, 0.25],
                [1.0, 0.25],
                [1.0, 0.95],
                [0.0, 0.95],
            ],
            dtype=np.float64,
        )
        resolved_name = None
        is_norm = True

    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        raise ValueError(f"Expected ROI polygon of shape (K>=3, 2), got {pts.shape}")
    return pts, is_norm, resolved_name


def _build_roi_polygon(
    roi_points: np.ndarray,
    is_normalized: bool,
    frame_width: int,
    frame_height: int,
) -> np.ndarray:
    """Scale (if normalized) and clip an ROI polygon to (K, 2) int32 pixel coordinates."""
    if is_normalized:
        pts = np.column_stack([roi_points[:, 0] * frame_width, roi_points[:, 1] * frame_height])
    else:
        pts = roi_points.astype(np.float64, copy=False)

    rounded = np.rint(pts).astype(np.int32)
    rounded[:, 0] = np.clip(rounded[:, 0], 0, max(0, frame_width))
    rounded[:, 1] = np.clip(rounded[:, 1], 0, max(0, frame_height))
    return rounded


def _build_roi_mask(polygon: np.ndarray, height: int, width: int) -> np.ndarray:
    """Rasterize a (K, 2) ROI polygon into an (H, W) boolean mask."""
    mask_u8 = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask_u8, [polygon.reshape(-1, 1, 2)], 1)
    return mask_u8 > 0


def _draw_label_pill(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    bg_color: tuple[int, int, int],
    text_color: tuple[int, int, int] = (255, 255, 255),
    font_scale: float = 0.55,
    thickness: int = 1,
) -> None:
    """Draw readable text on a filled rectangular background inside image bounds."""
    h, w = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad = 4
    x = max(0, min(max(0, w - tw - 2 * pad), int(origin[0])))
    y_top = max(0, min(max(0, h - th - baseline - 2 * pad), int(origin[1])))
    y_bot = min(h, y_top + th + baseline + 2 * pad)
    x_right = min(w, x + tw + 2 * pad)
    cv2.rectangle(image, (x, y_top), (x_right, y_bot), bg_color, -1)
    cv2.putText(
        image,
        text,
        (x + pad, y_top + th + pad),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


class VideoLoadingPipeline:
    """Processes JCB timber loading videos via grapple-driven ROI state transitions."""

    def __init__(
        self,
        config: AppConfig,
        detector: Optional[TimberDetector] = None,
    ) -> None:
        self.config = config
        self.detector = detector
        self.homography = build_homography(
            config.geometry.homography_src_points,
            config.geometry.homography_dst_points,
        )
        self._mask_annotator = sv.MaskAnnotator(opacity=0.35)
        self._box_annotator = sv.BoxAnnotator(thickness=2)
        self._label_annotator = sv.LabelAnnotator(text_scale=0.5, text_thickness=1)

    def _ensure_detector(self) -> TimberDetector:
        if self.detector is None:
            self.detector = TimberDetector(self.config.for_video())
        return self.detector

    def _create_roi_zone(
        self,
        roi_polygon: np.ndarray,
    ) -> sv.PolygonZone:
        """Create a supervision PolygonZone triggered if center or bottom-center enters ROI."""
        return sv.PolygonZone(
            polygon=roi_polygon,
            triggering_anchors=(sv.Position.CENTER, sv.Position.BOTTOM_CENTER),
            require_all_anchors=False,
        )

    def _is_grapple_in_roi(
        self,
        grapple_out: DetectionOutput,
        grapple_roi_zone: sv.PolygonZone,
        roi_mask: np.ndarray,
    ) -> bool:
        """Determine whether any grapple detection enters or overlaps the truck bed ROI."""
        if len(grapple_out) == 0:
            return False

        grapple_sv = grapple_out.to_supervision()
        if bool(np.any(grapple_roi_zone.trigger(detections=grapple_sv))):
            return True

        # Fallback mask overlap check in case a grapple enters obliquely along an ROI edge.
        for mask in grapple_out.masks:
            area = int(np.count_nonzero(mask))
            if area > 0 and (np.count_nonzero(mask & roi_mask) / float(area)) >= 0.15:
                return True
        return False

    def _deduplicate_timbers(
        self,
        timber_out: DetectionOutput,
        candidate_indices: list[int],
        height: int,
        width: int,
    ) -> _FilteredTimbers:
        """Sort candidate timber indices by confidence and deduplicate overlapping masks."""
        if not candidate_indices:
            return _FilteredTimbers.empty(height, width)

        sorted_candidates = sorted(
            candidate_indices,
            key=lambda i: float(timber_out.confidences[i]),
            reverse=True,
        )
        dedup_thresh = max(0.50, float(self.config.model.iou_threshold))
        kept_indices: list[int] = []
        kept_masks_list: list[np.ndarray] = []

        for idx in sorted_candidates:
            cand_mask = np.asarray(timber_out.masks[idx], dtype=bool)
            if kept_masks_list:
                kept_stack = np.stack(kept_masks_list, axis=0)
                ious = compute_mask_iou_matrix(cand_mask[None, ...], kept_stack)
                if float(ious.max()) >= dedup_thresh:
                    continue
            kept_indices.append(idx)
            kept_masks_list.append(cand_mask)

        kept_arr = np.asarray(kept_indices, dtype=int)
        return _FilteredTimbers(
            masks=np.stack(kept_masks_list, axis=0).astype(bool, copy=False),
            boxes_xyxy=np.asarray(timber_out.boxes_xyxy[kept_arr], dtype=np.float32),
            confidences=np.asarray(timber_out.confidences[kept_arr], dtype=np.float32),
            class_ids=np.asarray(timber_out.class_ids[kept_arr], dtype=int),
            class_names=[timber_out.class_names[i] for i in kept_indices],
            roles=[timber_out.roles[i] for i in kept_indices],
        )

    def _filter_roi_timbers(
        self,
        timber_out: DetectionOutput,
        roi_zone: sv.PolygonZone,
        roi_mask: np.ndarray,
    ) -> _FilteredTimbers:
        """Filter timber masks inside/overlapping the ROI, enforce min area, and deduplicate."""
        height, width = roi_mask.shape
        if len(timber_out) == 0:
            return _FilteredTimbers.empty(height, width)

        timber_sv = timber_out.to_supervision()
        in_zone = roi_zone.trigger(detections=timber_sv)
        min_area = int(self.config.video.min_timber_area_px)

        candidate_indices: list[int] = []
        for idx in range(len(timber_out)):
            mask = np.asarray(timber_out.masks[idx], dtype=bool)
            area = int(np.count_nonzero(mask))
            if area < min_area or area == 0:
                continue
            overlap_px = int(np.count_nonzero(mask & roi_mask))
            if overlap_px == 0:
                continue
            overlap_ratio = overlap_px / float(area)
            if bool(in_zone[idx]) or overlap_ratio >= 0.25:
                candidate_indices.append(idx)

        return self._deduplicate_timbers(timber_out, candidate_indices, height, width)

    def _extract_grapple_held_timbers(
        self,
        timber_out: DetectionOutput,
        grapple_out: DetectionOutput,
        roi_polygon: np.ndarray,
        height: int,
        width: int,
    ) -> _FilteredTimbers:
        """Extract timber masks held by valid-sized grapples inside/above the truck ROI."""
        if len(timber_out) == 0 or len(grapple_out) == 0:
            return _FilteredTimbers.empty(height, width)

        frame_area = float(height * width)
        expanded_grapple_mask = np.zeros((height, width), dtype=bool)
        for idx in range(len(grapple_out)):
            x1, y1, x2, y2 = [float(v) for v in grapple_out.boxes_xyxy[idx]]
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            if frame_area > 0.0 and (bw * bh) > (_MAX_GRAPPLE_BOX_AREA_RATIO * frame_area):
                # Reject oversized/full-machine grapple boxes that swallow ground logs.
                continue

            bw = max(1.0, bw)
            bh = max(1.0, bh)
            pad_x = max(20.0, 0.30 * bw)
            pad_y = max(20.0, 0.25 * bh)
            ex1 = max(0, int(math.floor(x1 - pad_x)))
            ey1 = max(0, int(math.floor(y1 - pad_y)))
            ex2 = min(width, int(math.ceil(x2 + pad_x)))
            ey2 = min(height, int(math.ceil(y2 + pad_y)))
            if ex2 > ex1 and ey2 > ey1:
                expanded_grapple_mask[ey1:ey2, ex1:ex2] = True

            g_mask = np.asarray(grapple_out.masks[idx], dtype=bool)
            if g_mask.shape == (height, width) and g_mask.any():
                k = max(15, int(round(0.15 * max(bw, bh))) | 1)
                dilated = cv2.dilate(g_mask.astype(np.uint8), np.ones((k, k), dtype=np.uint8)) > 0
                expanded_grapple_mask |= dilated

        if not expanded_grapple_mask.any():
            return _FilteredTimbers.empty(height, width)

        roi_min_x = float(roi_polygon[:, 0].min())
        roi_max_x = float(roi_polygon[:, 0].max())
        roi_max_y = float(roi_polygon[:, 1].max())
        roi_width = max(1.0, roi_max_x - roi_min_x)
        slack = max(16.0, 0.05 * roi_width)

        min_area = int(self.config.video.min_timber_area_px)
        candidate_indices: list[int] = []
        for idx in range(len(timber_out)):
            t_mask = np.asarray(timber_out.masks[idx], dtype=bool)
            ys, xs = np.nonzero(t_mask)
            area = int(xs.size)
            if area < min_area or area == 0:
                continue
            cx = float(xs.mean())
            cy = float(ys.mean())
            if cy > roi_max_y or cx < (roi_min_x - slack) or cx > (roi_max_x + slack):
                continue
            if np.any(t_mask & expanded_grapple_mask):
                candidate_indices.append(idx)

        return self._deduplicate_timbers(timber_out, candidate_indices, height, width)

    def _register_timbers_direct(
        self,
        timbers: _FilteredTimbers,
        timestamp_sec: float,
        snapshot_path: Path,
        next_log_id: int,
    ) -> tuple[list[TimberRecord], list[TimberMeasurement], list[int]]:
        """Measure and register all candidate timbers directly (used for grapple_drop)."""
        new_records: list[TimberRecord] = []
        new_measurements: list[TimberMeasurement] = []
        new_indices: list[int] = []
        log_id = next_log_id

        for idx in range(len(timbers)):
            measurement = measure_timber_mask(
                timbers.masks[idx],
                pixel_to_meter=float(self.config.geometry.pixel_to_meter),
                homography=self.homography,
            )
            if measurement is None:
                continue

            record = TimberRecord(
                log_id=log_id,
                drop_timestamp=round(float(timestamp_sec), 3),
                length_m=round(float(measurement.length_m), 4),
                diameter_cm=round(float(measurement.diameter_cm), 2),
                length_px=round(float(measurement.length_px), 2),
                diameter_px=round(float(measurement.diameter_px), 2),
                size_flag="NORMAL",
                confidence=round(float(timbers.confidences[idx]), 4),
                snapshot_path=str(snapshot_path),
            )
            new_records.append(record)
            new_measurements.append(measurement)
            new_indices.append(idx)
            log_id += 1

        return new_records, new_measurements, new_indices

    def _register_delta_timbers(
        self,
        roi_timbers: _FilteredTimbers,
        prev_clear_masks: np.ndarray,
        timestamp_sec: float,
        snapshot_path: Path,
        next_log_id: int,
    ) -> tuple[list[TimberRecord], list[TimberMeasurement], list[int], np.ndarray]:
        """Compare current ROI timber masks to previous CLEAR masks and log newly added ones."""
        if len(roi_timbers) == 0:
            return [], [], [], prev_clear_masks

        iou_matrix = compute_mask_iou_matrix(roi_timbers.masks, prev_clear_masks)
        delta_thresh = float(self.config.video.delta_iou_threshold)

        new_records: list[TimberRecord] = []
        new_measurements: list[TimberMeasurement] = []
        new_indices: list[int] = []
        log_id = next_log_id

        for idx in range(len(roi_timbers)):
            max_iou = float(iou_matrix[idx].max()) if iou_matrix.shape[1] > 0 else 0.0
            if max_iou >= delta_thresh:
                continue

            measurement = measure_timber_mask(
                roi_timbers.masks[idx],
                pixel_to_meter=float(self.config.geometry.pixel_to_meter),
                homography=self.homography,
            )
            if measurement is None:
                continue

            record = TimberRecord(
                log_id=log_id,
                drop_timestamp=round(float(timestamp_sec), 3),
                length_m=round(float(measurement.length_m), 4),
                diameter_cm=round(float(measurement.diameter_cm), 2),
                length_px=round(float(measurement.length_px), 2),
                diameter_px=round(float(measurement.diameter_px), 2),
                size_flag="NORMAL",
                confidence=round(float(roi_timbers.confidences[idx]), 4),
                snapshot_path=str(snapshot_path),
            )
            new_records.append(record)
            new_measurements.append(measurement)
            new_indices.append(idx)
            log_id += 1

        return new_records, new_measurements, new_indices, roi_timbers.masks

    def _annotate_event_snapshot(
        self,
        frame_bgr: np.ndarray,
        roi_polygon: np.ndarray,
        roi_timbers: _FilteredTimbers,
        grapple_out: DetectionOutput,
        new_records: list[TimberRecord],
        new_measurements: list[TimberMeasurement],
        new_indices: list[int],
        session_id: str,
        state_label: str,
        event_label: str,
        timestamp_sec: float,
        total_logged_so_far: int,
    ) -> np.ndarray:
        """Render supervision detections, ROI polygon, rotated log boxes, and summary overlay."""
        canvas = frame_bgr.copy()

        # Draw ROI polygon overlay first so detections remain crisp on top.
        cv2.polylines(
            canvas,
            [roi_polygon.reshape(-1, 1, 2)],
            isClosed=True,
            color=(255, 220, 0),
            thickness=2,
        )

        # Annotate existing vs newly counted timbers with supervision.
        new_idx_set = set(new_indices)
        if len(roi_timbers) > 0:
            sv_timbers = roi_timbers.to_supervision()
            canvas = self._mask_annotator.annotate(scene=canvas, detections=sv_timbers)
            canvas = self._box_annotator.annotate(scene=canvas, detections=sv_timbers)

            labels: list[str] = []
            new_lookup = {idx: rec for idx, rec in zip(new_indices, new_records)}
            for idx in range(len(roi_timbers)):
                if idx in new_lookup:
                    rec = new_lookup[idx]
                    labels.append(
                        f"NEW #{rec.log_id} {rec.length_m:.2f}m x {rec.diameter_cm:.1f}cm"
                    )
                else:
                    labels.append(f"EXISTING ({roi_timbers.confidences[idx]:.2f})")
            canvas = self._label_annotator.annotate(
                scene=canvas,
                detections=sv_timbers,
                labels=labels,
            )

        if len(grapple_out) > 0:
            sv_grapple = grapple_out.to_supervision()
            canvas = self._box_annotator.annotate(scene=canvas, detections=sv_grapple)
            grapple_labels = [f"grapple {c:.2f}" for c in grapple_out.confidences]
            canvas = self._label_annotator.annotate(
                scene=canvas,
                detections=sv_grapple,
                labels=grapple_labels,
            )

        # Draw rotated minAreaRect contours and clear ID badges for newly registered logs.
        for idx, rec, meas in zip(new_indices, new_records, new_measurements):
            if idx in new_idx_set:
                pts = np.rint(meas.rect_box).astype(np.int32).reshape(-1, 1, 2)
                cv2.drawContours(canvas, [pts], 0, (0, 255, 0), 3)
                cx, cy = int(round(meas.center_xy[0])), int(round(meas.center_xy[1]))
                _draw_label_pill(
                    canvas,
                    f"#{rec.log_id} L={rec.length_m:.2f}m D={rec.diameter_cm:.1f}cm",
                    (max(0, cx - 60), max(0, cy - 12)),
                    bg_color=(0, 140, 0),
                )

        banner = (
            f"Session: {session_id} | State: {state_label} | {event_label} | "
            f"t={timestamp_sec:.2f}s | +{len(new_records)} new | Total: {total_logged_so_far}"
        )
        _draw_label_pill(canvas, banner, (12, 12), bg_color=(20, 20, 20), font_scale=0.6)
        return canvas

    def _record_event_snapshot(
        self,
        frame_bgr: np.ndarray,
        roi_polygon: np.ndarray,
        roi_timbers: _FilteredTimbers,
        grapple_out: DetectionOutput,
        prev_clear_masks: np.ndarray,
        timestamp_sec: float,
        snap_file: Path,
        session_id: str,
        state_label: str,
        event_label: str,
        logs: list[TimberRecord],
        snapshot_paths: list[str],
    ) -> np.ndarray:
        """Register newly added ROI timbers, render debug snapshot, and return updated baseline."""
        new_records, new_meas, new_indices, updated_prev = self._register_delta_timbers(
            roi_timbers=roi_timbers,
            prev_clear_masks=prev_clear_masks,
            timestamp_sec=timestamp_sec,
            snapshot_path=snap_file,
            next_log_id=len(logs) + 1,
        )
        logs.extend(new_records)
        if len(roi_timbers) > 0:
            prev_clear_masks = updated_prev

        annotated_snap = self._annotate_event_snapshot(
            frame_bgr=frame_bgr,
            roi_polygon=roi_polygon,
            roi_timbers=roi_timbers,
            grapple_out=grapple_out,
            new_records=new_records,
            new_measurements=new_meas,
            new_indices=new_indices,
            session_id=session_id,
            state_label=state_label,
            event_label=event_label,
            timestamp_sec=timestamp_sec,
            total_logged_so_far=len(logs),
        )
        cv2.imwrite(str(snap_file), annotated_snap)
        snapshot_paths.append(str(snap_file))
        return prev_clear_masks

    def _record_grapple_drop_snapshot(
        self,
        fallback_frame_bgr: np.ndarray,
        fallback_grapple_out: DetectionOutput,
        peak_held_candidate: Optional[_HeldTimberCache],
        roi_polygon: np.ndarray,
        timestamp_sec: float,
        snap_file: Path,
        session_id: str,
        state_label: str,
        event_label: str,
        logs: list[TimberRecord],
        snapshot_paths: list[str],
    ) -> int:
        """Register grapple-held timbers from LOADING peak frame and save annotated snapshot."""
        height, width = fallback_frame_bgr.shape[:2]
        if peak_held_candidate is not None and len(peak_held_candidate.held_timbers) > 0:
            held_recs, held_meas, held_idx = self._register_timbers_direct(
                timbers=peak_held_candidate.held_timbers,
                timestamp_sec=timestamp_sec,
                snapshot_path=snap_file,
                next_log_id=len(logs) + 1,
            )
            logs.extend(held_recs)
            annotated_snap = self._annotate_event_snapshot(
                frame_bgr=peak_held_candidate.frame_bgr,
                roi_polygon=roi_polygon,
                roi_timbers=peak_held_candidate.held_timbers,
                grapple_out=peak_held_candidate.grapple_out,
                new_records=held_recs,
                new_measurements=held_meas,
                new_indices=held_idx,
                session_id=session_id,
                state_label=state_label,
                event_label=event_label,
                timestamp_sec=timestamp_sec,
                total_logged_so_far=len(logs),
            )
        else:
            held_recs = []
            annotated_snap = self._annotate_event_snapshot(
                frame_bgr=fallback_frame_bgr,
                roi_polygon=roi_polygon,
                roi_timbers=_FilteredTimbers.empty(height, width),
                grapple_out=fallback_grapple_out,
                new_records=[],
                new_measurements=[],
                new_indices=[],
                session_id=session_id,
                state_label=state_label,
                event_label=event_label,
                timestamp_sec=timestamp_sec,
                total_logged_so_far=len(logs),
            )
        cv2.imwrite(str(snap_file), annotated_snap)
        snapshot_paths.append(str(snap_file))
        return len(held_recs)

    def _annotate_video_frame(
        self,
        frame_bgr: np.ndarray,
        roi_polygon: np.ndarray,
        det_out: DetectionOutput,
        state: LoadingState,
        timestamp_sec: float,
        total_count: int,
    ) -> np.ndarray:
        """Render lightweight live state overlay when save_annotated_video is enabled."""
        canvas = frame_bgr.copy()
        cv2.polylines(
            canvas,
            [roi_polygon.reshape(-1, 1, 2)],
            isClosed=True,
            color=(255, 220, 0),
            thickness=2,
        )
        if len(det_out) > 0:
            sv_det = det_out.to_supervision()
            canvas = self._mask_annotator.annotate(scene=canvas, detections=sv_det)
            canvas = self._box_annotator.annotate(scene=canvas, detections=sv_det)
        _draw_label_pill(
            canvas,
            f"State: {state.value} | t={timestamp_sec:.2f}s | Count: {total_count}",
            (12, 12),
            bg_color=(20, 20, 20),
            font_scale=0.6,
        )
        return canvas

    def process_video(
        self,
        video_path: str | Path,
        output_dir: Optional[str | Path] = None,
        session_id: Optional[str] = None,
        max_seconds: Optional[float] = None,
        roi_profile: Optional[str] = None,
        on_frame: Optional[Callable[[np.ndarray, str, float, int], bool]] = None,
        live: bool = False,
    ) -> TruckSessionReport:
        """Analyze a JCB timber loading video or RTSP/HTTP stream and save snapshots + JSON report.

        ``on_frame(annotated_bgr, state, timestamp_sec, count)`` is called after each
        analyzed frame; returning False stops the run and still writes the report.
        ``live`` analyzes only the newest frame and times events by the wall clock.
        """
        if max_seconds is not None and max_seconds <= 0.0:
            raise ValueError(f"max_seconds must be positive when provided, got {max_seconds}")

        # "auto" picks the side-view profile that matches the picture's shape once the first
        # frame is read; until then the generic ROI stands in.
        auto_roi = roi_profile == ROI_PROFILE_AUTO
        roi_points, roi_is_norm, resolved_roi_profile = _resolve_roi_spec(
            self.config,
            roi_profile=None if auto_roi else roi_profile,
        )

        is_stream = _is_stream_url(video_path)
        if is_stream:
            source_str = str(video_path).strip()
        else:
            src_path = Path(video_path)
            if not src_path.exists():
                raise FileNotFoundError(f"Video file not found: {src_path}")
            source_str = str(src_path)

        sess_id = (
            _sanitize_session_id(session_id)
            if session_id
            else _default_session_id(video_path, is_stream=is_stream)
        )
        base_out_dir, snapshots_dir, reports_dir = _resolve_output_dirs(self.config, output_dir)
        detector = self._ensure_detector()

        public_source = redact_url(source_str) if is_stream else source_str
        cap = _LatestFrameCapture(source_str) if live else cv2.VideoCapture(source_str)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open video capture for: {public_source}")

        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        source_fps, fps_clamped = _normalize_stream_fps(raw_fps)
        target_fps = float(self.config.video.target_fps)
        frame_step = max(1, int(round(source_fps / target_fps)))
        effective_fps = source_fps / float(frame_step)
        clear_hold_frames = max(
            1,
            int(math.ceil(float(self.config.video.clear_hold_seconds) * target_fps)),
        )

        roi_polygon: Optional[np.ndarray] = None
        grapple_roi_zone: Optional[sv.PolygonZone] = None
        timber_roi_zone: Optional[sv.PolygonZone] = None
        roi_mask: Optional[np.ndarray] = None
        prev_clear_masks: Optional[np.ndarray] = None
        video_writer: Optional[cv2.VideoWriter] = None
        annotated_video_path: Optional[Path] = None

        state = LoadingState.IDLE
        outside_clear_frames = 0
        clear_events_count = 0
        sampled_frames_count = 0
        total_frames_read = 0
        grapple_seen_frames = 0
        grapple_roi_frames = 0
        pan_paused_frames = 0
        stopped_by_max_seconds = False
        stopped_by_request = False
        started_at = time.monotonic()
        next_due = started_at
        outside_since = 0.0
        counting_mode = str(self.config.video.counting_mode)
        event_count_sources: list[str] = []
        bed_delta_logged = 0
        grapple_drop_logged = 0
        state_transitions: list[dict[str, Any]] = []

        prev_gray_small: Optional[np.ndarray] = None
        hann_window = cv2.createHanningWindow(_PAN_DOWNSCALE_WH, cv2.CV_32F)

        logs: list[TimberRecord] = []
        snapshot_paths: list[str] = []
        last_sampled_cache: Optional[_SampledFrameCache] = None
        last_timber_cache: Optional[_SampledFrameCache] = None
        last_unoccluded_timber_cache: Optional[_SampledFrameCache] = None
        peak_held_candidate: Optional[_HeldTimberCache] = None
        empty_grapple_samples = 0  # samples in a row with the grapple seen holding nothing

        frame_idx = 0
        frame_h = 0
        frame_w = 0

        try:
            while True:
                if live:
                    time.sleep(max(0.0, next_due - time.monotonic()))
                    next_due = time.monotonic() + 1.0 / target_fps
                    timestamp_sec = time.monotonic() - started_at
                else:
                    timestamp_sec = float(frame_idx) / source_fps
                if max_seconds is not None and timestamp_sec >= float(max_seconds):
                    stopped_by_max_seconds = True
                    break

                if not live and frame_idx % frame_step != 0:
                    grabbed = cap.grab()
                    if not grabbed:
                        break
                    total_frames_read += 1
                    frame_idx += 1
                    continue

                ret, frame_bgr = cap.read()
                if not ret or frame_bgr is None:
                    break

                total_frames_read += 1
                sampled_frames_count += 1

                if roi_polygon is None:
                    frame_h, frame_w = frame_bgr.shape[:2]
                    if auto_roi:
                        roi_points, roi_is_norm, resolved_roi_profile = _resolve_roi_spec(
                            self.config,
                            roi_profile="landscape_side" if frame_w >= frame_h else "portrait_side",
                        )
                    roi_polygon = _build_roi_polygon(roi_points, roi_is_norm, frame_w, frame_h)
                    grapple_roi_zone = self._create_roi_zone(roi_polygon)
                    timber_roi_zone = self._create_roi_zone(roi_polygon)
                    roi_mask = _build_roi_mask(roi_polygon, frame_h, frame_w)
                    prev_clear_masks = np.zeros((0, frame_h, frame_w), dtype=bool)

                    if self.config.video.save_annotated_video:
                        annotated_video_path = base_out_dir / f"{sess_id}_annotated.mp4"
                        annotated_video_path.parent.mkdir(parents=True, exist_ok=True)
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        video_writer = cv2.VideoWriter(
                            str(annotated_video_path),
                            fourcc,
                            effective_fps,
                            (frame_w, frame_h),
                        )

                assert grapple_roi_zone is not None and timber_roi_zone is not None and roi_mask is not None
                assert prev_clear_masks is not None

                curr_gray_small = cv2.resize(
                    cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY),
                    _PAN_DOWNSCALE_WH,
                    interpolation=cv2.INTER_AREA,
                ).astype(np.float32)
                is_pan = _detect_camera_pan(
                    prev_gray_small=prev_gray_small,
                    curr_gray_small=curr_gray_small,
                    hann_window=hann_window,
                    frame_width=frame_w,
                    frame_height=frame_h,
                )
                prev_gray_small = curr_gray_small

                det_out = detector.detect_frame(
                    frame_bgr,
                    target_roles=("timber", "grapple"),
                )
                grapple_out = det_out.filter_by_role("grapple")
                timber_out = det_out.filter_by_role("timber")

                if len(grapple_out) > 0:
                    grapple_seen_frames += 1

                grapple_in_roi = self._is_grapple_in_roi(
                    grapple_out=grapple_out,
                    grapple_roi_zone=grapple_roi_zone,
                    roi_mask=roi_mask,
                )
                if grapple_in_roi:
                    grapple_roi_frames += 1

                roi_timbers = self._filter_roi_timbers(
                    timber_out=timber_out,
                    roi_zone=timber_roi_zone,
                    roi_mask=roi_mask,
                )

                cached = _SampledFrameCache(
                    frame_bgr=frame_bgr,
                    frame_index=frame_idx,
                    timestamp_sec=timestamp_sec,
                    grapple_out=grapple_out,
                    roi_timbers=roi_timbers,
                    grapple_in_roi=grapple_in_roi,
                )
                last_sampled_cache = cached
                if not is_pan and len(roi_timbers) > 0:
                    last_timber_cache = cached
                    if not grapple_in_roi:
                        last_unoccluded_timber_cache = cached

                display_state = state
                if is_pan:
                    pan_paused_frames += 1
                    outside_clear_frames = 0
                    prev_clear_masks = np.zeros((0, frame_h, frame_w), dtype=bool)
                else:
                    if state == LoadingState.IDLE:
                        if grapple_in_roi:
                            state = LoadingState.LOADING
                            outside_clear_frames = 0
                            peak_held_candidate = None
                            display_state = state
                            state_transitions.append(
                                {
                                    "frame_index": frame_idx,
                                    "timestamp_sec": round(timestamp_sec, 3),
                                    "from": LoadingState.IDLE.value,
                                    "to": LoadingState.LOADING.value,
                                }
                            )

                    if state == LoadingState.LOADING:
                        if counting_mode in ("grapple_drop", "hybrid"):
                            held_timbers = self._extract_grapple_held_timbers(
                                timber_out=timber_out,
                                grapple_out=grapple_out,
                                roi_polygon=roi_polygon,
                                height=frame_h,
                                width=frame_w,
                            )
                            seen_empty = len(grapple_out) > 0 and len(held_timbers) == 0
                            empty_grapple_samples = empty_grapple_samples + 1 if seen_empty else 0
                            if len(held_timbers) > 0:
                                score = (len(held_timbers), float(held_timbers.confidences.sum()))
                                if peak_held_candidate is None or score > peak_held_candidate.score:
                                    peak_held_candidate = _HeldTimberCache(
                                        frame_bgr=frame_bgr,
                                        frame_index=frame_idx,
                                        timestamp_sec=timestamp_sec,
                                        grapple_out=grapple_out,
                                        held_timbers=held_timbers,
                                        score=score,
                                    )

                        if grapple_in_roi:
                            outside_clear_frames = 0
                        else:
                            outside_clear_frames += 1
                            if outside_clear_frames == 1:
                                outside_since = timestamp_sec
                            # Live frames arrive at the speed of inference, so hold by time.
                            hold_done = (
                                timestamp_sec - outside_since
                                >= float(self.config.video.clear_hold_seconds)
                                if live
                                else outside_clear_frames >= clear_hold_frames
                            )
                            if hold_done:
                                clear_events_count += 1
                                display_state = LoadingState.CLEAR
                                snap_file = snapshots_dir / f"{sess_id}_clear_{clear_events_count}.jpg"

                                event_source = "bed_delta"
                                use_grapple_drop = counting_mode == "grapple_drop"
                                if not use_grapple_drop:
                                    prev_count_before = len(logs)
                                    prev_clear_masks = self._record_event_snapshot(
                                        frame_bgr=frame_bgr,
                                        roi_polygon=roi_polygon,
                                        roi_timbers=roi_timbers,
                                        grapple_out=grapple_out,
                                        prev_clear_masks=prev_clear_masks,
                                        timestamp_sec=timestamp_sec,
                                        snap_file=snap_file,
                                        session_id=sess_id,
                                        state_label=LoadingState.CLEAR.value,
                                        event_label=f"CLEAR #{clear_events_count}",
                                        logs=logs,
                                        snapshot_paths=snapshot_paths,
                                    )
                                    delta_added = len(logs) - prev_count_before
                                    if delta_added > 0:
                                        bed_delta_logged += delta_added
                                    elif (
                                        counting_mode == "hybrid"
                                        and peak_held_candidate is not None
                                        and len(peak_held_candidate.held_timbers) > 0
                                    ):
                                        snapshot_paths.pop()
                                        use_grapple_drop = True

                                if use_grapple_drop:
                                    event_source = "grapple_drop"
                                    grapple_drop_logged += self._record_grapple_drop_snapshot(
                                        fallback_frame_bgr=frame_bgr,
                                        fallback_grapple_out=grapple_out,
                                        peak_held_candidate=peak_held_candidate,
                                        roi_polygon=roi_polygon,
                                        timestamp_sec=timestamp_sec,
                                        snap_file=snap_file,
                                        session_id=sess_id,
                                        state_label=LoadingState.CLEAR.value,
                                        event_label=f"CLEAR #{clear_events_count} (GRAPPLE DROP)",
                                        logs=logs,
                                        snapshot_paths=snapshot_paths,
                                    )

                                event_count_sources.append(event_source)
                                state_transitions.append(
                                    {
                                        "frame_index": frame_idx,
                                        "timestamp_sec": round(timestamp_sec, 3),
                                        "from": LoadingState.LOADING.value,
                                        "to": LoadingState.CLEAR.value,
                                        "clear_event_index": clear_events_count,
                                        "count_source": event_source,
                                    }
                                )

                                # Reset to IDLE so subsequent loading drops trigger new cycles.
                                state = LoadingState.IDLE
                                outside_clear_frames = 0
                                peak_held_candidate = None

                if video_writer is not None or on_frame is not None:
                    annotated_frame = self._annotate_video_frame(
                        frame_bgr=frame_bgr,
                        roi_polygon=roi_polygon,
                        det_out=det_out,
                        state=display_state,
                        timestamp_sec=timestamp_sec,
                        total_count=len(logs),
                    )
                    if video_writer is not None:
                        video_writer.write(annotated_frame)
                    if on_frame is not None and not on_frame(
                        annotated_frame, display_state.value, timestamp_sec, len(logs)
                    ):
                        stopped_by_request = True
                        break

                frame_idx += 1
        finally:
            cap.release()
            if video_writer is not None:
                video_writer.release()

        fallback_used = False
        fallback_reason: Optional[str] = None

        if clear_events_count == 0:
            fallback_used = True
            if counting_mode == "grapple_drop":
                fallback_candidate = None
            elif last_unoccluded_timber_cache is not None:
                fallback_candidate = last_unoccluded_timber_cache
            elif last_sampled_cache is not None and len(last_sampled_cache.roi_timbers) > 0:
                fallback_candidate = last_sampled_cache
            else:
                fallback_candidate = last_timber_cache

            if fallback_candidate is not None and roi_polygon is not None:
                fallback_reason = "no_clear_event_before_eof_with_roi_timbers"
                snap_file = snapshots_dir / f"{sess_id}_clear_fallback.jpg"
                assert prev_clear_masks is not None
                prev_clear_masks = self._record_event_snapshot(
                    frame_bgr=fallback_candidate.frame_bgr,
                    roi_polygon=roi_polygon,
                    roi_timbers=fallback_candidate.roi_timbers,
                    grapple_out=fallback_candidate.grapple_out,
                    prev_clear_masks=prev_clear_masks,
                    timestamp_sec=fallback_candidate.timestamp_sec,
                    snap_file=snap_file,
                    session_id=sess_id,
                    state_label=f"{state.value} (EOF FALLBACK)",
                    event_label="FALLBACK",
                    logs=logs,
                    snapshot_paths=snapshot_paths,
                )
                bed_delta_logged += len(logs)
                event_count_sources.append("bed_delta")
            elif (
                counting_mode in ("grapple_drop", "hybrid")
                and peak_held_candidate is not None
                and roi_polygon is not None
            ):
                fallback_reason = "no_clear_event_before_eof_with_grapple_held_timbers"
                snap_file = snapshots_dir / f"{sess_id}_clear_fallback.jpg"
                grapple_drop_logged += self._record_grapple_drop_snapshot(
                    fallback_frame_bgr=peak_held_candidate.frame_bgr,
                    fallback_grapple_out=peak_held_candidate.grapple_out,
                    peak_held_candidate=peak_held_candidate,
                    roi_polygon=roi_polygon,
                    timestamp_sec=peak_held_candidate.timestamp_sec,
                    snap_file=snap_file,
                    session_id=sess_id,
                    state_label=f"{state.value} (EOF FALLBACK)",
                    event_label="FALLBACK (GRAPPLE DROP)",
                    logs=logs,
                    snapshot_paths=snapshot_paths,
                )
                event_count_sources.append("grapple_drop")
            elif sampled_frames_count == 0:
                fallback_reason = "no_frames_decoded"
            else:
                fallback_reason = "no_clear_event_and_no_roi_timbers"
        elif (
            state == LoadingState.LOADING
            and counting_mode in ("grapple_drop", "hybrid")
            and empty_grapple_samples >= 2  # one missed log must not count as released
            and peak_held_candidate is not None
            and roi_polygon is not None
        ):
            # The video ended after the grapple put its logs down but before it moved away.
            fallback_used = True
            fallback_reason = "video_ended_after_grapple_let_go"
            snap_file = snapshots_dir / f"{sess_id}_clear_fallback.jpg"
            grapple_drop_logged += self._record_grapple_drop_snapshot(
                fallback_frame_bgr=peak_held_candidate.frame_bgr,
                fallback_grapple_out=peak_held_candidate.grapple_out,
                peak_held_candidate=peak_held_candidate,
                roi_polygon=roi_polygon,
                timestamp_sec=peak_held_candidate.timestamp_sec,
                snap_file=snap_file,
                session_id=sess_id,
                state_label=f"{state.value} (END OF VIDEO)",
                event_label="END OF VIDEO (GRAPPLE DROP)",
                logs=logs,
                snapshot_paths=snapshot_paths,
            )
            event_count_sources.append("grapple_drop")

        lengths = [float(rec.length_m) for rec in logs]
        diameters = [float(rec.diameter_cm) for rec in logs]
        median_length_m, median_diameter_cm, size_flags = classify_batch_sizes(
            lengths=lengths,
            diameters=diameters,
            short_ratio=float(self.config.geometry.short_length_ratio),
            thin_ratio=float(self.config.geometry.thin_diameter_ratio),
        )
        for rec, flag in zip(logs, size_flags):
            rec.size_flag = flag

        if not math.isfinite(median_length_m):
            median_length_m = 0.0
        if not math.isfinite(median_diameter_cm):
            median_diameter_cm = 0.0

        smaller_count = sum(1 for rec in logs if rec.size_flag != "NORMAL")
        report_file = reports_dir / f"{sess_id}_video_report.json"

        if counting_mode == "grapple_drop" or (grapple_drop_logged > 0 and bed_delta_logged == 0):
            count_source = "grapple_drop"
        elif grapple_drop_logged > bed_delta_logged:
            count_source = "grapple_drop"
        else:
            count_source = "bed_delta"

        metadata: dict[str, Any] = {
            "source_fps": round(source_fps, 3),
            "raw_source_fps": round(raw_fps, 3) if math.isfinite(raw_fps) else None,
            "fps_clamped": fps_clamped,
            "target_fps": target_fps,
            "effective_fps": round(effective_fps, 3),
            "frame_step": frame_step,
            "frame_size": [frame_w, frame_h],
            "is_stream": is_stream,
            "max_seconds": max_seconds,
            "stopped_by_max_seconds": stopped_by_max_seconds,
            "stopped_by_request": stopped_by_request,
            # The camera went away before anyone stopped the run, so the count may be only part of it.
            "source_lost": live and not (stopped_by_request or stopped_by_max_seconds),
            "live": live,
            "roi_profile": resolved_roi_profile,
            "roi_polygon": roi_polygon.tolist() if roi_polygon is not None else [],
            "counting_mode": counting_mode,
            "detector_mode": getattr(detector, "mode", None),  # model that produced this count
            "count_source": count_source,
            "event_count_sources": event_count_sources,
            "bed_delta_logged": bed_delta_logged,
            "grapple_drop_logged": grapple_drop_logged,
            "clear_hold_frames": clear_hold_frames,
            "total_frames_read": total_frames_read,
            "sampled_frames": sampled_frames_count,
            "grapple_seen_frames": grapple_seen_frames,
            "grapple_roi_frames": grapple_roi_frames,
            "pan_paused_frames": pan_paused_frames,
            "clear_events_count": clear_events_count,
            "final_state": state.value,
            "fallback_used": fallback_used,
            "fallback_reason": fallback_reason,
            "homography_enabled": self.homography is not None,
            "state_transitions": state_transitions,
        }

        report = TruckSessionReport(
            session_id=sess_id,
            source_file=public_source,
            total_count=len(logs),
            median_length_m=round(float(median_length_m), 4),
            median_diameter_cm=round(float(median_diameter_cm), 2),
            smaller_than_batch_count=smaller_count,
            logs=logs,
            snapshot_paths=snapshot_paths,
            annotated_video_path=str(annotated_video_path) if annotated_video_path else None,
            report_path=str(report_file),
            metadata=metadata,
        )
        report_file.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return report
