"""Object detection and instance segmentation wrapper for timber loading CV."""

from __future__ import annotations

from dataclasses import dataclass
import errno
import hashlib
import logging
import math
from pathlib import Path
import threading
from typing import Any, Iterator, Optional

import cv2
import numpy as np
import supervision as sv
import torch

try:
    from src.sam_decoder import decode_near_points
    from src.schemas import AppConfig
except ImportError:  # pragma: no cover - supports running with src/ on sys.path
    from sam_decoder import decode_near_points
    from schemas import AppConfig

logger = logging.getLogger(__name__)

_FAINT_BOX_CONFIDENCE = 0.002  # see faint_boxes: a hint of where round things are, never a count
_SAM_WINDOW_MAX = 0.8  # of the mask's side: a larger window leaves too little outside to mark a piece as too large
_SAM_POINTS_PER_CALL = 32  # SAM prompts per call; bounds the memory of the masks (see masks_at_points)

VALID_ROLES = ("timber", "grapple", "rear_log_end")

_ROLE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "grapple": ("grapple", "claw", "bucket", "arm", "jcb", "excavator", "crane"),
    "rear_log_end": ("rear", "end", "cross section", "cross_section", "stump", "circular"),
    "timber": ("timber", "log", "trunk", "wood", "pole"),
}


@dataclass
class DetectionOutput:
    """Container for instance masks, boxes, scores, and canonical roles."""

    masks: np.ndarray  # shape (N, H, W), dtype bool
    boxes_xyxy: np.ndarray  # shape (N, 4), dtype float32
    confidences: np.ndarray  # shape (N,), dtype float32
    class_ids: np.ndarray  # shape (N,), dtype int
    class_names: list[str]
    roles: list[str]  # each in {"timber", "grapple", "rear_log_end"}

    def __len__(self) -> int:
        return int(self.boxes_xyxy.shape[0])

    @classmethod
    def empty(cls, height: int, width: int) -> DetectionOutput:
        """Create an empty DetectionOutput matching image dimensions."""
        h = max(0, int(height))
        w = max(0, int(width))
        return cls(
            masks=np.zeros((0, h, w), dtype=bool),
            boxes_xyxy=np.zeros((0, 4), dtype=np.float32),
            confidences=np.zeros((0,), dtype=np.float32),
            class_ids=np.zeros((0,), dtype=int),
            class_names=[],
            roles=[],
        )

    def filter_by_role(self, role: str) -> DetectionOutput:
        """Return a new DetectionOutput containing only detections for `role`."""
        h, w = self.masks.shape[1:] if self.masks.ndim == 3 else (0, 0)
        indices = [idx for idx, item_role in enumerate(self.roles) if item_role == role]
        if not indices:
            return DetectionOutput.empty(h, w)

        idx_arr = np.asarray(indices, dtype=int)
        return DetectionOutput(
            masks=self.masks[idx_arr].astype(bool, copy=False),
            boxes_xyxy=self.boxes_xyxy[idx_arr].astype(np.float32, copy=False),
            confidences=self.confidences[idx_arr].astype(np.float32, copy=False),
            class_ids=self.class_ids[idx_arr].astype(int, copy=False),
            class_names=[self.class_names[i] for i in indices],
            roles=[self.roles[i] for i in indices],
        )

    def to_supervision(self) -> sv.Detections:
        """Convert detections to supervision.Detections with metadata fields."""
        if len(self) == 0:
            return sv.Detections(
                xyxy=np.empty((0, 4), dtype=np.float32),
                mask=None,
                confidence=np.empty((0,), dtype=np.float32),
                class_id=np.empty((0,), dtype=int),
                data={
                    "class_name": np.empty((0,), dtype=object),
                    "role": np.empty((0,), dtype=object),
                },
            )

        return sv.Detections(
            xyxy=np.asarray(self.boxes_xyxy, dtype=np.float32),
            mask=np.asarray(self.masks, dtype=bool),
            confidence=np.asarray(self.confidences, dtype=np.float32),
            class_id=np.asarray(self.class_ids, dtype=int),
            data={
                "class_name": np.asarray(self.class_names, dtype=object),
                "role": np.asarray(self.roles, dtype=object),
            },
        )


_OUT_OF_MEMORY_MARKERS = ("not enough memory", "out of memory", "bad alloc", "insufficient memory")
OUT_OF_MEMORY_MESSAGE = "The computer is out of memory. Close other programs and try again."


def is_out_of_memory(exc: Optional[BaseException]) -> bool:
    """True if ``exc``, or anything that led to it, was a failed memory allocation.

    Libraries often hide the allocation failure behind a later error, such as an
    ``EOFError`` while CLIP retries reading its weights.
    """
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, MemoryError):
            return True
        if any(marker in str(exc).lower() for marker in _OUT_OF_MEMORY_MARKERS):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


PROMPT_CACHE_DIR = Path(__file__).resolve().parent.parent / "models" / "prompt_cache"


def apply_prompts(
    model: Any,
    weights_name: str,
    prompts: list[str],
    cache_dir: Optional[Path] = None,
) -> None:
    """Point an open-vocabulary model at ``prompts``, reusing saved text embeddings.

    Turning words into embeddings needs the CLIP text model, which takes far more
    memory than detection itself. The result never changes for the same weights
    and words, so it is computed once and then read from disk.
    """
    key = "\n".join([Path(weights_name).name, *prompts])
    cache_file = (cache_dir or PROMPT_CACHE_DIR) / f"{hashlib.sha1(key.encode()).hexdigest()}.pt"
    core = getattr(model, "model", None)

    if core is not None and cache_file.is_file():
        try:
            features = torch.load(cache_file, map_location="cpu", weights_only=True)
            # The same three assignments YOLOWorld.set_classes makes, minus CLIP.
            core.txt_feats = features.to(next(core.parameters()).device)
            core.model[-1].nc = len(prompts)
            core.names = list(prompts)
            model.predictor = None
            return
        except Exception as exc:  # pragma: no cover - damaged or incompatible cache
            logger.warning("Ignoring prompt cache %s: %s", cache_file, exc)

    model.set_classes(prompts)
    features = getattr(core, "txt_feats", None)
    if isinstance(features, torch.Tensor):
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            torch.save(features.detach().cpu(), cache_file)
        except OSError as exc:  # pragma: no cover - read-only models folder
            logger.warning("Could not save prompt cache %s: %s", cache_file, exc)


DISK_FULL_MESSAGE = "The disk is full. Free some space and try again."


def is_disk_full(exc: Optional[BaseException]) -> bool:
    """True if ``exc``, or anything that led to it, was a write to a full disk."""
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _resolve_weights_path(weights: str) -> str:
    """Resolve local weight path (direct or under models/) or return identifier for hub download."""
    candidate = Path(weights)
    if candidate.exists():
        return str(candidate)
    models_candidate = Path("models") / weights
    if models_candidate.exists():
        return str(models_candidate)
    return weights


def _clip_boxes_xyxy(boxes_xyxy: np.ndarray, width: int, height: int) -> np.ndarray:
    """Clip (N, 4) xyxy boxes to valid pixel coordinates within frame dimensions."""
    clipped = np.asarray(boxes_xyxy, dtype=np.float32).copy()
    if clipped.size == 0:
        return clipped.reshape((0, 4))
    clipped[:, [0, 2]] = np.clip(clipped[:, [0, 2]], 0.0, float(width))
    clipped[:, [1, 3]] = np.clip(clipped[:, [1, 3]], 0.0, float(height))
    return clipped


def _single_box_mask(box_xyxy: np.ndarray, height: int, width: int) -> np.ndarray:
    """Create a single (H, W) boolean rectangular mask from one xyxy box."""
    mask = np.zeros((height, width), dtype=bool)
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy[:4]]
    x1 = max(0, min(width, x1))
    x2 = max(0, min(width, x2))
    y1 = max(0, min(height, y1))
    y2 = max(0, min(height, y2))
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = True
    return mask


def _boxes_to_rectangular_masks(boxes_xyxy: np.ndarray, height: int, width: int) -> np.ndarray:
    """Convert (N, 4) xyxy boxes into fallback rectangular boolean masks of shape (N, H, W)."""
    n = len(boxes_xyxy)
    if n == 0:
        return np.zeros((0, height, width), dtype=bool)
    masks = np.zeros((n, height, width), dtype=bool)
    for idx, box in enumerate(boxes_xyxy):
        masks[idx] = _single_box_mask(box, height, width)
    return masks


def _resize_mask_if_needed(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resize a 2D mask to (height, width) boolean if its spatial shape differs."""
    if mask.shape == (height, width):
        return mask > 0.5
    resized = cv2.resize(
        mask.astype(np.float32, copy=False),
        (width, height),
        interpolation=cv2.INTER_NEAREST,
    )
    return resized > 0.5


def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between (N, 4) and (M, 4) xyxy boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    ax1, ay1, ax2, ay2 = np.split(boxes_a, 4, axis=1)
    bx1, by1, bx2, by2 = np.split(boxes_b, 4, axis=1)

    inter_x1 = np.maximum(ax1, bx1.T)
    inter_y1 = np.maximum(ay1, by1.T)
    inter_x2 = np.minimum(ax2, bx2.T)
    inter_y2 = np.minimum(ay2, by2.T)

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b.T - inter_area
    return np.where(union > 0.0, inter_area / union, 0.0).astype(np.float32)


def _masks_to_boxes(masks: np.ndarray) -> np.ndarray:
    """Compute tight xyxy bounding boxes for (M, H, W) boolean masks."""
    boxes = np.zeros((len(masks), 4), dtype=np.float32)
    for idx, mask in enumerate(masks):
        ys, xs = np.where(mask)
        if xs.size > 0 and ys.size > 0:
            boxes[idx] = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
    return boxes


class TimberDetector:
    """Unified zero-shot (YOLO-World + SAM) and custom (YOLO-seg) detector."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        device_pref = (config.hardware.device or "auto").strip().lower()
        self.device = (
            "cuda"
            if torch.cuda.is_available() and device_pref in ("auto", "cuda")
            else "cpu"
        )
        self.is_fp16 = bool(self.device == "cuda" and config.hardware.use_fp16)
        self.mode = config.model.mode

        if self.mode not in ("zero_shot", "custom"):
            raise ValueError(
                f"Unsupported model.mode '{self.mode}'; expected 'zero_shot' or 'custom'."
            )

        self._infer_lock = threading.Lock()
        self._active_prompts: Optional[tuple[str, ...]] = None
        self._builtin_vocabulary: Optional[tuple[torch.Tensor, int, Any]] = None
        self.detector_model: Any = None
        self.sam_model: Any = None
        self.sam_is_fastsam: bool = False

        if self.mode == "custom":
            self._init_custom_model()
        else:
            self._init_zero_shot_models()

    def _init_custom_model(self) -> None:
        from ultralytics import YOLO

        weights_path = Path(self.config.model.custom_weights_path)
        if not weights_path.exists():
            raise FileNotFoundError(
                f"Custom weights file not found: {weights_path}. "
                "Place best.pt at the configured path or set model.mode='zero_shot'."
            )
        logger.info("Loading custom YOLO model from %s on %s", weights_path, self.device)
        self.detector_model = YOLO(str(weights_path))

    def _init_zero_shot_models(self) -> None:
        from ultralytics import YOLO, YOLOWorld

        yolo_weights = _resolve_weights_path(self.config.model.yolo_world_weights)
        candidates: list[tuple[str, Any, str]] = [
            ("YOLOWorld", YOLOWorld, yolo_weights),
            ("YOLO", YOLO, yolo_weights),
        ]
        if Path(yolo_weights).name != "yolov8s-world.pt":
            candidates.append(("YOLOWorld", YOLOWorld, "yolov8s-world.pt"))

        last_exc: Optional[Exception] = None
        for loader_name, loader_cls, weights in candidates:
            try:
                logger.info(
                    "Loading zero-shot detector %s(%s) on %s",
                    loader_name,
                    weights,
                    self.device,
                )
                self.detector_model = loader_cls(weights)
                break
            except Exception as exc:  # pragma: no cover - fallback path
                last_exc = exc
                logger.warning("Failed loading %s(%s): %s", loader_name, weights, exc)

        if self.detector_model is None:
            raise RuntimeError(
                f"Could not load zero-shot detector '{yolo_weights}': {last_exc}"
            ) from last_exc

        core = getattr(self.detector_model, "model", None)
        features = getattr(core, "txt_feats", None)
        if isinstance(features, torch.Tensor):  # kept because setting our own prompts replaces it
            self._builtin_vocabulary = (features.detach().clone(), int(core.model[-1].nc), core.names)
        self._init_sam_model()

    def _init_sam_model(self) -> None:
        from ultralytics import FastSAM, SAM

        sam_weights = _resolve_weights_path(self.config.model.sam_weights)
        try:
            logger.info("Loading SAM segmentation model '%s' on %s", sam_weights, self.device)
            self.sam_model = SAM(sam_weights)
            self.sam_is_fastsam = False
            return
        except Exception as exc:  # pragma: no cover - fallback path
            logger.warning(
                "Failed loading SAM('%s'): %s. Trying FastSAM fallback.", sam_weights, exc
            )

        try:
            self.sam_model = FastSAM(_resolve_weights_path("FastSAM-s.pt"))
            self.sam_is_fastsam = True
            logger.info("Loaded FastSAM-s.pt fallback on %s", self.device)
        except Exception as exc:  # pragma: no cover - fallback path
            logger.warning(
                "Failed loading FastSAM fallback (%s); falling back to rectangular box masks.",
                exc,
            )
            self.sam_model = None
            self.sam_is_fastsam = False

    def _build_prompt_mapping(self, target_roles: tuple[str, ...]) -> tuple[list[str], list[str]]:
        """Collect unique text prompts and aligned canonical roles for `target_roles`."""
        prompts: list[str] = []
        prompt_roles: list[str] = []
        seen: set[str] = set()

        for role in target_roles:
            role_prompts = self.config.model.classes.get(role, [])
            if not role_prompts:
                logger.warning("No prompts configured for role '%s'", role)
                continue
            for prompt in role_prompts:
                normalized = prompt.strip()
                if not normalized or normalized.lower() in seen:
                    continue
                seen.add(normalized.lower())
                prompts.append(normalized)
                prompt_roles.append(role)

        return prompts, prompt_roles

    def _map_custom_class_to_role(self, class_name: str) -> str:
        """Map a custom model's class label to a canonical role."""
        normalized = class_name.strip().lower()
        if normalized in VALID_ROLES:
            return normalized

        for role, configured_prompts in self.config.model.classes.items():
            if any(normalized == p.strip().lower() for p in configured_prompts):
                return role

        for role, keywords in _ROLE_KEYWORDS.items():
            if any(kw in normalized for kw in keywords):
                return role

        return "timber"

    def can_segment_rear_logs(self) -> bool:
        """False for a custom model that was not trained on rear log ends."""
        if self.config.model.mode != "custom":
            return True
        names = getattr(self.detector_model, "names", None) or {}
        labels = names.values() if isinstance(names, dict) else names
        return any(self._map_custom_class_to_role(str(n)) == "rear_log_end" for n in labels)

    def _predict_detector(self, frame_bgr: np.ndarray, conf: float) -> Any:
        kwargs: dict[str, Any] = {
            "source": frame_bgr,
            "conf": conf,
            "iou": float(self.config.model.iou_threshold),
            "device": self.device,
            "verbose": False,
        }
        if self.is_fp16:
            kwargs["half"] = True
        return self.detector_model.predict(**kwargs)

    def faint_boxes(self, image_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Every box the open-vocabulary model has the faintest reason to draw, as (N, 4) xyxy.

        Uses the everyday words the weights ship with, not our prompts: our log-end prompts draw almost
        nothing on real yard photos, while round everyday things (apple, clock, orange) light up on log
        ends. Only good for finding where a crowd of round things is. None when it cannot be asked.
        """
        if self._builtin_vocabulary is None:
            return None
        features, count, names = self._builtin_vocabulary
        try:
            with self._infer_lock:
                core = self.detector_model.model
                self._active_prompts = None  # the next prompted call sets its own words again
                core.txt_feats = features.to(next(core.parameters()).device)
                core.model[-1].nc = count
                core.names = names
                self.detector_model.predictor = None
                results = self._predict_detector(image_bgr, conf=_FAINT_BOX_CONFIDENCE)
                if not results or results[0].boxes is None:
                    return np.empty((0, 4), dtype=np.float32)
                return results[0].boxes.xyxy.detach().cpu().numpy().astype(np.float32).reshape(-1, 4)
        except Exception as exc:  # the circle finders can still count the photo
            logger.warning("Looking for the stack failed: %s", exc)
            return None

    def mask_logits_at_points(
        self, image_bgr: np.ndarray, points_xy: list[tuple[float, float]], reach_px: Optional[float] = None
    ) -> Iterator[tuple[int, np.ndarray, np.ndarray, float]]:
        """SAM's coarse answers for many points on one image: ``(point index, logits, scores, scale)``.

        ``logits`` is (3, 256, 256), three readings of the point from part to whole, positive inside;
        ``scale`` is mask size / image size. The image is encoded once and the masks are never blown up to
        photo size, so this suits hundreds of points where ``masks_at_points`` suits a few dozen. With
        ``reach_px`` a mask is drawn only that far round its point, and all beyond counts as inside: a piece
        that runs out of the drawn part comes out far too large for anything looked for. Yields
        nothing when SAM is not loaded (or is the FastSAM fallback). Read it to the end or close it: the
        models are locked meanwhile.
        """
        if self.sam_model is None or self.sam_is_fastsam or not points_xy:
            return
        with self._infer_lock:
            if self.sam_model.predictor is None:  # ultralytics builds it on the first prediction
                self.sam_model.predict(
                    np.zeros((64, 64, 3), dtype=np.uint8), points=[[32.0, 32.0]], labels=[1],
                    device=self.device, verbose=False,
                )
            predictor = self.sam_model.predictor
            try:
                predictor.set_image(np.ascontiguousarray(image_bgr))
                model, embedded = predictor.model, predictor.features
                side = float(model.image_encoder.img_size)
                shrink = side / float(max(image_bgr.shape[:2]))
                grid = embedded.shape[-1]
                cell = side / grid
                window = grid if reach_px is None else math.ceil(2.0 * reach_px * shrink / cell) + 2
                if window > _SAM_WINDOW_MAX * grid:
                    window = grid
                for start in range(0, len(points_xy), _SAM_POINTS_PER_CALL):
                    chunk = points_xy[start : start + _SAM_POINTS_PER_CALL]
                    points = torch.tensor(chunk, dtype=embedded.dtype, device=embedded.device)[:, None] * shrink
                    labels = torch.ones((len(chunk), 1), dtype=torch.int32, device=embedded.device)
                    with torch.inference_mode():
                        sparse, dense = model.prompt_encoder(points=(points, labels), boxes=None, masks=None)
                        logits, scores, corners = decode_near_points(
                            model.mask_decoder, embedded, model.prompt_encoder.get_dense_pe(),
                            sparse, dense[:1], points[:, 0] / cell, window,
                        )
                    small, marks = logits.float().cpu().numpy(), scores.float().cpu().numpy()
                    zoom = small.shape[-1] // window
                    for offset, (left, top) in enumerate((corners * zoom).tolist()):
                        mask = small[offset]
                        if window < grid:
                            mask = np.ones((len(mask), grid * zoom, grid * zoom), dtype=np.float32)
                            mask[:, top : top + window * zoom, left : left + window * zoom] = small[offset]
                        yield start + offset, mask, marks[offset], shrink * zoom / cell
            finally:
                predictor.reset_image()

    def masks_at_points(
        self,
        image_bgr: np.ndarray,
        points_xy: list[tuple[float, float]],
        long_side: int = 1024,
    ) -> Optional[tuple[np.ndarray, float]]:
        """One SAM mask for each point, on the photo shrunk so its long side is ``long_side``.

        Returns ``(masks, scale)``: ``masks`` is (N, h, w) uint8 on the shrunk photo and ``scale`` is
        shrunk size / original size, so a point in the photo is at ``scale`` times its coordinates in
        the masks. None when SAM is not loaded (or is the FastSAM fallback, which takes no point
        prompts) or the prediction fails: a caller that only wants a second opinion can go on without it.
        """
        if self.sam_model is None or self.sam_is_fastsam or not points_xy:
            return None
        height, width = image_bgr.shape[:2]
        scale = min(1.0, long_side / float(max(height, width)))
        small = (
            image_bgr
            if scale >= 1.0
            else cv2.resize(image_bgr, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        )
        prompts = [[float(x) * scale, float(y) * scale] for x, y in points_xy]
        # SAM makes a float mask for each prompt at the photo's size (4 MB each on a 1024 px photo, several
        # copies at once: 167 prompts asked for 700 MB in one allocation and failed beside the other models
        # on an 8 GB machine), so the prompts go in small batches. The photo is encoded again for each
        # batch, which costs about a second.
        batches: list[np.ndarray] = []
        try:
            with self._infer_lock:
                for start in range(0, len(prompts), _SAM_POINTS_PER_CALL):
                    chunk = prompts[start : start + _SAM_POINTS_PER_CALL]
                    # conf=0: SAM drops the masks it is unsure of (score under 0.25), which leaves fewer
                    # masks than prompts and no way to tell which prompt each one answers.
                    results = self.sam_model.predict(
                        small, points=chunk, labels=[1] * len(chunk), conf=0.0, verbose=False
                    )
                    if not results or results[0].masks is None or results[0].masks.data is None:
                        return None
                    part = results[0].masks.data.detach().cpu().numpy().astype(np.uint8)
                    if part.ndim != 3 or part.shape[0] != len(chunk):
                        return None
                    batches.append(part)
        except Exception as exc:  # a second opinion must never fail the audit
            logger.warning("SAM point prompts failed: %s", exc)
            return None
        return np.concatenate(batches, axis=0), scale

    def _refine_boxes_with_sam(
        self,
        frame_bgr: np.ndarray,
        boxes_xyxy: np.ndarray,
    ) -> np.ndarray:
        """Refine (N, 4) xyxy boxes into (N, H, W) boolean masks via SAM/FastSAM."""
        height, width = frame_bgr.shape[:2]
        n = len(boxes_xyxy)
        if n == 0:
            return np.zeros((0, height, width), dtype=bool)
        if self.sam_model is None:
            return _boxes_to_rectangular_masks(boxes_xyxy, height, width)

        try:
            kwargs: dict[str, Any] = {
                "source": frame_bgr,
                "bboxes": boxes_xyxy.tolist(),
                "device": self.device,
                "verbose": False,
            }
            if self.sam_is_fastsam:
                kwargs["retina_masks"] = True
            if self.is_fp16:
                kwargs["half"] = True

            try:
                sam_results = self.sam_model.predict(**kwargs)
            except Exception as half_exc:
                if kwargs.pop("half", False):
                    logger.debug("Retrying SAM without FP16 after: %s", half_exc)
                    sam_results = self.sam_model.predict(**kwargs)
                else:
                    raise

            if not sam_results or sam_results[0].masks is None or sam_results[0].masks.data is None:
                logger.warning("SAM returned no masks; falling back to rectangular box masks.")
                return _boxes_to_rectangular_masks(boxes_xyxy, height, width)

            raw_masks = sam_results[0].masks.data.detach().cpu().numpy()
            return self._align_sam_masks(raw_masks, boxes_xyxy, height, width)
        except Exception as exc:
            logger.warning("SAM refinement failed (%s); falling back to rectangular box masks.", exc)
            return _boxes_to_rectangular_masks(boxes_xyxy, height, width)

    def _align_sam_masks(
        self,
        raw_masks: np.ndarray,
        boxes_xyxy: np.ndarray,
        height: int,
        width: int,
    ) -> np.ndarray:
        """Resize SAM/FastSAM masks to (N, H, W) bool, matching by order or box IoU."""
        n = len(boxes_xyxy)
        resized = np.stack(
            [_resize_mask_if_needed(m, height, width) for m in raw_masks],
            axis=0,
        ) if len(raw_masks) > 0 else np.zeros((0, height, width), dtype=bool)

        if len(resized) == n:
            output = resized.copy()
            for idx in range(n):
                if not output[idx].any():
                    output[idx] = _single_box_mask(boxes_xyxy[idx], height, width)
            return output

        if len(resized) == 0:
            return _boxes_to_rectangular_masks(boxes_xyxy, height, width)

        mask_boxes = _masks_to_boxes(resized)
        ious = _box_iou_matrix(boxes_xyxy, mask_boxes)
        output = np.zeros((n, height, width), dtype=bool)
        for idx in range(n):
            best_j = int(np.argmax(ious[idx]))
            if ious[idx, best_j] > 0.1 and resized[best_j].any():
                output[idx] = resized[best_j]
            else:
                output[idx] = _single_box_mask(boxes_xyxy[idx], height, width)
        return output

    def _extract_masks_from_result(
        self,
        frame_bgr: np.ndarray,
        result: Any,
        boxes_xyxy: np.ndarray,
        keep_indices: list[int],
        roles: list[str],
    ) -> np.ndarray:
        """Use native segmentation masks if present (custom YOLOv11-seg), else refine with SAM."""
        height, width = frame_bgr.shape[:2]
        if result.masks is not None and result.masks.data is not None:
            raw_masks = result.masks.data.detach().cpu().numpy()
            if len(raw_masks) > max(keep_indices, default=-1):
                selected = raw_masks[np.asarray(keep_indices, dtype=int)]
                output = np.zeros((len(boxes_xyxy), height, width), dtype=bool)
                for idx, mask in enumerate(selected):
                    resized = _resize_mask_if_needed(mask, height, width)
                    output[idx] = (
                        resized if resized.any() else _single_box_mask(boxes_xyxy[idx], height, width)
                    )
                return output

        # A grapple only needs a box to tell whether it is over the truck. Skipping SAM
        # for it saves about 0.5 GB and most of the time on a CPU.
        masks = _boxes_to_rectangular_masks(boxes_xyxy, height, width)
        logs = [idx for idx, role in enumerate(roles) if role != "grapple"]
        if logs:
            masks[logs] = self._refine_boxes_with_sam(frame_bgr, boxes_xyxy[logs])
        return masks

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        target_roles: tuple[str, ...] = ("timber", "grapple"),
        conf: Optional[float] = None,
    ) -> DetectionOutput:
        """Detect objects for `target_roles` in a BGR frame and produce instance masks."""
        if (
            frame_bgr is None
            or not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.size == 0
            or frame_bgr.ndim not in (2, 3)
        ):
            raise ValueError("Invalid input frame: expected non-empty 2D/3D BGR numpy array.")
        if frame_bgr.ndim == 2:
            frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)

        height, width = frame_bgr.shape[:2]
        if not target_roles:
            return DetectionOutput.empty(height, width)

        conf_thresh = float(self.config.model.conf_threshold if conf is None else conf)
        target_role_set = set(target_roles)

        with self._infer_lock:
            if self.mode == "zero_shot":
                prompts, prompt_roles = self._build_prompt_mapping(target_roles)
                if not prompts:
                    return DetectionOutput.empty(height, width)
                prompt_tuple = tuple(prompts)
                if prompt_tuple != self._active_prompts:
                    apply_prompts(
                        self.detector_model, self.config.model.yolo_world_weights, prompts
                    )
                    self._active_prompts = prompt_tuple

            results = self._predict_detector(frame_bgr, conf=conf_thresh)
            if (
                not results
                or results[0].boxes is None
                or results[0].boxes.xyxy is None
                or len(results[0].boxes.xyxy) == 0
            ):
                return DetectionOutput.empty(height, width)

            result = results[0]
            boxes_all = result.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
            confs_all = result.boxes.conf.detach().cpu().numpy().astype(np.float32)
            cls_ids_all = result.boxes.cls.detach().cpu().numpy().astype(int)

            keep_indices: list[int] = []
            class_names: list[str] = []
            roles: list[str] = []

            if self.mode == "zero_shot":
                for idx, cls_id in enumerate(cls_ids_all):
                    if 0 <= cls_id < len(prompts):
                        keep_indices.append(idx)
                        class_names.append(prompts[cls_id])
                        roles.append(prompt_roles[cls_id])
            else:
                model_names = getattr(self.detector_model, "names", {}) or {}
                for idx, cls_id in enumerate(cls_ids_all):
                    raw_name = (
                        model_names.get(int(cls_id), str(cls_id))
                        if isinstance(model_names, dict)
                        else (model_names[int(cls_id)] if 0 <= int(cls_id) < len(model_names) else str(cls_id))
                    )
                    role = self._map_custom_class_to_role(str(raw_name))
                    if role in target_role_set:
                        keep_indices.append(idx)
                        class_names.append(str(raw_name))
                        roles.append(role)

            if not keep_indices:
                return DetectionOutput.empty(height, width)

            keep_arr = np.asarray(keep_indices, dtype=int)
            boxes_kept = _clip_boxes_xyxy(boxes_all[keep_arr], width=width, height=height)
            confs_kept = confs_all[keep_arr].astype(np.float32, copy=False)
            cls_ids_kept = cls_ids_all[keep_arr].astype(int, copy=False)

            masks_kept = self._extract_masks_from_result(
                frame_bgr=frame_bgr,
                result=result,
                boxes_xyxy=boxes_kept,
                keep_indices=keep_indices,
                roles=roles,
            )

        return DetectionOutput(
            masks=masks_kept,
            boxes_xyxy=boxes_kept,
            confidences=confs_kept,
            class_ids=cls_ids_kept,
            class_names=class_names,
            roles=roles,
        )

    def segment_rear_logs(
        self,
        image_bgr: np.ndarray,
        conf: Optional[float] = None,
    ) -> DetectionOutput:
        """Detect and segment circular log ends from a rear-view truck image."""
        return self.detect_frame(
            frame_bgr=image_bgr,
            target_roles=("rear_log_end",),
            conf=conf,
        )
