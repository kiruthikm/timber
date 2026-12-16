"""Yard log yellow circular tag & painted white-ID detector."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from pathlib import Path
import re
from typing import Any, Literal, Optional
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

try:
    from src.rear_audit import load_image_bgr
except ImportError:  # pragma: no cover - fallback if rear_audit unavailable
    def load_image_bgr(image_path: str | Path) -> np.ndarray:
        """Load an image file upright as BGR using PIL EXIF transpose."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        with Image.open(path) as img:
            rgb = np.asarray(ImageOps.exif_transpose(img).convert("RGB"), dtype=np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

try:
    from src.schemas import AppConfig
except ImportError:  # pragma: no cover - supports running with src/ on sys.path
    from schemas import AppConfig

FitMethod = Literal["contour", "hough+contour"]

logger = logging.getLogger(__name__)


class TagRecord(BaseModel):
    """Single detected circular yard tag and associated parent log end-face regions."""

    tag_id: int
    center_xy: tuple[float, float]
    diameter_px: float
    circularity: float
    confidence: float = 0.0
    fit_method: FitMethod = "contour"
    crop_path: str
    parent_end_bbox_xyxy: tuple[int, int, int, int]
    parent_end_crop_path: Optional[str] = None
    painted_id_bbox_xyxy: Optional[tuple[int, int, int, int]] = None
    painted_id_crop_path: Optional[str] = None
    tag_ocr_text: Optional[str] = None
    painted_id_ocr_text: Optional[str] = None


class TagReadReport(BaseModel):
    """Aggregated tag detection report for a yard log image."""

    session_id: str
    source_file: str
    tagged_log_count: int
    tags: list[TagRecord] = Field(default_factory=list)
    annotated_image_path: Optional[str] = None
    report_path: Optional[str] = None
    crops_dir: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


@dataclass
class _TagCandidate:
    """Internal geometric representation of a candidate yellow circular tag."""

    center_xy: tuple[float, float]
    diameter_px: float
    circularity: float
    solidity: float
    circle_fill: float
    confidence: float
    fit_method: FitMethod


def _sanitize_session_id(raw_id: str) -> str:
    """Normalize session identifier to safe filename characters."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_id).strip("_")
    return cleaned or f"tags_{uuid4().hex[:8]}"


def _clamp_box(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    cx1 = max(0, min(width - 1, int(x1)))
    cy1 = max(0, min(height - 1, int(y1)))
    cx2 = max(cx1 + 1, min(width, int(x2)))
    cy2 = max(cy1 + 1, min(height, int(y2)))
    return cx1, cy1, cx2, cy2


def read_tag_text(crop_bgr: np.ndarray, recognize: Any, prefix: str) -> Optional[str]:
    """Read a round two-line tag (``prefix`` over a number) lying at any angle.

    ``recognize(line_bgr)`` returns ``(text, score)`` for one line of text. Every
    rotation that shows the prefix upright votes for the number below it. Returns
    None unless one number clearly wins, so an unclear tag is never guessed.
    """
    size = 200
    square = cv2.resize(crop_bgr, (size, size), interpolation=cv2.INTER_CUBIC)
    votes: dict[str, float] = {}
    for angle in range(0, 360, 10):
        matrix = cv2.getRotationMatrix2D((size / 2, size / 2), angle, 1.0)
        turned = cv2.warpAffine(square, matrix, (size, size), borderMode=cv2.BORDER_REPLICATE)
        top, top_score = recognize(turned[22:102, 20:180])
        if re.sub(r"\W", "", top).upper() != prefix or top_score < 0.8:
            continue
        bottom, bottom_score = recognize(turned[98:178, 20:180])
        match = re.fullmatch(r"\W*(\d{2,6})\W*", bottom)
        if match and bottom_score >= 0.8:
            number = match.group(1)
            votes[number] = votes.get(number, 0.0) + min(top_score, bottom_score)

    ranked = sorted(votes.items(), key=lambda item: item[1], reverse=True)
    # At least two rotations must agree, and clearly more than for any other number.
    if not ranked or ranked[0][1] < 1.5 or (len(ranked) > 1 and ranked[0][1] < 2 * ranked[1][1]):
        return None
    return f"{prefix} {ranked[0][0]}"


class _OptionalOcrBackend:
    """Lazy optional OCR wrapper: rapidocr, rapidocr_onnxruntime or pytesseract."""

    def __init__(self) -> None:
        self.backend_name: str = "none"
        self._rapidocr: Any = None
        self._pytesseract: Any = None
        self._line_reader: Any = None
        self._initialized = False

    def _ensure_init(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        try:
            from rapidocr import RapidOCR as LineReader  # type: ignore

            self._line_reader = LineReader(params={"Global.log_level": "error"})
            self.backend_name = "rapidocr"
            return
        except Exception:
            pass

        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            self._rapidocr = RapidOCR()
            self.backend_name = "rapidocr"
            return
        except Exception:
            pass

        try:
            import pytesseract  # type: ignore

            self._pytesseract = pytesseract
            self.backend_name = "pytesseract"
        except Exception:
            self.backend_name = "none"

    def _recognize_line(self, line_bgr: np.ndarray) -> tuple[str, float]:
        result = self._line_reader(line_bgr, use_det=False, use_cls=False, use_rec=True)
        texts = getattr(result, "txts", None) or [""]
        scores = getattr(result, "scores", None) or [0.0]
        return str(texts[0]), float(scores[0])

    def read_tag(self, image_bgr: np.ndarray, cx: float, cy: float, diameter: float, prefix: str) -> Optional[str]:
        """Read the number on a detected tag, or None if it cannot be read reliably."""
        self._ensure_init()
        radius = 0.5 * diameter
        height, width = image_bgr.shape[:2]
        x1, y1, x2, y2 = _clamp_box(
            int(cx - radius), int(cy - radius), int(cx + radius), int(cy + radius), width, height
        )
        face = image_bgr[y1:y2, x1:x2]
        if self._line_reader is None:
            return self.read_text(face)
        try:
            return read_tag_text(face, self._recognize_line, prefix)
        except Exception as exc:  # reading is a bonus; the tag crop is still returned
            logger.warning("Tag reading failed: %s", exc)
            return None

    def read_text(self, crop_bgr: np.ndarray) -> Optional[str]:
        """Attempt OCR on a BGR crop if an optional OCR backend is available."""
        self._ensure_init()
        if crop_bgr.size == 0 or self.backend_name == "none":
            return None
        try:
            if self._rapidocr is not None:
                res, _ = self._rapidocr(crop_bgr)
                if res:
                    tokens = [str(item[1]).strip() for item in res if len(item) >= 2 and str(item[1]).strip()]
                    return " ".join(tokens) if tokens else None
            elif self._pytesseract is not None:
                gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
                text = str(self._pytesseract.image_to_string(gray, config="--psm 6")).strip()
                return " ".join(text.split()) if text else None
        except Exception:
            return None
        return None


def _drop_shared_painted_ids(records: list[TagRecord]) -> None:
    """Give a painted ID found next to two tags only to the nearer one."""

    def _distance(rec: TagRecord) -> float:
        x1, y1, x2, y2 = rec.painted_id_bbox_xyxy  # type: ignore[misc]
        return math.hypot(0.5 * (x1 + x2) - rec.center_xy[0], 0.5 * (y1 + y2) - rec.center_xy[1])

    kept: list[TagRecord] = []
    for rec in sorted((r for r in records if r.painted_id_bbox_xyxy is not None), key=_distance):
        ax1, ay1, ax2, ay2 = rec.painted_id_bbox_xyxy  # type: ignore[misc]
        shared = False
        for other in kept:
            bx1, by1, bx2, by2 = other.painted_id_bbox_xyxy  # type: ignore[misc]
            overlap = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
            smaller = min((ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1))
            shared = shared or overlap > 0.5 * smaller
        if not shared:
            kept.append(rec)
            continue
        if rec.painted_id_crop_path:
            Path(rec.painted_id_crop_path).unlink(missing_ok=True)
        rec.painted_id_bbox_xyxy = None
        rec.painted_id_crop_path = None
        rec.painted_id_ocr_text = None


class TagReaderPipeline:
    """Detect bright yellow circular yard log tags, parent log end-faces, and painted IDs."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        hsv_lower: tuple[int, int, int] = (12, 95, 110),
        hsv_upper: tuple[int, int, int] = (34, 255, 255),
        min_circularity: float = 0.45,
        min_solidity: float = 0.85,
        min_circle_fill: float = 0.65,
        min_aspect_ratio: float = 0.70,
        min_diameter_ratio: float = 0.022,
        max_diameter_ratio: float = 0.14,
        max_outer_yellow_ratio: float = 0.45,
        min_area_px: int = 250,
        tag_prefix: str = "SUN",
    ) -> None:
        self.config = config
        self.hsv_lower = np.asarray(hsv_lower, dtype=np.uint8)
        self.hsv_upper = np.asarray(hsv_upper, dtype=np.uint8)
        self.min_circularity = float(min_circularity)
        self.min_solidity = float(min_solidity)
        self.min_circle_fill = float(min_circle_fill)
        self.min_aspect_ratio = float(min_aspect_ratio)
        self.min_diameter_ratio = float(min_diameter_ratio)
        self.max_diameter_ratio = float(max_diameter_ratio)
        self.max_outer_yellow_ratio = float(max_outer_yellow_ratio)
        self.min_area_px = int(min_area_px)
        self.tag_prefix = tag_prefix
        self._ocr = _OptionalOcrBackend()

    def _resolve_output_dirs(
        self,
        output_dir: Optional[str | Path],
        session_id: str,
    ) -> tuple[Path, Path, Path]:
        if output_dir is not None:
            base = Path(output_dir)
            snapshots_dir = base / "snapshots"
            reports_dir = base / "reports"
        elif self.config is not None:
            snapshots_dir = Path(self.config.paths.snapshots_dir)
            reports_dir = Path(self.config.paths.reports_dir)
        else:
            snapshots_dir = Path("data/outputs/snapshots")
            reports_dir = Path("data/outputs/reports")

        crops_dir = snapshots_dir / "tag_crops" / session_id
        snapshots_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)
        crops_dir.mkdir(parents=True, exist_ok=True)
        return snapshots_dir, reports_dir, crops_dir

    def _refine_tag_circle_hough(
        self,
        image_bgr: np.ndarray,
        yellow_mask: np.ndarray,
        cx: float,
        cy: float,
        radius: float,
    ) -> tuple[float, float, float, FitMethod]:
        """Refine a contour circle fit via local HoughCircles when supported by edge contrast."""
        height, width = image_bgr.shape[:2]
        pad = max(12, int(round(1.65 * radius)))
        x1, y1, x2, y2 = _clamp_box(int(cx - pad), int(cy - pad), int(cx + pad), int(cy + pad), width, height)
        patch_bgr = image_bgr[y1:y2, x1:x2]
        if min(patch_bgr.shape[:2]) < 16:
            return cx, cy, radius, "contour"

        patch_mask = yellow_mask[y1:y2, x1:x2]
        gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
        blended = cv2.addWeighted(gray, 0.55, patch_mask, 0.45, 0.0)
        blurred = cv2.GaussianBlur(blended, (5, 5), 1.2)

        min_r = max(4, int(round(0.82 * radius)))
        max_r = max(min_r + 2, int(round(1.12 * radius)))
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(8, int(round(1.4 * radius))),
            param1=90,
            param2=18,
            minRadius=min_r,
            maxRadius=max_r,
        )
        if circles is None or len(circles) == 0:
            return cx, cy, radius, "contour"

        lx, ly = cx - x1, cy - y1
        best: Optional[tuple[float, float, float, float]] = None
        for hx, hy, hr in circles[0]:
            dist = math.hypot(float(hx) - lx, float(hy) - ly)
            if dist <= 0.30 * radius:
                score = dist + 0.5 * abs(float(hr) - radius)
                if best is None or score < best[0]:
                    best = (score, float(hx) + x1, float(hy) + y1, float(hr))

        if best is None:
            return cx, cy, radius, "contour"

        _, hcx, hcy, hr = best
        refined_cx = 0.60 * cx + 0.40 * hcx
        refined_cy = 0.60 * cy + 0.40 * hcy
        refined_r = 0.60 * radius + 0.40 * hr
        return refined_cx, refined_cy, refined_r, "hough+contour"

    def detect_tags(self, image_bgr: np.ndarray) -> list[_TagCandidate]:
        """Detect circular yellow tags in an upright BGR yard image."""
        if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
            raise ValueError("Invalid image_bgr passed to detect_tags.")

        height, width = image_bgr.shape[:2]
        min_dim = min(height, width)
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        raw_mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)

        # Scale morphology kernels proportionally so both 640px and 4080px photos behave consistently.
        k_close_sz = max(3, int(round(0.0023 * min_dim)) | 1)
        k_open_sz = max(3, int(round(0.0016 * min_dim)) | 1)
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close_sz, k_close_sz))
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open_sz, k_open_sz))
        clean_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, k_close)
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_OPEN, k_open)

        contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates: list[_TagCandidate] = []

        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < float(self.min_area_px):
                continue

            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            diameter = 2.0 * float(radius)
            if diameter < self.min_diameter_ratio * min_dim or diameter > self.max_diameter_ratio * min_dim:
                continue

            perim = float(cv2.arcLength(contour, True))
            circularity = min(1.0, (4.0 * math.pi * area) / (perim * perim)) if perim > 0.0 else 0.0
            hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
            solidity = (area / hull_area) if hull_area > 0.0 else 0.0
            _, _, bw, bh = cv2.boundingRect(contour)
            aspect_ratio = (min(bw, bh) / max(bw, bh)) if max(bw, bh) > 0 else 0.0
            circle_fill = area / (math.pi * float(radius) * float(radius)) if radius > 0.0 else 0.0

            if (
                circularity < self.min_circularity
                or solidity < self.min_solidity
                or aspect_ratio < self.min_aspect_ratio
                or circle_fill < self.min_circle_fill
            ):
                continue

            # Reject small yellow speckles/highlights sitting inside large yellow excavator panels.
            r_in = max(1, int(round(1.18 * radius)))
            r_out = max(r_in + 2, int(round(1.85 * radius)))
            ax1, ay1, ax2, ay2 = _clamp_box(
                int(cx - r_out), int(cy - r_out), int(cx + r_out + 1), int(cy + r_out + 1), width, height
            )
            yy, xx = np.ogrid[ay1:ay2, ax1:ax2]
            dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
            annulus = (dist2 >= r_in * r_in) & (dist2 <= r_out * r_out)
            if np.any(annulus):
                outer_yellow = float(np.mean(raw_mask[ay1:ay2, ax1:ax2][annulus] > 0))
                if outer_yellow > self.max_outer_yellow_ratio:
                    continue

            ref_cx, ref_cy, ref_r, fit_method = self._refine_tag_circle_hough(
                image_bgr=image_bgr,
                yellow_mask=clean_mask,
                cx=float(cx),
                cy=float(cy),
                radius=float(radius),
            )
            score = float(max(0.0, min(1.0, 0.35 * circularity + 0.35 * solidity + 0.30 * circle_fill)))
            candidates.append(
                _TagCandidate(
                    center_xy=(ref_cx, ref_cy),
                    diameter_px=2.0 * ref_r,
                    circularity=circularity,
                    solidity=solidity,
                    circle_fill=circle_fill,
                    confidence=score,
                    fit_method=fit_method,
                )
            )

        # Deduplicate overlapping detections keeping higher confidence, then sort left-to-right.
        candidates.sort(key=lambda c: c.confidence, reverse=True)
        deduped: list[_TagCandidate] = []
        for cand in candidates:
            r_cand = 0.5 * cand.diameter_px
            if any(
                math.hypot(cand.center_xy[0] - k.center_xy[0], cand.center_xy[1] - k.center_xy[1])
                < 0.85 * (r_cand + 0.5 * k.diameter_px)
                for k in deduped
            ):
                continue
            deduped.append(cand)

        deduped.sort(key=lambda c: (c.center_xy[0], c.center_xy[1]))
        return deduped

    def _estimate_parent_and_painted_id(
        self,
        image_bgr: np.ndarray,
        hsv: np.ndarray,
        cx: float,
        cy: float,
        tag_diameter_px: float,
    ) -> tuple[tuple[int, int, int, int], Optional[tuple[int, int, int, int]]]:
        """Estimate parent log end-face bbox and nearby painted white-ID bbox inside that face."""
        height, width = image_bgr.shape[:2]
        radius = 0.5 * tag_diameter_px
        rad_roi = max(48, int(round(2.4 * tag_diameter_px)))
        x1, y1, x2, y2 = _clamp_box(
            int(cx - rad_roi), int(cy - rad_roi), int(cx + rad_roi), int(cy + rad_roi), width, height
        )

        patch_bgr = image_bgr[y1:y2, x1:x2]
        patch_hsv = hsv[y1:y2, x1:x2]
        v_chan = patch_hsv[:, :, 2]
        b_chan, g_chan, r_chan = cv2.split(patch_bgr)

        lx = max(0, min((x2 - x1) - 1, int(round(cx - x1))))
        ly = max(0, min((y2 - y1) - 1, int(round(cy - y1))))

        # Cut wood cross-sections are darker/warmer than sunlit bark, green foliage, and sky.
        wood_bool = (
            (v_chan < 105)
            & (r_chan.astype(np.int16) >= b_chan.astype(np.int16) - 5)
            & (g_chan.astype(np.int16) <= r_chan.astype(np.int16) + 10)
        )
        wood = wood_bool.astype(np.uint8) * 255
        seed = np.zeros(wood.shape, dtype=np.uint8)
        cv2.circle(seed, (lx, ly), max(4, int(round(1.3 * radius))), 255, -1)

        k_close = max(5, int(round(0.12 * tag_diameter_px)) | 1)
        k_open = max(3, int(round(0.07 * tag_diameter_px)) | 1)
        wood_closed = cv2.morphologyEx(
            wood | seed,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)),
        )
        wood_opened = cv2.morphologyEx(
            wood_closed,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)),
        )

        _, labels = cv2.connectedComponents(wood_opened)
        comp_mask = (labels == labels[ly, lx]).astype(np.uint8) * 255
        ys, xs = np.where(comp_mask > 0)
        if xs.size > 0 and ys.size > 0:
            ex1 = x1 + int(xs.min())
            ey1 = y1 + int(ys.min())
            ex2 = x1 + int(xs.max()) + 1
            ey2 = y1 + int(ys.max()) + 1
        else:
            ex1, ey1, ex2, ey2 = x1, y1, x2, y2

        min_half = int(round(1.35 * tag_diameter_px))
        ex1 = min(ex1, int(cx - min_half))
        ey1 = min(ey1, int(cy - min_half))
        ex2 = max(ex2, int(cx + min_half))
        ey2 = max(ey2, int(cy + min_half))
        parent_box = _clamp_box(ex1, ey1, ex2, ey2, width, height)

        # Restrict white-paint search to pixels surrounded by dark cut wood inside the parent face.
        px1, py1, px2, py2 = parent_box
        comp_full = np.zeros((height, width), dtype=bool)
        if xs.size > 0 and ys.size > 0:
            comp_full[y1:y2, x1:x2] = comp_mask > 0
        else:
            comp_full[py1:py2, px1:px2] = True

        sub_comp = comp_full[py1:py2, px1:px2]
        sub_hsv = hsv[py1:py2, px1:px2]
        sub_bgr = image_bgr[py1:py2, px1:px2]
        sb, sg, sr = cv2.split(sub_bgr)
        sub_dark_wood = (
            (sub_hsv[:, :, 2] < 102)
            & (sr.astype(np.int16) >= sb.astype(np.int16) - 5)
            & (sg.astype(np.int16) <= sr.astype(np.int16) + 10)
        ).astype(np.float32)
        nbr_k = max(15, int(round(0.38 * tag_diameter_px)) | 1)
        dark_support = cv2.blur(sub_dark_wood, (nbr_k, nbr_k))

        yy, xx = np.ogrid[py1:py2, px1:px2]
        outside_tag = ((xx - cx) ** 2 + (yy - cy) ** 2) > (1.35 * radius) ** 2
        white_strict = (
            sub_comp
            & outside_tag
            & (dark_support >= 0.46)
            & (sub_hsv[:, :, 1] < 55)
            & (sub_hsv[:, :, 2] > 168)
        )
        white_relaxed = (
            sub_comp
            & outside_tag
            & (dark_support >= 0.35)
            & (sub_hsv[:, :, 1] < 65)
            & (sub_hsv[:, :, 2] > 145)
        )
        white_paint = white_strict if int(np.count_nonzero(white_strict)) >= 25 else white_relaxed

        # Group nearby painted digit strokes and score by density & proximity to the tag.
        white_u8 = (white_paint.astype(np.uint8)) * 255
        if int(np.count_nonzero(white_u8)) < 25:
            return parent_box, None

        merge_w = max(9, int(round(0.32 * tag_diameter_px)) | 1)
        merge_h = max(7, int(round(0.22 * tag_diameter_px)) | 1)
        merged = cv2.dilate(
            white_u8,
            cv2.getStructuringElement(cv2.MORPH_RECT, (merge_w, merge_h)),
        )
        n_comp, _, stats, _ = cv2.connectedComponentsWithStats(merged)
        best_score = -1.0
        best_rect: Optional[tuple[int, int, int, int]] = None
        best_pixels = 0
        local_cx = cx - px1
        local_cy = cy - py1
        for comp_idx in range(1, n_comp):
            bx, by, bw, bh, _ = [int(v) for v in stats[comp_idx]]
            stroke_px = int(np.count_nonzero(white_u8[by : by + bh, bx : bx + bw]))
            if stroke_px < 20:
                continue
            ccx = bx + 0.5 * bw
            ccy = by + 0.5 * bh
            dist_norm = math.hypot(ccx - local_cx, ccy - local_cy) / max(1.0, tag_diameter_px)
            mean_support = float(dark_support[by : by + bh, bx : bx + bw].mean())
            score = (stroke_px * (0.5 + mean_support)) / (1.0 + 0.35 * dist_norm)
            if score > best_score:
                best_score = score
                best_pixels = stroke_px
                best_rect = (bx, by, bx + bw, by + bh)

        if best_rect is None or best_pixels < 25:
            return parent_box, None

        pad = max(8, int(round(0.14 * tag_diameter_px)))
        wx1 = px1 + best_rect[0] - pad
        wy1 = py1 + best_rect[1] - pad
        wx2 = px1 + best_rect[2] + pad
        wy2 = py1 + best_rect[3] + pad
        painted_box = _clamp_box(wx1, wy1, wx2, wy2, width, height)
        return parent_box, painted_box

    def _draw_annotations(
        self,
        image_bgr: np.ndarray,
        records: list[TagRecord],
        ocr_backend: str,
    ) -> np.ndarray:
        """Render parent end-faces, painted ID boxes, tag circles, and summary banner."""
        annotated = image_bgr.copy()
        height, width = annotated.shape[:2]
        scale_base = max(0.55, min(1.4, min(height, width) / 1400.0))
        line_thick = max(2, int(round(min(height, width) / 650.0)))

        for rec in records:
            px1, py1, px2, py2 = rec.parent_end_bbox_xyxy
            cv2.rectangle(annotated, (px1, py1), (px2, py2), (255, 220, 0), max(2, line_thick))

            if rec.painted_id_bbox_xyxy is not None:
                wx1, wy1, wx2, wy2 = rec.painted_id_bbox_xyxy
                cv2.rectangle(annotated, (wx1, wy1), (wx2, wy2), (255, 80, 220), max(1, line_thick - 1))

            cx_i, cy_i = int(round(rec.center_xy[0])), int(round(rec.center_xy[1]))
            rad_i = max(4, int(round(0.5 * rec.diameter_px)))
            cv2.circle(annotated, (cx_i, cy_i), rad_i, (0, 240, 80), line_thick + 1)
            cv2.circle(annotated, (cx_i, cy_i), max(2, line_thick), (0, 240, 80), -1)

            label = f"#{rec.tag_id} d={rec.diameter_px:.0f}px"
            if rec.tag_ocr_text:
                label = f"{label} [{rec.tag_ocr_text}]"
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), baseline = cv2.getTextSize(label, font, scale_base, max(1, line_thick))
            tx = max(4, min(width - tw - 12, cx_i - tw // 2))
            ty = max(th + 10, cy_i - rad_i - 8)
            cv2.rectangle(
                annotated,
                (tx - 4, ty - th - 6),
                (tx + tw + 6, ty + baseline + 4),
                (16, 24, 16),
                -1,
            )
            cv2.putText(
                annotated,
                label,
                (tx, ty),
                font,
                scale_base,
                (0, 255, 110),
                max(1, line_thick),
                cv2.LINE_AA,
            )

        banner_h = max(46, int(round(height * 0.045)))
        cv2.rectangle(annotated, (0, 0), (width, banner_h), (20, 24, 28), -1)
        banner_text = (
            f"Yard Log Tag Reader | Tagged Logs: {len(records)} | "
            f"OCR: {ocr_backend}"
        )
        cv2.putText(
            annotated,
            banner_text,
            (18, int(round(banner_h * 0.68))),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.6, scale_base * 1.05),
            (255, 255, 255),
            max(1, line_thick),
            cv2.LINE_AA,
        )
        return annotated

    def process_image(
        self,
        image_path: str | Path,
        output_dir: Optional[str | Path] = None,
        session_id: Optional[str] = None,
    ) -> TagReadReport:
        """Detect SUN tags, extract parent/painted-ID crops, and save snapshot + JSON report."""
        src_path = Path(image_path)
        image_bgr = load_image_bgr(src_path)
        height, width = image_bgr.shape[:2]
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

        resolved_session = _sanitize_session_id(
            session_id if session_id else f"{src_path.stem}_{uuid4().hex[:8]}"
        )
        snapshots_dir, reports_dir, crops_dir = self._resolve_output_dirs(
            output_dir=output_dir,
            session_id=resolved_session,
        )

        candidates = self.detect_tags(image_bgr)
        self._ocr._ensure_init()  # so a photo with no tags still reports the real backend
        records: list[TagRecord] = []

        for idx, cand in enumerate(candidates, start=1):
            cx, cy = cand.center_xy
            tag_d = cand.diameter_px
            tag_pad = max(8, int(round(0.75 * tag_d)))
            tx1, ty1, tx2, ty2 = _clamp_box(
                int(cx - tag_pad), int(cy - tag_pad), int(cx + tag_pad), int(cy + tag_pad), width, height
            )
            tag_crop = image_bgr[ty1:ty2, tx1:tx2]
            tag_crop_path = crops_dir / f"tag_{idx:02d}.jpg"
            cv2.imwrite(str(tag_crop_path), tag_crop)
            tag_ocr = self._ocr.read_tag(image_bgr, cx, cy, tag_d, self.tag_prefix)

            parent_box, painted_box = self._estimate_parent_and_painted_id(
                image_bgr=image_bgr,
                hsv=hsv,
                cx=cx,
                cy=cy,
                tag_diameter_px=tag_d,
            )
            px1, py1, px2, py2 = parent_box
            parent_crop_path = crops_dir / f"tag_{idx:02d}_endface.jpg"
            cv2.imwrite(str(parent_crop_path), image_bgr[py1:py2, px1:px2])

            painted_crop_path: Optional[Path] = None
            painted_ocr: Optional[str] = None
            if painted_box is not None:
                wx1, wy1, wx2, wy2 = painted_box
                painted_crop = image_bgr[wy1:wy2, wx1:wx2]
                painted_crop_path = crops_dir / f"tag_{idx:02d}_painted_id.jpg"
                cv2.imwrite(str(painted_crop_path), painted_crop)
                # Chalk digits lie at any angle with no known layout; rapidocr misreads them.
                if self._ocr._line_reader is None:
                    painted_ocr = self._ocr.read_text(painted_crop)

            records.append(
                TagRecord(
                    tag_id=idx,
                    center_xy=(round(cx, 2), round(cy, 2)),
                    diameter_px=round(tag_d, 2),
                    circularity=round(cand.circularity, 4),
                    confidence=round(cand.confidence, 4),
                    fit_method=cand.fit_method,
                    crop_path=str(tag_crop_path),
                    parent_end_bbox_xyxy=parent_box,
                    parent_end_crop_path=str(parent_crop_path),
                    painted_id_bbox_xyxy=painted_box,
                    painted_id_crop_path=str(painted_crop_path) if painted_crop_path else None,
                    tag_ocr_text=tag_ocr,
                    painted_id_ocr_text=painted_ocr,
                )
            )

        _drop_shared_painted_ids(records)

        annotated = self._draw_annotations(
            image_bgr=image_bgr,
            records=records,
            ocr_backend=self._ocr.backend_name,
        )
        snapshot_path = snapshots_dir / f"{resolved_session}_tags.jpg"
        cv2.imwrite(str(snapshot_path), annotated)

        report_path = reports_dir / f"{resolved_session}_tags_report.json"
        hough_refined = sum(1 for r in records if r.fit_method == "hough+contour")
        report = TagReadReport(
            session_id=resolved_session,
            source_file=str(src_path),
            tagged_log_count=len(records),
            tags=records,
            annotated_image_path=str(snapshot_path),
            report_path=str(report_path),
            crops_dir=str(crops_dir),
            metadata={
                "image_size": [width, height],
                "ocr_backend": self._ocr.backend_name,
                "hough_refined_count": hough_refined,
                "contour_only_count": len(records) - hough_refined,
                "painted_id_crops_count": sum(1 for r in records if r.painted_id_crop_path is not None),
            },
        )
        report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return report
