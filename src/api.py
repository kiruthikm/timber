"""FastAPI service exposing timber video loading analysis and rear-view log auditing."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
from typing import Any, Literal, Optional
from uuid import uuid4

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from src.corrections import RearCorrection, save_rear_correction, source_image_path
from src.detector import (
    DISK_FULL_MESSAGE,
    OUT_OF_MEMORY_MESSAGE,
    TimberDetector,
    is_disk_full,
    is_out_of_memory,
)
from src.export_xlsx import XLSX_MEDIA_TYPE, SheetLog, build_log_sheet
from src.live import LiveSession
from src.load_matching import choose_size, refresh_load_matches
from src.loads import (
    LoadNotFound,
    LoadStore,
    SetNotFound,
    SetPhoto,
    read_json,
    summarize_load,
)
from src.photo_quality import PhotoCheck
from src.rear_audit import RearAuditPipeline, load_image_bgr
from src.schemas import AppConfig, RearAuditReport, TruckSessionReport, load_settings
from src.tally_compare import MAX_FILE_BYTES as TALLY_MAX_BYTES, TallyError, compare_to_tally, parse_tally
from src.tag_reader import TagReaderPipeline, TagReadReport
from src.video_pipeline import VideoLoadingPipeline, redact_url

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"
STREAM_URL_PREFIXES = ("rtsp://", "rtsps://", "http://", "https://")
INDEX_PAGE = Path(__file__).resolve().parent / "static" / "index.html"


class StreamAnalyzeRequest(BaseModel):
    """Request payload for analyzing an RTSP/HTTP video stream."""

    rtsp_url: str = Field(..., min_length=1)
    max_seconds: Optional[float] = Field(default=30.0, gt=0.0)
    roi_profile: Optional[str] = None
    session_id: Optional[str] = None


class LiveStreamRequest(StreamAnalyzeRequest):
    """A stream to watch live; runs until stopped unless ``max_seconds`` is given."""

    max_seconds: Optional[float] = Field(default=None, gt=0.0)
    # With both, the final count is attached to that set of that load when the run ends.
    load_id: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9_.-]+$")
    set_index: Optional[int] = Field(default=None, ge=1)


class LoadCreateRequest(BaseModel):
    """A new truck load."""

    plate: str = Field(..., min_length=1, max_length=40)
    photo_scope: Literal["cumulative", "set_only"] = "cumulative"
    notes: str = Field(default="", max_length=500)


class SetVideoRequest(BaseModel):
    """The bay camera's count for a set: typed in, or taken from a finished video session."""

    count: Optional[int] = Field(default=None, ge=0, le=100000)
    session_id: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9_.-]+$")

    @model_validator(mode="after")
    def _one_of(self) -> "SetVideoRequest":
        if (self.count is None) == (self.session_id is None):
            raise ValueError("Give either count or session_id, not both or neither.")
        return self


class SetPhotoRequest(BaseModel):
    """A rear-photo session to use as the photo of a set."""

    session_id: str = Field(..., pattern=r"^[A-Za-z0-9_.-]+$")


class SizePickRequest(BaseModel):
    """Which reading of a flagged log is its right size: the log's number in the set's photo, and the
    position of the reading among its readings; no reading takes an earlier choice back."""

    index: int = Field(..., ge=0)
    reading: Optional[int] = Field(default=None, ge=0)


class ExportLog(BaseModel):
    """One log of the page's table: its end diameter, and whether that size is only a guess."""

    diameter_cm: float = Field(..., ge=1.0, le=300.0)
    estimated: bool = False


class RearExportRequest(BaseModel):
    """The logs the page shows, in its order, to be written as an Excel tally sheet."""

    logs: list[ExportLog] = Field(..., min_length=1, max_length=2000)
    log_length_m: float = Field(..., gt=0.0, le=30.0)
    vehicle: str = Field(default="", max_length=40)
    party: str = Field(default="", max_length=40)
    date: str = Field(default="", max_length=20)


MAX_COMPARE_LOGS = 2000


def _photo_sizes(raw: str) -> list[float]:
    """The photo's log diameters in pixels, from the JSON list the page sends."""
    try:
        sizes = json.loads(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="diameters_px must be a JSON list of numbers.") from exc
    if (
        not isinstance(sizes, list)
        or not sizes
        or len(sizes) > MAX_COMPARE_LOGS
        or not all(isinstance(s, (int, float)) and not isinstance(s, bool) and math.isfinite(s) and s > 0 for s in sizes)
    ):
        raise HTTPException(
            status_code=400,
            detail=f"diameters_px must be a list of 1 to {MAX_COMPARE_LOGS} positive numbers (one per log in the photo).",
        )
    return [float(s) for s in sizes]


def _require_stream_url(raw_url: str) -> str:
    stream_url = raw_url.strip()
    if not stream_url.lower().startswith(STREAM_URL_PREFIXES):
        raise HTTPException(
            status_code=400,
            detail="rtsp_url must start with rtsp://, rtsps://, http://, or https://.",
        )
    return stream_url


def _resolve_config_path(config_path: Optional[str | Path] = None) -> Path:
    """Resolve configuration path from explicit arg, env var, CWD, or project root."""
    raw = config_path or os.environ.get("TIMBER_CONFIG_PATH")
    if raw:
        candidate = Path(raw)
        if candidate.exists() or candidate.is_absolute():
            return candidate
        root_candidate = PROJECT_ROOT / candidate
        return root_candidate if root_candidate.exists() else candidate

    cwd_default = Path("config/settings.yaml")
    return cwd_default if cwd_default.exists() else DEFAULT_CONFIG_PATH


def _resolve_outputs_dir(config: AppConfig) -> Path:
    """Resolve and ensure the configured outputs root directory exists."""
    outputs_path = Path(config.paths.outputs_dir)
    if not outputs_path.is_absolute() and not outputs_path.exists() and Path.cwd() != PROJECT_ROOT:
        if not Path("config/settings.yaml").exists():
            outputs_path = PROJECT_ROOT / outputs_path
    outputs_path.mkdir(parents=True, exist_ok=True)
    return outputs_path


def _sanitize_filename(filename: Optional[str], fallback_name: str) -> str:
    """Return a safe basename for an uploaded file."""
    base = Path(filename or fallback_name).name
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", base).strip("._")
    if not cleaned:
        return fallback_name
    if "." not in cleaned and "." in fallback_name:
        cleaned = f"{cleaned}{Path(fallback_name).suffix}"
    return cleaned


def _to_output_url(path_str: Optional[str], outputs_dir: Path) -> Optional[str]:
    """Convert a local artifact path under ``outputs_dir`` into a ``/outputs/...`` URL."""
    if not path_str:
        return None
    candidate = Path(path_str)
    try:
        rel = candidate.resolve().relative_to(outputs_dir.resolve())
        return f"/outputs/{rel.as_posix()}"
    except ValueError:
        return path_str


async def _save_upload_to_path(upload: UploadFile, destination: Path) -> int:
    """Stream an UploadFile to disk in chunks, rejecting empty payloads."""
    total_bytes = 0
    with destination.open("wb") as handle:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            total_bytes += len(chunk)
            handle.write(chunk)

    if total_bytes == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    return total_bytes


def get_config(fastapi_app: Optional[FastAPI] = None) -> AppConfig:
    """Return the active ``AppConfig`` singleton attached to app state."""
    target_app = fastapi_app or app
    cfg = getattr(target_app.state, "config", None)
    if cfg is None:
        cfg = load_settings(_resolve_config_path())
        target_app.state.config = cfg
    return cfg


def get_detector(fastapi_app: Optional[FastAPI] = None) -> TimberDetector:
    """Return the lazily initialized ``TimberDetector`` singleton."""
    target_app = fastapi_app or app
    detector = getattr(target_app.state, "detector", None)
    if detector is not None:
        return detector

    lock = getattr(target_app.state, "detector_lock", None)
    if lock is None:
        lock = threading.Lock()
        target_app.state.detector_lock = lock

    with lock:
        detector = getattr(target_app.state, "detector", None)
        if detector is None:
            detector = TimberDetector(get_config(target_app))
            target_app.state.detector = detector
    return detector


def video_model_ready(cfg: AppConfig) -> bool:
    """False only when videos are set to the trained model and its weights file is missing."""
    return cfg.video_mode() != "custom" or Path(cfg.model.custom_weights_path).exists()


def require_video_model(cfg: AppConfig) -> None:
    """Raise a clear 503 when the configured trained video model has no weights file."""
    if not video_model_ready(cfg):
        raise HTTPException(
            status_code=503,
            detail=(
                f"Trained video model not found at {cfg.model.custom_weights_path}. "
                "Train it (see the README) or set video.detector_mode to null."
            ),
        )


def get_video_detector(fastapi_app: Optional[FastAPI] = None) -> TimberDetector:
    """Detector for videos and live streams.

    Normally the shared detector; a second, separate one when ``video.detector_mode`` names a
    different model than ``model.mode`` (the trained model for videos, shape-finding for photos).
    """
    target_app = fastapi_app or app
    cfg = get_config(target_app)
    if not cfg.uses_separate_video_model():
        return get_detector(target_app)

    detector = getattr(target_app.state, "video_detector", None)
    if detector is not None:
        return detector
    require_video_model(cfg)

    lock = getattr(target_app.state, "detector_lock", None)
    if lock is None:
        lock = threading.Lock()
        target_app.state.detector_lock = lock
    with lock:
        detector = getattr(target_app.state, "video_detector", None)
        if detector is None:
            detector = TimberDetector(cfg.for_video())
            target_app.state.video_detector = detector
    return detector


def _serialize_video_report(
    report: TruckSessionReport,
    outputs_dir: Path,
    source_filename: str,
) -> dict[str, Any]:
    """Convert local paths in ``TruckSessionReport`` into ``/outputs/...`` URLs."""
    payload = report.model_dump()
    payload["source_file"] = source_filename

    snapshot_urls = [
        _to_output_url(path, outputs_dir) or path for path in report.snapshot_paths
    ]
    annotated_video_url = _to_output_url(report.annotated_video_path, outputs_dir)
    report_url = _to_output_url(report.report_path, outputs_dir)

    payload["snapshot_paths"] = snapshot_urls
    payload["annotated_video_path"] = annotated_video_url
    payload["report_path"] = report_url

    for log_item in payload.get("logs", []):
        if log_item.get("snapshot_path"):
            log_item["snapshot_path"] = _to_output_url(
                log_item["snapshot_path"], outputs_dir
            )

    payload["output_urls"] = {
        "snapshots": snapshot_urls,
        "annotated_video": annotated_video_url,
        "report": report_url,
    }
    return payload


def _serialize_rear_report(
    report: RearAuditReport,
    outputs_dir: Path,
    source_filename: str,
) -> dict[str, Any]:
    """Convert local paths in ``RearAuditReport`` into ``/outputs/...`` URLs."""
    payload = report.model_dump()
    payload["source_file"] = source_filename

    annotated_image_url = _to_output_url(report.annotated_image_path, outputs_dir)
    report_url = _to_output_url(report.report_path, outputs_dir)

    payload["annotated_image_path"] = annotated_image_url
    payload["report_path"] = report_url
    payload["output_urls"] = {
        "annotated_image": annotated_image_url,
        "report": report_url,
    }
    return payload


def _serialize_tag_report(
    report: TagReadReport,
    outputs_dir: Path,
    source_filename: str,
) -> dict[str, Any]:
    """Convert local paths in ``TagReadReport`` into ``/outputs/...`` URLs."""
    payload = report.model_dump()
    payload["source_file"] = source_filename
    payload.pop("crops_dir", None)
    for key in ("annotated_image_path", "report_path"):
        payload[key] = _to_output_url(payload.get(key), outputs_dir)
    for tag in payload["tags"]:
        for key in ("crop_path", "parent_end_crop_path", "painted_id_crop_path"):
            tag[key] = _to_output_url(tag.get(key), outputs_dir)
    return payload


def _add_yard_tags(
    cfg: AppConfig,
    upload_path: Path,
    outputs_dir: Path,
    report: RearAuditReport,
) -> Optional[dict[str, Any]]:
    """Show yard tags for a rejected rear photo, which is often a yard shot.

    When tags are found, the rear annotated image and report carry them too, so
    neither is left without any marks. Returns the tag report, or ``None``.
    """
    try:
        tags = TagReaderPipeline(config=cfg).process_image(upload_path, outputs_dir, report.session_id)
        if not tags.tagged_log_count:
            return None
        shutil.copyfile(tags.annotated_image_path, report.annotated_image_path)
        report.metadata["tagged_log_count"] = tags.tagged_log_count
        report.metadata["tag_numbers"] = [tag.tag_ocr_text for tag in tags.tags]
        Path(report.report_path).write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return _serialize_tag_report(tags, outputs_dir, report.source_file)
    except Exception:  # the rear result is still worth returning without tags
        logger.warning("Could not check the rear photo for yard tags", exc_info=True)
        return None


def create_app(
    config: Optional[AppConfig] = None,
    detector: Optional[TimberDetector] = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    initial_config = config if config is not None else load_settings(_resolve_config_path())
    outputs_dir = _resolve_outputs_dir(initial_config)

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        active_cfg = get_config(fastapi_app)
        active_outputs = _resolve_outputs_dir(active_cfg)
        (active_outputs / "snapshots").mkdir(parents=True, exist_ok=True)
        (active_outputs / "reports").mkdir(parents=True, exist_ok=True)
        yield
        if fastapi_app.state.live is not None:
            fastapi_app.state.live.stop(timeout=20.0)

    fastapi_app = FastAPI(
        title="Timber Loading CV Prototype API",
        version="0.1.0",
        lifespan=lifespan,
    )
    fastapi_app.state.config = initial_config
    fastapi_app.state.detector = detector
    fastapi_app.state.detector_lock = threading.Lock()
    fastapi_app.state.outputs_dir = outputs_dir
    fastapi_app.state.live = None
    live_lock = threading.Lock()
    fastapi_app.state.loads = LoadStore(outputs_dir)

    def load_payload(load: Any) -> dict[str, Any]:
        """A load with its sets compared, using the configured tolerance."""
        tolerance = get_config(fastapi_app).loads
        report = summarize_load(load, tolerance.count_tolerance_logs, tolerance.count_tolerance_pct)
        return {**load.model_dump(), "report": report.model_dump()}

    def load_target(load_id: Optional[str], set_index: Optional[int]) -> Optional[tuple[str, int]]:
        """Check a ``load_id`` + ``set_index`` pair before any slow work starts."""
        if load_id is None and set_index is None:
            return None
        if load_id is None or set_index is None:
            raise HTTPException(status_code=400, detail="Give both load_id and set_index, or neither.")
        try:
            fastapi_app.state.loads.require_set(load_id, set_index)
        except LoadNotFound:
            raise HTTPException(status_code=404, detail="No load with this id.") from None
        except SetNotFound:
            raise HTTPException(status_code=404, detail=f"That load has no set {set_index}.") from None
        return load_id, set_index

    def photo_checks_of(report: Optional[dict[str, Any]]) -> list[PhotoCheck]:
        """The photo-quality checks saved with a rear report (none for an older report)."""
        found = ((report or {}).get("metadata") or {}).get("photo_checks") or []
        try:
            return [PhotoCheck.model_validate(item) for item in found]
        except ValueError:
            return []

    def photo_from_session(session_id: str) -> SetPhoto:
        """The count of a rear photo session: the checked count if one was saved, else the draft."""
        outputs_root = _resolve_outputs_dir(get_config(fastapi_app))
        checked = read_json(outputs_root / "corrections" / f"{session_id}.json")
        report = read_json(outputs_root / "reports" / f"{session_id}_rear_report.json")
        if checked is None and report is None:
            raise HTTPException(status_code=404, detail="No rear photo result with this session id.")
        if checked is not None:
            volume = checked.get("volume") or {}
            return SetPhoto(
                session_id=session_id,
                count=int(checked["total"]),
                volume_cft=volume.get("total_cft"),
                checked=True,
                scale_source=checked.get("scale_source"),
                checks=photo_checks_of(report),
            )
        assert report is not None
        scale = (report.get("metadata") or {}).get("scale") or {}
        return SetPhoto(
            session_id=session_id,
            count=int(report["total_count"]),
            volume_cft=report.get("total_volume_cft"),
            checked=False,
            scale_source=scale.get("source"),
            checks=photo_checks_of(report),
        )

    def refresh_matches(load_id: str) -> None:
        """Match the new photo's logs with the photo before it; never fails the request."""
        cfg = get_config(fastapi_app)
        try:
            refresh_load_matches(
                fastapi_app.state.loads,
                load_id,
                _resolve_outputs_dir(cfg),
                cfg.rear_audit,
                cfg.loads.match_photos,
            )
        except (LoadNotFound, SetNotFound, ValueError, OSError):
            logger.warning("Could not match the photos of load %s", load_id, exc_info=True)

    def attach_video(target: Optional[tuple[str, int]], report: TruckSessionReport) -> None:
        """Record a finished video analysis as a set's bay-camera count; never fails the analysis."""
        if target is None:
            return
        try:
            fastapi_app.state.loads.set_video(*target, report.total_count, session_id=report.session_id)
        except (LoadNotFound, SetNotFound, ValueError, OSError):
            logger.warning("Could not attach video %s to load set %s", report.session_id, target, exc_info=True)

    fastapi_app.mount(
        "/outputs",
        StaticFiles(directory=str(outputs_dir)),
        name="outputs",
    )

    @fastapi_app.exception_handler(Exception)
    async def explain_failure(_request: Any, exc: Exception) -> JSONResponse:
        """Give the page a reason instead of a bare 500; the traceback is still logged."""
        if is_out_of_memory(exc):
            return JSONResponse({"detail": OUT_OF_MEMORY_MESSAGE}, status_code=503)
        if is_disk_full(exc):
            return JSONResponse({"detail": DISK_FULL_MESSAGE}, status_code=507)
        return JSONResponse({"detail": "Server error. See the server log."}, status_code=500)

    @fastapi_app.get("/health")
    def health() -> dict[str, Any]:
        """Report service readiness and active detector hardware/model configuration."""
        cfg = get_config(fastapi_app)
        det = get_detector(fastapi_app)
        return {
            "status": "ok",
            "device": det.device,
            "fp16": det.is_fp16,
            "mode": cfg.model.mode,
            "video_mode": cfg.video_mode(),
            "video_model_ready": video_model_ready(cfg),
        }

    @fastapi_app.post("/analyze/video")
    async def analyze_video(
        file: UploadFile = File(...),
        session_id: Optional[str] = Query(default=None),
        load_id: Optional[str] = Query(default=None, pattern=r"^[A-Za-z0-9_.-]+$"),
        set_index: Optional[int] = Query(default=None, ge=1),
    ) -> dict[str, Any]:
        """Run event-triggered timber counting and sizing on an uploaded loading video."""
        target = load_target(load_id, set_index)
        cfg = get_config(fastapi_app)
        outputs_root = _resolve_outputs_dir(cfg)
        det = get_video_detector(fastapi_app)
        safe_name = _sanitize_filename(file.filename, "upload_video.mp4")
        resolved_session = session_id or f"{Path(safe_name).stem}_{uuid4().hex[:8]}"

        with tempfile.TemporaryDirectory(prefix="timber_video_") as tmp_dir:
            upload_path = Path(tmp_dir) / safe_name
            await _save_upload_to_path(file, upload_path)

            pipeline = VideoLoadingPipeline(config=cfg, detector=det)
            try:
                report = await run_in_threadpool(
                    pipeline.process_video,
                    upload_path,
                    outputs_root,
                    resolved_session,
                )
            except (FileNotFoundError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except RuntimeError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

        attach_video(target, report)
        payload = _serialize_video_report(report, outputs_root, safe_name)
        if target:
            payload["load"] = {"load_id": target[0], "set_index": target[1]}
        return payload

    @fastapi_app.post("/analyze/rear-image")
    async def analyze_rear_image(
        file: UploadFile = File(...),
        session_id: Optional[str] = Query(default=None),
        force: bool = Query(default=False),
        load_id: Optional[str] = Query(default=None, pattern=r"^[A-Za-z0-9_.-]+$"),
        set_index: Optional[int] = Query(default=None, ge=1),
    ) -> dict[str, Any]:
        """Run circular log-end counting and thin-log auditing on a rear-view image."""
        target = load_target(load_id, set_index)
        cfg = get_config(fastapi_app)
        outputs_root = _resolve_outputs_dir(cfg)
        try:
            det = get_detector(fastapi_app)
        except Exception as exc:
            if not is_out_of_memory(exc):
                raise
            det = None  # the pipeline retries, then falls back to shape-finding
        safe_name = _sanitize_filename(file.filename, "upload_rear.jpg")
        resolved_session = session_id or f"{Path(safe_name).stem}_{uuid4().hex[:8]}"

        with tempfile.TemporaryDirectory(prefix="timber_rear_") as tmp_dir:
            upload_path = Path(tmp_dir) / safe_name
            await _save_upload_to_path(file, upload_path)

            pipeline = RearAuditPipeline(config=cfg, detector=det)
            try:
                report = await run_in_threadpool(
                    pipeline.audit_image,
                    upload_path,
                    outputs_root,
                    resolved_session,
                    force,
                    source_name=safe_name,  # the upload's name, not the temp copy's path
                )
            except (FileNotFoundError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except RuntimeError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

            # Keep the upright, unmarked photo so the page can be corrected by hand.
            source_path = source_image_path(outputs_root, report.session_id)
            source_path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(source_path), load_image_bgr(upload_path)):
                raise HTTPException(
                    status_code=507, detail="Could not save the photo. Check free disk space."
                )

            yard_tags = None
            if report.metadata.get("stack_rejected"):
                yard_tags = await run_in_threadpool(
                    _add_yard_tags, cfg, upload_path, outputs_root, report
                )

        payload = _serialize_rear_report(report, outputs_root, safe_name)
        payload["source_image_url"] = _to_output_url(str(source_path), outputs_root)
        payload["yard_tags"] = yard_tags
        if target:
            # A photo that is not a log stack is not a count of the set, so it is not attached.
            attached = not report.metadata.get("stack_rejected")
            if attached:
                fastapi_app.state.loads.set_photo(
                    *target,
                    SetPhoto(
                        session_id=report.session_id,
                        count=report.total_count,
                        volume_cft=report.total_volume_cft,
                        checked=False,
                        scale_source=(report.metadata.get("scale") or {}).get("source"),
                        checks=[PhotoCheck.model_validate(c) for c in report.metadata.get("photo_checks") or []],
                    ),
                )
                await run_in_threadpool(refresh_matches, target[0])
            payload["load"] = {"load_id": target[0], "set_index": target[1], "attached": attached}
        return payload

    @fastapi_app.post("/corrections/rear")
    def correct_rear(correction: RearCorrection) -> dict[str, Any]:
        """Save a hand-checked rear count, plus training labels when every log is outlined."""
        cfg = get_config(fastapi_app)
        outputs_root = _resolve_outputs_dir(cfg)
        try:
            result = save_rear_correction(
                correction,
                outputs_root,
                correction_factor=cfg.rear_audit.volume_correction_factor,
                error_pct=cfg.rear_audit.volume_error_pct,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        for key in ("saved_url", "labels_url"):
            result[key] = _to_output_url(result[key], outputs_root)
        # A checked count replaces the draft count of any load set that uses this photo.
        volume = result.get("volume") or {}
        updated = fastapi_app.state.loads.update_photo_by_session(
            correction.session_id, int(result["total"]), volume.get("total_cft"), checked=True
        )
        result["loads_updated"] = [{"load_id": lid, "set_index": idx} for lid, idx in updated]
        for load_id in dict.fromkeys(lid for lid, _ in updated):
            refresh_matches(load_id)  # the checked logs may match the earlier photo differently
        return result

    @fastapi_app.post("/export/rear-xlsx")
    def export_rear_xlsx(request: RearExportRequest) -> Response:
        """The logs on the page as an Excel tally sheet, with each girth rounded to the whole cm."""
        cfg = get_config(fastapi_app)
        sheet = build_log_sheet(
            [SheetLog(log.diameter_cm, log.estimated) for log in request.logs],
            request.log_length_m,
            vehicle=request.vehicle,
            party=request.party,
            date_text=request.date,
            factor=cfg.rear_audit.volume_correction_factor,
        )
        return Response(
            content=sheet.content,
            media_type=XLSX_MEDIA_TYPE,
            headers={
                "Content-Disposition": f'attachment; filename="{sheet.filename}"',
                "X-Total-Cft": f"{sheet.total_cft:.2f}",
            },
        )

    @fastapi_app.post("/compare/tally")
    async def compare_tally(
        file: UploadFile = File(...),
        diameters_px: str = Form(...),
        cm_per_px: Optional[float] = Form(default=None, gt=0.0),
        log_length_m: Optional[float] = Form(default=None, gt=0.0, le=30.0),
        photo_count: Optional[int] = Form(default=None, ge=1, le=MAX_COMPARE_LOGS),
    ) -> dict[str, Any]:
        """Compare the photo's logs with the team's tally sheet (.xlsx or .csv) for the same truck.

        ``diameters_px`` is the JSON list of the stack logs' diameters in photo pixels; ``cm_per_px`` is the
        scale, when there is one; ``photo_count`` is the number of stack logs when some have no size. The
        sheet's logs are compared as a population, not one by one.
        """
        cfg = get_config(fastapi_app)
        sizes = _photo_sizes(diameters_px)
        content = await file.read(TALLY_MAX_BYTES + 1)
        try:
            sheet = await run_in_threadpool(parse_tally, content, file.filename or "")
            comparison = compare_to_tally(
                sizes,
                sheet,
                cm_per_px=cm_per_px,
                length_m=log_length_m,
                factor=cfg.rear_audit.volume_correction_factor,
                thin_ratio=cfg.rear_audit.thin_diameter_ratio,
                photo_count=photo_count,
            )
        except (TallyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"sheet": {"filename": _sanitize_filename(file.filename, "tally.xlsx"), **sheet.summary()},
                "comparison": comparison.to_dict()}

    @fastapi_app.post("/loads")
    def create_load(request: LoadCreateRequest) -> dict[str, Any]:
        """Start a truck load, to be filled in set by set."""
        try:
            load = fastapi_app.state.loads.create(request.plate, request.photo_scope, request.notes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return load_payload(load)

    @fastapi_app.get("/loads")
    def list_loads() -> dict[str, Any]:
        """The saved loads, newest first, with where each stands."""
        rows = []
        for load in fastapi_app.state.loads.all_loads():
            payload = load_payload(load)["report"]
            rows.append(
                {
                    "load_id": load.load_id,
                    "plate": load.plate,
                    "created_at": load.created_at,
                    "photo_scope": load.photo_scope,
                    "sets": len(load.sets),
                    "status": payload["status"],
                    "photo_total": payload["photo_total"],
                    "video_total": payload["video_total"],
                    "message": payload["message"],
                }
            )
        return {"loads": rows}

    def _find_load(load_id: str) -> Any:
        try:
            return fastapi_app.state.loads.get(load_id)
        except LoadNotFound:
            raise HTTPException(status_code=404, detail="No load with this id.") from None

    @fastapi_app.get("/loads/{load_id}")
    def get_load(load_id: str) -> dict[str, Any]:
        """One load with its sets and the photo and camera counts compared."""
        return load_payload(_find_load(load_id))

    @fastapi_app.post("/loads/{load_id}/sets")
    def add_load_set(load_id: str) -> dict[str, Any]:
        """Add the next set (round of loading) to a load."""
        store = fastapi_app.state.loads
        try:
            store.add_set(load_id)
            return load_payload(store.get(load_id))
        except LoadNotFound:
            raise HTTPException(status_code=404, detail="No load with this id.") from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @fastapi_app.put("/loads/{load_id}/sets/{index}/video")
    def set_load_video(load_id: str, index: int, request: SetVideoRequest) -> dict[str, Any]:
        """Set the bay camera's count for a set: typed in, or from a finished video session."""
        count = request.count
        if request.session_id is not None:
            outputs_root = _resolve_outputs_dir(get_config(fastapi_app))
            saved = read_json(outputs_root / "reports" / f"{request.session_id}_video_report.json")
            if saved is None or "total_count" not in saved:
                raise HTTPException(status_code=404, detail="No video result with this session id.")
            count = int(saved["total_count"])
        assert count is not None
        try:
            load = fastapi_app.state.loads.set_video(load_id, index, count, session_id=request.session_id)
        except LoadNotFound:
            raise HTTPException(status_code=404, detail="No load with this id.") from None
        except SetNotFound:
            raise HTTPException(status_code=404, detail=f"That load has no set {index}.") from None
        return load_payload(load)

    @fastapi_app.put("/loads/{load_id}/sets/{index}/photo")
    def set_load_photo(load_id: str, index: int, request: SetPhotoRequest) -> dict[str, Any]:
        """Use an analysed rear photo as the photo of a set."""
        photo = photo_from_session(request.session_id)
        try:
            fastapi_app.state.loads.set_photo(load_id, index, photo)
        except LoadNotFound:
            raise HTTPException(status_code=404, detail="No load with this id.") from None
        except SetNotFound:
            raise HTTPException(status_code=404, detail=f"That load has no set {index}.") from None
        refresh_matches(load_id)
        return load_payload(fastapi_app.state.loads.get(load_id))

    @fastapi_app.put("/loads/{load_id}/sets/{index}/size-pick")
    def pick_log_size(load_id: str, index: int, request: SizePickRequest) -> dict[str, Any]:
        """Choose which reading of a log the photos disagree about is right (or take the choice back)."""
        outputs_root = _resolve_outputs_dir(get_config(fastapi_app))
        try:
            load = choose_size(fastapi_app.state.loads, load_id, outputs_root, index, request.index, request.reading)
        except LoadNotFound:
            raise HTTPException(status_code=404, detail="No load with this id.") from None
        except SetNotFound:
            raise HTTPException(status_code=404, detail=f"That load has no set {index}.") from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return load_payload(load)

    @fastapi_app.post("/analyze/stream")
    async def analyze_stream(payload: StreamAnalyzeRequest) -> dict[str, Any]:
        """Run event-triggered timber counting and sizing on an RTSP/HTTP stream."""
        stream_url = _require_stream_url(payload.rtsp_url)

        cfg = get_config(fastapi_app)
        outputs_root = _resolve_outputs_dir(cfg)
        det = get_video_detector(fastapi_app)
        resolved_session = payload.session_id or f"stream_{uuid4().hex[:8]}"

        pipeline = VideoLoadingPipeline(config=cfg, detector=det)
        try:
            report = await run_in_threadpool(
                pipeline.process_video,
                stream_url,
                outputs_root,
                resolved_session,
                max_seconds=payload.max_seconds,
                roi_profile=payload.roi_profile,
            )
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return _serialize_video_report(report, outputs_root, stream_url)

    @fastapi_app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        """Serve the upload-and-view demo page."""
        return FileResponse(INDEX_PAGE, media_type="text/html")

    @fastapi_app.post("/analyze/tags")
    async def analyze_tags(file: UploadFile = File(...)) -> dict[str, Any]:
        """Find yellow yard tags in a photo and return per-tag crops."""
        cfg = get_config(fastapi_app)
        outputs_root = _resolve_outputs_dir(cfg)
        safe_name = _sanitize_filename(file.filename, "upload_tags.jpg")
        session_id = f"{Path(safe_name).stem}_{uuid4().hex[:8]}"

        with tempfile.TemporaryDirectory(prefix="timber_tags_") as tmp_dir:
            upload_path = Path(tmp_dir) / safe_name
            await _save_upload_to_path(file, upload_path)

            pipeline = TagReaderPipeline(config=cfg)
            try:
                report = await run_in_threadpool(
                    pipeline.process_image,
                    upload_path,
                    outputs_root,
                    session_id,
                )
            except (FileNotFoundError, ValueError, OSError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        return _serialize_tag_report(report, outputs_root, safe_name)

    def _start_live(
        source: str | Path,
        label: str,
        session_id: str,
        roi_profile: Optional[str],
        max_seconds: Optional[float] = None,
        is_camera: bool = False,
        cleanup_dir: Optional[str] = None,
        target: Optional[tuple[str, int]] = None,
    ) -> dict[str, Any]:
        """Start the single background session, refusing while another one runs."""
        cfg = get_config(fastapi_app)
        require_video_model(cfg)  # fail on the request, not silently inside the thread
        outputs_root = _resolve_outputs_dir(cfg)

        def _run(session: LiveSession) -> dict[str, Any]:
            try:
                pipeline = VideoLoadingPipeline(config=cfg, detector=get_video_detector(fastapi_app))
                report = pipeline.process_video(
                    source,
                    outputs_root,
                    session_id,
                    max_seconds=max_seconds,
                    roi_profile=roi_profile,
                    on_frame=session.on_frame,
                    live=is_camera,
                )
                attach_video(target, report)
                return _serialize_video_report(report, outputs_root, label)
            finally:
                if cleanup_dir:
                    shutil.rmtree(cleanup_dir, ignore_errors=True)

        with live_lock:
            current = fastapi_app.state.live
            if current is not None and current.active:
                if cleanup_dir:
                    shutil.rmtree(cleanup_dir, ignore_errors=True)
                raise HTTPException(
                    status_code=409,
                    detail="An analysis is already running. Stop it first.",
                )
            session = LiveSession(label)
            fastapi_app.state.live = session
            session.start(_run)
        return session.snapshot()

    @fastapi_app.post("/live/stream")
    def live_stream(payload: LiveStreamRequest) -> dict[str, Any]:
        """Start watching an RTSP/HTTP camera stream."""
        stream_url = _require_stream_url(payload.rtsp_url)
        target = load_target(payload.load_id, payload.set_index)
        return _start_live(
            stream_url,
            label=redact_url(stream_url),
            session_id=payload.session_id or f"live_{uuid4().hex[:8]}",
            roi_profile=payload.roi_profile,
            max_seconds=payload.max_seconds,
            is_camera=True,
            target=target,
        )

    @fastapi_app.post("/live/video")
    async def live_video(
        file: UploadFile = File(...),
        roi_profile: Optional[str] = Query(default=None),
        load_id: Optional[str] = Query(default=None, pattern=r"^[A-Za-z0-9_.-]+$"),
        set_index: Optional[int] = Query(default=None, ge=1),
    ) -> dict[str, Any]:
        """Analyze an uploaded clip in the background so its progress can be watched."""
        target = load_target(load_id, set_index)
        safe_name = _sanitize_filename(file.filename, "upload_video.mp4")
        tmp_dir = tempfile.mkdtemp(prefix="timber_live_")
        upload_path = Path(tmp_dir) / safe_name
        try:
            await _save_upload_to_path(file, upload_path)
        except BaseException:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
        return _start_live(
            upload_path,
            label=safe_name,
            session_id=f"{Path(safe_name).stem}_{uuid4().hex[:8]}",
            roi_profile=roi_profile,
            cleanup_dir=tmp_dir,
            target=target,
        )

    @fastapi_app.get("/live")
    def live_status() -> dict[str, Any]:
        """Report progress of the current or most recent background analysis."""
        session = fastapi_app.state.live
        return session.snapshot() if session is not None else {"status": "idle"}

    @fastapi_app.get("/live/frame.jpg")
    def live_frame() -> Response:
        """Return the newest annotated frame."""
        session = fastapi_app.state.live
        jpeg = session.jpeg if session is not None else None
        if jpeg is None:
            raise HTTPException(status_code=404, detail="No frame yet.")
        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @fastapi_app.post("/live/stop")
    def live_stop() -> dict[str, Any]:
        """Stop the running analysis; its report is still written."""
        session = fastapi_app.state.live
        if session is None:
            return {"status": "idle"}
        session.stop()
        return session.snapshot()

    return fastapi_app


app = create_app()
