"""FastAPI service exposing timber video loading analysis and rear-view log auditing."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path
import re
import tempfile
import threading
from typing import Any, Optional
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.detector import TimberDetector
from src.rear_audit import RearAuditPipeline
from src.schemas import AppConfig, RearAuditReport, TruckSessionReport, load_settings
from src.video_pipeline import VideoLoadingPipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"
STREAM_URL_PREFIXES = ("rtsp://", "rtsps://", "http://", "https://")


class StreamAnalyzeRequest(BaseModel):
    """Request payload for analyzing an RTSP/HTTP video stream."""

    rtsp_url: str = Field(..., min_length=1)
    max_seconds: Optional[float] = Field(default=30.0, gt=0.0)
    roi_profile: Optional[str] = None
    session_id: Optional[str] = None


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

    fastapi_app = FastAPI(
        title="Timber Loading CV Prototype API",
        version="0.1.0",
        lifespan=lifespan,
    )
    fastapi_app.state.config = initial_config
    fastapi_app.state.detector = detector
    fastapi_app.state.detector_lock = threading.Lock()
    fastapi_app.state.outputs_dir = outputs_dir

    fastapi_app.mount(
        "/outputs",
        StaticFiles(directory=str(outputs_dir)),
        name="outputs",
    )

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
        }

    @fastapi_app.post("/analyze/video")
    async def analyze_video(
        file: UploadFile = File(...),
        session_id: Optional[str] = Query(default=None),
    ) -> dict[str, Any]:
        """Run event-triggered timber counting and sizing on an uploaded loading video."""
        cfg = get_config(fastapi_app)
        outputs_root = _resolve_outputs_dir(cfg)
        det = get_detector(fastapi_app)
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

        return _serialize_video_report(report, outputs_root, safe_name)

    @fastapi_app.post("/analyze/rear-image")
    async def analyze_rear_image(
        file: UploadFile = File(...),
        session_id: Optional[str] = Query(default=None),
    ) -> dict[str, Any]:
        """Run circular log-end counting and thin-log auditing on a rear-view image."""
        cfg = get_config(fastapi_app)
        outputs_root = _resolve_outputs_dir(cfg)
        det = get_detector(fastapi_app)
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
                )
            except (FileNotFoundError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except RuntimeError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

        return _serialize_rear_report(report, outputs_root, safe_name)

    @fastapi_app.post("/analyze/stream")
    async def analyze_stream(payload: StreamAnalyzeRequest) -> dict[str, Any]:
        """Run event-triggered timber counting and sizing on an RTSP/HTTP stream."""
        stream_url = payload.rtsp_url.strip()
        if not stream_url.lower().startswith(STREAM_URL_PREFIXES):
            raise HTTPException(
                status_code=400,
                detail="rtsp_url must start with rtsp://, rtsps://, http://, or https://.",
            )

        cfg = get_config(fastapi_app)
        outputs_root = _resolve_outputs_dir(cfg)
        det = get_detector(fastapi_app)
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

    return fastapi_app


app = create_app()
