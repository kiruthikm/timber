"""FastAPI service exposing timber video loading analysis and rear-view log auditing."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import logging
import math
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import tempfile
import threading
from typing import Any, Literal, Optional, Union
from uuid import uuid4

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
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
from src import login, server_log
from src.accounts import Accounts
from src.live import LiveSession
from src.load_matching import choose_size, refresh_load_matches
from src.load_check import LoadCheck, check_load, overall_accuracy, size_accuracy, tally_sheet
from src.loads import (
    MAX_SETS,
    ExtraLog,
    HandCheck,
    LogLength,
    SidePhoto,
    StackLength,
    LoadNotFound,
    LoadSigned,
    LoadStore,
    LoadTally,
    SetNotFound,
    SetPhoto,
    read_json,
    summarize_load,
)
from src.log_length import LengthReading, Point, find_board, read_length
from src.log_sheet import LoadSheet, load_sheet, photo_scale, scale_from_log, signed_copy
from src.photo_quality import PhotoCheck
from src.photo_repeat import find_repeat
from src.rear_audit import MIN_LOGS_TO_JUDGE_STACK, RearAuditPipeline, load_image_bgr
from src.reference_board import board_pdf
from src.set_marks import current_marks
from src.stack_picture import stack_picture
from src.schemas import AppConfig, RearAuditReport, TruckSessionReport, load_settings
from src.storage import LOADS, SqliteRecords, StorageError, open_records
from src.tally_compare import MAX_FILE_BYTES as TALLY_MAX_BYTES, TallyError, compare_to_tally, parse_tally
from src.tag_reader import TagReaderPipeline, TagReadReport
from src.upload_limits import UploadLimitMiddleware
from src.video_pipeline import VideoLoadingPipeline, redact_url
from src.yard.api import PHOTO_ENDS, explain as explain_yard, router as yard_routes
from src.yard.app import Yard
from src.yard.errors import YardError

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"
STREAM_URL_PREFIXES = ("rtsp://", "rtsps://", "http://", "https://")
STATIC_DIR = Path(__file__).resolve().parent / "static"
PHONE_PAGE = STATIC_DIR / "phone" / "index.html"


REVALIDATE = {"Cache-Control": "no-cache"}  # ask again each time, so an update shows at once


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
    party: str = Field(..., max_length=60, pattern=r"\S")
    stacks: int = Field(default=0, ge=1, le=MAX_SETS)  # sets to start with; left out: none yet
    grade: str = Field(..., max_length=30, pattern=r"\S")
    length_m: Optional[float] = Field(default=None, ge=0.3, le=30.0)  # None: the usual length from the settings


class LoadDetailsRequest(BaseModel):
    """What to change about a load; one left out is not changed."""

    party: str = Field(default="", max_length=60, pattern=r"\S")  # may be left out, but not emptied
    grade: str = Field(default="", max_length=30, pattern=r"\S")
    length_m: float = Field(default=3.8, ge=0.3, le=30.0)


class SetCountsRequest(BaseModel):
    """The logs of a stack counted on the truck; null clears it."""

    hand_count: Optional[int] = Field(..., ge=0, le=100000)


class TappedEndsRequest(BaseModel):
    """Both ends of one log, tapped in a stack's side photo."""

    photo_id: str = Field(..., pattern=r"^[A-Za-z0-9_.-]+$")
    ends: tuple[Point, Point]


class TypedLengthRequest(BaseModel):
    length_m: float = Field(..., ge=0.3, le=30.0)


class LogLengthRequest(BaseModel):
    """One log of the stack's photo, by where its ring is; null gives it the length of its stack again."""

    session_id: str = Field(..., pattern=r"^[A-Za-z0-9_.-]+$")
    x: float
    y: float
    length_m: Optional[float] = Field(..., ge=0.3, le=30.0)


class LogScaleRequest(BaseModel):
    """A log of the photo that was measured with a tape: where its ring is, and its girth."""

    session_id: str = Field(..., pattern=r"^[A-Za-z0-9_.-]+$")
    x: float
    y: float
    girth_cm: float = Field(..., ge=10.0, le=500.0)


class SignOffRequest(BaseModel):
    """The name of the person who says the sheet is right. With the login on, it is the one signed in."""

    name: str = Field(default="", max_length=60)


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
    base = PureWindowsPath(filename or fallback_name).name  # knows both kinds of slash, whatever the server runs on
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
                "Train it (see docs/photo_and_video_tools.md) or set video.detector_mode to null."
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


NO_LOGS_MESSAGE = "No logs were found in this photo, so it is not used as the count of a set."


def _photo_not_used_reason(report: RearAuditReport, confirmed: bool) -> Optional[str]:
    """Why a fresh rear photo must not become a set's count by itself; ``None`` when it may.

    ``confirmed`` means the user insisted that the photo is a log stack (``force``).
    """
    if report.metadata.get("stack_rejected"):
        return "This does not look like a photo of a log stack, so it is not used as the count of a set."
    if report.total_count == 0:
        return NO_LOGS_MESSAGE
    found_by_model = report.metadata.get("primary_filtered_count", 0) > 0
    if report.total_count < MIN_LOGS_TO_JUDGE_STACK and not found_by_model and not confirmed:
        return (
            f"Only {report.total_count} round shape(s) were found, too few to tell whether this is a log stack. "
            "Check the marks and confirm the count before it is used for the set."
        )
    return None


def _repeat_message(index: int) -> str:
    return f"This is the same photo as set {index}, so it was not used again. Choose the photo of this set."


VIDEO_UPLOAD_PATHS = ("/analyze/video", "/live/video")
MAX_OTHER_BODY_MB = 10  # tally sheets have their own, smaller limit


def _upload_limit_mb(cfg: AppConfig, path: str) -> int:
    if path in VIDEO_UPLOAD_PATHS:
        return cfg.uploads.max_video_mb
    if path in ("/analyze/rear-image", "/analyze/tags") or path.endswith("/side-photo") or (path.startswith("/yard/") and path.endswith(PHOTO_ENDS)):
        return cfg.uploads.max_photo_mb
    return MAX_OTHER_BODY_MB


def _video_not_used_reason(report: TruckSessionReport) -> Optional[str]:
    """Why a finished run must not become a set's camera count by itself; ``None`` when it may."""
    if report.metadata.get("sampled_frames") == 0:
        return "No video frames could be read, so the set's camera count was not changed."
    if report.metadata.get("source_lost"):
        return (
            f"The camera stopped sending video, so the {report.total_count} log(s) counted may be only part of "
            "the set. The set's camera count was not changed: type it in if you know it."
        )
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
        stop_writing = server_log.start(active_cfg.server_log)
        logger.info("The app has started", extra={"database": records.name})
        (active_outputs / "snapshots").mkdir(parents=True, exist_ok=True)
        (active_outputs / "reports").mkdir(parents=True, exist_ok=True)
        try:
            if not await run_in_threadpool(records.all, LOADS) and any((active_outputs / "loads").glob("*.json")):
                logger.warning("The database has no loads, but there are load files of an older version. "
                               "To bring them in: python scripts/copy_records.py --from files --to %s", records.name)
        except StorageError as exc:  # it may be back in a minute, so the server starts all the same
            logger.error("%s", exc)
        yard = fastapi_app.state.yard
        yard.start()
        yield
        await run_in_threadpool(yard.stop)
        records.close()
        if fastapi_app.state.live is not None:
            fastapi_app.state.live.stop(timeout=20.0)
        logger.info("The app has stopped")
        stop_writing()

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
    records = open_records(initial_config.database)
    if isinstance(records, SqliteRecords) and records.path.resolve().is_relative_to(outputs_dir.resolve()):
        raise ValueError("database.sqlite_file must not be inside paths.outputs_dir, which the server hands out.")
    if initial_config.server_log.file and (PROJECT_ROOT / initial_config.server_log.file).resolve().is_relative_to(outputs_dir.resolve()):
        raise ValueError("server_log.file must not be inside paths.outputs_dir, which the server hands out.")
    fastapi_app.state.loads = LoadStore(records)
    fastapi_app.state.yard = Yard(initial_config, records, lambda: get_detector(fastapi_app), PROJECT_ROOT)
    fastapi_app.include_router(yard_routes)
    fastapi_app.add_exception_handler(YardError, explain_yard)
    photo_lock = threading.Lock()
    fastapi_app.add_middleware(
        UploadLimitMiddleware, limit_mb=lambda path: _upload_limit_mb(get_config(fastapi_app), path)
    )

    accounts = Accounts(records, initial_config.login.days)

    def login_on() -> bool:
        return login.login_needed(get_config(fastapi_app))

    # Added last, so they see a request before anything else does: the guard, and round it what writes down how it ended.
    fastapi_app.add_middleware(login.LoginGuard, accounts=accounts, needed=login_on)
    fastapi_app.add_middleware(server_log.RequestLog)
    fastapi_app.include_router(login.login_routes(accounts, login_on))

    def pictures_of(load: Any) -> dict[int, str]:
        """Address of each stack's small picture. The photo is in the address, so a new photo shows at once."""
        return {
            item.index: f"/loads/{load.load_id}/sets/{item.index}/picture.jpg?photo={item.photo.session_id}"
            for item in load.sets
            if item.photo is not None
        }

    def side_photo_path(photo_id: str) -> Path:
        return _resolve_outputs_dir(get_config(fastapi_app)) / "snapshots" / f"{photo_id}_side.jpg"

    def usual_lengths() -> list[float]:
        cfg = get_config(fastapi_app)
        return sorted({*cfg.loads.log_lengths_m, *([cfg.rear_audit.log_length_m] if cfg.rear_audit.log_length_m else [])})

    def length_source(length_m: Optional[float]) -> str:
        return "preset" if length_m in usual_lengths() else "typed"

    def sheet_of(load: Any) -> LoadSheet:
        cfg = get_config(fastapi_app)
        return load_sheet(_resolve_outputs_dir(cfg), load, cfg.rear_audit.volume_correction_factor)

    def load_payload(load: Any) -> dict[str, Any]:
        """A load with its sets compared, using the configured tolerance."""
        tolerance = get_config(fastapi_app).loads
        report = summarize_load(load, tolerance.count_tolerance_logs, tolerance.count_tolerance_pct)
        sheet = sheet_of(load)
        return {
            **load.model_dump(),
            "report": report.model_dump(),
            "check": check_load(load, sheet).model_dump(),
            "sheet": sheet.model_dump(),
            "pictures": pictures_of(load),
            "side_pictures": {
                s.index: _to_output_url(str(side_photo_path(s.side_photo.photo_id)), _resolve_outputs_dir(get_config(fastapi_app)))
                for s in load.sets if s.side_photo
            },
        }

    def load_target(load_id: Optional[str], set_index: Optional[int]) -> Optional[tuple[str, int]]:
        """Check a ``load_id`` + ``set_index`` pair before any slow work starts."""
        if load_id is None and set_index is None:
            return None
        if load_id is None or set_index is None:
            raise HTTPException(status_code=400, detail="Give both load_id and set_index, or neither.")
        try:
            fastapi_app.state.loads.get_open(load_id)
            fastapi_app.state.loads.require_set(load_id, set_index)
        except LoadNotFound:
            raise HTTPException(status_code=404, detail="No consignment with this id.") from None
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

    def hand_check_of(checked: dict[str, Any]) -> HandCheck:
        """What the person changed, from the summary saved with a checked count."""
        added = int(checked.get("added", 0))
        return HandCheck(kept=int(checked["total"]) - added, added=added, removed=int(checked.get("removed", 0)))

    def photo_from_session(session_id: str) -> SetPhoto:
        """The count of a rear photo session: the checked count if one was saved, else the draft."""
        outputs_root = _resolve_outputs_dir(get_config(fastapi_app))
        checked = read_json(outputs_root / "corrections" / f"{session_id}.json")
        report = read_json(outputs_root / "reports" / f"{session_id}_rear_report.json")
        if checked is None and report is None:
            raise HTTPException(status_code=404, detail="No rear photo result with this session id.")
        count = int(checked["total"] if checked is not None else report["total_count"])
        if count == 0:
            raise HTTPException(status_code=400, detail=NO_LOGS_MESSAGE)
        if checked is not None:
            volume = checked.get("volume") or {}
            return SetPhoto(
                session_id=session_id,
                count=count,
                volume_cft=volume.get("total_cft"),
                checked=True,
                hand_check=hand_check_of(checked),
                scale_source=checked.get("scale_source"),
                checks=photo_checks_of(report),
            )
        assert report is not None
        scale = (report.get("metadata") or {}).get("scale") or {}
        return SetPhoto(
            session_id=session_id,
            count=count,
            volume_cft=report.get("total_volume_cft"),
            checked=False,
            scale_source=scale.get("source"),
            checks=photo_checks_of(report),
        )

    def attach_photo(load_id: str, index: int, photo: SetPhoto) -> Optional[int]:
        """Make this the photo of the set, unless another set of the load has it: then that set's number."""
        store = fastapi_app.state.loads
        with photo_lock:  # two uploads at once must not both pass the check
            others = [(s.index, s.photo.session_id) for s in store.get(load_id).sets if s.photo and s.index != index]
            repeat = find_repeat(_resolve_outputs_dir(get_config(fastapi_app)), photo.session_id, others)
            if repeat is None:
                store.set_photo(load_id, index, photo)
        return repeat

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
        except (LoadNotFound, LoadSigned, SetNotFound, ValueError, OSError):
            logger.warning("Could not match the photos of load %s", load_id, exc_info=True)

    def attach_video(target: Optional[tuple[str, int]], report: TruckSessionReport) -> Optional[dict[str, Any]]:
        """Record a complete video analysis as a set's bay-camera count; never fails the analysis.

        Returns what happened, for the response: ``attached``, and a ``message`` when it was not.
        """
        if target is None:
            return None
        outcome: dict[str, Any] = {"load_id": target[0], "set_index": target[1], "attached": False}
        reason = _video_not_used_reason(report)
        if reason is not None:
            return {**outcome, "message": reason}
        try:
            fastapi_app.state.loads.set_video(*target, report.total_count, session_id=report.session_id)
        except (LoadNotFound, LoadSigned, SetNotFound, ValueError, OSError):
            logger.warning("Could not attach video %s to load set %s", report.session_id, target, exc_info=True)
            return {**outcome, "message": "The count could not be saved to the set. See the server log."}
        return {**outcome, "attached": True}

    fastapi_app.mount(
        "/outputs",
        StaticFiles(directory=str(outputs_dir)),
        name="outputs",
    )

    @fastapi_app.exception_handler(LoadSigned)
    async def explain_signed(_request: Any, exc: LoadSigned) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @fastapi_app.exception_handler(StorageError)
    async def explain_database(_request: Any, exc: StorageError) -> JSONResponse:
        logger.error("%s", exc)
        if is_disk_full(exc):
            return JSONResponse({"detail": DISK_FULL_MESSAGE}, status_code=507)
        return JSONResponse({"detail": login.DATABASE_DOWN}, status_code=503)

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
            "database": records.name,
            "device": det.device,
            "fp16": det.is_fp16,
            "mode": cfg.model.mode,
            "video_mode": cfg.video_mode(),
            "video_model_ready": video_model_ready(cfg),
            "max_photo_mb": cfg.uploads.max_photo_mb,
            "max_video_mb": cfg.uploads.max_video_mb,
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

        attached = attach_video(target, report)
        payload = _serialize_video_report(report, outputs_root, safe_name)
        if attached:
            payload["load"] = attached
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
            # A photo that shows no log stack, or may not, is not a count of the set until a person says so.
            reason = _photo_not_used_reason(report, confirmed=force)
            repeat: Optional[int] = None
            if reason is None:
                repeat = await run_in_threadpool(
                    attach_photo,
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
                if repeat is None:
                    await run_in_threadpool(refresh_matches, target[0])
                else:
                    reason = _repeat_message(repeat)
            payload["load"] = {"load_id": target[0], "set_index": target[1], "attached": reason is None}
            if reason is not None:
                payload["load"]["message"] = reason
            if repeat is not None:
                payload["load"]["same_as_set"] = repeat
        return payload

    @fastapi_app.post("/corrections/rear")
    def correct_rear(correction: RearCorrection) -> dict[str, Any]:
        """Save a hand-checked rear count, plus training labels when every log is outlined."""
        cfg = get_config(fastapi_app)
        outputs_root = _resolve_outputs_dir(cfg)
        used = fastapi_app.state.loads.sets_using_photo(correction.session_id)
        for load, _ in used:
            fastapi_app.state.loads.get_open(load.load_id)  # before anything is written
        if not correction.marks:
            if used:
                load, index = used[0]
                raise HTTPException(
                    status_code=400,
                    detail=f"No log is marked, and this photo is the count of set {index} of {load.plate}. "
                    "Mark the logs, or give that set another photo.",
                )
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
            correction.session_id, int(result["total"]), volume.get("total_cft"), checked=True, hand_check=hand_check_of(result)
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
        length_m = request.length_m or get_config(fastapi_app).rear_audit.log_length_m
        try:
            load = fastapi_app.state.loads.create(
                request.plate, request.photo_scope, request.notes, party=request.party, sets=request.stacks,
                grade=request.grade,
                length_m=length_m,
                length_source=length_source(length_m),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return load_payload(load)

    @fastapi_app.get("/loads")
    def list_loads() -> dict[str, Any]:
        """The saved loads, newest first, with where each stands."""
        rows = []
        checks: list[LoadCheck] = []
        for load in fastapi_app.state.loads.all_loads():
            full = load_payload(load)
            checks.append(LoadCheck.model_validate(full["check"]))
            payload = full["report"]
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
                    "party": load.party,
                    "check": full["check"],
                    "pictures": pictures_of(load),
                }
            )
        overall, sizes = overall_accuracy(checks), size_accuracy(checks)
        return {
            "loads": rows,
            "accuracy": overall.model_dump() if overall else None,
            "size_accuracy": sizes.model_dump() if sizes else None,
        }

    def _find_load(load_id: str) -> Any:
        try:
            return fastapi_app.state.loads.get(load_id)
        except LoadNotFound:
            raise HTTPException(status_code=404, detail="No consignment with this id.") from None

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
            raise HTTPException(status_code=404, detail="No consignment with this id.") from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def change_load(change: Any) -> dict[str, Any]:
        """Run a change of the store and answer with the load, or with why it could not be made."""
        try:
            return load_payload(change())
        except LoadNotFound:
            raise HTTPException(status_code=404, detail="No consignment with this id.") from None
        except SetNotFound:
            raise HTTPException(status_code=404, detail="That consignment has no such stack.") from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @fastapi_app.delete("/loads/{load_id}/sets/{index}")
    def remove_load_set(load_id: str, index: int) -> dict[str, Any]:
        """Take out the last set while it is still empty."""
        return change_load(lambda: fastapi_app.state.loads.remove_last_set(load_id, index))

    @fastapi_app.put("/loads/{load_id}/sets/{index}/counts")
    def set_load_counts(load_id: str, index: int, request: SetCountsRequest) -> dict[str, Any]:
        """The logs of a stack counted on the truck, which the sheet must then agree with."""
        return change_load(lambda: fastapi_app.state.loads.set_hand_count(load_id, index, request.hand_count))

    @fastapi_app.patch("/loads/{load_id}")
    def change_load_details(load_id: str, request: LoadDetailsRequest) -> dict[str, Any]:
        """Correct the party, the grade or the log length."""
        details = request.model_dump(include=request.model_fields_set)
        if "length_m" in details:
            details["length_source"] = length_source(request.length_m)
        return change_load(lambda: fastapi_app.state.loads.set_details(load_id, details))

    @fastapi_app.get("/log-lengths")
    def get_log_lengths() -> dict[str, Any]:
        """The usual log lengths, and the one to fill in for a new load."""
        return {"usual_m": usual_lengths(), "default_m": get_config(fastapi_app).rear_audit.log_length_m}

    @fastapi_app.put("/loads/{load_id}/sets/{index}/length")
    def set_stack_length(load_id: str, index: int, request: Union[TappedEndsRequest, TypedLengthRequest]) -> dict[str, Any]:
        """Give a stack its own log length: typed, or measured between two ends tapped in its side photo."""
        store = fastapi_app.state.loads
        if isinstance(request, TypedLengthRequest):
            length = StackLength(length_m=request.length_m, source=length_source(request.length_m))
            return change_load(lambda: store.set_length(load_id, index, length))

        def change() -> Any:
            reading = measure_side(load_id, index, request)
            if reading.length_m is None:
                raise ValueError(reading.problem)
            measured = StackLength(length_m=reading.length_m, source="measured", margin_cm=reading.margin_cm, ends=request.ends)
            return store.set_length(load_id, index, measured, request.photo_id)

        return change_load(change)

    @fastapi_app.delete("/loads/{load_id}/sets/{index}/length")
    def remove_stack_length(load_id: str, index: int) -> dict[str, Any]:
        """Give the stack the length of the load again."""
        return change_load(lambda: fastapi_app.state.loads.set_length(load_id, index, None))

    def measure_side(load_id: str, index: int, request: TappedEndsRequest) -> LengthReading:
        load = fastapi_app.state.loads.require_set(load_id, index)
        photo = next(s.side_photo for s in load.sets if s.index == index)
        if photo is None or photo.photo_id != request.photo_id:
            raise ValueError("The side photo was changed. Tap both ends again.")
        return read_length(photo, request.ends, get_config(fastapi_app).rear_audit.reference_marker_cm, usual_lengths())

    @fastapi_app.post("/loads/{load_id}/sets/{index}/measure-length")
    def measure_stack_length(load_id: str, index: int, request: TappedEndsRequest) -> dict[str, Any]:
        """What two tapped ends give. Nothing is saved until a person accepts it."""
        try:
            return measure_side(load_id, index, request).model_dump()
        except (LoadNotFound, SetNotFound):
            raise HTTPException(status_code=404, detail="That consignment has no such stack.") from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @fastapi_app.put("/loads/{load_id}/sets/{index}/side-photo")
    async def set_side_photo(load_id: str, index: int, file: UploadFile = File(...)) -> dict[str, Any]:
        """Keep a photo of the side of a stack, to measure a log's length in."""
        load_target(load_id, index)
        cfg = get_config(fastapi_app).rear_audit
        photo_id = f"{load_id}_{index}_{uuid4().hex[:8]}"
        path = side_photo_path(photo_id)

        def keep(upload: Path) -> SidePhoto:
            image = load_image_bgr(upload)
            path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(path), image):
                raise HTTPException(status_code=507, detail="Could not save the photo. Check free disk space.")
            board = find_board(image, cfg.reference_marker_dictionary, cfg.reference_marker_ids) if cfg.reference_marker_cm else []
            return SidePhoto(photo_id=photo_id, width=image.shape[1], height=image.shape[0], board=board)

        with tempfile.TemporaryDirectory(prefix="timber_side_") as tmp_dir:
            upload = Path(tmp_dir) / _sanitize_filename(file.filename, "side.jpg")
            await _save_upload_to_path(file, upload)
            try:
                photo = await run_in_threadpool(keep, upload)
            except (FileNotFoundError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return change_load(lambda: fastapi_app.state.loads.set_side_photo(load_id, index, photo))

    @fastapi_app.put("/loads/{load_id}/sets/{index}/log-length")
    def set_log_length(load_id: str, index: int, request: LogLengthRequest) -> dict[str, Any]:
        """Give one log a length that differs from its stack."""
        outputs_root = _resolve_outputs_dir(get_config(fastapi_app))

        def change() -> Any:
            marks = (current_marks(outputs_root, request.session_id) or {}).get("marks", [])
            near = LogLength(x=request.x, y=request.y, length_m=1.0)
            if request.length_m is not None and not any(near.is_at(m["x"], m["y"]) and not m["removed"] for m in marks):
                raise ValueError("Save the count first, then choose the log.")
            return fastapi_app.state.loads.set_log_length(
                load_id, index, request.session_id, request.x, request.y, request.length_m)

        return change_load(change)

    @fastapi_app.put("/loads/{load_id}/sets/{index}/scale")
    def set_stack_scale(load_id: str, index: int, request: LogScaleRequest) -> dict[str, Any]:
        """Take the sizes of a stack's photo from one log measured with a tape, when there is no size board."""
        outputs_root = _resolve_outputs_dir(get_config(fastapi_app))

        def change() -> Any:
            scale = scale_from_log(outputs_root, request.session_id, request.x, request.y, request.girth_cm)
            return fastapi_app.state.loads.set_scale(load_id, index, scale)

        return change_load(change)

    @fastapi_app.delete("/loads/{load_id}/sets/{index}/scale")
    def remove_stack_scale(load_id: str, index: int) -> dict[str, Any]:
        """Go back to the scale of the size board, if the photo has one."""
        return change_load(lambda: fastapi_app.state.loads.set_scale(load_id, index, None))

    @fastapi_app.post("/loads/{load_id}/sets/{index}/extra-logs")
    def add_extra_log(load_id: str, index: int, log: ExtraLog) -> dict[str, Any]:
        """Add a log the photo does not show: its girth by tape, or none for the middle size of the stack."""
        return change_load(lambda: fastapi_app.state.loads.add_extra_log(load_id, index, log))

    @fastapi_app.delete("/loads/{load_id}/sets/{index}/extra-logs/{position}")
    def remove_extra_log(load_id: str, index: int, position: int) -> dict[str, Any]:
        return change_load(lambda: fastapi_app.state.loads.remove_extra_log(load_id, index, position))

    @fastapi_app.get("/loads/{load_id}/sets/{index}/marks")
    def get_load_marks(load_id: str, index: int) -> dict[str, Any]:
        """The photo of a stack and its marks, to be checked by hand."""
        load = _find_load(load_id)
        item = next((s for s in load.sets if s.index == index), None)
        if item is None or item.photo is None:
            raise HTTPException(status_code=404, detail="This stack has no photo yet.")
        outputs_root = _resolve_outputs_dir(get_config(fastapi_app))
        marks = current_marks(outputs_root, item.photo.session_id)
        if marks is None:
            raise HTTPException(status_code=404, detail="The photo of this stack is no longer on the server.")
        source = source_image_path(outputs_root, item.photo.session_id)
        return {
            **marks,
            "image_url": _to_output_url(str(source), outputs_root),
            "scale": photo_scale(outputs_root, item.photo.session_id, item.scale).model_dump(),
            "taped": item.scale.model_dump() if item.scale else None,
            "length_m": item.length.length_m if item.length else load.length_m,
            "log_lengths": [own.model_dump() for own in item.log_lengths],
            "factor": get_config(fastapi_app).rear_audit.volume_correction_factor,
        }

    @fastapi_app.get("/loads/{load_id}/sets/{index}/picture.jpg")
    def get_stack_picture(load_id: str, index: int) -> FileResponse:
        """A small picture of a stack for the lists, cropped to its logs."""
        item = next((s for s in _find_load(load_id).sets if s.index == index), None)
        outputs_root = _resolve_outputs_dir(get_config(fastapi_app))
        path = stack_picture(outputs_root, item.photo.session_id) if item is not None and item.photo is not None else None
        if path is None:
            raise HTTPException(status_code=404, detail="There is no photo of this stack.")
        return FileResponse(path, media_type="image/jpeg", headers=REVALIDATE)

    @fastapi_app.put("/loads/{load_id}/tally")
    async def set_load_tally(load_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
        """Keep what the team's hand tally says, to compare it with the signed log sheet."""
        content = await file.read(TALLY_MAX_BYTES + 1)
        try:
            sheet = await run_in_threadpool(parse_tally, content, file.filename or "")
        except TallyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        tally = LoadTally(
            filename=_sanitize_filename(file.filename, "tally.xlsx"),
            logs=sheet.count,
            total_cft=round(sheet.total_cft, 2),
            mean_girth_cm=sum(log.girth_cm for log in sheet.logs) / sheet.count,
            warnings=sheet.warnings[:20],
        )
        return change_load(lambda: fastapi_app.state.loads.set_tally(load_id, tally))

    @fastapi_app.delete("/loads/{load_id}/tally")
    def remove_load_tally(load_id: str) -> dict[str, Any]:
        return change_load(lambda: fastapi_app.state.loads.set_tally(load_id, None))

    @fastapi_app.put("/loads/{load_id}/sign-off")
    def sign_off_load(load_id: str, request: SignOffRequest, asked: Request) -> dict[str, Any]:
        """Sign the log sheet, once every log is checked and has a size. The hand tally plays no part."""

        person = asked.scope["person"]
        name = person.name if person else request.name.strip()
        if not name:
            raise HTTPException(status_code=422, detail="Type your name to sign off.")

        def signed_sheet(load: Any) -> Any:
            if load.photo_scope != "set_only":
                raise ValueError("Only a load with one photo per stack can be signed off.")
            sheet = sheet_of(load)
            problems = check_load(load, sheet).problems
            if problems:
                raise ValueError(" ".join(problems))
            return signed_copy(sheet)

        return change_load(lambda: fastapi_app.state.loads.sign_off(load_id, name, signed_sheet))

    @fastapi_app.delete("/loads/{load_id}/sign-off")
    def reopen_load(load_id: str) -> dict[str, Any]:
        """Take the sign-off back so the load can be changed."""
        return change_load(lambda: fastapi_app.state.loads.reopen(load_id))

    @fastapi_app.get("/loads/{load_id}/summary.xlsx")
    def load_summary_sheet(load_id: str) -> Response:
        """The signed log sheet as Excel, laid out like the team's tally."""
        load = _find_load(load_id)
        try:
            sheet = tally_sheet(load, sheet_of(load))
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        headers = {"Content-Disposition": f'attachment; filename="{sheet.filename}"'}
        return Response(content=sheet.content, media_type=XLSX_MEDIA_TYPE, headers=headers)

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
            raise HTTPException(status_code=404, detail="No consignment with this id.") from None
        except SetNotFound:
            raise HTTPException(status_code=404, detail=f"That load has no set {index}.") from None
        return load_payload(load)

    @fastapi_app.put("/loads/{load_id}/sets/{index}/photo")
    def set_load_photo(load_id: str, index: int, request: SetPhotoRequest) -> dict[str, Any]:
        """Use an analysed rear photo as the photo of a set."""
        photo = photo_from_session(request.session_id)
        try:
            fastapi_app.state.loads.require_set(load_id, index)
            repeat = attach_photo(load_id, index, photo)
        except LoadNotFound:
            raise HTTPException(status_code=404, detail="No consignment with this id.") from None
        except SetNotFound:
            raise HTTPException(status_code=404, detail=f"That load has no set {index}.") from None
        if repeat is not None:
            raise HTTPException(status_code=409, detail=_repeat_message(repeat))
        refresh_matches(load_id)
        return load_payload(fastapi_app.state.loads.get(load_id))

    @fastapi_app.put("/loads/{load_id}/sets/{index}/size-pick")
    def pick_log_size(load_id: str, index: int, request: SizePickRequest) -> dict[str, Any]:
        """Choose which reading of a log the photos disagree about is right (or take the choice back)."""
        outputs_root = _resolve_outputs_dir(get_config(fastapi_app))
        try:
            load = choose_size(fastapi_app.state.loads, load_id, outputs_root, index, request.index, request.reading)
        except LoadNotFound:
            raise HTTPException(status_code=404, detail="No consignment with this id.") from None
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
        """The screens for checking a truck load, on a phone or a computer."""
        return FileResponse(PHONE_PAGE, media_type="text/html", headers=REVALIDATE)

    @fastapi_app.get("/tools", include_in_schema=False)
    def tools() -> RedirectResponse:
        """The tools had a page of their own; links to it now open their list in the app."""
        return RedirectResponse("/#/tools", 303)

    @fastapi_app.get("/size-board.pdf")
    def size_board() -> Response:
        """The size board, to print on A4 and hold level with the log ends in every photo."""
        cfg = get_config(fastapi_app).rear_audit
        if cfg.reference_marker_cm is None:
            raise HTTPException(status_code=404, detail="No size board is set up (rear_audit.reference_marker_cm).")
        try:
            content = board_pdf(cfg.reference_marker_cm, cfg.reference_marker_ids or [0, 1], cfg.reference_marker_dictionary)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return Response(content, media_type="application/pdf",
                        headers={"Content-Disposition": 'inline; filename="size-board.pdf"', **REVALIDATE})

    @fastapi_app.get("/sw.js", include_in_schema=False)
    def offline_copy() -> FileResponse:
        """Keeps the screens on the phone, so that they open without a connection. It may only look after pages below its own address."""
        return FileResponse(STATIC_DIR / "phone" / "sw.js", media_type="text/javascript", headers=REVALIDATE)

    @fastapi_app.get("/phone/{name}", include_in_schema=False)
    def phone_file(name: Literal["app.js", "account.js", "office.js", "tools.js", "outbox.js", "yard.js", "measure.js", "dispatch.js", "study.js", "app.css", "yard.css",
                                 "icon.svg", "app.webmanifest"]) -> FileResponse:
        kind = {".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".webmanifest": "application/manifest+json"}[Path(name).suffix]
        return FileResponse(STATIC_DIR / "phone" / name, media_type=kind, headers=REVALIDATE)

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
                attached = attach_video(target, report)
                payload = _serialize_video_report(report, outputs_root, label)
                if attached:
                    payload["load"] = attached
                return payload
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
