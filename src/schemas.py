"""Pydantic data contracts and configuration loader for the Timber CV prototype."""

import os
from pathlib import Path
from typing import Annotated, Any, Literal, Mapping, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

SizeFlag = Literal["NORMAL", "SHORT", "THIN", "SHORT_AND_THIN"]


class TimberRecord(BaseModel):
    """Single detected and measured timber log from a truck loading session."""

    log_id: int
    drop_timestamp: float
    length_m: float
    diameter_cm: float
    length_px: float
    diameter_px: float
    size_flag: SizeFlag
    confidence: float = 0.0
    snapshot_path: Optional[str] = None


class TruckSessionReport(BaseModel):
    """Aggregated video loading audit report for a truck session."""

    session_id: str
    source_file: str
    total_count: int
    median_length_m: float
    median_diameter_cm: float = 0.0
    smaller_than_batch_count: int
    logs: list[TimberRecord]
    snapshot_paths: list[str] = Field(default_factory=list)
    annotated_video_path: Optional[str] = None
    report_path: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RearLogRecord(BaseModel):
    """Single detected log cross-section from a rear-view truck stack image."""

    log_id: int
    center_xy: tuple[float, float]
    location: Literal["stack", "floor"] = "stack"
    # Size fields are None for floor logs: only a fragment of the log is detected there.
    diameter_px: Optional[float] = None
    diameter_cm: Optional[float] = None
    size_flag: Optional[SizeFlag] = None
    # Set only for detections made by the model; shape-finding has no real confidence.
    confidence: Optional[float] = None
    # Share (0-1) of the circle's rim that lies on a clear edge in the full-size photo. Set for
    # circles found by shape (Hough, contour, rescue), which have no model confidence. It is a
    # measure of how well the circle sits on a visible rim, not a probability that it is a log:
    # 0.5 or more is a clear rim; a low value is a circle worth a look, such as one drawn on a
    # ring inside a log or on a recessed one.
    rim_edge_cover: Optional[float] = None
    # Quarter-girth volume. A floor log has no outline, so it uses the median diameter.
    volume_cft: Optional[float] = None


class RearAuditReport(BaseModel):
    """Aggregated rear-view cross-section audit report for a loaded truck."""

    session_id: str
    source_file: str
    total_count: int
    median_diameter_px: float
    thin_count: int
    logs: list[RearLogRecord]
    # Set only when both rear_audit.pixel_to_cm and rear_audit.log_length_m are configured.
    total_volume_cft: Optional[float] = None
    annotated_image_path: Optional[str] = None
    report_path: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class HardwareConfig(BaseModel):
    """Compute device and precision configuration."""

    device: str = "auto"
    use_fp16: bool = True


class ModelConfig(BaseModel):
    """Detection and segmentation model configuration."""

    mode: Literal["zero_shot", "custom"] = "zero_shot"
    custom_weights_path: str = "models/best.pt"
    yolo_world_weights: str = "yolov8s-worldv2.pt"
    sam_weights: str = "mobile_sam.pt"
    conf_threshold: float = Field(default=0.20, ge=0.0, le=1.0)
    iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    classes: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "timber": ["wooden log", "timber", "tree trunk", "log"],
            "grapple": [
                "excavator grapple",
                "crane claw",
                "grapple claw",
                "excavator bucket",
            ],
            "rear_log_end": [
                "wooden log cross section",
                "round log end",
                "tree stump",
                "circular wood",
            ],
        }
    )


class VideoConfig(BaseModel):
    """Video loading pipeline and ROI state-machine settings."""

    target_fps: float = Field(default=4.0, gt=0.0)
    clear_hold_seconds: float = Field(default=1.5, ge=0.0)
    delta_iou_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    min_timber_area_px: int = Field(default=1500, ge=0)
    save_annotated_video: bool = False
    # Model for videos and live streams. None uses ``model.mode`` for everything; "custom"
    # runs videos on the trained ``model.custom_weights_path`` while rear photos keep using
    # ``model.mode`` (the trained model has no rear-log-end class).
    detector_mode: Optional[Literal["zero_shot", "custom"]] = None
    counting_mode: Literal["bed_delta", "grapple_drop", "hybrid"] = "hybrid"
    roi_polygon_norm: list[list[float]] = Field(
        default_factory=lambda: [[0.0, 0.25], [1.0, 0.25], [1.0, 0.95], [0.0, 0.95]]
    )
    roi_polygon: Optional[list[list[float]]] = None
    active_roi_profile: Optional[str] = None
    roi_profiles: dict[str, list[list[float]]] = Field(
        default_factory=lambda: {
            "landscape_side": [[0.04, 0.42], [0.78, 0.42], [0.78, 0.82], [0.04, 0.82]],
            "portrait_side": [[0.0, 0.65], [1.0, 0.65], [1.0, 1.0], [0.0, 1.0]],
            "overhead": [[0.10, 0.15], [0.90, 0.15], [0.90, 0.85], [0.10, 0.85]],
        }
    )


class GeometryConfig(BaseModel):
    """Metric conversion, optional homography, and size outlier thresholds."""

    pixel_to_meter: float = Field(default=0.005, gt=0.0)
    homography_src_points: Optional[list[list[float]]] = None
    homography_dst_points: Optional[list[list[float]]] = None
    short_length_ratio: float = Field(default=0.80, gt=0.0, le=1.0)
    thin_diameter_ratio: float = Field(default=0.75, gt=0.0, le=1.0)


class RearAuditConfig(BaseModel):
    """Rear-view circular log-end filtering and outlier parameters."""

    min_circularity: float = Field(default=0.45, ge=0.0, le=1.0)
    min_area_px: int = Field(default=400, ge=0)
    max_area_ratio: float = Field(default=0.15, gt=0.0, le=1.0)
    thin_diameter_ratio: float = Field(default=0.75, gt=0.0, le=1.0)
    pixel_to_cm: Optional[float] = Field(default=None, gt=0.0)
    # Logs lying on the truck floor in front of the stack are not part of the load being counted.
    # Turn this on to detect them, count them and give them the median volume.
    count_floor_logs: bool = False
    # One length for every log in the load. With pixel_to_cm it gives the quarter-girth cft.
    log_length_m: Optional[float] = Field(default=None, gt=0.0)
    # Side of the black square of a printed ArUco marker placed flat against the log ends.
    # When set, the marker found in the photo gives the scale in place of pixel_to_cm.
    reference_marker_cm: Optional[float] = Field(default=None, gt=0.0)
    reference_marker_dictionary: str = Field(default="DICT_4X4_50", pattern=r"^DICT_[A-Z0-9_]+$")
    # Only these marker ids count as the reference board; None accepts any id.
    reference_marker_ids: Optional[list[int]] = Field(default=None, max_length=64)
    # From scripts/calibrate_volume.py: multiplies every volume so it matches tape-measured loads,
    # and the typical error left over, which the page shows as a range around the total.
    volume_correction_factor: float = Field(default=1.0, gt=0.0, le=5.0)
    volume_error_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    # A dim photo is brightened (a straight gain on the whole photo) before the log finders see it,
    # because their edge limits are fixed grey levels. A photo that is bright enough is not touched.
    lift_dim_photos: bool = True
    # The shape-finding count of one photo jumps by a few logs on a mirrored, re-saved or resized copy.
    # With this on, the finders also run on a mirrored and a half-size copy and a circle is kept only
    # when two of the three runs agree on it. It triples the finding time (about 25 s for a 12 MP photo
    # on a CPU) and only runs on photos at least 2400 px on the short side.
    consensus_vote: bool = True
    # The photo gets a note ("count unstable") when the three runs differ by more than this many logs.
    consensus_max_spread: int = Field(default=3, ge=0)
    # A circle under the THIN limit may sit on a ring inside the log, off to one side of the log's own
    # rim. With this on, such a circle is replaced by the bigger, clearer outline it encloses within.
    # It only moves and resizes circles; the count never changes.
    regrow_thin_circles: bool = True
    # A second opinion from SAM, once the count is settled: it is asked for the mask at each circle's
    # centre and at the spots a log could be missing. A circle that sits well off its log's mask is
    # moved onto it, and a clean round log-sized mask that touches the stack and overlaps no circle is
    # added. Needs the zero-shot model mode (it loads SAM); costs roughly 10-15 s of CPU per photo.
    sam_check: bool = True
    # Count log ends from SAM outlines of the whole stack, and use the circle finders only when no stack
    # is found that way. Needs the zero-shot model mode; roughly 30-40 s of CPU for a full stack.
    outline_finder: bool = True
    # Where the truck bed is in the photo, as shares of its width and height (left, top, right, bottom),
    # for a camera that does not move. The circle finders search only there and a circle centred outside
    # it is dropped. None: the stack is found without it, which cannot tell a yard log behind the truck from a log in it.
    bed_region: Optional[list[float]] = Field(default=None, min_length=4, max_length=4)

    @field_validator("bed_region")
    @classmethod
    def _bed_region_is_a_box(cls, value: Optional[list[float]]) -> Optional[list[float]]:
        if value is not None:
            left, top, right, bottom = value
            if not (0.0 <= left < right <= 1.0 and 0.0 <= top < bottom <= 1.0):
                raise ValueError("bed_region must be [left, top, right, bottom] as shares of the photo, with left < right and top < bottom")
        return value


class LoadsConfig(BaseModel):
    """How closely the bay-camera count and the phone-photo count of a set must agree."""

    # A set is flagged when the two counts differ by more than the larger of these two.
    count_tolerance_logs: int = Field(default=1, ge=0)
    count_tolerance_pct: float = Field(default=5.0, ge=0.0, le=100.0)
    # Match the logs of each photo with the photo before it, so the new logs of a set are found one
    # by one instead of by subtracting counts. Off: counts are subtracted.
    match_photos: bool = True
    # The usual lengths of the logs in metres, offered as buttons. ``rear_audit.log_length_m`` is filled in.
    log_lengths_m: list[Annotated[float, Field(ge=0.3, le=30.0)]] = Field(default_factory=list, max_length=12)


class UploadsConfig(BaseModel):
    """The largest files the server accepts, in megabytes."""

    max_photo_mb: int = Field(default=40, ge=1)
    max_video_mb: int = Field(default=2048, ge=1)


class LoginConfig(BaseModel):
    """Who may use the app."""

    required: bool = True
    days: float = Field(default=14.0, gt=0.0, le=365.0)  # how long a sign-in lasts


class MeasurementConfig(BaseModel):
    """Measuring a log on the ground, one cut face at a time, and the rule it is paid by (``src/yard``)."""

    model_config = ConfigDict(extra="forbid")  # a name typed wrong is an error, not ignored

    # The printed marker held level with the cut face. None: the size board of ``rear_audit``.
    marker_cm: Optional[float] = Field(default=None, gt=0.0)
    marker_ids: Optional[list[int]] = Field(default=None, max_length=64)
    # The commercial rule: which diameter of a face counts, and which end.
    basis: Literal["area", "tape", "narrowest"] = "area"
    end: Literal["lower", "average"] = "lower"
    rule_confirmed: bool = False  # True once the business has said that this is how logs are paid
    # Ends that differ by more than this share of the bigger one may belong to two logs, so a person is asked. None: never.
    end_difference_pct: Optional[float] = Field(default=30.0, gt=0.0, lt=100.0)
    # Lens corrections made by scripts/calibrate_camera.py, one file per phone. None are needed to start.
    lenses_dir: str = "data/private/lenses"


class TimberIdConfig(BaseModel):
    """When a cut face counts as the same log. See docs/timberid.md before changing a limit."""

    model_config = ConfigDict(extra="forbid")

    accept_points: int = Field(default=25, ge=8)  # matching points that lie the same way on both faces
    review_points: int = Field(default=12, ge=4)  # fewer than ``accept_points``, enough for a person to look
    lead: float = Field(default=2.0, ge=1.0)  # the best log must have this many times the points of the next one
    min_spread: float = Field(default=0.12, ge=0.0, le=1.0)  # share of the face the matching points reach over
    min_face_px: int = Field(default=90, ge=40)  # narrower faces show too little of the wood
    shortlist: int = Field(default=5, ge=1, le=50)  # logs compared closely for each face


class YardConfig(BaseModel):
    """The digital inventory."""

    model_config = ConfigDict(extra="forbid")

    id_prefix: str = Field(default="TL", pattern=r"^[A-Z]{1,6}$")  # log numbers look like TL-000123
    photos_dir: str = "yard"  # inside paths.outputs_dir


class DatabaseConfig(BaseModel):
    """Where loads and accounts are kept (``src/storage.py``)."""

    use: Literal["sqlite", "postgres"] = "sqlite"
    sqlite_file: str = "data/private/timber.db"  # from the project folder; never inside outputs_dir
    postgres_url_env: str = "TIMBER_DATABASE_URL"  # the variable with the address, which holds a password


class ServerLogConfig(BaseModel):
    """What the app writes about itself (``src/server_log.py``)."""

    model_config = ConfigDict(extra="forbid")

    file: Optional[str] = "data/private/logs/timber.log"  # from the project folder; None: only in the window


class PathsConfig(BaseModel):
    """Workspace input and output directory paths."""

    raw_dir: str = "data/raw"
    keyframes_dir: str = "data/keyframes"
    outputs_dir: str = "data/outputs"
    snapshots_dir: str = "data/outputs/snapshots"
    reports_dir: str = "data/outputs/reports"


class AppConfig(BaseModel):
    """Root application configuration."""

    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    video: VideoConfig = Field(default_factory=VideoConfig)
    geometry: GeometryConfig = Field(default_factory=GeometryConfig)
    rear_audit: RearAuditConfig = Field(default_factory=RearAuditConfig)
    loads: LoadsConfig = Field(default_factory=LoadsConfig)
    uploads: UploadsConfig = Field(default_factory=UploadsConfig)
    login: LoginConfig = Field(default_factory=LoginConfig)
    measurement: MeasurementConfig = Field(default_factory=MeasurementConfig)
    timberid: TimberIdConfig = Field(default_factory=TimberIdConfig)
    yard: YardConfig = Field(default_factory=YardConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    server_log: ServerLogConfig = Field(default_factory=ServerLogConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)

    def video_mode(self) -> str:
        """The model mode videos and live streams run on."""
        return self.video.detector_mode or self.model.mode

    def uses_separate_video_model(self) -> bool:
        """True when videos run on a different model than photos."""
        return self.video_mode() != self.model.mode

    def for_video(self) -> "AppConfig":
        """This config with ``model.mode`` set to the video model (self when they match)."""
        if not self.uses_separate_video_model():
            return self
        video_cfg = self.model_copy(deep=True)
        video_cfg.model.mode = self.video_mode()  # type: ignore[assignment]
        return video_cfg


def _with_environment(raw: dict[str, Any], environ: Mapping[str, str]) -> dict[str, Any]:
    """``TIMBER__LOGIN__DAYS=30`` replaces ``days`` under ``login`` of the file: for servers where a file is awkward to edit."""
    for name, value in environ.items():
        if not name.upper().startswith("TIMBER__"):
            continue
        section, _, key = name.lower()[len("timber__"):].partition("__")
        known = AppConfig.model_fields.get(section)
        if known is None or key not in known.annotation.model_fields:
            raise ValueError(f"{name} is not a setting. Write TIMBER__SECTION__NAME, as in config/settings.yaml.")
        raw = {**raw, section: {**(raw.get(section) or {}), key: yaml.safe_load(value)}}
    return raw


def load_settings(config_path: str | Path = "config/settings.yaml") -> AppConfig:
    """Load and validate application configuration from a YAML file and ``TIMBER__...`` environment variables.

    Args:
        config_path: Path to the YAML settings file.

    Returns:
        Validated ``AppConfig`` instance.

    Raises:
        FileNotFoundError: If ``config_path`` does not exist.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Settings file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw_data = yaml.safe_load(fh) or {}

    return AppConfig.model_validate(_with_environment(raw_data, os.environ))
