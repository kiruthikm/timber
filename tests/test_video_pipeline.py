"""Verification tests for src.video_pipeline state machine and delta counting."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.detector import DetectionOutput
from src.schemas import AppConfig, TruckSessionReport
from src.video_pipeline import LoadingState, VideoLoadingPipeline


def _write_synthetic_video(path: Path, num_frames: int, fps: float = 4.0, width: int = 320, height: int = 240) -> None:
    """Create a synthetic MP4 clip with deterministic frame count."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), f"Could not create synthetic video at {path}"
    try:
        for idx in range(num_frames):
            frame = np.full((height, width, 3), 30 + (idx * 5) % 180, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def _make_rect_detection(
    height: int,
    width: int,
    items: list[tuple[str, tuple[int, int, int, int], float]],
) -> DetectionOutput:
    """Build a DetectionOutput from (role, (x1, y1, x2, y2), confidence) tuples."""
    if not items:
        return DetectionOutput.empty(height, width)

    masks = np.zeros((len(items), height, width), dtype=bool)
    boxes = np.zeros((len(items), 4), dtype=np.float32)
    confs = np.zeros((len(items),), dtype=np.float32)
    cls_ids = np.zeros((len(items),), dtype=int)
    names: list[str] = []
    roles: list[str] = []

    for i, (role, (x1, y1, x2, y2), conf) in enumerate(items):
        masks[i, y1:y2, x1:x2] = True
        boxes[i] = [x1, y1, x2, y2]
        confs[i] = conf
        cls_ids[i] = 0 if role == "timber" else 1
        names.append("wooden log" if role == "timber" else "excavator grapple")
        roles.append(role)

    return DetectionOutput(
        masks=masks,
        boxes_xyxy=boxes,
        confidences=confs,
        class_ids=cls_ids,
        class_names=names,
        roles=roles,
    )


class _ScriptedVideoDetector:
    """Mock TimberDetector yielding a scripted DetectionOutput per sampled frame."""

    def __init__(self, script: list[DetectionOutput]) -> None:
        self._script = script
        self.call_idx = 0

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        target_roles: tuple[str, ...] = ("timber", "grapple"),
        conf=None,
    ) -> DetectionOutput:
        if self.call_idx < len(self._script):
            out = self._script[self.call_idx]
        else:
            h, w = frame_bgr.shape[:2]
            out = DetectionOutput.empty(h, w)
        self.call_idx += 1
        return out


def test_loading_state_enum() -> None:
    """LoadingState exposes expected string enum values."""
    assert LoadingState.IDLE.value == "IDLE"
    assert LoadingState.LOADING.value == "LOADING"
    assert LoadingState.CLEAR.value == "CLEAR"


def test_video_pipeline_state_machine_hold_and_delta_counting(tmp_path: Path) -> None:
    """Verify IDLE->LOADING->CLEAR transitions, consecutive hold reset, and delta IoU counting."""
    w, h = 320, 240
    # ROI covers bottom 70% (y in [60, 228])
    cfg = AppConfig()
    cfg.video.target_fps = 4.0
    cfg.video.clear_hold_seconds = 0.5  # ceil(0.5 * 4.0) = 2 consecutive clear frames required
    cfg.video.delta_iou_threshold = 0.35
    cfg.video.min_timber_area_px = 400
    cfg.video.roi_polygon_norm = [[0.0, 0.25], [1.0, 0.25], [1.0, 0.95], [0.0, 0.95]]
    cfg.geometry.pixel_to_meter = 0.01
    cfg.geometry.short_length_ratio = 0.80
    cfg.geometry.thin_diameter_ratio = 0.75

    # Log geometries inside ROI (y >= 60):
    # log A: 160x30 (area 4800 -> L=1.6m, D=30cm)
    # log B: 160x30 (area 4800 -> L=1.6m, D=30cm)
    # log C: 80x16  (area 1280 -> L=0.8m, D=16cm -> SHORT_AND_THIN vs median 1.6m / 30cm)
    log_a = ("timber", (30, 80, 190, 110), 0.90)
    log_b = ("timber", (30, 120, 190, 150), 0.88)
    log_c = ("timber", (200, 170, 280, 186), 0.85)
    grapple_in = ("grapple", (120, 90, 180, 150), 0.85)
    grapple_out = ("grapple", (120, 5, 180, 40), 0.85)  # above y=60 ROI

    # Frame-by-frame script at 4 FPS:
    # 0: IDLE, grapple outside
    # 1: IDLE -> LOADING (grapple enters ROI)
    # 2: LOADING, grapple exits for 1 frame (hold=1 < 2, must NOT trigger CLEAR)
    # 3: LOADING, grapple re-enters ROI (resets outside counter to 0!)
    # 4: LOADING, grapple outside (hold=1)
    # 5: LOADING -> CLEAR #1 (hold=2): logs A and B present -> +2 logs, resets to IDLE
    # 6: IDLE -> LOADING (grapple enters ROI for second drop)
    # 7: LOADING, grapple outside (hold=1)
    # 8: LOADING -> CLEAR #2 (hold=2): logs A, B (overlap ~1.0) + new log C -> +1 log (total=3)
    script = [
        _make_rect_detection(h, w, [grapple_out]),
        _make_rect_detection(h, w, [grapple_in, log_a]),
        _make_rect_detection(h, w, [grapple_out, log_a, log_b]),
        _make_rect_detection(h, w, [grapple_in, log_a, log_b]),
        _make_rect_detection(h, w, [grapple_out, log_a, log_b]),
        _make_rect_detection(h, w, [grapple_out, log_a, log_b]),
        _make_rect_detection(h, w, [grapple_in, log_a, log_b, log_c]),
        _make_rect_detection(h, w, [grapple_out, log_a, log_b, log_c]),
        _make_rect_detection(h, w, [grapple_out, log_a, log_b, log_c]),
    ]

    video_path = tmp_path / "synthetic_loading.mp4"
    _write_synthetic_video(video_path, num_frames=len(script), fps=4.0, width=w, height=h)

    mock_detector = _ScriptedVideoDetector(script)
    pipeline = VideoLoadingPipeline(config=cfg, detector=mock_detector)  # type: ignore[arg-type]
    out_dir = tmp_path / "outputs"
    report = pipeline.process_video(video_path, output_dir=out_dir, session_id="unit_vid")

    assert isinstance(report, TruckSessionReport)
    assert report.metadata["clear_events_count"] == 2
    assert report.metadata["fallback_used"] is False
    assert report.total_count == 3
    assert len(report.logs) == 3
    assert len(report.snapshot_paths) == 2
    assert all(Path(p).exists() for p in report.snapshot_paths)

    # Verify batch sizing flagged log C as SHORT_AND_THIN
    assert report.median_length_m == pytest.approx(1.6, abs=0.05)
    assert report.median_diameter_cm == pytest.approx(30.0, abs=1.5)
    assert report.smaller_than_batch_count == 1
    assert report.logs[2].size_flag == "SHORT_AND_THIN"

    # Verify JSON report persisted accurately
    assert report.report_path is not None
    report_json = json.loads(Path(report.report_path).read_text(encoding="utf-8"))
    assert report_json["total_count"] == 3
    assert report_json["metadata"]["clear_events_count"] == 2


def test_video_pipeline_eof_fallback_without_clear_event(tmp_path: Path) -> None:
    """If a clip ends without a CLEAR transition, EOF fallback captures ROI logs safely."""
    w, h = 320, 240
    cfg = AppConfig()
    cfg.video.target_fps = 4.0
    cfg.video.clear_hold_seconds = 2.0
    cfg.video.min_timber_area_px = 400
    cfg.geometry.pixel_to_meter = 0.01

    log_a = ("timber", (40, 100, 200, 130), 0.92)
    grapple_in = ("grapple", (120, 90, 180, 150), 0.85)
    script = [
        _make_rect_detection(h, w, [grapple_in, log_a]),
        _make_rect_detection(h, w, [grapple_in, log_a]),
    ]

    video_path = tmp_path / "no_clear.mp4"
    _write_synthetic_video(video_path, num_frames=len(script), fps=4.0, width=w, height=h)

    pipeline = VideoLoadingPipeline(
        config=cfg,
        detector=_ScriptedVideoDetector(script),  # type: ignore[arg-type]
    )
    report = pipeline.process_video(video_path, output_dir=tmp_path / "out", session_id="eof_test")

    assert report.metadata["clear_events_count"] == 0
    assert report.metadata["fallback_used"] is True
    assert report.total_count == 1
    assert len(report.snapshot_paths) == 1
    assert Path(report.snapshot_paths[0]).exists()


def test_video_pipeline_auto_roi_profile_follows_frame_shape(tmp_path: Path) -> None:
    """roi_profile="auto" resolves to the landscape or portrait side profile from frame shape."""
    cfg = AppConfig()
    cfg.video.target_fps = 4.0

    for w, h, expected in ((400, 300, "landscape_side"), (300, 400, "portrait_side")):
        script = [_make_rect_detection(h, w, []) for _ in range(4)]
        video_path = tmp_path / f"auto_{expected}.mp4"
        _write_synthetic_video(video_path, num_frames=len(script), fps=4.0, width=w, height=h)
        report = VideoLoadingPipeline(
            config=cfg,
            detector=_ScriptedVideoDetector(script),  # type: ignore[arg-type]
        ).process_video(
            video_path,
            output_dir=tmp_path / f"out_{expected}",
            session_id=f"auto_{expected}",
            roi_profile="auto",
        )
        assert report.metadata["roi_profile"] == expected
        # The polygon is the named profile's, not the generic whole-frame one.
        expected_poly = cfg.video.roi_profiles[expected]
        top = min(p[1] for p in report.metadata["roi_polygon"])
        assert top == pytest.approx(min(p[1] for p in expected_poly) * h, abs=1.0)


def test_video_pipeline_max_seconds_and_roi_profiles(tmp_path: Path) -> None:
    """max_seconds truncates ingestion cleanly and roi_profile selects named ROIs."""
    w, h = 400, 300
    cfg = AppConfig()
    cfg.video.target_fps = 4.0
    cfg.video.clear_hold_seconds = 0.25  # 1 frame hold
    cfg.video.min_timber_area_px = 400
    cfg.geometry.pixel_to_meter = 0.01

    # landscape_side ROI is x in [0.04, 0.78] = [16, 312], y in [0.42, 0.82] = [126, 246].
    # Log inside bed vs ground log below y=0.82 (y=260..290) and right-stack log x>0.78 (x=330..390).
    bed_log = ("timber", (40, 160, 200, 190), 0.90)
    ground_log = ("timber", (40, 260, 200, 290), 0.90)
    right_stack_log = ("timber", (330, 150, 395, 220), 0.90)
    grapple_in = ("grapple", (100, 140, 180, 200), 0.85)
    grapple_out = ("grapple", (100, 10, 180, 50), 0.85)

    # 8 frames at 4 FPS = 2.0s total; max_seconds=1.0 stops before frame 4 (t=1.0s)
    script = [
        _make_rect_detection(h, w, [grapple_in, bed_log, ground_log, right_stack_log]),
        _make_rect_detection(h, w, [grapple_out, bed_log, ground_log, right_stack_log]),
        _make_rect_detection(h, w, [grapple_out, bed_log, ground_log, right_stack_log]),
        _make_rect_detection(h, w, [grapple_out, bed_log, ground_log, right_stack_log]),
        _make_rect_detection(h, w, [grapple_in, ("timber", (40, 200, 200, 230), 0.90)]),
        _make_rect_detection(h, w, [grapple_out, ("timber", (40, 200, 200, 230), 0.90)]),
        _make_rect_detection(h, w, [grapple_out, ("timber", (40, 200, 200, 230), 0.90)]),
        _make_rect_detection(h, w, [grapple_out, ("timber", (40, 200, 200, 230), 0.90)]),
    ]
    video_path = tmp_path / "profile_clip.mp4"
    _write_synthetic_video(video_path, num_frames=len(script), fps=4.0, width=w, height=h)

    pipeline = VideoLoadingPipeline(
        config=cfg,
        detector=_ScriptedVideoDetector(script),  # type: ignore[arg-type]
    )
    report = pipeline.process_video(
        video_path,
        output_dir=tmp_path / "out",
        session_id="profile_test",
        max_seconds=1.0,
        roi_profile="landscape_side",
    )

    assert report.metadata["roi_profile"] == "landscape_side"
    assert report.metadata["stopped_by_max_seconds"] is True
    assert report.metadata["sampled_frames"] == 4
    # Only bed_log inside landscape_side ROI should be counted (ground_log & right_stack_log excluded)
    assert report.total_count == 1

    with pytest.raises(ValueError, match="Unknown roi_profile"):
        pipeline.process_video(video_path, output_dir=tmp_path / "out", roi_profile="nonexistent")
    with pytest.raises(ValueError, match="max_seconds"):
        pipeline.process_video(video_path, output_dir=tmp_path / "out", max_seconds=0.0)


def test_video_pipeline_stream_url_and_fps_clamping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RTSP/HTTP URLs bypass Path.exists() and clamp degenerate stream FPS (e.g. 90000) to 30.0."""
    w, h = 320, 240
    captured_sources: list[str] = []

    class _FakeStreamCapture:
        def __init__(self, source: str) -> None:
            captured_sources.append(source)
            self._idx = 0
            self._frames = [np.full((h, w, 3), 40, dtype=np.uint8) for _ in range(3)]

        def isOpened(self) -> bool:
            return True

        def get(self, prop_id: int) -> float:
            if prop_id == cv2.CAP_PROP_FPS:
                return 90000.0  # degenerate MPEG-TS/RTSP clock rate
            return 0.0

        def grab(self) -> bool:
            if self._idx < len(self._frames):
                self._idx += 1
                return True
            return False

        def read(self):
            if self._idx < len(self._frames):
                frame = self._frames[self._idx]
                self._idx += 1
                return True, frame
            return False, None

        def release(self) -> None:
            return None

    monkeypatch.setattr("src.video_pipeline.cv2.VideoCapture", _FakeStreamCapture)

    cfg = AppConfig()
    cfg.video.target_fps = 30.0
    cfg.video.clear_hold_seconds = 0.01
    cfg.video.min_timber_area_px = 400
    # portrait_side starts at y=0.65 -> y>=156 on h=240
    script = [
        _make_rect_detection(h, w, [("grapple", (100, 160, 180, 215), 0.9)]),
        _make_rect_detection(h, w, [("grapple", (100, 5, 180, 30), 0.9), ("timber", (40, 170, 200, 205), 0.9)]),
        _make_rect_detection(h, w, [("grapple", (100, 5, 180, 30), 0.9), ("timber", (40, 170, 200, 205), 0.9)]),
    ]

    pipeline = VideoLoadingPipeline(
        config=cfg,
        detector=_ScriptedVideoDetector(script),  # type: ignore[arg-type]
    )
    rtsp_url = "rtsp://camera.yard.local:554/stream1"
    report = pipeline.process_video(rtsp_url, output_dir=tmp_path / "out", roi_profile="portrait_side")

    assert captured_sources == [rtsp_url]
    assert report.metadata["is_stream"] is True
    assert report.metadata["fps_clamped"] is True
    assert report.metadata["source_fps"] == pytest.approx(30.0)
    assert report.metadata["raw_source_fps"] == pytest.approx(90000.0)
    assert report.total_count == 1


def test_video_pipeline_counting_modes_sideboard_occlusion(tmp_path: Path) -> None:
    """hybrid and grapple_drop count logs held during LOADING when bed logs are occluded on CLEAR."""
    w, h = 320, 240
    # Sideboard occlusion scenario:
    # Cycle 1: grapple holds 2 logs above/in ROI during LOADING, then on CLEAR 0 bed timbers are visible.
    # Cycle 2: grapple holds 1 log during LOADING, then on CLEAR 0 bed timbers are visible.
    held_1 = ("timber", (40, 80, 180, 105), 0.85)
    held_2 = ("timber", (40, 110, 180, 135), 0.82)
    held_3 = ("timber", (80, 95, 220, 120), 0.88)
    grapple_in = ("grapple", (90, 75, 170, 145), 0.90)
    grapple_out = ("grapple", (90, 5, 170, 35), 0.90)

    script = [
        _make_rect_detection(h, w, [grapple_in, held_1, held_2]),
        _make_rect_detection(h, w, [grapple_out]),
        _make_rect_detection(h, w, [grapple_in, held_3]),
        _make_rect_detection(h, w, [grapple_out]),
    ]
    video_path = tmp_path / "occluded_loading.mp4"
    _write_synthetic_video(video_path, num_frames=len(script), fps=4.0, width=w, height=h)

    # 1. bed_delta sees 0 logs when bed is occluded on CLEAR
    cfg_delta = AppConfig()
    cfg_delta.video.target_fps = 4.0
    cfg_delta.video.clear_hold_seconds = 0.25
    cfg_delta.video.min_timber_area_px = 400
    cfg_delta.video.counting_mode = "bed_delta"
    rep_delta = VideoLoadingPipeline(
        config=cfg_delta,
        detector=_ScriptedVideoDetector(script),  # type: ignore[arg-type]
    ).process_video(video_path, output_dir=tmp_path / "out_delta", session_id="mode_delta")
    assert rep_delta.total_count == 0
    assert rep_delta.metadata["counting_mode"] == "bed_delta"

    # 2. hybrid falls back to grapple_drop on each occluded CLEAR cycle -> 2 + 1 = 3 logs
    cfg_hybrid = AppConfig()
    cfg_hybrid.video.target_fps = 4.0
    cfg_hybrid.video.clear_hold_seconds = 0.25
    cfg_hybrid.video.min_timber_area_px = 400
    cfg_hybrid.video.counting_mode = "hybrid"
    rep_hybrid = VideoLoadingPipeline(
        config=cfg_hybrid,
        detector=_ScriptedVideoDetector(script),  # type: ignore[arg-type]
    ).process_video(video_path, output_dir=tmp_path / "out_hybrid", session_id="mode_hybrid")
    assert rep_hybrid.total_count == 3
    assert rep_hybrid.metadata["counting_mode"] == "hybrid"
    assert rep_hybrid.metadata["count_source"] == "grapple_drop"
    assert rep_hybrid.metadata["grapple_drop_logged"] == 3
    assert rep_hybrid.metadata["bed_delta_logged"] == 0
    assert len(rep_hybrid.snapshot_paths) == 2

    # 3. grapple_drop commits held logs directly
    cfg_drop = AppConfig()
    cfg_drop.video.target_fps = 4.0
    cfg_drop.video.clear_hold_seconds = 0.25
    cfg_drop.video.min_timber_area_px = 400
    cfg_drop.video.counting_mode = "grapple_drop"
    rep_drop = VideoLoadingPipeline(
        config=cfg_drop,
        detector=_ScriptedVideoDetector(script),  # type: ignore[arg-type]
    ).process_video(video_path, output_dir=tmp_path / "out_drop", session_id="mode_drop")
    assert rep_drop.total_count == 3
    assert rep_drop.metadata["count_source"] == "grapple_drop"


def test_video_pipeline_oversized_grapple_below_roi_and_pan_guard(tmp_path: Path) -> None:
    """Reject oversized grapple boxes and below-ROI ground logs; pause transitions on pan."""
    w, h = 400, 300
    cfg = AppConfig()
    cfg.video.target_fps = 4.0
    cfg.video.clear_hold_seconds = 0.25
    cfg.video.min_timber_area_px = 400
    cfg.video.counting_mode = "grapple_drop"

    # landscape_side ROI: x in [16, 312], y in [126, 246]
    # 1) Oversized grapple (> 25% of 400*300 = 30000 px) -> rejected
    oversized_grapple = ("grapple", (10, 10, 350, 290), 0.90)  # area 95,200 > 30,000
    ground_log = ("timber", (80, 255, 240, 290), 0.90)        # cy=272 > roi_max_y=246
    # 2) Valid-size grapple (< 25%) holding overhead log (cy < roi_max_y) AND overlapping ground log
    valid_grapple = ("grapple", (120, 90, 220, 220), 0.90)    # 100x130=13,000 < 30,000
    overhead_log = ("timber", (60, 100, 240, 125), 0.88)      # cy=112 <= 246, cx=150 in [16, 312]
    far_right_log = ("timber", (340, 140, 395, 200), 0.88)    # cx=367 > 312 + slack(16)
    grapple_out = ("grapple", (120, 5, 200, 35), 0.90)

    # Frame 0: oversized grapple + ground log (must NOT capture ground log)
    # Frame 1: valid grapple + overhead log + ground log + far-right log (captures ONLY overhead_log)
    # Frame 2: grapple exits ROI -> CLEAR commits 1 overhead log
    script_box_filter = [
        _make_rect_detection(h, w, [oversized_grapple, ground_log]),
        _make_rect_detection(h, w, [valid_grapple, overhead_log, ground_log, far_right_log]),
        _make_rect_detection(h, w, [grapple_out]),
    ]
    vid_filter = tmp_path / "filter_test.mp4"
    _write_synthetic_video(vid_filter, num_frames=len(script_box_filter), fps=4.0, width=w, height=h)
    rep_filter = VideoLoadingPipeline(
        config=cfg,
        detector=_ScriptedVideoDetector(script_box_filter),  # type: ignore[arg-type]
    ).process_video(vid_filter, output_dir=tmp_path / "out_f", roi_profile="landscape_side")
    assert rep_filter.total_count == 1
    assert rep_filter.metadata["pan_paused_frames"] == 0

    # Pan guard test: create textured frames and shift horizontally by > 0.08 * w (= 32 px) on frame 2
    rng = np.random.default_rng(7)
    base_tex = rng.integers(0, 255, size=(h, w + 80, 3), dtype=np.uint8)
    pan_frames = [
        base_tex[:, 0:w].copy(),
        base_tex[:, 0:w].copy(),
        base_tex[:, 60 : w + 60].copy(),  # sudden pan shift of 60px (> 32px)
        base_tex[:, 60 : w + 60].copy(),  # settled after pan
    ]
    vid_pan = tmp_path / "pan_test.mp4"
    writer = cv2.VideoWriter(str(vid_pan), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (w, h))
    assert writer.isOpened()
    try:
        for fr in pan_frames:
            writer.write(fr)
    finally:
        writer.release()

    cfg_pan = AppConfig()
    cfg_pan.video.target_fps = 4.0
    cfg_pan.video.clear_hold_seconds = 0.25  # 1 frame hold
    cfg_pan.video.min_timber_area_px = 400
    cfg_pan.video.counting_mode = "bed_delta"
    bed_log = ("timber", (60, 150, 220, 185), 0.90)
    script_pan = [
        _make_rect_detection(h, w, [("grapple", (120, 140, 200, 210), 0.9)]),
        _make_rect_detection(h, w, [grapple_out, bed_log]),
        _make_rect_detection(h, w, [grapple_out, bed_log]),  # pan frame -> paused
        _make_rect_detection(h, w, [grapple_out, bed_log]),
    ]
    rep_pan = VideoLoadingPipeline(
        config=cfg_pan,
        detector=_ScriptedVideoDetector(script_pan),  # type: ignore[arg-type]
    ).process_video(vid_pan, output_dir=tmp_path / "out_pan", roi_profile="landscape_side")
    assert rep_pan.metadata["pan_paused_frames"] >= 1





@pytest.mark.parametrize(("still_holding", "expected"), [(False, 3), (True, 2)])
def test_video_pipeline_counts_last_load_only_once_the_grapple_lets_go(
    tmp_path: Path, still_holding: bool, expected: int
) -> None:
    """A load placed just before the video ends counts; one still in the grapple does not."""
    w, h = 320, 240
    grapple_in = ("grapple", (90, 75, 170, 145), 0.9)
    grapple_out = ("grapple", (100, 5, 180, 30), 0.9)
    held_1 = ("timber", (40, 80, 180, 105), 0.85)
    held_2 = ("timber", (40, 110, 180, 135), 0.82)
    script = [
        _make_rect_detection(h, w, [grapple_in, held_1, held_2]),
        _make_rect_detection(h, w, [grapple_out]),
        _make_rect_detection(h, w, [grapple_out]),
        _make_rect_detection(h, w, [grapple_in, held_1]),
        _make_rect_detection(h, w, [grapple_in]),
        # One empty sample could be a missed detection; still_holding shows the log again.
        _make_rect_detection(h, w, [grapple_in, held_1] if still_holding else [grapple_in]),
    ]
    video = tmp_path / "ends_on_truck.mp4"
    _write_synthetic_video(video, num_frames=len(script), width=w, height=h)

    cfg = AppConfig()
    cfg.video.counting_mode = "grapple_drop"
    cfg.video.target_fps = 4.0
    cfg.video.clear_hold_seconds = 0.5
    cfg.video.min_timber_area_px = 400
    pipeline = VideoLoadingPipeline(config=cfg, detector=_ScriptedVideoDetector(script))  # type: ignore[arg-type]
    report = pipeline.process_video(video, output_dir=tmp_path / "out")

    assert report.total_count == expected
