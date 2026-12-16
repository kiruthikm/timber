"""Verification tests for src.api FastAPI endpoints."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from src.api import create_app
from src.detector import DetectionOutput
from src.schemas import AppConfig


class _StubApiDetector:
    """Lightweight stub implementing TimberDetector attributes and inference methods."""

    def __init__(self, device: str = "cpu", is_fp16: bool = False) -> None:
        self.device = device
        self.is_fp16 = is_fp16
        self._video_call = 0

    def segment_rear_logs(self, image_bgr: np.ndarray, conf=None) -> DetectionOutput:
        h, w = image_bgr.shape[:2]
        specs = [(80, 100, 24), (160, 100, 24), (240, 100, 24), (160, 180, 12)]
        masks = np.zeros((len(specs), h, w), dtype=bool)
        boxes = np.zeros((len(specs), 4), dtype=np.float32)
        for i, (cx, cy, r) in enumerate(specs):
            canvas = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(canvas, (cx, cy), r, 1, -1)
            masks[i] = canvas.astype(bool)
            boxes[i] = [cx - r, cy - r, cx + r, cy + r]

        return DetectionOutput(
            masks=masks,
            boxes_xyxy=boxes,
            confidences=np.full((len(specs),), 0.85, dtype=np.float32),
            class_ids=np.zeros((len(specs),), dtype=int),
            class_names=["round log end"] * len(specs),
            roles=["rear_log_end"] * len(specs),
        )

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        target_roles: tuple[str, ...] = ("timber", "grapple"),
        conf=None,
    ) -> DetectionOutput:
        h, w = frame_bgr.shape[:2]
        idx = self._video_call
        self._video_call += 1

        # Script: frame 0 grapple in ROI, frames 1-2 grapple out (triggers CLEAR) with 2 logs
        items: list[tuple[str, tuple[int, int, int, int], float]] = []
        if idx == 0:
            items.append(("grapple", (100, 80, 180, 150), 0.9))
        else:
            items.append(("grapple", (100, 5, 180, 35), 0.9))
            items.append(("timber", (30, 80, 190, 110), 0.88))
            items.append(("timber", (30, 130, 190, 160), 0.86))

        masks = np.zeros((len(items), h, w), dtype=bool)
        boxes = np.zeros((len(items), 4), dtype=np.float32)
        confs = np.zeros((len(items),), dtype=np.float32)
        cls_ids = np.zeros((len(items),), dtype=int)
        names: list[str] = []
        roles: list[str] = []

        for i, (role, (x1, y1, x2, y2), score) in enumerate(items):
            masks[i, y1:y2, x1:x2] = True
            boxes[i] = [x1, y1, x2, y2]
            confs[i] = score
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


def _build_test_config(tmp_path: Path) -> AppConfig:
    outputs_dir = tmp_path / "outputs"
    cfg = AppConfig()
    cfg.paths.outputs_dir = str(outputs_dir)
    cfg.paths.snapshots_dir = str(outputs_dir / "snapshots")
    cfg.paths.reports_dir = str(outputs_dir / "reports")
    cfg.video.target_fps = 4.0
    cfg.video.clear_hold_seconds = 0.5
    cfg.video.min_timber_area_px = 400
    cfg.rear_audit.min_area_px = 200
    return cfg


def _encode_dummy_jpg_bytes(width: int = 320, height: int = 240) -> bytes:
    img = np.full((height, width, 3), 60, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _encode_dummy_mp4_bytes(tmp_path: Path, num_frames: int = 3, width: int = 320, height: int = 240) -> bytes:
    vid_path = tmp_path / "upload_sample.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (width, height))
    assert writer.isOpened()
    try:
        for _ in range(num_frames):
            writer.write(np.full((height, width, 3), 50, dtype=np.uint8))
    finally:
        writer.release()
    return vid_path.read_bytes()


def test_health_endpoint(tmp_path: Path) -> None:
    """GET /health returns active device, fp16 flag, and model mode."""
    cfg = _build_test_config(tmp_path)
    app = create_app(config=cfg, detector=_StubApiDetector(device="cpu", is_fp16=False))  # type: ignore[arg-type]
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data == {
        "status": "ok",
        "device": "cpu",
        "fp16": False,
        "mode": cfg.model.mode,
    }


def test_analyze_rear_image_endpoint_and_static_outputs(tmp_path: Path) -> None:
    """POST /analyze/rear-image processes image and serves /outputs URLs."""
    cfg = _build_test_config(tmp_path)
    app = create_app(config=cfg, detector=_StubApiDetector())  # type: ignore[arg-type]
    payload = _encode_dummy_jpg_bytes()

    with TestClient(app) as client:
        resp = client.post(
            "/analyze/rear-image?session_id=api_rear_test",
            files={"file": ("rear_sample.jpg", io.BytesIO(payload), "image/jpeg")},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["session_id"] == "api_rear_test"
        assert data["total_count"] >= 4
        assert data["annotated_image_path"].startswith("/outputs/")
        assert data["report_path"].startswith("/outputs/")
        assert data["output_urls"]["annotated_image"] == data["annotated_image_path"]
        assert data["output_urls"]["report"] == data["report_path"]

        snap_resp = client.get(data["output_urls"]["annotated_image"])
        assert snap_resp.status_code == 200
        assert len(snap_resp.content) > 0

        report_resp = client.get(data["output_urls"]["report"])
        assert report_resp.status_code == 200
        assert report_resp.json()["session_id"] == "api_rear_test"


def test_analyze_video_endpoint_and_static_outputs(tmp_path: Path) -> None:
    """POST /analyze/video processes video and serves /outputs snapshot and JSON URLs."""
    cfg = _build_test_config(tmp_path)
    app = create_app(config=cfg, detector=_StubApiDetector())  # type: ignore[arg-type]
    vid_bytes = _encode_dummy_mp4_bytes(tmp_path, num_frames=3)

    with TestClient(app) as client:
        resp = client.post(
            "/analyze/video?session_id=api_vid_test",
            files={"file": ("clip.mp4", io.BytesIO(vid_bytes), "video/mp4")},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["session_id"] == "api_vid_test"
        assert data["total_count"] == 2
        assert len(data["snapshot_paths"]) == 1
        assert data["snapshot_paths"][0].startswith("/outputs/")
        assert data["report_path"].startswith("/outputs/")
        assert data["output_urls"]["snapshots"] == data["snapshot_paths"]

        snap_resp = client.get(data["output_urls"]["snapshots"][0])
        assert snap_resp.status_code == 200
        assert len(snap_resp.content) > 0

        rep_resp = client.get(data["output_urls"]["report"])
        assert rep_resp.status_code == 200
        assert rep_resp.json()["total_count"] == 2


def test_empty_upload_returns_400(tmp_path: Path) -> None:
    """Uploading zero-byte files should fail cleanly with HTTP 400."""
    cfg = _build_test_config(tmp_path)
    app = create_app(config=cfg, detector=_StubApiDetector())  # type: ignore[arg-type]
    with TestClient(app) as client:
        resp = client.post(
            "/analyze/rear-image",
            files={"file": ("empty.jpg", io.BytesIO(b""), "image/jpeg")},
        )
    assert resp.status_code == 400


def test_analyze_stream_endpoint_and_validation(tmp_path: Path, monkeypatch) -> None:
    """POST /analyze/stream accepts RTSP/HTTP URLs with roi_profile/max_seconds and rejects bad inputs."""
    w, h = 320, 240

    class _FakeCapture:
        def __init__(self, source: str) -> None:
            self._idx = 0
            self._frames = [np.full((h, w, 3), 50, dtype=np.uint8) for _ in range(3)]

        def isOpened(self) -> bool:
            return True

        def get(self, prop_id: int) -> float:
            return 4.0 if prop_id == cv2.CAP_PROP_FPS else 0.0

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

    monkeypatch.setattr("src.video_pipeline.cv2.VideoCapture", _FakeCapture)

    cfg = _build_test_config(tmp_path)
    cfg.video.target_fps = 4.0
    cfg.video.clear_hold_seconds = 0.25
    app = create_app(config=cfg, detector=_StubApiDetector())  # type: ignore[arg-type]

    with TestClient(app) as client:
        ok_resp = client.post(
            "/analyze/stream",
            json={
                "rtsp_url": "rtsp://127.0.0.1:8554/yard1",
                "max_seconds": 2.0,
                "roi_profile": "landscape_side",
                "session_id": "api_stream_test",
            },
        )
        assert ok_resp.status_code == 200, ok_resp.text
        data = ok_resp.json()
        assert data["session_id"] == "api_stream_test"
        assert data["metadata"]["is_stream"] is True
        assert data["metadata"]["roi_profile"] == "landscape_side"
        assert data["report_path"].startswith("/outputs/")

        bad_scheme = client.post(
            "/analyze/stream",
            json={"rtsp_url": "ftp://invalid/stream"},
        )
        assert bad_scheme.status_code == 400

        bad_profile = client.post(
            "/analyze/stream",
            json={
                "rtsp_url": "rtsp://127.0.0.1:8554/yard1",
                "roi_profile": "unknown_profile",
            },
        )
        assert bad_profile.status_code == 400

