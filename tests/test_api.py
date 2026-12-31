"""Verification tests for src.api FastAPI endpoints."""

from __future__ import annotations

import io
import re
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.detector import DetectionOutput
from src.rear_audit import RearAuditPipeline, _LogCandidate
from src.schemas import AppConfig
from tests.stores import POSTGRES_URL
from src.volume import quarter_girth_cft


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


def _encode_dummy_jpg_bytes(width: int = 320, height: int = 240, shade: int = 60) -> bytes:
    img = np.full((height, width, 3), shade, dtype=np.uint8)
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
        "database": "postgres" if POSTGRES_URL else "sqlite",
        "device": "cpu",
        "fp16": False,
        "mode": cfg.model.mode,
        "video_mode": cfg.model.mode,
        "video_model_ready": True,
        "max_photo_mb": 40,
        "max_video_mb": 2048,
    }


def test_trained_video_model_is_separate_from_the_photo_model(tmp_path: Path, monkeypatch) -> None:
    """video.detector_mode="custom" runs videos on a second detector built for the custom mode,
    while rear photos stay on the injected photo detector."""
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"x")
    cfg = _build_test_config(tmp_path)
    cfg.model.custom_weights_path = str(weights)
    cfg.video.detector_mode = "custom"

    built: list[str] = []

    def _fake_detector(config: AppConfig) -> _StubApiDetector:
        built.append(config.model.mode)
        return _StubApiDetector()

    monkeypatch.setattr("src.api.TimberDetector", _fake_detector)
    photo_detector = _StubApiDetector()
    app = create_app(config=cfg, detector=photo_detector)  # type: ignore[arg-type]
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["mode"] == "zero_shot"
        assert health["video_mode"] == "custom"
        assert health["video_model_ready"] is True
        assert built == []  # /health does not load the video model

        video = client.post(
            "/analyze/video",
            files={"file": ("clip.mp4", io.BytesIO(_encode_dummy_mp4_bytes(tmp_path)), "video/mp4")},
        )
        assert video.status_code == 200
        assert built == ["custom"]
        assert photo_detector._video_call == 0  # the photo detector was not used for the video

        client.post(
            "/analyze/video",
            files={"file": ("clip.mp4", io.BytesIO(_encode_dummy_mp4_bytes(tmp_path)), "video/mp4")},
        )
        assert built == ["custom"]  # built once, then reused

    # The config itself still says zero_shot for photos.
    assert cfg.model.mode == "zero_shot"


def test_missing_trained_video_model_gives_clear_503(tmp_path: Path) -> None:
    """A custom video model with no weights file fails on the request with an explanation."""
    cfg = _build_test_config(tmp_path)
    cfg.model.custom_weights_path = str(tmp_path / "missing_best.pt")
    cfg.video.detector_mode = "custom"
    app = create_app(config=cfg, detector=_StubApiDetector())  # type: ignore[arg-type]
    with TestClient(app) as client:
        assert client.get("/health").json()["video_model_ready"] is False
        for url in ("/analyze/video", "/live/video"):
            resp = client.post(
                url,
                files={"file": ("clip.mp4", io.BytesIO(_encode_dummy_mp4_bytes(tmp_path)), "video/mp4")},
            )
            assert resp.status_code == 503, url
            assert "Trained video model not found" in resp.json()["detail"]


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
        # The saved report names the upload, not the temporary copy the audit read.
        assert report_resp.json()["source_file"] == "rear_sample.jpg"
        assert data["source_file"] == "rear_sample.jpg"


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



def _wait_for_live(client: TestClient, timeout_sec: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        data = client.get("/live").json()
        if data["status"] in ("done", "error"):
            return data
        time.sleep(0.05)
    raise AssertionError("live session did not finish")


def test_demo_page_and_tag_endpoint(tmp_path: Path) -> None:
    """The old tools address opens the list in the app, and POST /analyze/tags handles good and bad photos."""
    app = create_app(config=_build_test_config(tmp_path), detector=_StubApiDetector())  # type: ignore[arg-type]
    with TestClient(app) as client:
        page = client.get("/tools", follow_redirects=False)
        assert page.status_code == 303 and page.headers["location"] == "/#/tools"

        resp = client.post(
            "/analyze/tags",
            files={"file": ("yard.jpg", io.BytesIO(_encode_dummy_jpg_bytes()), "image/jpeg")},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["tagged_log_count"] == 0
        assert data["annotated_image_path"].startswith("/outputs/")

        bad = client.post("/analyze/tags", files={"file": ("x.jpg", io.BytesIO(b"no"), "image/jpeg")})
        assert bad.status_code == 400


def test_live_video_reports_progress_and_result(tmp_path: Path) -> None:
    """POST /live/video runs in the background and exposes a frame and the final report."""
    app = create_app(config=_build_test_config(tmp_path), detector=_StubApiDetector())  # type: ignore[arg-type]
    vid_bytes = _encode_dummy_mp4_bytes(tmp_path, num_frames=3)

    with TestClient(app) as client:
        assert client.get("/live").json() == {"status": "idle"}
        assert client.get("/live/frame.jpg").status_code == 404

        resp = client.post("/live/video", files={"file": ("clip.mp4", io.BytesIO(vid_bytes), "video/mp4")})
        assert resp.status_code == 200, resp.text

        data = _wait_for_live(client)
        assert data["status"] == "done", data["error"]
        assert data["frames"] == 3
        assert data["report"]["total_count"] == 2
        assert client.get("/live/frame.jpg").headers["content-type"] == "image/jpeg"


def test_live_stream_stop_busy_and_redaction(tmp_path: Path, monkeypatch) -> None:
    """A live stream runs until stopped, refuses a second start, and hides credentials."""

    class _EndlessCapture:
        def __init__(self, source: str) -> None:
            pass

        def isOpened(self) -> bool:
            return True

        def get(self, prop_id: int) -> float:
            return 25.0

        def read(self):
            time.sleep(0.02)
            return True, np.full((240, 320, 3), 50, dtype=np.uint8)

        def release(self) -> None:
            return None

    monkeypatch.setattr("src.video_pipeline.cv2.VideoCapture", _EndlessCapture)
    cfg = _build_test_config(tmp_path)
    cfg.video.target_fps = 20.0
    cfg.video.clear_hold_seconds = 0.2
    app = create_app(config=cfg, detector=_StubApiDetector())  # type: ignore[arg-type]
    request = {"rtsp_url": "rtsp://admin:s3cret@camera.local/stream"}

    with TestClient(app) as client:
        assert client.post("/live/stream", json={"rtsp_url": "ftp://x"}).status_code == 400
        assert client.post("/live/stream", json=request).status_code == 200
        assert client.post("/live/stream", json=request).status_code == 409

        deadline = time.monotonic() + 20.0
        while client.get("/live").json()["count"] < 2:
            assert time.monotonic() < deadline, client.get("/live").json()
            time.sleep(0.05)

        client.post("/live/stop")
        data = _wait_for_live(client)

    assert data["status"] == "done", data["error"]
    assert data["report"]["metadata"]["stopped_by_request"] is True
    assert data["report"]["metadata"]["live"] is True
    assert "s3cret" not in str(data)
    report_file = tmp_path / "outputs" / "reports" / Path(data["report"]["report_path"]).name
    assert "s3cret" not in report_file.read_text(encoding="utf-8")


def test_rear_correction_saves_checked_count_and_labels(tmp_path: Path) -> None:
    """Corrections keep the hand count; labels are written only when every log is outlined."""
    app = create_app(config=_build_test_config(tmp_path), detector=_StubApiDetector())  # type: ignore[arg-type]
    stack = {"x": 80, "y": 100, "diameter_px": 48, "location": "stack", "source": "detected"}
    dot = {"x": 200, "y": 200, "diameter_px": None, "location": "floor", "source": "added"}
    corrections = tmp_path / "outputs" / "corrections"
    labels = corrections / "labels" / "fix1.txt"

    with TestClient(app) as client:
        audit = client.post(
            "/analyze/rear-image?session_id=fix1",
            files={"file": ("r.jpg", io.BytesIO(_encode_dummy_jpg_bytes()), "image/jpeg")},
        ).json()
        assert client.get(audit["source_image_url"]).status_code == 200

        body = {"session_id": "fix1", "marks": [stack, dot], "removed_log_ids": [2]}
        data = client.post("/corrections/rear", json=body).json()
        assert (data["total"], data["stack"], data["floor"], data["removed"]) == (2, 1, 1, 1)
        assert data["labels_url"] is None and data["unsized"] == 1
        assert not labels.exists()
        assert client.get(data["saved_url"]).json()["total"] == 2

        body["marks"] = [stack, {**dot, "diameter_px": 30}]
        data = client.post("/corrections/rear", json=body).json()
        assert data["labels_url"].startswith("/outputs/")
        lines = labels.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2 and lines[0].startswith("2 ")
        assert (corrections / "images" / "fix1.jpg").is_file()

        outside = {**body, "marks": [{**stack, "x": 9999}]}
        assert client.post("/corrections/rear", json=outside).status_code == 400
        assert client.post("/corrections/rear", json={**body, "session_id": "none"}).status_code == 404
        assert client.post("/corrections/rear", json={**body, "session_id": "../x"}).status_code == 422


def test_rear_correction_saves_the_volume_of_the_checked_logs(tmp_path: Path) -> None:
    """The record holds the quarter-girth cft; a log with no outline is counted at the median."""
    app = create_app(config=_build_test_config(tmp_path), detector=_StubApiDetector())  # type: ignore[arg-type]
    stack = {"location": "stack", "source": "detected"}
    marks = [
        {**stack, "x": 80, "y": 100, "diameter_px": 48},
        {**stack, "x": 160, "y": 100, "diameter_px": 52},
        {"x": 200, "y": 200, "diameter_px": None, "location": "floor", "source": "added"},
    ]
    scale = {"cm_per_px": 0.5, "log_length_m": 3.0, "scale_source": "reference"}

    with TestClient(app) as client:
        client.post(
            "/analyze/rear-image?session_id=vol1",
            files={"file": ("r.jpg", io.BytesIO(_encode_dummy_jpg_bytes()), "image/jpeg")},
        )
        body = {"session_id": "vol1", "marks": marks, "removed_log_ids": []}

        data = client.post("/corrections/rear", json={**body, **scale}).json()
        # 24 cm and 26 cm are measured; the floor log takes the median stack size, 50 px = 25 cm.
        expected = [quarter_girth_cft(cm, 3.0) for cm in (24.0, 26.0, 25.0)]
        assert data["volume"]["total_cft"] == pytest.approx(sum(expected), abs=0.01)
        assert data["volume"]["estimated_log_count"] == 1
        assert data["volume"]["estimated_cft"] == pytest.approx(expected[2], abs=0.01)
        saved = client.get(data["saved_url"]).json()
        assert saved["scale_source"] == "reference" and saved["volume"]["method"] == "quarter_girth"
        # Every checked log is stored with the diameter and volume it was worked out from.
        assert [m["diameter_cm"] for m in saved["marks"]] == pytest.approx([24.0, 26.0, 25.0])
        assert [m["volume_cft"] for m in saved["marks"]] == pytest.approx(expected, abs=0.0001)
        assert [m["volume_estimated"] for m in saved["marks"]] == [False, False, True]
        assert sum(m["volume_cft"] for m in saved["marks"]) == pytest.approx(saved["volume"]["total_cft"], abs=0.01)

        # No scale or no length: no volume, and the saved count is unaffected.
        assert client.post("/corrections/rear", json=body).json()["volume"] is None
        only_scale = client.post("/corrections/rear", json={**body, "cm_per_px": 0.5}).json()
        assert only_scale["volume"] is None and only_scale["total"] == 3

        # A floor dot with no stack log to take a size from cannot be given a volume.
        dots = {**body, **scale, "marks": [marks[2]]}
        assert client.post("/corrections/rear", json=dots).json()["volume"] is None

        assert client.post("/corrections/rear", json={**body, **scale, "cm_per_px": 0}).status_code == 422


def test_low_memory_falls_back_for_rear_and_explains_elsewhere(tmp_path: Path) -> None:
    """A model that cannot load must not fail the rear count, and other failures say why."""

    class _NoMemoryDetector(_StubApiDetector):
        def _fail(self):
            # CLIP surfaces a failed allocation as a later, unrelated error.
            try:
                raise RuntimeError("DefaultCPUAllocator: not enough memory")
            except RuntimeError:
                raise EOFError

        def segment_rear_logs(self, image_bgr, conf=None):
            self._fail()

        def detect_frame(self, frame_bgr, target_roles=("timber", "grapple"), conf=None):
            self._fail()

    app = create_app(config=_build_test_config(tmp_path), detector=_NoMemoryDetector())  # type: ignore[arg-type]
    jpg = _encode_dummy_jpg_bytes()

    with TestClient(app, raise_server_exceptions=False) as client:
        rear = client.post("/analyze/rear-image", files={"file": ("r.jpg", io.BytesIO(jpg), "image/jpeg")})
        assert rear.status_code == 200, rear.text
        assert rear.json()["metadata"]["model_skipped"] is True

        video = client.post(
            "/analyze/video",
            files={"file": ("c.mp4", io.BytesIO(_encode_dummy_mp4_bytes(tmp_path)), "video/mp4")},
        )
        assert video.status_code in (422, 503)
        assert "memory" in video.json()["detail"].lower()


def test_rejected_rear_photo_with_yard_tags_is_not_left_blank(tmp_path: Path, monkeypatch) -> None:
    """A yard shot on the rear endpoint comes back with its tags on the image and report."""
    monkeypatch.setattr("src.rear_audit._looks_like_log_stack", lambda candidates: False)

    class _NothingDetector(_StubApiDetector):
        def segment_rear_logs(self, image_bgr, conf=None):
            return DetectionOutput.empty(*image_bgr.shape[:2])

    photo = np.full((600, 900, 3), 190, dtype=np.uint8)
    cv2.circle(photo, (240, 300), 115, (52, 62, 74), -1)  # dark wood end-face
    cv2.circle(photo, (215, 290), 26, (0, 215, 250), -1)  # yellow tag
    jpg = cv2.imencode(".jpg", photo)[1].tobytes()
    app = create_app(config=_build_test_config(tmp_path), detector=_NothingDetector())  # type: ignore[arg-type]

    with TestClient(app) as client:
        data = client.post("/analyze/rear-image", files={"file": ("y.jpg", io.BytesIO(jpg), "image/jpeg")}).json()
        assert data["metadata"]["stack_rejected"] is True
        assert data["yard_tags"]["tagged_log_count"] == 1
        assert client.get(data["report_path"]).json()["metadata"]["tagged_log_count"] == 1
        annotated = client.get(data["annotated_image_path"]).content
        assert annotated == client.get(data["yard_tags"]["annotated_image_path"]).content


def test_rear_correction_applies_the_configured_correction_factor_and_range(tmp_path: Path) -> None:
    """The saved volume matches the one the page shows: corrected, with its range."""
    cfg = _build_test_config(tmp_path)
    cfg.rear_audit.volume_correction_factor = 1.1
    cfg.rear_audit.volume_error_pct = 5.0
    app = create_app(config=cfg, detector=_StubApiDetector())  # type: ignore[arg-type]
    stack = {"location": "stack", "source": "detected"}
    marks = [{**stack, "x": 80, "y": 100, "diameter_px": 48}, {**stack, "x": 160, "y": 100, "diameter_px": 52}]
    body = {"session_id": "fit1", "marks": marks, "removed_log_ids": [],
            "cm_per_px": 0.5, "log_length_m": 3.0, "scale_source": "reference_board"}

    with TestClient(app) as client:
        client.post(
            "/analyze/rear-image?session_id=fit1",
            files={"file": ("r.jpg", io.BytesIO(_encode_dummy_jpg_bytes()), "image/jpeg")},
        )
        data = client.post("/corrections/rear", json=body).json()

        raw = quarter_girth_cft(24.0, 3.0) + quarter_girth_cft(26.0, 3.0)
        assert data["volume"]["total_cft"] == pytest.approx(raw * 1.1, abs=0.01)
        assert data["volume"]["correction_factor"] == 1.1
        assert data["volume"]["total_low_cft"] == pytest.approx(raw * 1.1 * 0.95, abs=0.01)
        assert data["volume"]["total_high_cft"] == pytest.approx(raw * 1.1 * 1.05, abs=0.01)
        saved = client.get(data["saved_url"]).json()
        assert saved["scale_source"] == "reference_board"
        assert sum(m["volume_cft"] for m in saved["marks"]) == pytest.approx(data["volume"]["total_cft"], abs=0.01)


# --- loads: sets of a truck load counted by the bay camera and by a phone photo -------------------


def _upload_rear(client: TestClient, session: str, query: str = "", shade: int = 60) -> dict:
    resp = client.post(
        f"/analyze/rear-image?session_id={session}{query}",
        files={"file": ("rear.jpg", io.BytesIO(_encode_dummy_jpg_bytes(shade=shade)), "image/jpeg")},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def _new_load(client: TestClient, sets: int = 2, **body) -> str:
    created = client.post("/loads", json={"plate": "TN 01 AB 1234", "party": "SAMPLE", "grade": "K", **body})
    assert created.status_code == 200, created.text
    load_id = created.json()["load_id"]
    for _ in range(sets):
        assert client.post(f"/loads/{load_id}/sets").status_code == 200
    return load_id


def test_a_load_is_built_set_by_set_and_photo_and_camera_are_compared(tmp_path: Path) -> None:
    app = create_app(config=_build_test_config(tmp_path), detector=_StubApiDetector())  # type: ignore[arg-type]
    stack = {"location": "stack", "source": "detected"}
    marks = [{**stack, "x": 80 + 80 * i, "y": 100, "diameter_px": 48} for i in range(3)] + [
        {**stack, "x": 160, "y": 180, "diameter_px": 24}
    ]

    with TestClient(app) as client:
        load_id = _new_load(client, sets=2)
        created = client.get(f"/loads/{load_id}").json()
        assert created["plate"] == "TN 01 AB 1234" and [s["index"] for s in created["sets"]] == [1, 2]
        assert load_id.startswith("TN-01-AB-1234_")

        # The photo of set 1 attaches itself to the set as a draft count.
        draft = _upload_rear(client, "photo_set1", f"&load_id={load_id}&set_index=1")
        assert draft["load"] == {"load_id": load_id, "set_index": 1, "attached": True}
        photo = client.get(f"/loads/{load_id}").json()["sets"][0]["photo"]
        assert photo["session_id"] == "photo_set1" and photo["count"] == draft["total_count"] and not photo["checked"]

        # The camera counted the same number of logs: the set agrees, but the photo is still a draft.
        client.put(f"/loads/{load_id}/sets/1/video", json={"count": draft["total_count"]})
        report = client.get(f"/loads/{load_id}").json()["report"]
        assert report["sets"][0]["status"] == "ok" and report["status"] == "in_progress"

        # Saving the checked count (one fewer log than the draft) updates the set the photo belongs to.
        body = {"session_id": "photo_set1", "marks": marks[:3], "removed_log_ids": []}
        saved = client.post("/corrections/rear", json=body).json()
        assert saved["loads_updated"] == [{"load_id": load_id, "set_index": 1}]
        report = client.get(f"/loads/{load_id}").json()["report"]
        assert report["sets"][0]["photo_checked"] is True and report["sets"][0]["photo_count"] == 3
        assert report["sets"][0]["difference"] == 3 - draft["total_count"]

        # Set 2: another photo with the same logs. Photos are cumulative, so nothing new is seen,
        # while the camera counted 5 more logs: that set is flagged and the load needs review.
        _upload_rear(client, "photo_set2", f"&load_id={load_id}&set_index=2", shade=90)
        client.put(f"/loads/{load_id}/sets/2/video", json={"count": 5})
        report = client.get(f"/loads/{load_id}").json()["report"]
        assert report["sets"][1]["status"] == "mismatch" and report["sets"][1]["photo_new_count"] == draft["total_count"] - 3
        assert report["status"] == "needs_review" and "Check set" in report["message"]

        listed = client.get("/loads").json()["loads"]
        assert [row["load_id"] for row in listed] == [load_id] and listed[0]["sets"] == 2
        assert listed[0]["status"] == "needs_review"


def test_the_configured_tolerance_decides_what_is_a_mismatch(tmp_path: Path) -> None:
    cfg = _build_test_config(tmp_path)
    cfg.loads.count_tolerance_logs = 10
    app = create_app(config=cfg, detector=_StubApiDetector())  # type: ignore[arg-type]

    with TestClient(app) as client:
        load_id = _new_load(client, sets=1)
        draft = _upload_rear(client, "tol_photo", f"&load_id={load_id}&set_index=1")
        client.put(f"/loads/{load_id}/sets/1/video", json={"count": draft["total_count"] + 5})
        report = client.get(f"/loads/{load_id}").json()["report"]
        assert report["sets"][0]["status"] == "ok" and report["sets"][0]["allowed_difference"] == 10


def test_a_video_analysis_attaches_its_count_to_a_set(tmp_path: Path) -> None:
    app = create_app(config=_build_test_config(tmp_path), detector=_StubApiDetector())  # type: ignore[arg-type]
    clip = _encode_dummy_mp4_bytes(tmp_path, num_frames=3)

    with TestClient(app) as client:
        load_id = _new_load(client, sets=2)
        resp = client.post(
            f"/analyze/video?session_id=bay_set1&load_id={load_id}&set_index=1",
            files={"file": ("clip.mp4", io.BytesIO(clip), "video/mp4")},
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["load"] == {"load_id": load_id, "set_index": 1, "attached": True}
        video = client.get(f"/loads/{load_id}").json()["sets"][0]["video"]
        assert video == {"count": 2, "source": "session", "session_id": "bay_set1"}

        # The same finished video can be used for another set by its session id.
        data = client.put(f"/loads/{load_id}/sets/2/video", json={"session_id": "bay_set1"}).json()
        assert data["sets"][1]["video"]["count"] == 2 and data["sets"][1]["video"]["source"] == "session"

        # A typed count replaces it.
        data = client.put(f"/loads/{load_id}/sets/2/video", json={"count": 9}).json()
        assert data["sets"][1]["video"] == {"count": 9, "source": "manual", "session_id": None}


def test_a_live_video_run_attaches_its_final_count_to_a_set(tmp_path: Path) -> None:
    app = create_app(config=_build_test_config(tmp_path), detector=_StubApiDetector())  # type: ignore[arg-type]
    clip = _encode_dummy_mp4_bytes(tmp_path, num_frames=3)

    with TestClient(app) as client:
        load_id = _new_load(client, sets=1)
        resp = client.post(
            f"/live/video?load_id={load_id}&set_index=1", files={"file": ("clip.mp4", io.BytesIO(clip), "video/mp4")}
        )
        assert resp.status_code == 200, resp.text
        assert _wait_for_live(client)["status"] == "done"
        assert client.get(f"/loads/{load_id}").json()["sets"][0]["video"]["count"] == 2


def test_a_session_can_be_used_as_the_photo_of_a_set_and_a_checked_count_wins(tmp_path: Path) -> None:
    app = create_app(config=_build_test_config(tmp_path), detector=_StubApiDetector())  # type: ignore[arg-type]
    stack = {"location": "stack", "source": "detected"}

    with TestClient(app) as client:
        load_id = _new_load(client, sets=1)
        draft = _upload_rear(client, "loose_photo")  # not attached to anything
        assert "load" not in draft
        photo = client.put(f"/loads/{load_id}/sets/1/photo", json={"session_id": "loose_photo"}).json()["sets"][0]["photo"]
        assert photo["count"] == draft["total_count"] and photo["checked"] is False

        marks = [{**stack, "x": 80, "y": 100, "diameter_px": 48}, {**stack, "x": 160, "y": 100, "diameter_px": 48}]
        client.post("/corrections/rear", json={"session_id": "loose_photo", "marks": marks, "removed_log_ids": []})
        photo = client.put(f"/loads/{load_id}/sets/1/photo", json={"session_id": "loose_photo"}).json()["sets"][0]["photo"]
        assert photo["count"] == 2 and photo["checked"] is True

        # A correction for a photo that belongs to no load changes no load.
        other = _upload_rear(client, "unused_photo")
        saved = client.post("/corrections/rear", json={"session_id": "unused_photo", "marks": marks, "removed_log_ids": []}).json()
        assert other["session_id"] == "unused_photo" and saved["loads_updated"] == []


def test_photo_checks_reach_the_report_and_the_set_the_photo_belongs_to(tmp_path: Path) -> None:
    app = create_app(config=_build_test_config(tmp_path), detector=_StubApiDetector())  # type: ignore[arg-type]
    stack = {"location": "stack", "source": "detected"}
    marks = [{**stack, "x": 80 + 80 * i, "y": 100, "diameter_px": 48} for i in range(3)]

    with TestClient(app) as client:
        load_id = _new_load(client, sets=2)
        # The dummy photo is a flat grey 320 x 240 picture: small, and with nothing in focus.
        data = _upload_rear(client, "check_one", f"&load_id={load_id}&set_index=1")
        codes = {c["code"]: c["severity"] for c in data["metadata"]["photo_checks"]}
        assert codes["blurry"] == "retake" and codes["low_resolution"] == "note"

        photo = client.get(f"/loads/{load_id}").json()["sets"][0]["photo"]
        assert {c["code"] for c in photo["checks"]} == set(codes)

        # Checking the count keeps what was said about the photo; a session used later brings it along too.
        client.post("/corrections/rear", json={"session_id": "check_one", "marks": marks, "removed_log_ids": []})
        assert {c["code"] for c in client.get(f"/loads/{load_id}").json()["sets"][0]["photo"]["checks"]} == set(codes)
        _upload_rear(client, "check_two", shade=90)
        photo = client.put(f"/loads/{load_id}/sets/2/photo", json={"session_id": "check_two"}).json()["sets"][1]["photo"]
        assert {c["code"] for c in photo["checks"]} == set(codes)


def test_a_photo_needing_the_board_is_to_be_retaken_without_it(tmp_path: Path) -> None:
    cfg = _build_test_config(tmp_path)
    cfg.rear_audit.reference_marker_cm = 15.0
    app = create_app(config=cfg, detector=_StubApiDetector())  # type: ignore[arg-type]

    with TestClient(app) as client:
        data = _upload_rear(client, "needs_board")

    checks = {c["code"]: c for c in data["metadata"]["photo_checks"]}
    assert checks["board_missing"]["severity"] == "retake" and "size board" in checks["board_missing"]["message"]
    assert data["metadata"]["scale"]["warning"]  # the older scale warning is still there


def test_the_new_logs_of_a_set_are_found_by_matching_the_photo_with_the_one_before(tmp_path: Path) -> None:
    app = create_app(config=_build_test_config(tmp_path), detector=_StubApiDetector())  # type: ignore[arg-type]
    stack = {"location": "stack", "source": "detected"}
    # 3 x 3 logs in the first photo; the second shows the same nine and two new ones on the right.
    first = [{**stack, "x": 50 + 60 * c, "y": 50 + 60 * r, "diameter_px": 52} for r in range(3) for c in range(3)]
    new = [{**stack, "x": 50 + 60 * 3, "y": 50 + 60 * r, "diameter_px": 52} for r in range(2)]
    second = first[:-1] + new  # one old log hidden in the second photo, two new ones: 10 logs

    with TestClient(app) as client:
        load_id = _new_load(client, sets=2)
        for session, marks, shade in (("match_one", first, 60), ("match_two", second, 90)):
            _upload_rear(client, session, shade=shade)
            saved = client.post("/corrections/rear", json={"session_id": session, "marks": marks, "removed_log_ids": []})
            assert saved.status_code == 200, saved.text
        client.put(f"/loads/{load_id}/sets/1/photo", json={"session_id": "match_one"})
        data = client.put(f"/loads/{load_id}/sets/2/photo", json={"session_id": "match_two"}).json()
        client.put(f"/loads/{load_id}/sets/2/video", json={"count": 2})

        found = data["sets"][1]["match"]
        assert found["confident"] and (found["matched"], found["new"], found["lost"]) == (8, 2, 1)
        assert [round(x) for x, _, _ in found["new_logs"]] == [230, 230]
        assert client.get(f"/outputs/{found['overlay']}").status_code == 200

        report = client.get(f"/loads/{load_id}").json()["report"]
        second_set = report["sets"][1]
        # Subtracting the counts would say 1 new log (10 - 9); matching finds the 2 that really are new.
        assert second_set["new_by"] == "match" and second_set["new_by_subtraction"] == 1
        assert second_set["photo_new_count"] == 2 and second_set["lost_count"] == 1
        assert second_set["status"] == "ok"

        # Saving a correction on the second photo matches it again against the first.
        client.post("/corrections/rear", json={"session_id": "match_two", "marks": second[:-1], "removed_log_ids": []})
        again = client.get(f"/loads/{load_id}").json()
        assert again["sets"][1]["match"]["new"] == 1 and again["report"]["sets"][1]["photo_new_count"] == 1


def test_matching_can_be_switched_off_so_that_counts_are_subtracted(tmp_path: Path) -> None:
    cfg = _build_test_config(tmp_path)
    cfg.loads.match_photos = False
    app = create_app(config=cfg, detector=_StubApiDetector())  # type: ignore[arg-type]
    stack = {"location": "stack", "source": "detected"}
    marks = [{**stack, "x": 50 + 60 * c, "y": 50 + 60 * r, "diameter_px": 52} for r in range(3) for c in range(3)]

    with TestClient(app) as client:
        load_id = _new_load(client, sets=2)
        for session, shade in (("off_one", 60), ("off_two", 90)):
            _upload_rear(client, session, shade=shade)
            client.post("/corrections/rear", json={"session_id": session, "marks": marks, "removed_log_ids": []})
        client.put(f"/loads/{load_id}/sets/1/photo", json={"session_id": "off_one"})
        data = client.put(f"/loads/{load_id}/sets/2/photo", json={"session_id": "off_two"}).json()

        assert data["sets"][1]["match"] is None
        assert data["report"]["sets"][1]["new_by"] == "subtraction"


def test_a_photo_that_is_not_a_log_stack_is_not_attached_to_a_set(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("src.rear_audit._looks_like_log_stack", lambda candidates: False)

    class _FindsNothing(_StubApiDetector):
        def segment_rear_logs(self, image_bgr, conf=None):
            return DetectionOutput.empty(*image_bgr.shape[:2])

    app = create_app(config=_build_test_config(tmp_path), detector=_FindsNothing())  # type: ignore[arg-type]

    with TestClient(app) as client:
        load_id = _new_load(client, sets=1)
        data = _upload_rear(client, "not_a_stack", f"&load_id={load_id}&set_index=1")
        assert data["metadata"]["stack_rejected"] is True
        assert data["load"]["attached"] is False
        assert client.get(f"/loads/{load_id}").json()["sets"][0]["photo"] is None


class _FindsNoLogEnds(_StubApiDetector):
    """The model finds nothing, so every mark comes from the shape finders (as on real photos)."""

    def segment_rear_logs(self, image_bgr, conf=None):
        return DetectionOutput.empty(*image_bgr.shape[:2])


def _shape_finders_find(monkeypatch, count: int) -> None:
    """Make the audit see ``count`` circles found by shape and none found by the model."""
    found = [
        _LogCandidate(center_xy=(40.0 + 55.0 * i, 120.0), diameter_px=48.0, circularity=1.0, area_px=1810.0,
                      confidence=0.0, method="hough")
        for i in range(count)
    ]
    monkeypatch.setattr(RearAuditPipeline, "_detect_ordered_candidates", lambda self, image: (found, 0, 0, True))
    monkeypatch.setattr("src.rear_audit.edge_alignment", lambda *args: None)


def test_a_photo_with_no_logs_is_never_the_count_of_a_set(tmp_path: Path) -> None:
    app = create_app(config=_build_test_config(tmp_path), detector=_FindsNoLogEnds())  # type: ignore[arg-type]

    with TestClient(app) as client:
        load_id = _new_load(client, sets=1)
        for session, force in (("blank", ""), ("blank_forced", "&force=true")):
            data = _upload_rear(client, session, f"&load_id={load_id}&set_index=1{force}")
            assert data["total_count"] == 0
            assert data["load"]["attached"] is False and "No logs" in data["load"]["message"]
            put = client.put(f"/loads/{load_id}/sets/1/photo", json={"session_id": session})
            assert put.status_code == 400 and "No logs" in put.json()["detail"]
        assert client.get(f"/loads/{load_id}").json()["sets"][0]["photo"] is None

        # A person who marks the logs that were missed can still use the photo.
        mark = {"x": 80, "y": 100, "diameter_px": 48, "location": "stack", "source": "added"}
        client.post("/corrections/rear", json={"session_id": "blank", "marks": [mark], "removed_log_ids": []})
        data = client.put(f"/loads/{load_id}/sets/1/photo", json={"session_id": "blank"}).json()
        assert data["sets"][0]["photo"]["count"] == 1 and data["sets"][0]["photo"]["checked"] is True


def test_an_unusable_photo_does_not_replace_the_photo_a_set_already_has(tmp_path: Path, monkeypatch) -> None:
    app = create_app(config=_build_test_config(tmp_path), detector=_FindsNoLogEnds())  # type: ignore[arg-type]

    with TestClient(app) as client:
        load_id = _new_load(client, sets=1)
        with monkeypatch.context() as patch:
            _shape_finders_find(patch, 5)
            good = _upload_rear(client, "good", f"&load_id={load_id}&set_index=1")
        assert good["load"]["attached"] is True and "message" not in good["load"]
        assert _upload_rear(client, "bad", f"&load_id={load_id}&set_index=1")["load"]["attached"] is False
        assert client.get(f"/loads/{load_id}").json()["sets"][0]["photo"]["session_id"] == "good"


def test_a_photo_with_very_few_logs_waits_for_a_person_to_confirm_it(tmp_path: Path, monkeypatch) -> None:
    """Under five circles the "is this a stack?" test cannot judge, so a small load must be confirmed."""
    app = create_app(config=_build_test_config(tmp_path), detector=_FindsNoLogEnds())  # type: ignore[arg-type]
    _shape_finders_find(monkeypatch, 4)

    with TestClient(app) as client:
        load_id = _new_load(client, sets=1)
        data = _upload_rear(client, "few", f"&load_id={load_id}&set_index=1")
        assert data["total_count"] == 4  # the draft is still shown, to be checked
        assert data["load"]["attached"] is False and "Only 4" in data["load"]["message"]
        assert client.get(f"/loads/{load_id}").json()["sets"][0]["photo"] is None

        # Confirmed by choosing the photo for the set, or by insisting when it is sent.
        chosen = client.put(f"/loads/{load_id}/sets/1/photo", json={"session_id": "few"}).json()
        assert chosen["sets"][0]["photo"]["count"] == 4
        forced = _upload_rear(client, "few_forced", f"&load_id={load_id}&set_index=1&force=true")
        assert forced["load"]["attached"] is True


def test_a_camera_that_drops_out_does_not_overwrite_the_count_of_a_set(tmp_path: Path, monkeypatch) -> None:
    class _DroppingCapture:
        def __init__(self, source: str) -> None:
            self.left = 4

        def isOpened(self) -> bool:
            return True

        def get(self, prop_id: int) -> float:
            return 25.0

        def read(self):
            self.left -= 1
            return (True, np.full((240, 320, 3), 50, dtype=np.uint8)) if self.left >= 0 else (False, None)

        def release(self) -> None:
            return None

    monkeypatch.setattr("src.video_pipeline._LatestFrameCapture", _DroppingCapture)
    cfg = _build_test_config(tmp_path)
    cfg.video.target_fps = 20.0
    app = create_app(config=cfg, detector=_StubApiDetector())  # type: ignore[arg-type]

    with TestClient(app) as client:
        load_id = _new_load(client, sets=1)
        client.put(f"/loads/{load_id}/sets/1/video", json={"count": 37})
        body = {"rtsp_url": "rtsp://camera.local/x", "load_id": load_id, "set_index": 1, "session_id": "cut_short"}
        assert client.post("/live/stream", json=body).status_code == 200
        report = _wait_for_live(client)["report"]

        assert report["metadata"]["source_lost"] is True
        assert report["load"]["attached"] is False and "stopped sending video" in report["load"]["message"]
        video = client.get(f"/loads/{load_id}").json()["sets"][0]["video"]
        assert video == {"count": 37, "source": "manual", "session_id": None}

        # Reaching the asked-for length is a normal end, so that count is used.
        monkeypatch.setattr(_DroppingCapture, "read", lambda self: (True, np.full((240, 320, 3), 50, dtype=np.uint8)))
        assert client.post("/live/stream", json={**body, "session_id": "full", "max_seconds": 0.4}).status_code == 200
        report = _wait_for_live(client)["report"]
        assert report["metadata"]["source_lost"] is False and report["load"]["attached"] is True
        assert client.get(f"/loads/{load_id}").json()["sets"][0]["video"]["session_id"] == "full"


def test_load_requests_fail_clearly_for_unknown_loads_sets_and_bad_input(tmp_path: Path) -> None:
    who = {"party": "SAMPLE", "grade": "K"}
    app = create_app(config=_build_test_config(tmp_path), detector=_StubApiDetector())  # type: ignore[arg-type]
    photo = {"file": ("r.jpg", io.BytesIO(_encode_dummy_jpg_bytes()), "image/jpeg")}

    with TestClient(app) as client:
        assert client.post("/loads", json={"plate": "AB/12", **who}).status_code == 400
        assert client.post("/loads", json={"plate": "", **who}).status_code == 422
        assert client.post("/loads", json={"plate": "AB12", "photo_scope": "both", **who}).status_code == 422
        for missing in ({}, {"party": "SAMPLE"}, {"grade": "K"}, {"party": " ", "grade": "K"}, {"party": "SAMPLE", "grade": ""}):
            assert client.post("/loads", json={"plate": "AB12", **missing}).status_code == 422, missing
        assert client.get("/loads").json()["loads"] == []
        assert client.get("/loads/nothing_here").status_code == 404
        assert client.post("/loads/nothing_here/sets").status_code == 404
        assert client.put("/loads/nothing_here/sets/1/video", json={"count": 1}).status_code == 404

        load_id = _new_load(client, sets=1)
        assert client.put(f"/loads/{load_id}/sets/7/video", json={"count": 1}).status_code == 404
        assert client.put(f"/loads/{load_id}/sets/1/video", json={}).status_code == 422
        assert client.put(f"/loads/{load_id}/sets/1/video", json={"count": 1, "session_id": "x"}).status_code == 422
        assert client.put(f"/loads/{load_id}/sets/1/video", json={"count": -1}).status_code == 422
        assert client.put(f"/loads/{load_id}/sets/1/video", json={"session_id": "no_such_video"}).status_code == 404
        assert client.put(f"/loads/{load_id}/sets/1/photo", json={"session_id": "no_such_photo"}).status_code == 404

        # A bad target is refused before the slow analysis starts, and nothing is saved.
        for query in ("&load_id=nothing_here&set_index=1", f"&load_id={load_id}&set_index=9", f"&load_id={load_id}"):
            bad = client.post(f"/analyze/rear-image?session_id=refused{query}", files=photo)
            assert bad.status_code in (400, 404), query
        assert not (tmp_path / "outputs" / "reports" / "refused_rear_report.json").exists()


# --- Excel tally sheet of the logs on the page ------------------------------------------------


def _sheet_total_cft(content: bytes) -> float:
    """The CFT total stored in a downloaded sheet: the SUM cell under the last log."""
    with zipfile.ZipFile(io.BytesIO(content)) as book:
        xml = book.read("xl/worksheets/sheet1.xml").decode("utf-8")
    found = re.search(r"<f>SUM\(G3:G\d+\)</f><v>([^<]+)</v>", xml)
    assert found, "the sheet has no CFT total"
    return float(found.group(1))


def _export_body(**changes) -> dict:
    body = {
        "logs": [{"diameter_cm": 27.4}, {"diameter_cm": 31.9, "estimated": True}],
        "log_length_m": 3.8,
        "vehicle": "TN 01 AB 1234",
        "party": "Sample Timber",
        "date": "15.01.2026",
    }
    return {**body, **changes}


def test_the_page_can_download_its_logs_as_an_excel_sheet_with_rounded_girths(tmp_path: Path) -> None:
    app = create_app(config=_build_test_config(tmp_path), detector=_StubApiDetector())  # type: ignore[arg-type]

    with TestClient(app) as client:
        resp = client.post("/export/rear-xlsx", json=_export_body())

    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith(
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    assert resp.headers["content-disposition"] == 'attachment; filename="1234. 15.01.2026.xlsx"'
    # Girths 86 and 100 cm (27.4 and 31.9 cm across), so the volume is that of the rounded girths.
    expected = (86 * 86 + 100 * 100) * 3.8 / 160000 * 35.315
    assert resp.headers["x-total-cft"] == f"{expected:.2f}"
    assert resp.content[:2] == b"PK"
    assert _sheet_total_cft(resp.content) == pytest.approx(expected)


def test_the_sheet_applies_the_configured_correction_factor_like_the_page(tmp_path: Path) -> None:
    cfg = _build_test_config(tmp_path)
    cfg.rear_audit.volume_correction_factor = 1.1
    app = create_app(config=cfg, detector=_StubApiDetector())  # type: ignore[arg-type]

    with TestClient(app) as client:
        resp = client.post("/export/rear-xlsx", json=_export_body())

    expected = (86 * 86 + 100 * 100) * 3.8 / 160000 * 35.315 * 1.1
    assert resp.status_code == 200, resp.text
    assert _sheet_total_cft(resp.content) == pytest.approx(expected)
    assert resp.headers["x-total-cft"] == f"{expected:.2f}"


def test_the_excel_export_refuses_a_request_with_nothing_to_put_on_the_sheet(tmp_path: Path) -> None:
    app = create_app(config=_build_test_config(tmp_path), detector=_StubApiDetector())  # type: ignore[arg-type]
    bad_bodies = [
        _export_body(logs=[]),
        _export_body(logs=[{"diameter_cm": 0}]),
        _export_body(logs=[{"diameter_cm": 5000}]),
        _export_body(log_length_m=0),
        _export_body(vehicle="x" * 41),
    ]

    with TestClient(app) as client:
        assert [client.post("/export/rear-xlsx", json=body).status_code for body in bad_bodies] == [422] * 5


def test_a_log_one_photo_misreads_is_corrected_from_the_other_photos_of_the_load(tmp_path: Path) -> None:
    app = create_app(config=_build_test_config(tmp_path), detector=_StubApiDetector())  # type: ignore[arg-type]
    stack = {"location": "stack", "source": "detected"}
    grid = [{**stack, "x": 50 + 60 * c, "y": 50 + 60 * r, "diameter_px": 52} for r in range(4) for c in range(4)]
    misread = [{**m, "diameter_px": 34} if i == 5 else m for i, m in enumerate(grid)]  # photo two locked onto a ring

    with TestClient(app) as client:
        load_id = _new_load(client, sets=3)
        for number, (session, marks) in enumerate((("size_one", grid), ("size_two", misread), ("size_three", grid)), 1):
            _upload_rear(client, session, shade=30 * number)
            saved = client.post(
                "/corrections/rear",
                json={"session_id": session, "marks": marks, "removed_log_ids": [], "cm_per_px": 0.5, "log_length_m": 3.8},
            )
            assert saved.status_code == 200, saved.text
            data = client.put(f"/loads/{load_id}/sets/{number}/photo", json={"session_id": session}).json()

        sizes = data["sets"][1]["sizes"]
        assert sizes["photos"] == 3 and sizes["compared"] == 16 and sizes["disagree"] == []
        assert [(fix["index"], fix["diameter_px"], round(fix["fixed_px"])) for fix in sizes["corrected"]] == [(5, 34.0, 52)]
        assert client.get(f"/outputs/{sizes['overlay']}").status_code == 200

        report = client.get(f"/loads/{load_id}").json()["report"]
        second = report["sets"][1]
        photo = data["sets"][1]["photo"]["volume_cft"]
        assert (second["sizes_corrected"], second["sizes_disagree"]) == (1, 0)
        assert second["photo_volume_checked_cft"] > photo  # the misread log was too small
        assert report["sets"][0]["photo_volume_checked_cft"] is None
        assert report["volume_size_checked_cft"] is None  # the last photo is the load, and it needed nothing


def test_a_person_can_choose_the_size_of_a_log_the_photos_disagree_about(tmp_path: Path) -> None:
    app = create_app(config=_build_test_config(tmp_path), detector=_StubApiDetector())  # type: ignore[arg-type]
    stack = {"location": "stack", "source": "detected"}
    grid = [{**stack, "x": 50 + 60 * c, "y": 50 + 60 * r, "diameter_px": 52} for r in range(4) for c in range(4)]
    # Three different readings of log 5: 40, 52 and 62 px across, none of them within 5% of another.
    small = [{**m, "diameter_px": 40} if i == 5 else m for i, m in enumerate(grid)]
    large = [{**m, "diameter_px": 62} if i == 5 else m for i, m in enumerate(grid)]

    with TestClient(app) as client:
        load_id = _new_load(client, sets=3)
        for number, (session, marks) in enumerate((("pick_one", grid), ("pick_two", small), ("pick_three", large)), 1):
            _upload_rear(client, session, shade=30 * number)
            saved = client.post(
                "/corrections/rear",
                json={"session_id": session, "marks": marks, "removed_log_ids": [], "cm_per_px": 0.5, "log_length_m": 3.8},
            )
            assert saved.status_code == 200, saved.text
            data = client.put(f"/loads/{load_id}/sets/{number}/photo", json={"session_id": session}).json()

        (flag,) = data["sets"][1]["sizes"]["disagree"]
        assert flag["index"] == 5 and flag["sets"] == [1, 2, 3] and flag["fixed_px"] is None
        assert client.get(f"/outputs/{flag['picture']}").status_code == 200  # the readings side by side
        assert client.get(f"/loads/{load_id}").json()["report"]["sets"][1]["sizes_disagree"] == 1

        # Set 1's reading is right: it decides the log in all three photos.
        chosen = client.put(f"/loads/{load_id}/sets/2/size-pick", json={"index": 5, "reading": 0})
        assert chosen.status_code == 200, chosen.text
        body = chosen.json()
        assert [len(item["sizes"]["picked"]) for item in body["sets"]] == [1, 1, 1]
        assert all(item["sizes"]["disagree"] == [] for item in body["sets"])
        assert [(pick["session_id"], round(pick["diameter_px"])) for pick in body["size_picks"]] == [("pick_two", 52)]
        picked = body["sets"][1]["sizes"]["picked"][0]
        assert picked["chosen"] == 0 and round(picked["fixed_px"]) == 52
        assert client.get(f"/outputs/{picked['picture']}").status_code == 200
        report = client.get(f"/loads/{load_id}").json()["report"]
        assert [item["sizes_picked"] for item in report["sets"]] == [1, 1, 1]
        assert report["volume_size_checked_cft"] is not None

        # Take it back from another photo: the log is flagged again and nothing is stored.
        undone = client.put(f"/loads/{load_id}/sets/3/size-pick", json={"index": 5, "reading": None})
        assert undone.status_code == 200, undone.text
        assert undone.json()["size_picks"] == []
        assert [len(item["sizes"]["disagree"]) for item in undone.json()["sets"]] == [1, 1, 1]


def test_a_size_choice_that_cannot_be_made_is_refused_with_a_reason(tmp_path: Path) -> None:
    app = create_app(config=_build_test_config(tmp_path), detector=_StubApiDetector())  # type: ignore[arg-type]

    with TestClient(app) as client:
        load_id = _new_load(client, sets=2)
        pick = {"index": 0, "reading": 0}
        assert client.put("/loads/nothing_here/sets/1/size-pick", json=pick).status_code == 404
        assert client.put(f"/loads/{load_id}/sets/9/size-pick", json=pick).status_code == 404
        assert client.put(f"/loads/{load_id}/sets/1/size-pick", json={"index": -1, "reading": 0}).status_code == 422
        assert client.put(f"/loads/{load_id}/sets/1/size-pick", json={"index": 0, "reading": -1}).status_code == 422
        empty = client.put(f"/loads/{load_id}/sets/1/size-pick", json=pick)  # no photo in the set yet
        assert empty.status_code == 400 and "not been checked" in empty.json()["detail"]
