"""Verification tests for repeated set photos, a checked count of zero, and upload limits."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.photo_repeat import same_picture
from test_api import _StubApiDetector, _build_test_config, _new_load

MARK = {"x": 80, "y": 100, "diameter_px": 48, "location": "stack", "source": "detected"}


def _scene(logs: int = 12) -> np.ndarray:
    image = np.full((480, 640, 3), 45, dtype=np.uint8)
    for i in range(logs):
        cv2.circle(image, (80 + 120 * (i % 5), 80 + 120 * (i // 5)), 50, (90, 120, 160 + 5 * i), -1)
    return image


def _jpg(image: np.ndarray, quality: int = 95) -> bytes:
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def _huge_png(side: int) -> bytes:
    """A valid black-and-white PNG of side x side pixels: a small file, a huge picture."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", side, side, 1, 0, 0, 0, 0)
    pixels = zlib.compress(b"\0" * ((side // 8 + 1) * side))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", pixels) + chunk(b"IEND", b"")


@pytest.fixture
def client(tmp_path: Path):
    config = _build_test_config(tmp_path)
    config.uploads.max_photo_mb = 1
    config.uploads.max_video_mb = 2
    with TestClient(create_app(config=config, detector=_StubApiDetector())) as test_client:
        yield test_client


def _upload(client: TestClient, content: bytes, session: str, load_id: str, index: int) -> dict:
    response = client.post(
        "/analyze/rear-image",
        params={"session_id": session, "load_id": load_id, "set_index": index, "force": True},
        files={"file": ("rear.jpg", content)},
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_a_resaved_or_shrunk_copy_is_the_same_picture_and_a_new_shot_is_not() -> None:
    scene = cv2.cvtColor(_scene(), cv2.COLOR_BGR2GRAY)
    small = cv2.resize(scene, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
    copy = cv2.imdecode(np.frombuffer(_jpg(small, 60), np.uint8), cv2.IMREAD_GRAYSCALE)
    moved = np.roll(scene, 6, axis=1)

    assert same_picture(scene, copy)
    assert not same_picture(scene, moved)
    assert not same_picture(scene, cv2.cvtColor(_scene(logs=13), cv2.COLOR_BGR2GRAY))  # one more log
    assert not same_picture(scene, scene[:, :500])


@pytest.mark.parametrize("scope", ["cumulative", "set_only"])
def test_one_photo_cannot_be_the_count_of_two_sets(client: TestClient, scope: str) -> None:
    load_id = client.post("/loads", json={"plate": "TN 1", "party": "A", "grade": "K", "photo_scope": scope}).json()["load_id"]
    for _ in range(3):
        client.post(f"/loads/{load_id}/sets")
    first = _upload(client, _jpg(_scene()), "one", load_id, 1)
    assert first["load"]["attached"] is True

    again = _upload(client, _jpg(_scene(), 60), "two", load_id, 2)["load"]

    assert again["attached"] is False and again["same_as_set"] == 1 and "same photo as set 1" in again["message"]
    for session in ("one", "two"):  # nor by naming the session
        refused = client.put(f"/loads/{load_id}/sets/2/photo", json={"session_id": session})
        assert refused.status_code == 409 and "same photo as set 1" in refused.json()["detail"]
    assert client.get(f"/loads/{load_id}").json()["sets"][1]["photo"] is None
    # Another photo is fine, and so is sending set 1's own photo again.
    assert _upload(client, _jpg(_scene(logs=14)), "three", load_id, 2)["load"]["attached"] is True
    assert _upload(client, _jpg(_scene()), "four", load_id, 1)["load"]["attached"] is True


def test_a_checked_count_of_zero_does_not_replace_the_count_of_a_set(client: TestClient) -> None:
    load_id = _new_load(client, sets=1)
    draft = _upload(client, _jpg(_scene()), "zero", load_id, 1)
    before = client.get(f"/loads/{load_id}").json()["sets"][0]["photo"]
    assert before["count"] == draft["total_count"] > 0

    refused = client.post("/corrections/rear", json={"session_id": "zero", "marks": []})

    assert refused.status_code == 400 and "set 1" in refused.json()["detail"]
    assert client.get(f"/loads/{load_id}").json()["sets"][0]["photo"] == before
    # A count of one is still a count, and a photo outside any load may be saved with none.
    assert client.post("/corrections/rear", json={"session_id": "zero", "marks": [MARK]}).status_code == 200
    client.post("/analyze/rear-image?session_id=loose", files={"file": ("rear.jpg", _jpg(_scene()))})
    assert client.post("/corrections/rear", json={"session_id": "loose", "marks": []}).status_code == 200


@pytest.mark.parametrize(
    ("path", "megabytes"), [("/analyze/rear-image", 1), ("/analyze/tags", 1), ("/analyze/video", 2), ("/live/video", 2)]
)
def test_a_file_over_the_limit_is_refused(client: TestClient, path: str, megabytes: int) -> None:
    response = client.post(path, files={"file": ("big.bin", b"x" * (megabytes * 1024 * 1024 + 100_000))})

    assert response.status_code == 413 and f"limit is {megabytes} MB" in response.json()["detail"]


def test_a_body_that_does_not_say_its_size_is_cut_off_at_the_limit(client: TestClient) -> None:
    sent = 0

    def body():
        nonlocal sent
        yield b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.jpg"\r\n\r\n'
        for _ in range(3 * 16):
            sent += 65536
            yield b"x" * 65536
        yield b"\r\n--b--\r\n"

    headers = {"Content-Type": "multipart/form-data; boundary=b"}
    response = client.post("/analyze/rear-image", content=body(), headers=headers)

    assert response.status_code == 413 and "limit is 1 MB" in response.json()["detail"]


@pytest.mark.parametrize("side", [9_000, 20_000])  # over our limit, and over the one Pillow raises itself
@pytest.mark.parametrize("path", ["/analyze/rear-image", "/analyze/tags"])
def test_a_small_file_holding_a_huge_picture_is_refused(client: TestClient, path: str, side: int) -> None:
    response = client.post(path, files={"file": ("huge.png", _huge_png(side))})

    assert response.status_code == 400 and "too many pixels" in response.json()["detail"]


def test_an_unreadable_photo_is_named_without_the_servers_folders(client: TestClient) -> None:
    response = client.post("/analyze/rear-image", files={"file": ("notes.jpg", b"not a photo")})

    assert response.status_code == 400
    assert response.json()["detail"] == "notes.jpg could not be read as a photo. Use a JPG or PNG file."


def test_the_page_is_told_the_limits(client: TestClient) -> None:
    health = client.get("/health").json()

    assert (health["max_photo_mb"], health["max_video_mb"]) == (1, 2)
