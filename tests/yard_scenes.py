"""Made-up photos of cut faces for the yard tests: a known shape, seen by a known camera, with a real marker.

They prove the geometry and the rules. They say nothing about how well real wood is measured or recognised.
"""

from __future__ import annotations

import math
from typing import Iterator, Optional, Sequence

import cv2
import numpy as np

from src.reference_board import marker_image

PX_PER_CM = 12.0  # of the flat drawing the photo is made from
GROUND = (96, 112, 100)  # BGR; no wood is this colour


def wood(seed: int, side: int = 720) -> np.ndarray:
    """A picture that looks enough like end grain: rings round an off-centre heart, cracks and stains."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:side, 0:side].astype(np.float32) / side - 0.5
    hx, hy = rng.uniform(-0.12, 0.12, 2)
    angle = np.arctan2(y - hy, x - hx)
    radius = np.hypot(x - hx, y - hy)
    for wave in range(2, 6):
        radius = radius * (1 + rng.uniform(-0.04, 0.04) * np.cos(wave * angle + rng.uniform(0, 6.3)))
    steps = np.cumsum(rng.uniform(0.4, 1.8, 60))
    tone = np.interp(radius * steps[-1] / 0.75, steps, rng.uniform(-28, 28, 60)).astype(np.float32)
    for cells, strength in ((9, 26), (28, 26), (80, 16)):
        tone += cv2.resize(rng.normal(0, strength, (cells, cells)).astype(np.float32), (side, side), interpolation=cv2.INTER_CUBIC)
    for _ in range(int(rng.integers(5, 11))):
        way, start, length = rng.uniform(0, 6.3), rng.uniform(0.02, 0.2), rng.uniform(0.1, 0.35)
        points = [((hx + 0.5 + r * math.cos(way + bend)) * side, (hy + 0.5 + r * math.sin(way + bend)) * side)
                  for r, bend in zip(np.linspace(start, start + length, 6), np.cumsum(rng.normal(0, 0.08, 6)))]
        cv2.polylines(tone, [np.int32(points)], False, -70.0, int(rng.integers(2, 7)))
    base = np.array([70.0, 115.0, 160.0]) + rng.uniform(-10, 10)
    return np.clip(base[None, None, :] + tone[:, :, None] * np.array([0.6, 0.9, 1.0]), 0, 255).astype(np.uint8)


def ellipse(width_cm: float, height_cm: float, bumps: float = 0.0, seed: int = 0) -> np.ndarray:
    """An outline in centimetres round (0, 0), with the given share of unevenness."""
    turn = np.linspace(0, 2 * math.pi, 240, endpoint=False)
    rng = np.random.default_rng(seed)
    r = 1.0 + bumps * sum(rng.uniform(-1, 1) * np.cos(k * turn + rng.uniform(0, 6.3)) for k in (2, 3, 5))
    return np.column_stack([0.5 * width_cm * r * np.cos(turn), 0.5 * height_cm * r * np.sin(turn)])


class Camera:
    """A phone looking at a flat scene: ``tilt`` degrees turned about the upright, ``pitch`` about the level."""

    def __init__(self, distance_cm: float = 200.0, tilt: float = 0.0, pitch: float = 0.0, roll: float = 0.0,
                 focal_px: float = 2400.0, size: tuple[int, int] = (1500, 1500)) -> None:
        a, b, c = (math.radians(v) for v in (pitch, tilt, roll))
        rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
        ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
        rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
        self.turn, self.distance, self.focal, self.size = rz @ rx @ ry, distance_cm, focal_px, size

    def plane(self, own_turn: Optional[np.ndarray] = None, at: Sequence[float] = (0.0, 0.0, 0.0)) -> np.ndarray:
        """Homography from centimetres in a plane through ``at`` to photo pixels."""
        axes = np.eye(3) if own_turn is None else own_turn
        lens = np.array([[self.focal, 0, self.size[0] / 2], [0, self.focal, self.size[1] / 2], [0, 0, 1.0]])
        move = self.turn @ np.asarray(at, dtype=float) + (0, 0, self.distance)
        return lens @ np.column_stack([self.turn @ axes[:, 0], self.turn @ axes[:, 1], move])


def _lay(photo: np.ndarray, flat: np.ndarray, mask: np.ndarray, origin_cm: tuple[float, float], to_photo: np.ndarray) -> None:
    """Draw a flat picture, ``PX_PER_CM`` fine, into the photo."""
    s = 1.0 / PX_PER_CM
    matrix = to_photo @ np.array([[s, 0, origin_cm[0] + s / 2], [0, s, origin_cm[1] + s / 2], [0, 0, 1.0]])
    size = (photo.shape[1], photo.shape[0])
    alpha = cv2.warpPerspective(mask.astype(np.float32), matrix, size, flags=cv2.INTER_AREA)[:, :, None]
    layer = cv2.warpPerspective(flat.astype(np.float32), matrix, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    photo[:] = np.clip(photo * (1 - alpha) + layer * alpha, 0, 255).astype(np.uint8)


def put_face(photo: np.ndarray, camera: Camera, outline_cm: np.ndarray, seed: int, at: Sequence[float] = (0.0, 0.0, 0.0)) -> None:
    low, high = outline_cm.min(axis=0) - 1, outline_cm.max(axis=0) + 1
    w, h = np.ceil((high - low) * PX_PER_CM).astype(int)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.round((outline_cm - low) * PX_PER_CM - 0.5).astype(np.int32)], 1)
    _lay(photo, cv2.resize(wood(seed), (int(w), int(h)), interpolation=cv2.INTER_AREA), mask, (low[0], low[1]), camera.plane(at=at))


def put_marker(photo: np.ndarray, camera: Camera, center_cm: Sequence[float], marker_id: int = 0, side_cm: float = 15.0,
               own_turn: Optional[np.ndarray] = None) -> None:
    side = int(round(side_cm * PX_PER_CM))
    edge = side // 5
    card = cv2.copyMakeBorder(np.asarray(marker_image(marker_id, side)), edge, edge, edge, edge, cv2.BORDER_CONSTANT, value=255)
    card = card if card.ndim == 3 else cv2.cvtColor(card, cv2.COLOR_GRAY2BGR)
    half = card.shape[0] / PX_PER_CM / 2
    _lay(photo, card, np.ones(card.shape[:2]), (-half, -half), camera.plane(own_turn, center_cm))


def empty_photo(camera: Camera, seed: int = 0) -> np.ndarray:
    noise = np.random.default_rng(seed).normal(0, 4, (camera.size[1], camera.size[0], 1))
    return np.clip(np.array(GROUND, dtype=float) + noise, 0, 255).astype(np.uint8)


def end_photo(outline_cm: Optional[np.ndarray] = None, seed: int = 1, camera: Optional[Camera] = None,
              marker_at: Optional[Sequence[float]] = (31.0, 0.0, 0.0), **marker) -> np.ndarray:
    """A cut face in the middle of the photo, with a marker beside it unless ``marker_at`` is None."""
    camera = camera or Camera()
    photo = empty_photo(camera, seed)
    put_face(photo, camera, ellipse(40, 36) if outline_cm is None else outline_cm, seed)
    if marker_at is not None:
        put_marker(photo, camera, marker_at, **marker)
    return photo


class ColourSam:
    """Stands in for the segmentation model: outlines whatever wood-coloured patch a point falls on."""

    device, is_fp16 = "cpu", False  # what /health tells about the real one

    def __init__(self) -> None:
        self.asked = 0

    def mask_logits_at_points(self, image_bgr: np.ndarray, points: Sequence[tuple[float, float]], reach_px=None) -> Iterator:
        self.asked += 1
        smooth = cv2.GaussianBlur(image_bgr, (0, 0), 2.0).astype(np.int32)
        # The limit is halfway from ground to wood, so the edge stays where it is.
        is_wood = ((smooth[:, :, 2] - smooth[:, :, 0]) > 45).astype(np.uint8)
        is_wood = cv2.morphologyEx(is_wood, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        _, labels = cv2.connectedComponents(is_wood)
        scale = 256.0 / max(image_bgr.shape[:2])
        for index, (x, y) in enumerate(points):
            label = labels[min(int(y), labels.shape[0] - 1), min(int(x), labels.shape[1] - 1)]
            if not label:
                continue
            patch = (labels == label).astype(np.uint8)
            contours, _ = cv2.findContours(patch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(patch, contours, -1, 1, -1)
            grid = np.full((256, 256), -8.0, np.float32)
            small = cv2.resize(patch.astype(np.float32), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            grid[: small.shape[0], : small.shape[1]] = (small - 0.5) * 16.0
            yield index, np.stack([grid] * 3), np.array([0.90, 0.95, 0.97], np.float32), scale
