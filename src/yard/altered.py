"""Real log ends made harder on purpose: smaller, slanted, dirty, dark, half hidden.

This shows where recognition gives way, one thing at a time. It is no field test: mud drawn by a computer is not mud,
and nothing here copies wood that dried for a week.
"""

from __future__ import annotations

import math
from typing import Callable, NamedTuple

import cv2
import numpy as np

from src.yard.closeup import Closeup, closeup, disc


class Face(NamedTuple):
    """A piece of a photo with one cut face in it."""

    image: np.ndarray
    x: float
    y: float
    d: float

    def closeup(self) -> Closeup:
        return closeup(self.image, disc(self.x, self.y, self.d))


Alteration = Callable[[Face, np.random.Generator], Face]


def cut_out(image: np.ndarray, x: float, y: float, d: float, margin: float = 0.8) -> Face:
    """The face with some of what is round it. What lies outside the photo is filled from its edge."""
    side = int(2 * margin * d)
    left, top = int(x - margin * d), int(y - margin * d)
    pad = side
    height, width = image.shape[:2]
    x0, y0, x1, y1 = max(0, left), max(0, top), min(width, left + side), min(height, top + side)
    part = cv2.copyMakeBorder(image[y0:y1, x0:x1], min(pad, y0 - top), min(pad, top + side - y1), min(pad, x0 - left), min(pad, left + side - x1), cv2.BORDER_REPLICATE)
    return Face(part, x - left, y - top, d)


def _distance_along(face: Face, rng: np.random.Generator) -> np.ndarray:
    """For every pixel, how far it lies from the middle of the face in some direction."""
    angle = rng.uniform(0, 2 * math.pi)
    y, x = np.mgrid[: face.image.shape[0], : face.image.shape[1]]
    return (x - face.x) * math.cos(angle) + (y - face.y) * math.sin(angle)


def smaller(width_px: int) -> Alteration:
    def change(face: Face, _: np.random.Generator) -> Face:
        k = min(1.0, width_px / face.d)
        return Face(cv2.resize(face.image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), face.x * k, face.y * k, face.d * k)

    return change


def turned(degrees: float) -> Alteration:
    def change(face: Face, _: np.random.Generator) -> Face:
        h, w = face.image.shape[:2]
        return face._replace(image=cv2.warpAffine(face.image, cv2.getRotationMatrix2D((face.x, face.y), degrees, 1.0), (w, h), borderMode=cv2.BORDER_REPLICATE))

    return change


def slanted(degrees: float) -> Alteration:
    """As seen from the side."""

    def change(face: Face, _: np.random.Generator) -> Face:
        h, a = face.image.shape[0], math.radians(degrees)
        away = 4.0 * h
        corners = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]) * h
        seen = [(away * x * math.cos(a) / (away + x * math.sin(a)) + h / 2, away * y / (away + x * math.sin(a)) + h / 2) for x, y in corners]
        warp = cv2.getPerspectiveTransform(np.float32(corners + h / 2), np.float32(seen))
        x, y = cv2.perspectiveTransform(np.float32([[[face.x, face.y]]]), warp)[0, 0]
        return Face(cv2.warpPerspective(face.image, warp, (h, h)), float(x), float(y), face.d * math.sqrt(math.cos(a)))

    return change


def hidden(share: float) -> Alteration:
    """Something stands in front of this share of the width."""

    def change(face: Face, rng: np.random.Generator) -> Face:
        image = face.image.copy()
        image[_distance_along(face, rng) > face.d * (0.5 - share)] = (40, 45, 50)
        return face._replace(image=image)

    return change


def light(gamma: float, gain: float) -> Alteration:
    def change(face: Face, _: np.random.Generator) -> Face:
        return face._replace(image=np.clip(255.0 * (face.image / 255.0) ** gamma * gain, 0, 255).astype(np.uint8))

    return change


def hard_sun(face: Face, rng: np.random.Generator) -> Face:
    """One half in shadow, the other in full sun."""
    shaded = _distance_along(face, rng) > 0
    image = face.image.astype(np.float32)
    image[shaded] *= 0.4
    image[~shaded] *= 1.5
    return face._replace(image=np.clip(image, 0, 255).astype(np.uint8))


def blurred(share: float) -> Alteration:
    """Out of focus by this share of the face's width."""
    return lambda face, _: face._replace(image=cv2.GaussianBlur(face.image, (0, 0), share * face.d))


def muddy(share: float) -> Alteration:
    """Mud over this share of the picture, in patches."""

    def change(face: Face, rng: np.random.Generator) -> Face:
        height, width = face.image.shape[:2]
        patches = cv2.resize(rng.random((9, 9)).astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)
        covered, image = patches > np.quantile(patches, 1.0 - share), face.image.copy()
        image[covered] = (0.25 * image[covered] + 0.75 * np.array([60, 85, 110])).astype(np.uint8)
        return face._replace(image=image)

    return change


def poor_outline(face: Face, _: np.random.Generator) -> Face:
    """The ring sits a tenth to the side and is 15% too large."""
    return Face(face.image, face.x + 0.1 * face.d, face.y, 1.15 * face.d)


def together(*changes: Alteration) -> Alteration:
    def change(face: Face, rng: np.random.Generator) -> Face:
        for one in changes:
            face = one(face, rng)
        return face

    return change


ALTERATIONS: dict[str, Alteration] = {
    "turned upside down": turned(180),
    "120 px wide": smaller(120),
    "90 px wide": smaller(90),
    "70 px wide": smaller(70),
    "seen 25 degrees from the side": slanted(25),
    "seen 40 degrees from the side": slanted(40),
    "half hidden": hidden(0.5),
    "70% hidden": hidden(0.7),
    "dark": light(1.6, 0.6),
    "bright": light(0.6, 1.3),
    "half in hard shadow": hard_sun,
    "blurred by 1% of its width": blurred(0.01),
    "blurred by 2% of its width": blurred(0.02),
    "30% under mud": muddy(0.3),
    "60% under mud": muddy(0.6),
    "outline 10% off and 15% too large": poor_outline,
    "120 px, 25 degrees, turned, hard shadow, 30% mud": together(muddy(0.3), hard_sun, slanted(25), turned(70), smaller(120)),
}
