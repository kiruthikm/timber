"""The length of a log from a photo of the side of the stack.

A person taps both ends of one log; the size board held flat against that log gives the scale. The scale
holds only near the board. In simulated photos (3.8 m log, camera at 5 m) a camera turned by 10 degrees gave
30-50 cm of error with the board at one end of the log, and under 6 cm with it at the middle. So a board away
from the middle, or turned away, is refused, and every length comes with a margin.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
from pydantic import BaseModel

from src.loads import BoardSpot, SidePhoto
from src.reference_board import detect_markers

MIN_SIDE_RATIO = 0.9  # shorter / longer side of a square; below it the board is turned by 25 degrees or more
MAX_OFF_MIDDLE = 0.12  # board to the middle of the log, as a share of the log
MAX_ASIDE = 0.25  # board to the line between the two ends, as a share of the log
MIN_LENGTH_M, MAX_LENGTH_M = 0.3, 30.0
NO_BOARD = "No size board was found in this photo. Take it again with the board flat against the log, or type the length."

Point = tuple[float, float]


class LengthReading(BaseModel):
    """What two tapped ends give; ``problem`` says why they give nothing."""

    length_m: Optional[float] = None
    margin_cm: Optional[int] = None
    usual_m: Optional[float] = None  # a usual length that lies within the margin
    problem: Optional[str] = None


def find_board(image_bgr: np.ndarray, dictionary: str, ids: Optional[Sequence[int]]) -> list[BoardSpot]:
    """The squares of the size board in a side photo."""
    spots = []
    for marker in detect_markers(image_bgr, dictionary, ids):
        corners = marker.corners
        sides = [math.dist(corners[i], corners[(i + 1) % 4]) for i in range(4)]
        across, down = sides[0] + sides[2], sides[1] + sides[3]
        spots.append(BoardSpot(x=marker.center_xy[0], y=marker.center_xy[1], side_px=marker.side_px,
                               ratio=min(across, down) / max(across, down)))
    return spots


def read_length(photo: SidePhoto, ends: tuple[Point, Point], marker_cm: Optional[float], usual: Sequence[float] = ()) -> LengthReading:
    """The length between two tapped points of a side photo."""
    if not photo.board or marker_cm is None:
        return LengthReading(problem=NO_BOARD)
    (ax, ay), (bx, by) = ends
    if not all(0 <= x <= photo.width and 0 <= y <= photo.height for x, y in ends):
        return LengthReading(problem="Tap both ends inside the photo.")
    pixels = math.dist(*ends)
    side = sum(spot.side_px for spot in photo.board) / len(photo.board)
    if pixels < 2 * side:
        return LengthReading(problem="The two points are too close together. Tap both ends of one log.")
    if min(spot.ratio for spot in photo.board) < MIN_SIDE_RATIO:
        return LengthReading(problem="The size board is turned away from the camera. Stand square to the side of the stack and take the photo again.")
    dx = sum(spot.x for spot in photo.board) / len(photo.board) - (ax + bx) / 2
    dy = sum(spot.y for spot in photo.board) / len(photo.board) - (ay + by) / 2
    along = abs(dx * (bx - ax) + dy * (by - ay)) / pixels**2
    aside = abs(dx * (by - ay) - dy * (bx - ax)) / pixels**2
    if along > MAX_OFF_MIDDLE:
        return LengthReading(problem="The size board is not at the middle of this log, so the length would be wrong. Tap a log with the board at its middle, or take the photo again.")
    if aside > MAX_ASIDE:
        return LengthReading(problem="The size board is too far from this log. Tap the log it is held against.")
    # Averaging 1 / side is the scale of each square on its own, then the mean.
    metres = pixels * marker_cm * sum(1 / spot.side_px for spot in photo.board) / len(photo.board) / 100
    length = round(metres, 2)
    if not MIN_LENGTH_M <= length <= MAX_LENGTH_M:
        return LengthReading(problem=f"That gives {length:.2f} m, which cannot be a log. Check the two ends.")
    # A pixel on the board, the taps and a camera turned by up to 20 degrees; from the same simulation.
    margin = metres * (0.01 + 1 / side + 0.5 * along)
    near = min((u for u in usual if abs(u - metres) <= margin), key=lambda u: abs(u - metres), default=None)
    return LengthReading(length_m=length, margin_cm=max(1, math.ceil(margin * 100)), usual_m=near)
