"""Check the size of each log against the other photos of the same stack.

The audit measures every log end on its own, and on a hard log it can lock onto a ring inside
the log or a neighbour's rim. The same log photographed three times came out up to 39% apart
in a few logs, although most agree within a few percent. Once the logs of two photos have been
matched one by one (``src/photo_match.py``), every matched log has a reading in each photo, and
those readings can be compared.

The rule is a vote, and it is deliberately modest:

* The photos are brought to one scale first (the median ratio of the sizes of their matched
  logs), so a photo taken from a little closer can be compared with one from further away.
* Readings of one log that lie within ``AGREE`` of each other agree. When most of the photos
  agree and one reading is ``FIX`` or more away from them, that reading is replaced by the size
  the others agree on (in that photo's own pixels, so the circle's centre does not move).
* When the photos do not agree with each other (no majority, or only two photos) nobody can say
  which reading is right, so the log is only flagged for a person to look at. Taking the middle
  reading would be wrong as often as right: a log read 20, 23 and 30 cm in three photos has
  one good reading, and it is the largest.

The pixels cannot settle a flagged log either: the outline finder prefers the ring inside a log,
and that ring is what gave the wrong reading in the first place.
"""

from __future__ import annotations

import statistics
from typing import Optional, Sequence

from pydantic import BaseModel, Field

Circle = tuple[float, float, float]  # x, y, diameter in pixels

AGREE = 0.05  # readings within this share of each other agree
FIX = 0.10  # a reading this far from the size the others agree on is replaced; a spread this wide is flagged
MIN_PAIRS_FOR_SCALE = 3  # matched logs needed to compare the scale of two photos


class SizeFix(BaseModel):
    """One log of one photo whose size was corrected, or whose photos disagree about its size."""

    index: int  # position in the photo's circle list
    x: float
    y: float
    diameter_px: float  # what this photo read
    fixed_px: Optional[float] = None  # the size the other photos agree on, in this photo's pixels; None when flagged
    readings_px: list[float] = Field(default_factory=list)  # every photo's reading, in this photo's pixels, in photo order


class PhotoSizes(BaseModel):
    """The size check of one photo."""

    compared: int = 0  # logs of this photo that were read in at least one other photo
    corrected: list[SizeFix] = Field(default_factory=list)
    disagree: list[SizeFix] = Field(default_factory=list)
    # Volume goes with the diameter squared: this photo's volume after the corrections, as a share of before.
    volume_ratio: float = 1.0


def _largest_agreeing_group(values: list[float]) -> list[int]:
    """Indexes of the largest group of readings within ``AGREE`` of each other; empty when two groups tie."""
    order = sorted(range(len(values)), key=values.__getitem__)
    best: list[list[int]] = []
    for start, first in enumerate(order):
        group = [i for i in order[start:] if values[i] <= values[first] * (1.0 + AGREE)]
        if not best or len(group) > len(best[0]):
            best = [group]
        elif len(group) == len(best[0]) and set(group) != set(best[0]):
            best.append(group)
    return best[0] if len(best) == 1 else []


def reconcile_sizes(
    photos: Sequence[Sequence[Circle]],
    pairs: Sequence[Optional[Sequence[tuple[int, int]]]],
) -> list[PhotoSizes]:
    """Check the size of every matched log against the same log in the other photos.

    Args:
        photos: The logs of each photo, in the order the photos were taken, as ``(x, y, diameter)``.
        pairs: ``pairs[k]`` matches ``photos[k]`` with ``photos[k + 1]``: ``(index in k, index in
            k + 1)`` of the same log. ``None`` when the two photos could not be matched
            reliably; the photos on either side are then checked separately.

    Returns:
        One ``PhotoSizes`` per photo, in the same order.
    """
    if len(pairs) != max(0, len(photos) - 1):
        raise ValueError("pairs needs one entry for each neighbouring two photos")

    count = len(photos)
    scale: list[float] = [1.0] * count
    group_of: list[int] = [0] * count
    for k in range(1, count):
        link = pairs[k - 1]
        if link is not None and len(link) >= MIN_PAIRS_FOR_SCALE:
            ratios = [photos[k][j][2] / photos[k - 1][i][2] for i, j in link if photos[k - 1][i][2] > 0]
            scale[k] = scale[k - 1] * statistics.median(ratios)
            group_of[k] = group_of[k - 1]
        else:
            group_of[k] = group_of[k - 1] + 1  # no usable link: a new, separate scale

    # Tracks: the same log through the photos, chained along the matched pairs.
    parent: dict[tuple[int, int], tuple[int, int]] = {}

    def find(node: tuple[int, int]) -> tuple[int, int]:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for k, link in enumerate(pairs):
        if link is None or group_of[k] != group_of[k + 1]:
            continue
        for i, j in link:
            if 0 <= i < len(photos[k]) and 0 <= j < len(photos[k + 1]):
                parent[find((k, i))] = find((k + 1, j))
    tracks: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for node in list(parent):
        tracks.setdefault(find(node), []).append(node)

    results = [PhotoSizes() for _ in range(count)]
    fixed: list[dict[int, float]] = [{} for _ in range(count)]
    for nodes in tracks.values():
        nodes.sort()
        if len({k for k, _ in nodes}) != len(nodes) or len(nodes) < 2:
            continue  # a photo twice in one track means a bad match; leave it alone
        normalised = [photos[k][i][2] / scale[k] for k, i in nodes]
        for k, _ in nodes:
            results[k].compared += 1

        def record(position: int) -> SizeFix:
            k, i = nodes[position]
            x, y, diameter = photos[k][i]
            return SizeFix(
                index=i, x=x, y=y, diameter_px=diameter,
                readings_px=[round(value * scale[k], 2) for value in normalised],
            )

        group = _largest_agreeing_group(normalised)
        if len(group) >= 2 and len(group) * 2 > len(nodes):
            centre = statistics.median(normalised[p] for p in group)
            for position, (k, i) in enumerate(nodes):
                if position in group or abs(normalised[position] / centre - 1.0) < FIX:
                    continue
                entry = record(position)
                entry.fixed_px = round(centre * scale[k], 2)
                results[k].corrected.append(entry)
                fixed[k][i] = entry.fixed_px
        elif max(normalised) / min(normalised) - 1.0 >= FIX:
            for position, (k, _) in enumerate(nodes):
                results[k].disagree.append(record(position))

    for k, result in enumerate(results):
        before = sum(c[2] ** 2 for c in photos[k])
        after = sum(fixed[k].get(i, c[2]) ** 2 for i, c in enumerate(photos[k]))
        result.volume_ratio = round(after / before, 6) if before > 0 else 1.0
        result.corrected.sort(key=lambda entry: entry.index)
        result.disagree.sort(key=lambda entry: entry.index)
    return results


def apply_size_fixes(circles: Sequence[Circle], corrected: Sequence[SizeFix]) -> list[Circle]:
    """The photo's circles with each corrected log's diameter replaced; centres do not move."""
    sizes = {entry.index: entry.fixed_px for entry in corrected if entry.fixed_px is not None}
    return [(x, y, sizes.get(i, d)) for i, (x, y, d) in enumerate(circles)]
