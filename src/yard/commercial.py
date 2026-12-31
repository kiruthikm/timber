"""What a log is paid by: which of its measured diameters counts, and the CFT that gives.

The measurements themselves are kept as they were taken; this module only chooses and rounds. Every way of
working out a volume has a name with a version. A saved log keeps that name, so its CFT can be worked out
again years later. Never change a formula that is in ``FORMULAS``: add a new one beside it.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Literal, Mapping, Optional

from pydantic import BaseModel

from src.export_xlsx import CFT_PER_CBM, ICBM_DIVISOR, JAS_DIVISOR, round_girth_cm

End = Literal["A", "B"]
Basis = Literal["area", "tape", "narrowest"]
BASIS_NAMES: dict[str, str] = {
    "area": "circle with the same area as the cut face",
    "tape": "girth as a tape reads it, divided by pi",
    "narrowest": "narrowest width of the cut face",
}


class EndSize(BaseModel):
    """The diameters of one cut face, in centimetres, as measured. Nothing is rounded."""

    area_cm: float  # diameter of the circle with the same area
    tape_cm: float  # girth of a tape pulled tight round it, divided by pi
    narrowest_cm: float  # minimum Feret diameter
    widest_cm: float  # maximum Feret diameter
    face_cm2: Optional[float] = None

    @classmethod
    def round(cls, diameter_cm: float) -> "EndSize":
        """A face known by a single diameter, for example from a tape."""
        return cls(area_cm=diameter_cm, tape_cm=diameter_cm, narrowest_cm=diameter_cm, widest_cm=diameter_cm)

    def diameter(self, basis: Basis) -> float:
        return {"area": self.area_cm, "tape": self.tape_cm, "narrowest": self.narrowest_cm}[basis]


class Rule(BaseModel):
    """The commercial rule, from the settings, as it was when a log was registered."""

    basis: Basis = "area"
    end: Literal["lower", "average"] = "lower"
    confirmed: bool = False  # False: the business has not confirmed this rule yet

    def words(self) -> str:
        which = "the lower of the two ends" if self.end == "lower" else "the average of the two ends"
        return f"{BASIS_NAMES[self.basis].capitalize()}, {which}"


class Chosen(BaseModel):
    """The diameter a log is paid by, and the end it came from (None when both were averaged)."""

    diameter_cm: float
    end: Optional[End] = None


def choose_diameter(ends: Mapping[str, EndSize], rule: Rule) -> Optional[Chosen]:
    """Apply the rule to the accepted ends. None until both ends are there: one end alone proves nothing."""
    if "A" not in ends or "B" not in ends:
        return None
    a, b = ends["A"].diameter(rule.basis), ends["B"].diameter(rule.basis)
    if rule.end == "average":
        return Chosen(diameter_cm=(a + b) / 2.0)
    return Chosen(diameter_cm=min(a, b), end="A" if a <= b else "B")


@dataclass(frozen=True)
class Volume:
    """The figures of one log on a tally sheet. Only the girth is rounded, as on the team's own sheet."""

    girth_cm: int
    icbm: float
    jas_cbm: float
    cft: float


def _hoppus_whole_girth(diameter_cm: float, length_m: float, factor: float) -> Volume:
    """Quarter girth, from the girth in whole centimetres: girth² x length / 160000, x 35.315.

    Checked on 29 December 2026 against two of the team's own Excel tallies (260 logs): the same formulas
    and the same totals.
    """
    girth = round_girth_cm(diameter_cm)
    icbm = girth * girth * length_m / ICBM_DIVISOR * factor
    return Volume(girth, icbm, icbm / JAS_DIVISOR, icbm * CFT_PER_CBM)


HOPPUS = "hoppus-whole-girth/1"
FORMULAS: dict[str, Callable[[float, float, float], Volume]] = {HOPPUS: _hoppus_whole_girth}


def volume(diameter_cm: float, length_m: float, factor: float = 1.0, formula: str = HOPPUS) -> Volume:
    """The commercial figures of a log by a named formula."""
    if formula not in FORMULAS:
        raise ValueError(f"Unknown volume formula {formula!r}.")
    for name, value in (("diameter", diameter_cm), ("length", length_m), ("factor", factor)):
        if not (math.isfinite(value) and value > 0.0):
            raise ValueError(f"The {name} must be a positive number, not {value}.")
    return FORMULAS[formula](diameter_cm, length_m, factor)
