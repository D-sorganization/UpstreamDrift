"""Wrist and scapula ranges of the matcher, re-exported by ``range_of_motion``.

Scapula rows are cited literature ranges (#14795: Kapandji 2008, Ludewig 2009).
Wrist rows hold no numbers: they are the audit's own limits
(``anatomical_angles.wrist_rom.HARD_LIMITS_DEG``, an engineering default)
carried into the model's wrist coordinates, so the matcher cannot accept a bend
the audit rejects on an axis (#18297). The box is not the coupled envelope:
score frames with ``wrist_rom.evaluate_rom`` and report what it flags.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.shared.python.anatomical_angles.wrist_rom import (
    LIMIT_SOURCE,
    matcher_box_deg,
)
from src.shared.python.contracts import require

_K2 = "Kapandji (2008) Physiology of the Joints, Vol. 2: Lower Limb & Shoulder"
_LU = "Ludewig et al. (2009) J Orthop Sports Phys Ther 39(2):90-104"


@dataclass(frozen=True)
class WristScapulaRom:
    """Sourced range of motion for a wrist or scapula coordinate.

    ``capture_observed`` is the extreme reached by earlier capture fits. It is
    a record, not evidence for the range, and may lie outside it.
    """

    coordinate: str
    motion: str
    lower_deg: float
    upper_deg: float
    sources: tuple[str, ...]
    capture_observed: tuple[float, float] | None = None
    margin_deg: float | None = None
    verified_from_primary: bool = False

    @property
    def capture_excess_deg(self) -> tuple[float, float]:
        """Degrees by which ``capture_observed`` passes the lower, upper bound."""
        if self.capture_observed is None:
            return 0.0, 0.0
        low, high = self.capture_observed
        return max(0.0, self.lower_deg - low), max(0.0, high - self.upper_deg)


_D, _FE, _DE = "radial/ulnar deviation", "flexion/extension", "depression/elevation"
_BOX = matcher_box_deg()
_SRC = (LIMIT_SOURCE,)
# The observed wrist extremes predate the #18390 anatomical zero.
_RAW = (
    ("LWInputX", _D, *_BOX.deviation, _SRC, (-49.4, 40.1), None),
    ("RWInputX", _D, *_BOX.deviation, _SRC, (-53.4, 12.8), None),
    ("LWInputY", _FE, *_BOX.flexion_extension, _SRC, (-49.4, 49.3), None),
    ("RWInputY", _FE, *_BOX.flexion_extension, _SRC, (-74.4, 49.3), None),
    ("LScapInputX", _DE, -20.0, 35.0, (_K2, _LU), None, 5.0),
    ("RScapInputX", _DE, -35.0, 20.0, (_K2, _LU), (-21.7, 12.5), 13.3),
    ("LScapInputY", "protraction/retraction", -45.0, 45.0, (_K2, _LU), None, 5.0),
    ("RScapInputY", "retraction/protraction", -45.0, 45.0, (_K2, _LU), None, 5.0),
)

WRIST_SCAPULA_ROM: dict[str, WristScapulaRom] = {
    r[0]: WristScapulaRom(*r) for r in _RAW
}


def wrist_scapula_range_rad(coordinate: str) -> tuple[float, float]:
    """Lower and upper bound of a wrist or scapula coordinate in radians."""
    require(
        coordinate in WRIST_SCAPULA_ROM,
        f"not a wrist or scapula coordinate: {coordinate}",
    )
    rom = WRIST_SCAPULA_ROM[coordinate]
    return math.radians(rom.lower_deg), math.radians(rom.upper_deg)
