"""Human ranges of motion for the full-body coordinates and violation flags.

Matching must never put the golfer where a human cannot go. ``HUMAN_RANGES_DEG``
lists conservative adult ranges (Kapandji, Rajagopal 2016 for the legs) in
the anthropometric document's sign conventions: elbow flexion negative,
right scapula elevation positive, wrist cock positive toward the elbow pit
(radial), wrist Y flexion/extension about the palm normal.
Coordinates that are Euler components of a ball joint (the shoulder gimbal)
have no anatomical range on their own and are absent. ``violations`` flags,
per coordinate, how far a trajectory leaves its range.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.shared.python.motion_matching.neck_rom import NECK_ROM
from src.shared.python.motion_matching.wrist_scapula_rom import WRIST_SCAPULA_ROM

Array = NDArray[np.float64]

LOWER_LIMB_RANGES_DEG: dict[str, tuple[float, float]] = {
    "hip_flexion": (-30.0, 120.0),
    "hip_adduction": (-50.0, 30.0),
    "hip_rotation": (-40.0, 40.0),
    "knee_angle": (-120.0, 10.0),
    "ankle_angle": (-40.0, 30.0),
    "subtalar_angle": (-20.0, 20.0),
    "mtp_angle": (-30.0, 30.0),
}
UPPER_RANGES_DEG: dict[str, tuple[float, float]] = {
    "SpineInputX": (-35.0, 35.0),
    "SpineInputY": (-45.0, 45.0),
    "TorsoInput": (-100.0, 100.0),
    **{name: (rom.lower_deg, rom.upper_deg) for name, rom in NECK_ROM.items()},
    **{
        name: (rom.lower_deg, rom.upper_deg)
        for name, rom in WRIST_SCAPULA_ROM.items()
        if "Scap" in name
    },
    "LEInput": (-150.0, 5.0),
    "REInput": (-150.0, 5.0),
    "LFInput": (-90.0, 90.0),
    "RFInput": (-90.0, 90.0),
    **{
        name: (rom.lower_deg, rom.upper_deg)
        for name, rom in WRIST_SCAPULA_ROM.items()
        if "WInput" in name
    },
}
#: Canonical #12683 snapshot: widening any bound is forbidden (exact, atol=0).
CANONICAL_LOWER_LIMB_RANGES_DEG: dict[str, tuple[float, float]] = dict(
    LOWER_LIMB_RANGES_DEG
)


class RomLimitWideningViolationError(ValueError):
    """A lower-limb ROM bound differs from the canonical #12683 snapshot."""


def _canonical_key(name: str) -> str:
    for suffix in ("_l", "_r"):
        if name.endswith(suffix) and name[:-2] in CANONICAL_LOWER_LIMB_RANGES_DEG:
            return name[:-2]
    return name


def assert_lower_limb_rom_not_widened(
    ranges_deg: Mapping[str, tuple[float, float]],
) -> None:
    """Raise if any known lower-limb bound differs from canonical (#12683).

    Suffixed keys (``hip_rotation_l``) resolve to their unsuffixed canonical
    entry. Unknown keys are ignored (callers may pass HUMAN_RANGES_DEG).
    """
    for name, bounds in ranges_deg.items():
        key = _canonical_key(name)
        if key not in CANONICAL_LOWER_LIMB_RANGES_DEG:
            continue
        lo, hi = float(bounds[0]), float(bounds[1])
        clo, chi = CANONICAL_LOWER_LIMB_RANGES_DEG[key]
        if lo != clo or hi != chi:
            raise RomLimitWideningViolationError(
                f"{name} ROM {(lo, hi)} differs from canonical #12683 bounds "
                f"{(clo, chi)}; widening lower-limb limits is forbidden"
            )


HUMAN_RANGES_DEG: dict[str, tuple[float, float]] = {
    **UPPER_RANGES_DEG,
    **{
        f"{joint}_{side}": bounds
        for joint, bounds in LOWER_LIMB_RANGES_DEG.items()
        for side in ("r", "l")
    },
}


@dataclass(frozen=True)
class Violation:
    coordinate: str
    max_excess_deg: float
    frames: int
    fraction: float


def violations(
    q: Array,
    coordinate_order: Sequence[str],
    ranges_deg: Mapping[str, tuple[float, float]] = HUMAN_RANGES_DEG,
    tolerance_deg: float = 0.5,
) -> dict[str, Violation]:
    """Coordinates that leave their range by more than ``tolerance_deg``.

    ``q`` is (frames, coordinates) in radians. Precondition: shapes agree.
    Postcondition: only coordinates with a range and at least one offending
    frame are returned, keyed by name.
    """
    values = np.asarray(q, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(coordinate_order):
        raise ValueError("q must be (frames, coordinates) matching the order")
    if tolerance_deg < 0:
        raise ValueError("Tolerance must be nonnegative")
    out: dict[str, Violation] = {}
    for index, name in enumerate(coordinate_order):
        if name not in ranges_deg:
            continue
        lo, hi = ranges_deg[name]
        # Continuous trajectories may carry whole turns (unwrapped Euler
        # angles); ranges are stated within a turn, so compare modulo 360.
        deg = (np.degrees(values[:, index]) + 180.0) % 360.0 - 180.0
        excess = np.maximum(lo - deg, deg - hi)
        bad = excess > tolerance_deg
        if bad.any():
            out[name] = Violation(
                name,
                float(excess.max()),
                int(bad.sum()),
                float(bad.mean()),
            )
    return out


def as_document(
    ranges_deg: Mapping[str, tuple[float, float]],
) -> dict[str, list[float]]:
    """JSON form of a range table."""
    return {name: [float(lo), float(hi)] for name, (lo, hi) in ranges_deg.items()}
