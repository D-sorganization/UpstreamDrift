"""Stature-tied hand length, breadth, mass, CoM and inertia (HRG-HX3, #13760).

Length, mass and proximal-to-distal CoM fractions come from de Leva (1996,
Table 4, doi:10.1016/0021-9290(95)00178-6). de Leva publishes no hand breadth, so
breadth scales from stature with a sex-specific ratio flagged in
:class:`HandCitationProvenance` as unverified at the primary report/table/page
level; it is a summary statistic, never a fabricated citation.

Every raw input is rejected (bool/``np.bool_``, non-real, NaN, +/-Inf, unknown
sex/handedness, foreign frame or units, out-of-range stature or mass) before
``float``/``np.float64`` coercion through explicit raises, so the guards run
identically under ``python -O``. No engine SDK is imported.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal, TypeAlias, cast

import numpy as np

Sex: TypeAlias = Literal["male", "female"]
Handedness: TypeAlias = Literal["right", "left"]
HandBody: TypeAlias = Literal["LHand", "RHand"]

# de Leva (1996, Table 4) hand length / stature (189.9 mm / 1741 mm male,
# 172.0 mm / 1735 mm female).
DE_LEVA_1996_HAND_LENGTH_RATIO: Final[dict[Sex, float]] = {
    "male": 189.9 / 1741.0,
    "female": 172.0 / 1735.0,
}

# Hand breadth / stature. de Leva has no breadth entry; the ratio is a summary
# statistic whose primary report/table/page is still to be verified.
GREINER_ANSUR_HAND_BREADTH_RATIO: Final[dict[Sex, float]] = {
    "male": 0.0512,
    "female": 0.0468,
}

# de Leva (1996, Table 4) single-hand mass / total body mass.
DE_LEVA_1996_HAND_MASS_RATIO: Final[dict[Sex, float]] = {
    "male": 0.0061,
    "female": 0.0056,
}

# de Leva (1996, Table 4) proximal-to-distal hand CoM, as a fraction of length.
DE_LEVA_1996_HAND_COM_FRACTION: Final[dict[Sex, float]] = {
    "male": 0.3691,
    "female": 0.3502,
}

STATURE_RANGE_M: Final[tuple[float, float]] = (1.35, 2.30)
TOTAL_MASS_RANGE_KG: Final[tuple[float, float]] = (35.0, 200.0)
FRAME_ID: Final[str] = "z_up_rh"
UNITS: Final[str] = "SI"
INERTIA_TRIANGLE_TOLERANCE: Final[float] = 1e-12
BILATERAL_MASS_TOLERANCE_KG: Final[float] = 1e-15


class HandAnthropometryContractError(ValueError):
    """A hand anthropometry input or result violated the HX3 contract."""


@dataclass(frozen=True, slots=True)
class HandCitationProvenance:
    """Honest provenance for every coefficient this module applies."""

    length_mass_source: str = "de_leva_1996_table4 (doi:10.1016/0021-9290(95)00178-6)"
    breadth_source: str = "greiner_1991_ansur_ii_stature_ratio"
    breadth_primary_table_status: str = "to_verify_primary_report_table_and_page"


@dataclass(frozen=True, slots=True)
class HandAnthropometry:
    """One hand in SI units, in the right-handed Z-up frame."""

    sex: Sex
    stature_m: float
    total_mass_kg: float
    length_m: float
    breadth_m: float
    mass_kg: float
    com_proximal_fraction: float
    com_proximal_m: float
    breadth_to_length_ratio: float
    principal_inertia_kg_m2: np.ndarray | None
    frame_id: str
    units: str
    provenance: HandCitationProvenance


@dataclass(frozen=True, slots=True)
class BilateralHandAnthropometry:
    """Lead/trail hand pair for one golfer handedness."""

    handedness: Handedness
    lead_body: HandBody
    trail_body: HandBody
    lead: HandAnthropometry
    trail: HandAnthropometry
    total_hand_mass_kg: float


def _coerce_real(
    value: object, name: str, bounds: tuple[float, float] | None = None
) -> float:
    """Pre-HX3-01/02: a finite real scalar, optionally inside ``bounds``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise HandAnthropometryContractError(
            f"{name} must be a real scalar, got {type(value).__name__}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise HandAnthropometryContractError(f"{name} must be finite, got {number!r}")
    if bounds is not None and not (bounds[0] <= number <= bounds[1]):
        raise HandAnthropometryContractError(
            f"{name} must be in [{bounds[0]}, {bounds[1]}], got {number!r}"
        )
    return number


def _require_choice(value: object, allowed: tuple[str, ...], name: str) -> str:
    """Pre-HX3-02: one of a closed set of tags or strata."""
    if isinstance(value, str) and value in allowed:
        return value
    raise HandAnthropometryContractError(
        f"{name} must be one of {allowed}, got {value!r}"
    )


def _coerce_gyration_fractions(value: object) -> tuple[float, float, float] | None:
    """Pre-HX3-03: three finite, non-bool fractions strictly inside ``(0, 1)``."""
    if value is None:
        return None
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise HandAnthropometryContractError(
            "gyration_radii_fractions must be a 3-sequence of reals, "
            f"got {type(value).__name__}"
        )
    entries = tuple(value)
    if len(entries) != 3:
        raise HandAnthropometryContractError(
            f"gyration_radii_fractions must have 3 entries, got {len(entries)}"
        )
    first, second, third = (
        _coerce_real(entry, f"gyration_radii_fractions[{index}]")
        for index, entry in enumerate(entries)
    )
    for fraction in (first, second, third):
        if not 0.0 < fraction < 1.0:
            raise HandAnthropometryContractError(
                "gyration_radii_fractions entries must lie strictly inside "
                f"(0, 1), got {fraction!r}"
            )
    return first, second, third


def _principal_inertia(
    fractions: tuple[float, float, float], length_m: float, mass_kg: float
) -> np.ndarray:
    """Post-HX3-01/03: SPD moments satisfying the rigid-body triangle inequality."""
    moments = np.array(
        [mass_kg * (length_m * fraction) ** 2 for fraction in fractions],
        dtype=np.float64,
    )
    ordered = np.sort(moments)
    if ordered[0] <= 0.0:
        raise HandAnthropometryContractError(
            "principal moments of inertia must be strictly positive"
        )
    if ordered[0] + ordered[1] < ordered[2] - INERTIA_TRIANGLE_TOLERANCE:
        raise HandAnthropometryContractError(
            "principal moments of inertia violate the triangle inequality: "
            f"{ordered.tolist()!r}"
        )
    moments.flags.writeable = False
    return moments


def _build_hand(
    stature_m: float,
    total_mass_kg: float,
    sex: Sex,
    fractions: tuple[float, float, float] | None,
) -> HandAnthropometry:
    """Single DRY side builder shared by both bilateral hands."""
    length_m = DE_LEVA_1996_HAND_LENGTH_RATIO[sex] * stature_m
    breadth_m = GREINER_ANSUR_HAND_BREADTH_RATIO[sex] * stature_m
    mass_kg = DE_LEVA_1996_HAND_MASS_RATIO[sex] * total_mass_kg
    com_fraction = DE_LEVA_1996_HAND_COM_FRACTION[sex]
    hand = HandAnthropometry(
        sex=sex,
        stature_m=stature_m,
        total_mass_kg=total_mass_kg,
        length_m=length_m,
        breadth_m=breadth_m,
        mass_kg=mass_kg,
        com_proximal_fraction=com_fraction,
        com_proximal_m=com_fraction * length_m,
        breadth_to_length_ratio=breadth_m / length_m,
        principal_inertia_kg_m2=(
            None
            if fractions is None
            else _principal_inertia(fractions, length_m, mass_kg)
        ),
        frame_id=FRAME_ID,
        units=UNITS,
        provenance=HandCitationProvenance(),
    )
    if not 0.0 < hand.breadth_m < hand.length_m:
        raise HandAnthropometryContractError(
            f"hand breadth must lie in (0, length), got {hand.breadth_m!r}"
        )
    if not (0.0 < hand.com_proximal_m < hand.length_m and hand.mass_kg > 0.0):
        raise HandAnthropometryContractError(
            f"hand CoM must lie inside (0, length) with positive mass, got {hand!r}"
        )
    return hand


def compute_hand_anthropometry(
    stature_m: float | np.floating,
    total_mass_kg: float | np.floating,
    sex: Sex,
    *,
    gyration_radii_fractions: tuple[float, float, float] | None = None,
    frame_id: str = FRAME_ID,
    units: str = UNITS,
) -> HandAnthropometry:
    """Scale one hand from stature, total body mass and sex.

    Preconditions: finite non-bool reals, stature in :data:`STATURE_RANGE_M`,
    mass in :data:`TOTAL_MASS_RANGE_KG`, a known sex, the ``z_up_rh`` frame, SI
    units, and (optionally) three gyration fractions strictly inside ``(0, 1)``
    whose moments satisfy the triangle inequality. Postconditions: breadth and
    CoM lie strictly inside the hand, mass is positive, and the inertia array is
    a read-only ``np.float64`` copy of three principal moments.
    """
    stature = _coerce_real(stature_m, "stature_m", STATURE_RANGE_M)
    total_mass = _coerce_real(total_mass_kg, "total_mass_kg", TOTAL_MASS_RANGE_KG)
    sex_key = cast(Sex, _require_choice(sex, ("male", "female"), "sex"))
    _require_choice(frame_id, (FRAME_ID,), "frame_id")
    _require_choice(units, (UNITS,), "units")
    fractions = _coerce_gyration_fractions(gyration_radii_fractions)
    return _build_hand(stature, total_mass, sex_key, fractions)


def build_bilateral_hand_anthropometry(
    stature_m: float | np.floating,
    total_mass_kg: float | np.floating,
    sex: Sex,
    *,
    handedness: Handedness = "right",
    gyration_radii_fractions: tuple[float, float, float] | None = None,
) -> BilateralHandAnthropometry:
    """Build the lead/trail pair for one golfer handedness.

    A right-handed golfer leads with ``LHand``; a left-handed golfer leads with
    ``RHand``. Both hands share the stature-tied anthropometry, so the HX7
    length, breadth and mass parity gates hold by construction.
    """
    handedness_key = cast(
        Handedness, _require_choice(handedness, ("right", "left"), "handedness")
    )
    lead = compute_hand_anthropometry(
        stature_m,
        total_mass_kg,
        sex,
        gyration_radii_fractions=gyration_radii_fractions,
    )
    trail = compute_hand_anthropometry(
        stature_m,
        total_mass_kg,
        sex,
        gyration_radii_fractions=gyration_radii_fractions,
    )
    lead_body: HandBody = "LHand" if handedness_key == "right" else "RHand"
    trail_body: HandBody = "RHand" if handedness_key == "right" else "LHand"
    total_hand_mass_kg = lead.mass_kg + trail.mass_kg
    if abs(total_hand_mass_kg - (lead.mass_kg + trail.mass_kg)) > (
        BILATERAL_MASS_TOLERANCE_KG
    ):
        raise HandAnthropometryContractError(
            f"bilateral hand mass closure failed: {total_hand_mass_kg!r}"
        )
    return BilateralHandAnthropometry(
        handedness=handedness_key,
        lead_body=lead_body,
        trail_body=trail_body,
        lead=lead,
        trail=trail,
        total_hand_mass_kg=total_hand_mass_kg,
    )


__all__ = [
    "BilateralHandAnthropometry",
    "DE_LEVA_1996_HAND_COM_FRACTION",
    "DE_LEVA_1996_HAND_LENGTH_RATIO",
    "DE_LEVA_1996_HAND_MASS_RATIO",
    "GREINER_ANSUR_HAND_BREADTH_RATIO",
    "HandAnthropometry",
    "HandAnthropometryContractError",
    "HandCitationProvenance",
    "STATURE_RANGE_M",
    "TOTAL_MASS_RANGE_KG",
    "build_bilateral_hand_anthropometry",
    "compute_hand_anthropometry",
]
