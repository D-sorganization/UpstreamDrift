"""Rigid-vs-flexible comparison and disclosure envelope gate (#15684 Slice 5).

F2: :func:`compare_chain_vs_rigid_delivery` compares the canonical Stiff chain
shaft delivery against an explicit ``ballpark_rigid`` fallback and returns the
signed SI deltas ``chain - rigid`` in the ``z_up_rh`` frame. The rigid side must
be logged with a reason, and every comparison emits one WARNING, so a rigid
fallback is never silent.

F5: :func:`verify_flex_sweep_disclosure_envelope` passes an open-loop flex sweep
only when the prescribed grip track is replayed exactly (``0.0`` m grip
deviation), the EI profile is the ``default_not_measured`` default, and all
three modeling-limit disclosures are present with non-blank text.

Checks raise ``ValueError`` directly instead of using ``contracts.require``,
because that helper is disabled under ``python -O`` and these gates must not be.
Headless: no Qt, no printing.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import logging
import math

import numpy as np

from src.shared.python.club_fitting.flex_sweep import EI_PROVENANCE_DEFAULT

LOGGER_NAME = "upstream_drift.same_input.shaft_comparison_gate"
LOGGER = logging.getLogger(LOGGER_NAME)

CANONICAL_FRAME = "z_up_rh"
CHAIN_MODE = "chain"
RIGID_MODE = "ballpark_rigid"
CANONICAL_FLEX = "Stiff"
REQUIRED_DISCLOSURE_FLAGS: frozenset[str] = frozenset(
    {
        "prescribed_hands_no_adaptation",
        "rigid_fit_absorbed_bend",
        "default_not_measured_ei",
    }
)

# (field, unit, bound) per delivery metric; bound is "positive", "non_negative"
# or "" (finite only). Order fixes the order of the comparison deltas.
_METRIC_SPECS: tuple[tuple[str, str, str], ...] = (
    ("head_speed_mps", "m/s", "positive"),
    ("dynamic_loft_rad", "rad", ""),
    ("launch_rad", "rad", ""),
    ("spin_rpm", "rpm", "non_negative"),
    ("carry_m", "m", "non_negative"),
    ("tracking_rmse_m", "m", "non_negative"),
)


@dataclass(frozen=True)
class DeliveryMetrics:
    """Delivery and ball-launch metrics for one shaft model (SI, ``z_up_rh``)."""

    head_speed_mps: np.float64
    dynamic_loft_rad: np.float64
    launch_rad: np.float64
    spin_rpm: np.float64
    carry_m: np.float64
    tracking_rmse_m: np.float64
    shaft_mode: str
    flex_rating: str
    ei_profile_provenance: str
    fallback_logged: bool
    fallback_reason: str
    coordinate_frame: str = CANONICAL_FRAME


@dataclass(frozen=True)
class ChainVsRigidComparisonReport:
    """Signed deltas ``chain - rigid`` with the rigid fallback provenance."""

    club_id: str
    coordinate_frame: str
    delta_head_speed_mps: np.float64
    delta_dynamic_loft_rad: np.float64
    delta_launch_rad: np.float64
    delta_spin_rpm: np.float64
    delta_carry_m: np.float64
    delta_tracking_rmse_m: np.float64
    rigid_fallback_logged: bool
    rigid_fallback_reason: str


@dataclass(frozen=True)
class SweepDisclosureEnvelope:
    """What an open-loop flex sweep declares about its modeling limits."""

    club_id: str
    ei_profile_provenance: str
    max_grip_deviation_m: np.float64
    disclosure_flags: frozenset[str]
    disclosure_texts: Mapping[str, str]
    point_count: int
    coordinate_frame: str = CANONICAL_FRAME


@dataclass(frozen=True)
class DisclosureGateVerdict:
    """A passed F5 gate: the verified flags and the exact zero grip deviation."""

    club_id: str
    passed: bool
    verified_flags: frozenset[str]
    max_grip_deviation_m: np.float64
    ei_profile_provenance: str
    point_count: int
    coordinate_frame: str


def _check(condition: bool, message: str) -> None:
    """Raise ``ValueError(message)`` unless *condition*; active under ``-O``."""
    if not condition:
        raise ValueError(message)


def _finite_f64(value: object, name: str, unit: str, bound: str = "") -> np.float64:
    """Validate a real scalar before coercion and return it as ``np.float64``.

    Rejects bool, None and non-numeric types before coercion, then NaN/Inf, then
    the *bound* (``"positive"``, ``"non_negative"`` or ``""``).
    """
    _check(
        not isinstance(value, bool)
        and isinstance(value, (int, float, np.integer, np.floating)),
        f"{name} ({unit}) must be a real numeric scalar, got {type(value).__name__}",
    )
    coerced = np.float64(value)  # type: ignore[arg-type]
    _check(math.isfinite(coerced), f"{name} ({unit}) must be finite, got {coerced}")
    if bound == "positive":
        _check(
            bool(coerced > 0.0), f"{name} ({unit}) must be > 0.0 {unit}, got {coerced}"
        )
    elif bound == "non_negative":
        _check(
            bool(coerced >= 0.0),
            f"{name} ({unit}) must be >= 0.0 {unit}, got {coerced}",
        )
    return coerced


def _club_id(club_id: object) -> str:
    _check(
        isinstance(club_id, str) and bool(club_id.strip()),
        "club_id must be a non-empty str",
    )
    return str(club_id).strip()


def _frame(frame: str) -> None:
    _check(
        frame == CANONICAL_FRAME,
        f"coordinate_frame must be '{CANONICAL_FRAME}', got '{frame}'",
    )


def _ei_default(provenance: str) -> None:
    _check(
        provenance == EI_PROVENANCE_DEFAULT,
        f"ei_profile_provenance must be '{EI_PROVENANCE_DEFAULT}', got '{provenance}'",
    )


def _check_provenance(m: DeliveryMetrics, mode: str) -> None:
    """Shaft-mode, flex and fallback provenance of one side of the comparison."""
    _check(m.shaft_mode == mode, f"shaft_mode must be '{mode}', got '{m.shaft_mode}'")
    _check(isinstance(m.fallback_logged, bool), "fallback_logged must be a bool")
    if mode == CHAIN_MODE:
        _check(
            m.flex_rating == CANONICAL_FLEX,
            f"canonical chain flex_rating must be '{CANONICAL_FLEX}', "
            f"got '{m.flex_rating}'",
        )
        _check(
            m.fallback_logged is False,
            "canonical chain delivery must have fallback_logged=False",
        )
        return
    _check(
        m.fallback_logged is True,
        f"{RIGID_MODE} fallback must be logged (fallback_logged=True)",
    )
    _check(
        isinstance(m.fallback_reason, str) and bool(m.fallback_reason.strip()),
        f"{RIGID_MODE} fallback requires a non-blank fallback_reason",
    )


def _validated_metrics(m: DeliveryMetrics, mode: str) -> tuple[np.float64, ...]:
    """Validate one side and return its metrics in ``_METRIC_SPECS`` order."""
    _frame(m.coordinate_frame)
    _ei_default(m.ei_profile_provenance)
    _check_provenance(m, mode)
    return tuple(
        _finite_f64(getattr(m, name), name, unit, bound)
        for name, unit, bound in _METRIC_SPECS
    )


def compare_chain_vs_rigid_delivery(
    club_id: str,
    chain: DeliveryMetrics,
    rigid: DeliveryMetrics,
) -> ChainVsRigidComparisonReport:
    """F2 gate: canonical Stiff chain against an explicit logged rigid fallback.

    Preconditions: *chain* is ``chain``/``Stiff``/not a fallback; *rigid* is
    ``ballpark_rigid`` with ``fallback_logged=True`` and a non-blank reason; both
    are ``z_up_rh``, ``default_not_measured`` EI, finite SI metrics with
    ``head_speed_mps > 0`` and non-negative spin, carry and tracking RMSE.

    Postconditions: every delta is a finite ``np.float64`` equal to
    ``chain - rigid``, and exactly one WARNING naming ``ballpark_rigid`` and the
    reason is logged.

    Raises:
        ValueError: On any violated precondition; the message names the unit.
    """
    name = _club_id(club_id)
    chain_values = _validated_metrics(chain, CHAIN_MODE)
    rigid_values = _validated_metrics(rigid, RIGID_MODE)
    deltas = [
        np.float64(c - r) for c, r in zip(chain_values, rigid_values, strict=True)
    ]
    _check(all(math.isfinite(d) for d in deltas), "comparison deltas must be finite")
    reason = rigid.fallback_reason.strip()
    LOGGER.warning(
        "F2 comparison used explicit %s fallback for club_id=%s (reason=%s)",
        RIGID_MODE,
        name,
        reason,
    )
    return ChainVsRigidComparisonReport(
        club_id=name,
        coordinate_frame=CANONICAL_FRAME,
        delta_head_speed_mps=deltas[0],
        delta_dynamic_loft_rad=deltas[1],
        delta_launch_rad=deltas[2],
        delta_spin_rpm=deltas[3],
        delta_carry_m=deltas[4],
        delta_tracking_rmse_m=deltas[5],
        rigid_fallback_logged=True,
        rigid_fallback_reason=reason,
    )


def _check_disclosures(flags: frozenset[str], texts: Mapping[str, str]) -> None:
    missing = sorted(REQUIRED_DISCLOSURE_FLAGS - set(flags))
    _check(not missing, f"missing mandatory disclosure flags: {missing}")
    for flag in sorted(REQUIRED_DISCLOSURE_FLAGS):
        text = texts.get(flag, "")
        _check(
            isinstance(text, str) and bool(text.strip()),
            f"disclosure text for '{flag}' must be non-blank",
        )


def verify_flex_sweep_disclosure_envelope(
    envelope: SweepDisclosureEnvelope,
) -> DisclosureGateVerdict:
    """F5 gate: all three disclosures and exactly zero grip deviation.

    Preconditions: non-empty ``club_id``; ``z_up_rh``; integer
    ``point_count >= 1``; ``default_not_measured`` EI; finite
    ``max_grip_deviation_m == 0.0`` m (open-loop prescribed hands);
    every :data:`REQUIRED_DISCLOSURE_FLAGS` flag set with non-blank text.

    Postconditions: ``passed`` is True, ``verified_flags`` equals
    :data:`REQUIRED_DISCLOSURE_FLAGS` and the grip deviation is ``0.0``.

    Raises:
        ValueError: On any violated precondition.
    """
    name = _club_id(envelope.club_id)
    _frame(envelope.coordinate_frame)
    count = envelope.point_count
    _check(
        not isinstance(count, bool) and isinstance(count, int) and count >= 1,
        f"point_count must be an integer >= 1, got {count!r}",
    )
    _ei_default(envelope.ei_profile_provenance)
    grip = _finite_f64(
        envelope.max_grip_deviation_m, "max_grip_deviation_m", "m", "non_negative"
    )
    _check(
        grip == 0.0,
        f"max_grip_deviation_m must be 0.0 m for open-loop prescribed hands, "
        f"got {grip} m",
    )
    _check_disclosures(envelope.disclosure_flags, envelope.disclosure_texts)
    return DisclosureGateVerdict(
        club_id=name,
        passed=True,
        verified_flags=REQUIRED_DISCLOSURE_FLAGS,
        max_grip_deviation_m=grip,
        ei_profile_provenance=envelope.ei_profile_provenance,
        point_count=count,
        coordinate_frame=CANONICAL_FRAME,
    )
