"""Rigid-vs-flexible comparison and disclosure envelope gate (#15684 Slice 5).

F2 compares the canonical Stiff chain against an explicit, logged
``ballpark_rigid`` fallback (signed SI deltas ``chain - rigid``, ``z_up_rh``).
F5 passes an open-loop flex sweep only with exactly 0.0 m grip deviation,
``default_not_measured`` EI and every required modeling-limit disclosure. Checks
raise ``ValueError`` directly: ``contracts.require`` is off under ``python -O``.

The club-fitting CLI runs F5 on every sweep before it writes a result
(:func:`verify_flex_sweep`). F2 has no production caller yet: the closed-loop
rigid and chain bundles it compares are private and local.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging
import math

import numpy as np

from src.shared.python.club_fitting.flex_sweep import (
    DISCLOSURES,
    EI_PROVENANCE_DEFAULT,
    FlexRow,
    ei_disclosure,
)
from src.shared.python.motion_matching.club_shaft_chain import BALLPARK_RIGID

LOGGER_NAME = "upstream_drift.same_input.shaft_comparison_gate"
LOGGER = logging.getLogger(LOGGER_NAME)

CANONICAL_FRAME = "z_up_rh"
CHAIN_MODE = "chain"
RIGID_MODE = BALLPARK_RIGID
CANONICAL_FLEX = "Stiff"
EI_FLAG = "default_not_measured_ei"
#: Gate flag -> the ``flex_sweep.DISCLOSURES`` key whose text states that limit.
#: The EI limit depends on the row's provenance: ``flex_sweep.ei_disclosure``.
FLAG_DISCLOSURE_KEYS: dict[str, str] = {
    "prescribed_hands_no_adaptation": "open_loop_same_motion_assumption",
    "rigid_fit_absorbed_bend": "capture_absorbed_bend_caveat",
    "start_rate_from_static_bend": "start_state_lead_in_sensitivity",
}
REQUIRED_DISCLOSURE_FLAGS: frozenset[str] = frozenset({*FLAG_DISCLOSURE_KEYS, EI_FLAG})

# (field, unit, bound) per delivery metric; bound is ">" or ">=" against 0.0,
# or "" (finite only). Order fixes the order of the comparison deltas.
_METRIC_SPECS: tuple[tuple[str, str, str], ...] = (
    ("head_speed_mps", "m/s", ">"),
    ("dynamic_loft_rad", "rad", ""),
    ("launch_rad", "rad", ""),
    ("spin_rpm", "rpm", ">="),
    ("carry_m", "m", ">="),
    ("tracking_rmse_m", "m", ">="),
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
    """Reject bool/None/non-numeric before coercion, then NaN/Inf, then *bound*."""
    _check(
        not isinstance(value, bool)
        and isinstance(value, (int, float, np.integer, np.floating)),
        f"{name} ({unit}) must be a real numeric scalar, got {type(value).__name__}",
    )
    x = float(value)  # type: ignore[arg-type]
    _check(math.isfinite(x), f"{name} ({unit}) must be finite, got {x}")
    if bound:
        ok = x > 0.0 if bound == ">" else x >= 0.0
        _check(ok, f"{name} ({unit}) must be {bound} 0.0 {unit}, got {x}")
    return np.float64(x)


def _expect(actual: object, expected: object, name: str) -> None:
    _check(actual == expected, f"{name} must be '{expected}', got '{actual}'")


def _club_id(club_id: object) -> str:
    _check(
        isinstance(club_id, str) and bool(club_id.strip()),
        "club_id must be a non-empty str",
    )
    return str(club_id).strip()


def verify_ei_provenance(provenance: object) -> None:
    """Only the frequency-derived EI profile is available for fitting (C8)."""
    _check(
        isinstance(provenance, str) and provenance == EI_PROVENANCE_DEFAULT,
        f"ei_profile_provenance must be '{EI_PROVENANCE_DEFAULT}'",
    )


def _validated_metrics(m: DeliveryMetrics, mode: str) -> tuple[np.float64, ...]:
    """Validate frame, EI and fallback provenance of one side; return its metrics."""
    _expect(m.coordinate_frame, CANONICAL_FRAME, "coordinate_frame")
    verify_ei_provenance(m.ei_profile_provenance)
    _expect(m.shaft_mode, mode, "shaft_mode")
    _check(isinstance(m.fallback_logged, bool), "fallback_logged must be a bool")
    if mode == CHAIN_MODE:
        _expect(m.flex_rating, CANONICAL_FLEX, "canonical chain flex_rating")
        _check(not m.fallback_logged, "canonical chain must have fallback_logged=False")
    else:
        _check(
            m.fallback_logged,
            f"{RIGID_MODE} fallback must be logged (fallback_logged=True)",
        )
        _check(
            isinstance(m.fallback_reason, str) and bool(m.fallback_reason.strip()),
            f"{RIGID_MODE} fallback requires a non-blank fallback_reason",
        )
    return tuple(_finite_f64(getattr(m, n), n, u, b) for n, u, b in _METRIC_SPECS)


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

    Raises ``ValueError`` on any violated precondition, naming the unit.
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
        rigid_fallback_logged=True,
        rigid_fallback_reason=reason,
        delta_head_speed_mps=deltas[0],
        delta_dynamic_loft_rad=deltas[1],
        delta_launch_rad=deltas[2],
        delta_spin_rpm=deltas[3],
        delta_carry_m=deltas[4],
        delta_tracking_rmse_m=deltas[5],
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
    """F5 gate: every required disclosure and exactly zero grip deviation.

    Preconditions: non-empty ``club_id``; ``z_up_rh``; integer
    ``point_count >= 1``; ``default_not_measured`` EI; finite
    ``max_grip_deviation_m == 0.0`` m (open-loop prescribed hands);
    every :data:`REQUIRED_DISCLOSURE_FLAGS` flag set with non-blank text.

    Postconditions: ``passed`` is True, ``verified_flags`` equals
    :data:`REQUIRED_DISCLOSURE_FLAGS` and the grip deviation is ``0.0``.
    Raises ``ValueError`` on any violated precondition.
    """
    name = _club_id(envelope.club_id)
    _expect(envelope.coordinate_frame, CANONICAL_FRAME, "coordinate_frame")
    count = envelope.point_count
    _check(
        not isinstance(count, bool) and isinstance(count, int) and count >= 1,
        f"point_count must be an integer >= 1, got {count!r}",
    )
    verify_ei_provenance(envelope.ei_profile_provenance)
    grip = _finite_f64(envelope.max_grip_deviation_m, "max_grip_deviation_m", "m", ">=")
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


def verify_flex_sweep(
    rows: Sequence[FlexRow],
    club_id: str,
    disclosures: Mapping[str, str] = DISCLOSURES,
) -> DisclosureGateVerdict:
    """F5 gate on the rows of :func:`flex_sweep.run_flex_sweep`.

    ``disclosures`` are the texts published beside the rows. Every row is
    checked, so one bad row refuses the sweep. Raises ``ValueError`` for no
    rows, a row whose grip deviation is unrecorded or not exactly 0.0 m, a row
    whose EI is not ``default_not_measured``, or a missing disclosure.
    """
    _check(len(rows) >= 1, "point_count must be an integer >= 1, got 0")
    texts = {
        flag: disclosures[key]
        for flag, key in FLAG_DISCLOSURE_KEYS.items()
        if key in disclosures
    }
    verdicts = [
        verify_flex_sweep_disclosure_envelope(
            SweepDisclosureEnvelope(
                club_id=club_id,
                ei_profile_provenance=row.ei_profile_provenance,
                # None (not recorded) is refused by the envelope check
                max_grip_deviation_m=row.max_grip_deviation_m,  # type: ignore[arg-type]
                disclosure_flags=frozenset({*texts, EI_FLAG}),
                disclosure_texts={
                    **texts,
                    EI_FLAG: ei_disclosure(row.ei_profile_provenance),
                },
                point_count=len(rows),
            )
        )
        for row in rows
    ]
    return verdicts[0]
