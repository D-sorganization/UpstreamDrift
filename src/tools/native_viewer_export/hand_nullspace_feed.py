"""Least-cancellation hand loads for the 3D export (#16057).

The closed two-hand loop leaves a one-parameter null space of force pairs that
all deliver the same net wrench; the recorded closure multipliers pick one
member of it by accident of the solve. This module picks the member that
cancels the least opposing force — ``hand_load_nullspace.solver`` with
``objective="min_cancellation"`` — and turns it into scene glyphs.

Every input is strict Pinocchio: the net wrench is ``club_subtree_load``
evaluated at the closed-loop accelerations of the ZTCF and ZVCF parts, the
hand points are the lead-wrist weld and the closure frame origin. Nothing is
substituted when Pinocchio is missing, and an inadmissible allocation raises
rather than drawing a zero force.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from src.shared.python.force_overlay.contracts import (
    ForceTorqueFrame,
    OverlayWrench,
    WrenchKind,
)
from src.shared.python.force_overlay.glyphs import ForceGlyphStyle, build_glyphs
from src.shared.python.hand_load_nullspace.solver import HandLoadProblem, solve
from src.tools.native_viewer_export.core import BackendUnavailable

__all__ = [
    "NULLSPACE_LEGEND",
    "NULLSPACE_LOADS",
    "NULLSPACE_OBJECTIVES",
    "cancellation_n",
    "least_cancellation_arrows",
    "nullspace_arrows",
    "nullspace_wrenches",
]

#: Which part of the ZTCF/ZVCF split delivers the net wrench.
NULLSPACE_LOADS = ("total", "ztcf", "zvcf")
#: The null-space member the solver selects.
NULLSPACE_OBJECTIVES = ("min_cancellation", "min_squared_force")
_LEAD = "swing_plane:nullspace_lead"
_TRAIL = "swing_plane:nullspace_trail"
#: Names the strict source: every number traces back to Pinocchio's RNEA.
_SOURCE = "pinocchio:club_subtree_load"
_ORIGIN = (0.0, 0.0, 0.0)
#: a 1-D vector from either a sequence or an array
Vec = Sequence[float] | np.ndarray
NULLSPACE_LEGEND = (
    "Least-cancellation two-hand split of the strict Pinocchio ZTCF/ZVCF "
    "club load (null-space member, not a measured contact)"
)


def _triple(value: Vec, name: str) -> tuple[float, float, float]:
    arr = np.asarray(value, dtype=float)
    if arr.shape != (3,) or not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} must be a finite 3-vector")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def nullspace_wrenches(
    p_l: Sequence[float],
    p_r: Sequence[float],
    force_n: Vec,
    moment_nm: Vec,
    *,
    load_kind: str = "total",
    objective: str = "min_cancellation",
    reference_point_m: Sequence[float] | None = None,
    max_force_n: float | None = None,
) -> tuple[OverlayWrench, ...]:
    """The two hand wrenches of the selected null-space member.

    ``p_l``/``p_r`` are the lead and trail hand points, ``force_n`` the net
    force the hands supply together and ``moment_nm`` the accompanying moment
    about ``reference_point_m`` (omit when it is already about the origin).
    Preconditions: ``load_kind`` in :data:`NULLSPACE_LOADS`, ``objective`` in
    :data:`NULLSPACE_OBJECTIVES`. Postcondition: the two forces sum to
    ``force_n`` and the two couples carry only the axial free moment.

    Raises:
        ValueError: an argument is not a finite 3-vector, the kind or
            objective is unknown, or the solver reports the split
            inadmissible (never zero-filled in its place).
    """
    if load_kind not in NULLSPACE_LOADS:
        raise ValueError(
            f"load_kind must be one of {NULLSPACE_LOADS}, got {load_kind!r}"
        )
    if objective not in NULLSPACE_OBJECTIVES:
        raise ValueError(
            f"objective must be one of {NULLSPACE_OBJECTIVES}, got {objective!r}"
        )
    left, right = _triple(p_l, "p_l"), _triple(p_r, "p_r")
    solution = solve(
        HandLoadProblem(
            p_l=left,
            p_r=right,
            force_n=_triple(force_n, "force_n"),
            moment_nm=_triple(moment_nm, "moment_nm"),
            reference_point_m=(
                None
                if reference_point_m is None
                else _triple(reference_point_m, "reference_point_m")
            ),
            load_kind=load_kind,
            objective=objective,
            max_force_n=max_force_n,
        )
    )
    if not solution.feasible or solution.f_l_n is None or solution.f_r_n is None:
        raise ValueError(
            f"the hand-load null space admits no split of this wrench: {solution.reason}"
        )
    return (
        OverlayWrench(
            WrenchKind.GRIP,
            _LEAD,
            "lead_hand",
            left,
            solution.f_l_n,
            solution.m_l_nm,
            _SOURCE,
        ),
        OverlayWrench(
            WrenchKind.GRIP,
            _TRAIL,
            "trail_hand",
            right,
            solution.f_r_n,
            solution.m_r_nm,
            _SOURCE,
        ),
    )


def cancellation_n(wrenches: Sequence[OverlayWrench]) -> float:
    """|f_l| + |f_r| - |net force| of a split: the quantity the objective minimises."""
    forces = [np.asarray(w.force_n, dtype=float) for w in wrenches]
    if not forces:
        return 0.0
    return float(
        sum(float(np.linalg.norm(f)) for f in forces)
        - float(np.linalg.norm(sum(forces, np.zeros(3))))
    )


def _glyphs(
    wrenches: Sequence[OverlayWrench], style: ForceGlyphStyle, time_s: float
) -> tuple[Any, ...]:
    """``wrenches`` as scene glyphs, scaled and coloured by ``style``."""
    set_ = build_glyphs(
        ForceTorqueFrame(time_s=time_s, engine="pinocchio", wrenches=tuple(wrenches)),
        style,
    )
    return (*set_.arrows, *set_.torque_arcs)


def nullspace_arrows(
    p_l: Sequence[float],
    p_r: Sequence[float],
    force_n: Vec,
    moment_nm: Vec,
    style: ForceGlyphStyle,
    *,
    time_s: float = 0.0,
    **problem: Any,
) -> tuple[Any, ...]:
    """Least-cancellation hand arrows and couple arcs of one net wrench."""
    return _glyphs(
        nullspace_wrenches(p_l, p_r, force_n, moment_nm, **problem), style, time_s
    )


def _stream(swing: Any) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
    """The strict-Pinocchio provider and the rollout states behind ``swing``.

    Raises:
        BackendUnavailable: Pinocchio is not importable — the caller must fail
            closed rather than draw an approximate wrist share.
        ValueError: the bundle is a kinematic replay with no efforts.
    """
    from src.tools.native_viewer_export.ztcf_feed import _states, split_provider

    bundle = swing.bundle
    if not np.any(np.asarray(bundle.efforts)):
        raise ValueError(
            "the least-cancellation hand force needs a dynamics bundle with "
            "efforts; this is a kinematic replay (run the kinetic match first)"
        )
    try:
        provider = split_provider(bundle.spec_bytes, tuple(bundle.coordinate_order))
    except ImportError as exc:  # strict Pinocchio only, no stand-in
        raise BackendUnavailable(
            "the least-cancellation hand load needs Pinocchio's constrained "
            f"dynamics; no approximation is substituted ({exc})"
        ) from exc
    return provider, *_states(swing)


def _part_wrench(
    provider: Any, q: np.ndarray, v: np.ndarray, tau: np.ndarray, k: int, load_kind: str
) -> tuple[np.ndarray, np.ndarray]:
    """Net ``(force, moment about the origin)`` of ``load_kind`` at state ``k``.

    The parts add to the total, so ``total`` sums the ZTCF and ZVCF club loads
    and each named part takes its own (:func:`part_states` fixes the
    accelerations and whether weight counts).
    """
    from src.shared.python.simulation_backends.hand_force_split import part_states

    force, moment = np.zeros(3), np.zeros(3)
    for part, rates, a, _lambda, gravity in part_states(
        provider.provider, q[k], v[k], tau[k]
    ):
        if load_kind != "total" and load_kind != part:
            continue
        load = provider.club_load(q[k], rates, a, gravity)
        force += np.asarray(load[0], dtype=float)
        moment += np.asarray(load[1], dtype=float)
    return force, moment


def least_cancellation_arrows(
    swing: Any,
    style: ForceGlyphStyle,
    load_kind: str = "total",
    objective: str = "min_cancellation",
) -> Callable[[int], tuple[Any, ...]]:
    """Glyphs of the selected null-space member, by source state index.

    Each state is solved once and cached, so a repeated view of one frame
    cannot disagree with the first.
    """
    if load_kind not in NULLSPACE_LOADS:
        raise ValueError(
            f"load_kind must be one of {NULLSPACE_LOADS}, got {load_kind!r}"
        )
    if objective not in NULLSPACE_OBJECTIVES:
        raise ValueError(
            f"objective must be one of {NULLSPACE_OBJECTIVES}, got {objective!r}"
        )
    provider, q, v, tau = _stream(swing)
    rows = int(q.shape[0])
    dt_s = float(swing.bundle.dt_s)
    cache: dict[int, tuple[Any, ...]] = {}

    def glyphs(index: int) -> tuple[Any, ...]:
        k = min(max(int(index), 0), rows - 1)
        if k not in cache:
            left = _triple(provider.lead_point(q[k]), "lead point")
            right = _triple(provider.frame_at(q[k])[1], "trail point")
            force, moment = _part_wrench(provider, q, v, tau, k, load_kind)
            cache[k] = nullspace_arrows(
                left,
                right,
                force,
                moment,
                style,
                time_s=k * dt_s,
                load_kind=load_kind,
                objective=objective,
                reference_point_m=_ORIGIN,
            )
        return cache[k]

    return glyphs
