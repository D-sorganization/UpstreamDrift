"""Least-cancellation two-hand allocation of the strict Pinocchio ZTCF/ZVCF loads (#16057).

The export's usual hand-wrench split is one member of the null space of the
two-hand loop: the grip-weld multiplier fixes it. This module keeps that
member's evidence — the same strict Pinocchio closed-loop solve of the
bundle's own specification (``ztcf_feed.split_provider``,
``PinocchioForceAdapter``; no wrist-share approximation anywhere) — but
re-allocates each part's net wrench between the hands by the
least-opposing-force member of the two-hand null space
(``hand_load_nullspace.solver``, ``objective="min_cancellation"``). The
solver's postconditions keep lead+trail equal to the part's net force and
midhands moment, so the render shows adjusted hand force and couple profiles
at the unchanged total. It fails closed when Pinocchio is absent
(``BackendUnavailable``): no approximation is substituted.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any

import numpy as np

from src.shared.python.hand_load_nullspace.solver import HandLoadProblem, solve
from src.shared.python.simulation_backends.hand_force_split import (
    HANDS,
    PARTS,
    HandWrench,
    HandWrenchSplit,
    part_states,
)
from src.tools.native_viewer_export import ztcf_feed
from src.tools.native_viewer_export.core import BackendUnavailable
from src.shared.python.force_overlay.glyphs import ForceGlyphStyle

__all__ = [
    "MIN_CANCEL_NOTE",
    "least_cancellation_wrench_split",
    "min_cancellation_arrows",
]

MIN_CANCEL_NOTE = "least-cancellation null-space member"
_ORIGIN = (0.0, 0.0, 0.0)


def _tup(v: Any) -> tuple[float, float, float]:
    a = np.asarray(v, dtype=float)
    return (float(a[0]), float(a[1]), float(a[2]))


def least_cancellation_wrench_split(
    sp: Any, q: Any, v: Any, tau: Any, *, objective: str = "min_cancellation"
) -> HandWrenchSplit:
    """One state's both-hand club loads, re-allocated over the null space.

    ``sp`` is a :class:`ztcf_feed.SplitProvider` (strict Pinocchio). Each
    part's net club wrench comes from ``club_load`` at that part's own
    ``(rates, a, gravity)``; the allocation is the ``objective`` member.

    Raises:
        ValueError: the solver reports the problem infeasible (never a
            fabricated load), or the states are malformed.
    """
    grip = np.asarray(sp.frame_at(q)[1], dtype=float)
    lead = np.asarray(sp.lead_point(q), dtype=float)
    out: dict[str, dict[str, tuple[np.ndarray, ...]]] = {h: {} for h in HANDS}
    for part, rates, a, _lam, gravity in part_states(sp.provider, q, v, tau):
        force, moment = sp.club_load(q, rates, a, gravity)
        solution = solve(
            HandLoadProblem(
                p_l=_tup(lead),
                p_r=_tup(grip),
                force_n=_tup(force),
                moment_nm=_tup(moment),
                reference_point_m=_ORIGIN,
                objective=objective,
                load_kind=part,
            )
        )
        if not solution.feasible or solution.f_l_n is None or solution.f_r_n is None:
            raise ValueError(
                f"the {objective} allocation is unavailable: {solution.reason}"
            )
        pairs = (
            ("lead", lead, solution.f_l_n, solution.m_l_nm),
            ("trail", grip, solution.f_r_n, solution.m_r_nm),
        )
        for hand, point, force_n, torque_nm in pairs:
            out[hand][part] = (
                np.asarray(point, dtype=float)[None, :],
                np.asarray(force_n, dtype=float)[None, :],
                np.asarray(torque_nm, dtype=float)[None, :],
            )
    parts = {
        h: MappingProxyType({p: HandWrench(*out[h][p]) for p in PARTS}) for h in HANDS
    }
    return HandWrenchSplit(MappingProxyType(parts))


def min_cancellation_arrows(
    swing: Any,
    style: ForceGlyphStyle,
    colours: Any = None,
    view: str = "tip_to_tail",
    quantity: str = "force",
    hands: tuple[str, ...] = HANDS,
    gain: float = 1.0,
) -> Any:
    """The ZTCF/ZVCF hand arrows of the least-cancellation member by state.

    Same rendering as :func:`ztcf_feed.ztcf_zvcf_arrows` (``draw`` and the
    caching of :func:`ztcf_feed.split_glyphs`), on
    :func:`least_cancellation_wrench_split` instead of the weld split.

    Raises:
        BackendUnavailable: Pinocchio is not installed (fail closed).
        ValueError: the usual ``split_glyphs`` guards (kinematic replay,
            no declared closure) or an infeasible allocation.
    """

    def draw(split: Any) -> Any:
        return ztcf_feed.hand_arrows(split, style, view, quantity, hands, colours, gain)

    def build(sp: Any, q: Any, v: Any, tau: Any) -> Any:
        return least_cancellation_wrench_split(sp, q, v, tau)

    try:
        return ztcf_feed.split_glyphs(swing, draw, build)
    except ImportError as exc:
        raise BackendUnavailable(
            f"pinocchio is not available for the least-cancellation split: {exc}"
        ) from exc
