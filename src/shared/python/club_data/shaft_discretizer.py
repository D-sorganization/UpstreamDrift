"""Conserving N-link shaft discretizer and N=4/N=12 convergence gate (#18002).

Equal links conserving piecewise-linear mass/centroid/butt inertia exactly;
Hencky-bar bending hinges, exact torsional compliance. Strict SI. Epic #17998.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from typing import Final

import numpy as np

from src.shared.python.club_data.assemble import AssembledClub

MAX_LINKS: Final[int] = 64
MAX_DEPTH: Final[int] = 16
N_SCREENING: Final[int] = 4
N_CONVERGED: Final[int] = 12
CANTILEVER_BETA1: Final[float] = 1.87510407
_MAX_ABS: Final[float] = 1e300
_CONS_RTOL: Final[float] = 1e-9


class ShaftDiscretizationError(ValueError):
    """Contract violation carrying a machine-readable ``code``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class ShaftLink:
    index: int
    s_start_m: float
    s_end_m: float
    length_m: float
    mass_kg: float
    x_cg_m: float
    i_cg_kg_m2: float
    k_bend_nm_rad: float
    k_tors_nm_rad: float


@dataclass(frozen=True, slots=True)
class DiscretizedShaft:
    build_id: str
    n_links: int
    length_m: float
    links: tuple[ShaftLink, ...]
    total_mass_kg: float
    shaft_cg_m: float
    shaft_moi_butt_kg_m2: float


@dataclass(frozen=True, slots=True)
class ConvergenceGateVerdict:
    passed: bool
    max_rel_diff: float
    observed_max_rel_diff: float
    rank_flipped: bool
    flipped_pairs: tuple[tuple[str, str], ...]
    n4_ranking: tuple[str, ...]
    n12_ranking: tuple[str, ...]
    reason: str


def _reject_bool(value: object, name: str) -> None:
    if isinstance(value, (bool, np.bool_)):
        raise ShaftDiscretizationError("BOOL_AS_NUMERIC", f"{name} must not be bool")


def _scalar(value: object, name: str) -> float:
    _reject_bool(value, name)
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ShaftDiscretizationError("NON_FINITE_PROPERTY", "not numeric") from exc
    if not math.isfinite(result) or abs(result) > _MAX_ABS:
        raise ShaftDiscretizationError("NON_FINITE_PROPERTY", f"{name} is not finite")
    return result


def _array(values: object, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind == "b":
        raise ShaftDiscretizationError("BOOL_AS_NUMERIC", f"{name} must not be bool")
    if arr.dtype == object or arr.dtype.kind not in "fiu":
        raise ShaftDiscretizationError("NON_FINITE_PROPERTY", "not a numeric array")
    result = arr.astype(np.float64)
    if not np.all(np.isfinite(result)) or np.any(np.abs(result) > _MAX_ABS):
        raise ShaftDiscretizationError("NON_FINITE_PROPERTY", "NaN/inf/overflow")
    return result


def _compliance(h: float, r_u: float, r_v: float) -> float:
    """Exact integral of ds/R(s) for piecewise-linear rigidity R on a segment."""
    delta = r_v - r_u
    return h / delta * math.log(r_v / r_u) if abs(delta) > 1e-12 * r_u else h / r_u


def discretize_shaft(club: AssembledClub, n_links: int) -> DiscretizedShaft:
    """Return ``n_links`` exactly conserving links for ``club`` (DbC guards)."""
    _reject_bool(n_links, "n_links")
    if not isinstance(n_links, (int, np.integer)) or not (
        1 <= int(n_links) <= MAX_LINKS
    ):
        raise ShaftDiscretizationError("INVALID_LINK_COUNT", "n_links out of range")
    n = int(n_links)
    length = _scalar(club.trimmed_length_m, "trimmed_length_m")
    shaft_mass = _scalar(club.shaft_mass_kg, "shaft_mass_kg")
    moi_butt = _scalar(club.moi_butt_kg_m2, "moi_butt_kg_m2")
    moi_head = _scalar(club.moi_head_butt_kg_m2, "moi_head_butt_kg_m2")
    s = _array(club.s_m, "s_m")
    ei = _array(club.ei_nm2, "ei_nm2")
    gj = _array(club.gj_nm2, "gj_nm2")
    rho = _array(club.rho_lin_kg_m, "rho_lin_kg_m")
    if (
        length <= 0.0
        or s.size < 2
        or not (ei.size == gj.size == rho.size == s.size)
        or np.any(np.diff(s) <= 0.0)
        or abs(float(s[0])) > 1e-9 * length
        or abs(float(s[-1]) - length) > 1e-9 * length
    ):
        raise ShaftDiscretizationError("DEGENERATE_STATION_GRID", "bad station grid")
    if (
        np.any(rho <= 0.0)
        or np.any(ei <= 0.0)
        or np.any(gj <= 0.0)
        or shaft_mass <= 0.0
        or moi_butt <= 0.0
        or moi_head < 0.0
    ):
        raise ShaftDiscretizationError("NON_POSITIVE_PHYSICS", "non-positive physics")

    links: list[ShaftLink] = []
    for i in range(n):
        a, b = i * length / n, (i + 1) * length / n
        breaks = np.concatenate(([a], s[(s > a) & (s < b)], [b]))
        seg_rho = np.interp(breaks, s, rho)
        seg_ei = np.interp(breaks, s, ei)
        seg_gj = np.interp(breaks, s, gj)
        u, v, h = breaks[:-1], breaks[1:], np.diff(breaks)
        ru, rv = seg_rho[:-1], seg_rho[1:]
        mass = float(np.sum(h * (ru + rv) / 2.0))
        first = float(np.sum(h * (ru * (2.0 * u + v) + rv * (u + 2.0 * v)) / 6.0))
        second = float(
            np.sum(
                h
                * (
                    ru * (3.0 * u**2 + 2.0 * u * v + v**2)
                    + rv * (u**2 + 2.0 * u * v + 3.0 * v**2)
                )
                / 12.0
            )
        )
        x_cg = first / mass
        i_cg = second - mass * x_cg**2
        c_ei = sum(
            _compliance(float(hk), float(seg_ei[k]), float(seg_ei[k + 1]))
            for k, hk in enumerate(h)
        )
        c_gj = sum(
            _compliance(float(hk), float(seg_gj[k]), float(seg_gj[k + 1]))
            for k, hk in enumerate(h)
        )
        k_bend, k_tors = (2.0 / c_ei if i == 0 else 1.0 / c_ei), 1.0 / c_gj
        if mass <= 0.0 or i_cg <= 0.0 or k_bend <= 0.0 or k_tors <= 0.0:
            raise ShaftDiscretizationError("NON_POSITIVE_PHYSICS", "bad link physics")
        links.append(ShaftLink(i, a, b, b - a, mass, x_cg, i_cg, k_bend, k_tors))

    total_mass = sum(lk.mass_kg for lk in links)
    shaft_moi = sum(lk.i_cg_kg_m2 + lk.mass_kg * lk.x_cg_m**2 for lk in links)
    if not math.isclose(total_mass, shaft_mass, rel_tol=_CONS_RTOL, abs_tol=1e-15) or (
        not math.isclose(
            shaft_moi, moi_butt - moi_head, rel_tol=_CONS_RTOL, abs_tol=1e-15
        )
    ):
        raise ShaftDiscretizationError("CONSERVATION_MISMATCH", "mass/MOI mismatch")
    shaft_cg = sum(lk.mass_kg * lk.x_cg_m for lk in links) / total_mass
    return DiscretizedShaft(
        club.build_id,
        n,
        float(length),
        tuple(links),
        float(total_mass),
        float(shaft_cg),
        float(shaft_moi),
    )


def _check_acyclic(payload: object, name: str) -> None:
    visited: set[int] = set()
    stack: list[tuple[object, int]] = [(payload, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > MAX_DEPTH:
            raise ShaftDiscretizationError("CYCLIC_OR_DEEP_PAYLOAD", "payload too deep")
        if isinstance(node, Mapping):
            children: list[object] = [*node.keys(), *node.values()]
        elif isinstance(node, (list, tuple, set, frozenset)):
            children = list(node)
        else:
            continue
        if id(node) in visited:
            raise ShaftDiscretizationError("CYCLIC_OR_DEEP_PAYLOAD", "cyclic payload")
        visited.add(id(node))
        stack.extend((child, depth + 1) for child in children)


def _scores(scores: Mapping[str, float], name: str) -> dict[str, float]:
    result: dict[str, float] = {}
    for key, value in scores.items():
        if not isinstance(key, str):
            raise ShaftDiscretizationError("INVALID_GATE_INPUT", "keys must be str")
        _reject_bool(value, f"{name}[{key!r}]")
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ShaftDiscretizationError("INVALID_GATE_INPUT", "not numeric") from exc
        if not math.isfinite(numeric) or abs(numeric) > _MAX_ABS:
            raise ShaftDiscretizationError("INVALID_GATE_INPUT", "score not finite")
        result[key] = numeric
    return result


def evaluate_convergence_gate(
    n4_scores: Mapping[str, float],
    n12_scores: Mapping[str, float],
    *,
    max_rel_diff: float = 0.05,
) -> ConvergenceGateVerdict:
    """Flag rank flips and excess relative drift between N=4 and N=12 scores."""
    _check_acyclic(n4_scores, "n4_scores")
    _check_acyclic(n12_scores, "n12_scores")
    _reject_bool(max_rel_diff, "max_rel_diff")
    try:
        threshold = float(max_rel_diff)
    except (TypeError, ValueError) as exc:
        raise ShaftDiscretizationError("INVALID_GATE_INPUT", "not numeric") from exc
    if not math.isfinite(threshold) or threshold <= 0.0 or abs(threshold) > _MAX_ABS:
        raise ShaftDiscretizationError("INVALID_GATE_INPUT", "bad threshold")
    if not isinstance(n4_scores, Mapping) or not isinstance(n12_scores, Mapping):
        raise ShaftDiscretizationError("INVALID_GATE_INPUT", "scores must be mappings")
    if len(n4_scores) == 0 or set(n4_scores) != set(n12_scores):
        raise ShaftDiscretizationError("INVALID_GATE_INPUT", "score maps mismatch")
    s4, s12 = _scores(n4_scores, "n4_scores"), _scores(n12_scores, "n12_scores")
    observed = max(abs(s12[k] - s4[k]) / max(abs(s12[k]), 1e-12) for k in s4)
    n4_ranking = tuple(sorted(s4, key=lambda k: (-s4[k], k)))
    n12_ranking = tuple(sorted(s12, key=lambda k: (-s12[k], k)))
    flipped = tuple(
        (a, b)
        for a, b in combinations(n4_ranking, 2)
        if (s4[a] - s4[b]) * (s12[a] - s12[b]) < 0.0
    )
    rank_flipped = bool(flipped)
    passed = (not rank_flipped) and (observed <= threshold)
    reason = (
        f"rank flip(s): {flipped}"
        if rank_flipped
        else f"rel diff {observed:.6g} > {threshold:.6g}"
        if not passed
        else "no rank flips, within threshold"
    )
    return ConvergenceGateVerdict(
        passed,
        threshold,
        float(observed),
        rank_flipped,
        flipped,
        n4_ranking,
        n12_ranking,
        reason,
    )
