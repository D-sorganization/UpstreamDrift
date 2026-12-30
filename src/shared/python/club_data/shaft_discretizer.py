"""Conserving N-link shaft discretizer and N=4/N=12 convergence gate (#18002).

Equal links conserve piecewise-linear mass, centroid and butt inertia exactly.
Hencky-bar hinge ``i`` sits at the start of link ``i`` and lumps the bending
compliance within half a link of it, so static and modal errors fall as 1/N^2
for tapered shafts too. Torsional compliance is exact. Strict SI. Epic #17998.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from typing import Final, Protocol

import numpy as np

MAX_LINKS: Final[int] = 64
MAX_DEPTH: Final[int] = 16
CANTILEVER_BETA1: Final[float] = 1.87510407
_MAX_ABS: Final[float] = 1e300
_CONS_RTOL: Final[float] = 1e-9


class ShaftDiscretizationError(ValueError):
    """Contract violation carrying a machine-readable ``code``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class AssembledClubLike(Protocol):
    """Read-only slice of the WP2 ``AssembledClub`` (#18001) consumed here.

    ``s_m`` rises from 0 (butt) to ``trimmed_length_m`` (tip); profiles are
    piecewise linear on it. ``moi_butt_kg_m2`` covers shaft, head and any grip.
    """

    @property
    def build_id(self) -> str:
        """Return the build identifier."""

    @property
    def trimmed_length_m(self) -> float:
        """Return the trimmed shaft length in metres."""

    @property
    def s_m(self) -> np.ndarray:
        """Return station positions in metres from the butt."""

    @property
    def ei_nm2(self) -> np.ndarray:
        """Return bending rigidity EI at each station in N m2."""

    @property
    def gj_nm2(self) -> np.ndarray:
        """Return torsional rigidity GJ at each station in N m2."""

    @property
    def rho_lin_kg_m(self) -> np.ndarray:
        """Return linear density at each station in kg/m."""

    @property
    def shaft_mass_kg(self) -> float:
        """Return the shaft mass in kilograms."""

    @property
    def moi_butt_kg_m2(self) -> float:
        """Return mass moment of inertia about the butt in kg m2."""

    @property
    def moi_head_butt_kg_m2(self) -> float:
        """Return the head contribution to butt inertia in kg m2."""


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


def _scalar(value: object, name: str, code: str = "NON_FINITE_PROPERTY") -> float:
    _reject_bool(value, name)
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise ShaftDiscretizationError(code, f"{name} is not numeric")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ShaftDiscretizationError(code, f"{name} overflows") from exc
    if not math.isfinite(result) or abs(result) > _MAX_ABS:
        raise ShaftDiscretizationError(code, f"{name} is not finite")
    return result


def _array(values: object, name: str) -> np.ndarray:
    items = values.tolist() if isinstance(values, np.ndarray) else values
    if not isinstance(items, (list, tuple)):
        raise ShaftDiscretizationError("NON_FINITE_PROPERTY", f"{name} is not 1D")
    return np.array([_scalar(v, name) for v in items], dtype=np.float64)


def _segments(
    s: np.ndarray, values: np.ndarray, lo: float, hi: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the station breaks on [lo, hi] and ``values`` interpolated there."""
    breaks = np.concatenate(([lo], s[(s > lo) & (s < hi)], [hi]))
    return breaks, np.interp(breaks, s, values)


def _compliance(s: np.ndarray, rigidity: np.ndarray, lo: float, hi: float) -> float:
    """Exact integral of ds/R(s) over [lo, hi] for piecewise-linear rigidity R."""
    breaks, r = _segments(s, rigidity, lo, hi)
    x = np.diff(r) / r[:-1]
    # log1p(x)/x stays accurate as x -> 0, where log(r1/r0)/(r1 - r0) cancels.
    ratio = np.divide(np.log1p(x), x, out=np.ones_like(x), where=x != 0.0)
    return float(np.sum(np.diff(breaks) / r[:-1] * ratio))


def discretize_shaft(club: AssembledClubLike, n_links: int) -> DiscretizedShaft:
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
    smallest = min(rho.min(), ei.min(), gj.min(), shaft_mass, moi_butt)
    if smallest <= 0.0 or moi_head < 0.0:
        raise ShaftDiscretizationError("NON_POSITIVE_PHYSICS", "non-positive physics")

    links: list[ShaftLink] = []
    for i in range(n):
        a, b = i * length / n, (i + 1) * length / n
        breaks, seg_rho = _segments(s, rho, a, b)
        u, v, h = breaks[:-1], breaks[1:], np.diff(breaks)
        ru, rv = seg_rho[:-1], seg_rho[1:]
        mass = float(np.sum(h * (ru + rv) / 2.0))
        first = float(np.sum(h * (ru * (2.0 * u + v) + rv * (u + 2.0 * v)) / 6.0))
        w_u, w_v = 3.0 * u**2 + 2.0 * u * v + v**2, u**2 + 2.0 * u * v + 3.0 * v**2
        second = float(np.sum(h * (ru * w_u + rv * w_v) / 12.0))
        x_cg = first / mass
        i_cg = second - mass * x_cg**2
        half = 0.5 * length / n
        k_bend = 1.0 / _compliance(s, ei, max(a - half, 0.0), a + half)
        k_tors = 1.0 / _compliance(s, gj, a, b)
        if mass <= 0.0 or i_cg <= 0.0 or k_bend <= 0.0 or k_tors <= 0.0:
            raise ShaftDiscretizationError("NON_POSITIVE_PHYSICS", "bad link physics")
        links.append(ShaftLink(i, a, b, b - a, mass, x_cg, i_cg, k_bend, k_tors))

    total_mass = sum(lk.mass_kg for lk in links)
    shaft_moi = sum(lk.i_cg_kg_m2 + lk.mass_kg * lk.x_cg_m**2 for lk in links)
    # The residual butt inertia is the grip's, so it is bounded, not zero.
    if (
        not math.isclose(total_mass, shaft_mass, rel_tol=_CONS_RTOL)
        or shaft_moi > (moi_butt - moi_head) + _CONS_RTOL * moi_butt
    ):
        raise ShaftDiscretizationError("CONSERVATION_MISMATCH", "mass/MOI mismatch")
    shaft_cg = sum(lk.mass_kg * lk.x_cg_m for lk in links) / total_mass
    return DiscretizedShaft(
        club.build_id, n, length, tuple(links), total_mass, shaft_cg, shaft_moi
    )


def _check_acyclic(payload: object) -> None:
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
        result[key] = _scalar(value, f"{name}[{key!r}]", "INVALID_GATE_INPUT")
    return result


def _relative_drift(value: float, reference: float) -> float:
    """Return |value - reference| / |reference|; infinite drift from zero."""
    if value == reference:
        return 0.0
    return abs(value - reference) / abs(reference) if reference else math.inf


def evaluate_convergence_gate(
    n4_scores: Mapping[str, float],
    n12_scores: Mapping[str, float],
    *,
    max_rel_diff: float = 0.05,
) -> ConvergenceGateVerdict:
    """Flag rank flips and excess relative drift between N=4 and N=12 scores."""
    _check_acyclic(n4_scores)
    _check_acyclic(n12_scores)
    threshold = _scalar(max_rel_diff, "max_rel_diff", "INVALID_GATE_INPUT")
    if threshold <= 0.0:
        raise ShaftDiscretizationError("INVALID_GATE_INPUT", "bad threshold")
    if not isinstance(n4_scores, Mapping) or not isinstance(n12_scores, Mapping):
        raise ShaftDiscretizationError("INVALID_GATE_INPUT", "scores must be mappings")
    if len(n4_scores) == 0 or set(n4_scores) != set(n12_scores):
        raise ShaftDiscretizationError("INVALID_GATE_INPUT", "score maps mismatch")
    s4, s12 = _scores(n4_scores, "n4_scores"), _scores(n12_scores, "n12_scores")
    observed = max(_relative_drift(s4[k], s12[k]) for k in s4)
    n4_ranking = tuple(sorted(s4, key=lambda k: (-s4[k], k)))
    n12_ranking = tuple(sorted(s12, key=lambda k: (-s12[k], k)))
    flipped = tuple(
        (a, b)
        for a, b in combinations(n4_ranking, 2)
        if s4[a] > s4[b] and s12[a] < s12[b]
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
    rankings = (flipped, n4_ranking, n12_ranking)
    return ConvergenceGateVerdict(
        passed, threshold, observed, rank_flipped, *rankings, reason
    )
