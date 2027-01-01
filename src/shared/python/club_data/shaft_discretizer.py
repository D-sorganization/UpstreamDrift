"""Conserving N-link shaft discretizer and N=4/N=12 convergence gate (#18002).

Hinge ``i`` sits at link ``i``'s centre and owns its bending compliance; mass,
centroid, butt inertia and torsional compliance are exact. SI. Epic #17998.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from typing import Final, Protocol

import numpy as np

from src.shared.python.club_data.address import MountedHead

MAX_LINKS: Final[int] = 64
MAX_DEPTH: Final[int] = 16
MAX_NODES: Final[int] = 4096
CANTILEVER_BETA1: Final[float] = 1.87510407
_MAX_ABS: Final[float] = 1e90  # moments square station values; keeps them finite
_CONS_RTOL: Final[float] = 1e-12


class ShaftDiscretizationError(ValueError):
    """Contract violation carrying a machine-readable ``code``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class AssembledClubLike(Protocol):
    """Read-only WP2 ``AssembledClub`` (#18001) slice: butt-origin stations.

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
    mounted_head: MountedHead | None = None


@dataclass(frozen=True, slots=True)
class ConvergenceGateVerdict:
    passed: bool
    observed_max_rel_diff: float
    rank_flipped: bool
    flipped_pairs: tuple[tuple[str, str], ...]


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


def _compliance(s: np.ndarray, rigidity: np.ndarray, lo: float, hi: float) -> float:
    """Exact integral of ds/R(s) over [lo, hi] for piecewise-linear rigidity R."""
    breaks = np.concatenate(([lo], s[(s > lo) & (s < hi)], [hi]))
    r = np.interp(breaks, s, rigidity)
    x = np.diff(r) / r[:-1]
    # log1p(x)/x is accurate as x -> 0, where log(r1/r0)/(r1 - r0) cancels;
    # below 1e-12 the third-order Taylor series is exact to float64 precision.
    small = np.abs(x) < 1e-12
    safe = np.where(small, 1.0, x)
    ratio = np.where(small, 1.0 - x / 2.0 + x * x / 3.0, np.log1p(x) / safe)
    return float(np.sum(np.diff(breaks) / r[:-1] * ratio))


def discretize_shaft(club: AssembledClubLike, n_links: int) -> DiscretizedShaft:
    """Return ``n_links`` exactly conserving links for ``club`` (DbC guards)."""
    _reject_bool(n_links, "n_links")
    if not isinstance(n_links, (int, np.integer)) or not 0 < n_links <= MAX_LINKS:
        raise ShaftDiscretizationError("INVALID_LINK_COUNT", "n_links out of range")
    n = int(n_links)
    build_id = club.build_id
    if not isinstance(build_id, str) or not build_id.strip():
        raise ShaftDiscretizationError("INVALID_BUILD_ID", "build_id must be a str")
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
        breaks = np.concatenate(([a], s[(s > a) & (s < b)], [b]))
        seg_rho = np.interp(breaks, s, rho)
        u, v, h = breaks[:-1], breaks[1:], np.diff(breaks)
        ru, rv = seg_rho[:-1], seg_rho[1:]
        mass = float(np.sum(h * (ru + rv) / 2.0))
        first = float(np.sum(h * (ru * (2.0 * u + v) + rv * (u + 2.0 * v)) / 6.0))
        x_cg = first / mass
        # Shifted origin leaves sums of squares: i_cg stays positive, no cancellation.
        uc, vc = u - x_cg, v - x_cg
        p = uc + vc
        w_u, w_v = 2.0 * uc**2 + p**2, 2.0 * vc**2 + p**2
        i_cg = float(np.sum(h * (ru * w_u + rv * w_v) / 12.0))
        # The hinge owns the whole link, so bending compliance has no tip residual.
        k_bend = 1.0 / _compliance(s, ei, a, b)
        k_tors = 1.0 / _compliance(s, gj, a, b)
        if not all(math.isfinite(q) for q in (mass, x_cg, i_cg, k_bend, k_tors)):
            raise ShaftDiscretizationError("NON_FINITE_PROPERTY", "non-finite link")
        if mass <= 0.0 or i_cg <= 0.0 or k_bend <= 0.0 or k_tors <= 0.0:
            raise ShaftDiscretizationError("NON_POSITIVE_PHYSICS", "bad link physics")
        links.append(ShaftLink(i, a, b, b - a, mass, x_cg, i_cg, k_bend, k_tors))

    total_mass = sum(lk.mass_kg for lk in links)
    shaft_moi = sum(lk.i_cg_kg_m2 + lk.mass_kg * lk.x_cg_m**2 for lk in links)
    # The residual butt inertia is the grip's: non-negative and no larger than
    # the shaft plus head it supplements, so unit errors cannot hide in it.
    grip_moi = moi_butt - moi_head - shaft_moi
    tol = _CONS_RTOL * moi_butt
    if (
        not math.isclose(total_mass, shaft_mass, rel_tol=_CONS_RTOL)
        or moi_head >= moi_butt
        or not -tol <= grip_moi <= moi_head + shaft_moi + tol
    ):
        raise ShaftDiscretizationError("CONSERVATION_MISMATCH", "mass/MOI mismatch")
    shaft_cg = sum(lk.mass_kg * lk.x_cg_m for lk in links) / total_mass
    head = getattr(club, "mounted_head", None)
    if head is not None and not isinstance(head, MountedHead):
        raise ShaftDiscretizationError("INVALID_HEAD", "Expected a mounted head")
    return DiscretizedShaft(
        build_id, n, length, tuple(links), total_mass, shaft_cg, shaft_moi, head
    )


def _check_acyclic(payload: object) -> None:
    """Reject cycles and oversized/deep payloads; shared DAG refs are allowed."""
    done: set[int] = set()

    def visit(node: object, depth: int, path: frozenset[int]) -> None:
        if depth > MAX_DEPTH or len(done) > MAX_NODES:
            raise ShaftDiscretizationError("CYCLIC_OR_DEEP_PAYLOAD", "too big")
        if id(node) in done:
            return
        if id(node) in path:
            raise ShaftDiscretizationError("CYCLIC_OR_DEEP_PAYLOAD", "cyclic payload")
        if isinstance(node, Mapping):
            children: list[object] = [*node.keys(), *node.values()]
        elif isinstance(node, (list, tuple, set, frozenset)):
            children = list(node)
        else:
            return
        for child in children:
            visit(child, depth + 1, path | {id(node)})
        done.add(id(node))

    visit(payload, 0, frozenset())


def _scores(scores: Mapping[str, float], name: str) -> dict[str, float]:
    if not all(isinstance(key, str) for key in scores):
        raise ShaftDiscretizationError("INVALID_GATE_INPUT", "keys must be str")
    return {
        k: _scalar(v, f"{name}[{k!r}]", "INVALID_GATE_INPUT") for k, v in scores.items()
    }


def _relative_drift(value: float, reference: float) -> float:
    if value == reference:
        return 0.0
    return abs(value - reference) / abs(reference) if reference else math.inf


def evaluate_convergence_gate(
    n4_scores: Mapping[str, float],
    n12_scores: Mapping[str, float],
    *,
    max_rel_diff: float = 0.05,
) -> ConvergenceGateVerdict:
    """Flag rank flips and excess relative drift between N=4 and N=12 scores.

    ``max_rel_diff`` is capped at 1.0 so a huge threshold cannot bypass the gate.
    """
    _check_acyclic(n4_scores)
    _check_acyclic(n12_scores)
    threshold = min(_scalar(max_rel_diff, "max_rel_diff", "INVALID_GATE_INPUT"), 1.0)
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
    return ConvergenceGateVerdict(passed, observed, rank_flipped, flipped)
