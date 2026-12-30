"""Conservative line elements for a cut shaft. See docs/research/shaft_links.md."""

from collections.abc import Callable
from dataclasses import dataclass
from math import fsum, isfinite
from itertools import pairwise
from typing import Literal

import numpy as np

from src.shared.python.club_fitting.assembly import AssembledClub

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(8)


@dataclass(frozen=True)
class ShaftLink:
    start_m: float
    end_m: float
    mass_kg: float
    centroid_m: float
    inertia_kg_m2: float
    bend_nm_rad: float
    twist_nm_rad: float
    tip_compliance_m_n: float
    delivery_model: Literal["replay", "adaptive"]
    label: Literal["synthetic"]


def _link(club: AssembledClub, start: float, end: float) -> ShaftLink:
    """Split at every material change before integrating a link."""
    length = club.stations[-1].s_m
    samples: list[tuple[float, float, float, float]] = []
    for a, b in pairwise(club.stations):
        lo, hi = max(start, a.s_m), min(end, b.s_m)
        if hi <= lo:
            continue
        half = (hi - lo) / 2
        for node, w in zip(_NODES, _WEIGHTS, strict=True):
            s = lo + half * (1 + float(node))
            t = (s - a.s_m) / (b.s_m - a.s_m)
            weight = half * float(w)
            dm = weight * ((1 - t) * a.density_kg_m + t * b.density_kg_m)
            bend = weight / ((1 - t) * a.ei_nm2 + t * b.ei_nm2)
            twist = weight / ((1 - t) * a.gj_nm2 + t * b.gj_nm2)
            samples.append((s, dm, bend, twist))
    mass = fsum(dm for _, dm, _, _ in samples)
    centre = fsum(s * dm for s, dm, _, _ in samples) / mass
    inertia = fsum((s - centre) ** 2 * dm for s, dm, _, _ in samples)
    bend_k = 1 / fsum(b for _, _, b, _ in samples)
    twist_k = 1 / fsum(g for _, _, _, g in samples)
    tip = fsum((length - s) ** 2 * b for s, _, b, _ in samples)
    if not start < centre < end or not all(
        isfinite(x) and x > 0 for x in (mass, inertia, bend_k, twist_k, tip)
    ):
        raise ValueError("Invalid shaft link integrals")
    return ShaftLink(
        start,
        end,
        mass,
        centre,
        inertia,
        bend_k,
        twist_k,
        tip,
        club.delivery_model,
        club.label,
    )


def discretize(club: AssembledClub, n: int) -> tuple[ShaftLink, ...]:
    """Return shaft-only links. Grip and rigid head remain separate."""
    if not isinstance(club, AssembledClub) or type(n) is not int or n < 1:
        raise ValueError("Expected an assembled club and a positive integer count")
    length = club.stations[-1].s_m
    bounds = (length * (i / n) for i in range(n + 1))
    return tuple(_link(club, a, b) for a, b in pairwise(bounds))


def rank_gate(
    scores_4: tuple[float, float],
    scores_12: tuple[float, float],
    *,
    uncertainty: float = 0.0,
) -> Literal["tie", "unresolved", "first", "second"]:
    """Compare two higher-is-better scores at both resolutions. Never rank a flip."""
    if not isfinite(uncertainty) or uncertainty < 0:
        raise ValueError("Expected a nonnegative uncertainty half-width")
    for pair in (scores_4, scores_12):
        if len(pair) != 2 or not all(map(isfinite, pair)):
            raise ValueError("Expected two finite scores per resolution")
    coarse, fine = (a - b for a, b in (scores_4, scores_12))
    if min(abs(coarse), abs(fine)) <= 2 * uncertainty:
        return "tie"
    if (coarse > 0) != (fine > 0):
        return "unresolved"
    return "first" if fine > 0 else "second"


def compare_clubs(
    first: AssembledClub,
    second: AssembledClub,
    score: Callable[[tuple[ShaftLink, ...]], float],
    *,
    uncertainty: float = 0.0,
) -> Literal["tie", "unresolved", "first", "second"]:
    """Screen at four links and always refine at twelve before declaring a winner."""
    if first.delivery_model != second.delivery_model:
        raise ValueError("Cannot rank across delivery models")

    def evaluate(n: int) -> tuple[float, float]:
        return score(discretize(first, n)), score(discretize(second, n))

    return rank_gate(evaluate(4), evaluate(12), uncertainty=uncertainty)
