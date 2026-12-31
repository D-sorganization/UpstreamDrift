"""Pareto fronts for paired N=4 and N=12 shaft sweep records (#18005)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from graphlib import TopologicalSorter
from itertools import combinations
from typing import Any, Literal

from src.shared.python.club_data.shaft_discretizer import evaluate_convergence_gate
from src.shared.python.club_fitting.replay_sweep import ShaftFitRecord

Records = Mapping[str, ShaftFitRecord]
Widths = Mapping[str, Mapping[str, float]]
Reason = Literal["n12_rank_flip", "uncertainty_overlap", "identical_score"]
_PRIORITY: tuple[Reason, ...] = (
    "n12_rank_flip",
    "uncertainty_overlap",
    "identical_score",
)


@dataclass(frozen=True, slots=True)
class RankedFit:
    """One front assignment with every pairwise tie, including across fronts."""

    record_id: str
    delivery_model: str
    rank: int
    bands: tuple[tuple[str, float, float], ...]
    ties: tuple[tuple[str, Reason], ...]
    torque_rom_feasible: bool | None

    def as_response(self) -> dict[str, Any]:
        """Project to the WP7 v2 schema, which cannot encode unknown feasibility."""
        if self.torque_rom_feasible is None:
            raise ValueError("Report requires evidence for both engineering limits")
        reasons = {reason for _, reason in self.ties}
        return {
            "schema_version": 2,
            "record_id": self.record_id,
            "club_label": self.record_id,
            "delivery_model": self.delivery_model,
            "torque_rom_feasible": self.torque_rom_feasible,
            "metrics": {
                key: {"center": value, "half_width": width}
                for key, value, width in self.bands
            },
            "rank": self.rank,
            "is_tied": bool(self.ties),
            "tie_reason": next((r for r in _PRIORITY if r in reasons), None),
        }


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Expected a numeric score or half-width")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError("Score or half-width out of range") from exc
    if not math.isfinite(number):
        raise ValueError("Expected a finite score or half-width")
    return number


def _check_pair(coarse: ShaftFitRecord, fine: ShaftFitRecord) -> bool | None:
    if not all(
        isinstance(row, ShaftFitRecord) and row.schema_version == 2
        for row in (coarse, fine)
    ):
        raise ValueError("Expected paired v2 shaft records")
    if (coarse.parameters, coarse.input_hash) != (fine.parameters, fine.input_hash):
        raise ValueError("Refinement must preserve design and replay inputs")
    flags = (
        coarse.torque_feasible,
        coarse.rom_feasible,
        fine.torque_feasible,
        fine.rom_feasible,
    )
    if False in flags:
        raise ValueError("Exclude infeasible designs before ranking")
    return None if None in flags else True


def _flips(n4: Records, n12: Records, goals: Mapping[str, str]) -> set[frozenset[str]]:
    pairs: set[frozenset[str]] = set()
    for key in goals:
        verdict = evaluate_convergence_gate(
            {k: _number(v.metrics.get(key)) for k, v in n4.items()},
            {k: _number(v.metrics.get(key)) for k, v in n12.items()},
        )
        pairs.update(frozenset(pair) for pair in verdict.flipped_pairs)
    return pairs


def _compare(
    a: str, b: str, scores: Mapping[str, dict[str, float]], widths: Widths
) -> tuple[str | None, Reason | None]:
    """Return the dominant ID, a tie reason, or neither for a trade-off."""
    better = set()
    for key, x in scores[a].items():
        y = scores[b][key]
        dx, dy = widths[a][key], widths[b][key]
        if x == y and dx == dy == 0:
            continue
        if x - dx <= y + dy and y - dy <= x + dx:
            return None, "uncertainty_overlap"
        better.add(a if x > y else b)
    if not better:
        return None, "identical_score"
    return (better.pop() if len(better) == 1 else None), None


def rank_fits(
    n4: Records, n12: Records, goals: Mapping[str, str], half_widths: Widths
) -> tuple[RankedFit, ...]:
    """Rank a common delivery scenario by conservative nondomination layers.

    Supply all objective directions ('min' or 'max') and N=12 half-widths
    explicitly. Each solver runs the same design with a different link count.
    Raises ValueError for mismatched inputs, failed limits or missing scores.
    """
    if not n4 or n4.keys() != n12.keys() or n4.keys() != half_widths.keys():
        raise ValueError("Expected matching nonempty candidate IDs")
    if not goals or any(
        direction not in ("min", "max") for direction in goals.values()
    ):
        raise ValueError("Declare min or max for each objective")
    if any(not isinstance(k, str) or not k or k != k.strip() for k in (*n4, *goals)):
        raise ValueError("Expected nonblank, trimmed IDs and objectives")
    ids = sorted(n4)
    feasible = {k: _check_pair(n4[k], n12[k]) for k in ids}
    scenarios = {
        (r.delivery_model, r.strike, r.torque_limit_nm, r.rom_limit_deg)
        for rows in (n4, n12)
        for r in rows.values()
    }
    if len(scenarios) != 1:
        raise ValueError("Use one delivery model, strike and set of limits")
    flips = _flips(n4, n12, goals)
    scores: dict[str, dict[str, float]] = {}
    widths: dict[str, dict[str, float]] = {}
    for k in ids:
        if half_widths[k].keys() != goals.keys():
            raise ValueError("Provide exactly one half-width per objective")
        scores[k] = {}
        widths[k] = {}
        for key, direction in goals.items():
            x = _number(n12[k].metrics[key])
            width = _number(half_widths[k][key])
            if width < 0 or not math.isfinite(abs(x) + width):
                raise ValueError("Expected finite intervals and nonnegative widths")
            scores[k][key] = x if direction == "max" else -x
            widths[k][key] = width

    ties: dict[str, list[tuple[str, Reason]]] = {k: [] for k in ids}
    predecessors: dict[str, set[str]] = {k: set() for k in ids}
    for a, b in combinations(ids, 2):
        winner, reason = _compare(a, b, scores, widths)
        if frozenset((a, b)) in flips:
            reason = "n12_rank_flip"
        if reason:
            ties[a].append((b, reason))
            ties[b].append((a, reason))
        elif winner:
            predecessors[b if winner == a else a].add(winner)

    fronts = TopologicalSorter(predecessors)
    fronts.prepare()
    ranked = []
    rank = 1
    while fronts.is_active():
        front = sorted(fronts.get_ready())
        for k in front:
            bands = tuple(
                (key, _number(n12[k].metrics[key]), widths[k][key])
                for key in sorted(goals)
            )
            ranked.append(
                RankedFit(
                    k, n12[k].delivery_model, rank, bands, tuple(ties[k]), feasible[k]
                )
            )
        fronts.done(*front)
        rank += 1
    return tuple(ranked)
