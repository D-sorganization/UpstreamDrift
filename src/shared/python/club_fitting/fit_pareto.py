"""Pairwise comparisons of WP5 shaft fits in their native metric units (#18005)."""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
import math
from typing import Literal

from src.shared.python.club_data.shaft_discretizer import evaluate_convergence_gate
from src.shared.python.club_fitting.replay_sweep import ShaftFitRecord

Rows = Mapping[str, ShaftFitRecord]
Reason = Literal["uncertainty_overlap", "n12_rank_flip", "identical_score"]


@dataclass(frozen=True, slots=True)
class Objective:
    """Metric direction and optional key for its symmetric error half-width."""

    direction: Literal["min", "max"]
    half_width: str | None = None

    def __post_init__(self) -> None:
        if self.direction not in ("min", "max"):
            raise ValueError("Expected min or max")
        if self.half_width is not None and not _named(self.half_width):
            raise ValueError("Expected a half-width metric name")


@dataclass(frozen=True, slots=True)
class Tie:
    """A pairwise finding, including comparisons below the frontier."""

    left: str
    right: str
    reason: Reason


@dataclass(frozen=True, slots=True)
class FitFront:
    """Stable design IDs, without a total ordering of incomparable fits."""

    frontier: tuple[str, ...]
    ties: tuple[Tie, ...]
    refined: bool


def _named(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _metric(row: ShaftFitRecord, key: str) -> float:
    value = row.metrics.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected a numeric fitting metric: {key}")
    try:
        if math.isfinite(value):
            return float(value)
    except OverflowError:
        pass
    raise ValueError(f"Expected a finite fitting metric: {key}")


@dataclass(frozen=True, slots=True)
class _Score:
    center: float
    width: float

    def overlaps(self, other: "_Score") -> bool:
        # Exact equality on a single axis permits ordinary weak dominance.
        return (self.width > 0 or other.width > 0) and (
            self.center - self.width <= other.center + other.width
            and other.center - other.width <= self.center + self.width
        )


def _score(row: ShaftFitRecord, key: str, spec: Objective) -> _Score:
    center = _metric(row, key)
    width = 0.0 if spec.half_width is None else _metric(row, spec.half_width)
    if width < 0 or not math.isfinite(abs(center) + width):
        raise ValueError(f"Invalid uncertainty interval for {key}")
    return _Score(center if spec.direction == "max" else -center, width)


Scores = dict[str, dict[str, _Score]]


def _scores(rows: Rows, objectives: Mapping[str, Objective], reference: Rows) -> Scores:
    if not isinstance(rows, Mapping) or rows.keys() != reference.keys():
        raise ValueError("Refinement requires the same candidate IDs")
    result: Scores = {}
    first = next(iter(reference.values()))
    for name, row in rows.items():
        if not isinstance(row, ShaftFitRecord) or row.schema_version != 2:
            raise ValueError("Expected ShaftFitRecord v2")
        if row.delivery_model != first.delivery_model or row.strike != first.strike:
            raise ValueError("Mixed delivery or strike assumptions")
        if row.parameters != reference[name].parameters:
            raise ValueError(f"Design changed during refinement: {name}")
        result[name] = {k: _score(row, k, spec) for k, spec in objectives.items()}
    return result


def _flips(coarse: Scores, fine: Scores) -> set[tuple[str, str]]:
    flipped: set[tuple[str, str]] = set()
    for key in next(iter(coarse.values())):
        gate = evaluate_convergence_gate(
            {k: v[key].center for k, v in coarse.items()},
            {k: v[key].center for k, v in fine.items()},
        )
        flipped.update((min(a, b), max(a, b)) for a, b in gate.flipped_pairs)
    return flipped


def pareto_front(
    n4: Rows, objectives: Mapping[str, Objective], *, n12: Rows | None = None
) -> FitFront:
    """Compare one sweep with optional matched N=12 rows, keyed by design ID.

    A strict improvement and no loss are required at each supplied resolution.
    Closed intervals that touch, or a reversal on any axis, prevent elimination.
    Callers select eligible designs and supply consistent motion and units.
    """
    if not isinstance(n4, Mapping) or not n4 or not all(_named(i) for i in n4):
        raise ValueError("Expected named designs")
    if (
        not isinstance(objectives, Mapping)
        or not objectives
        or not all(
            _named(k) and isinstance(v, Objective) for k, v in objectives.items()
        )
    ):
        raise ValueError("Expected named objectives")
    levels = [_scores(n4, objectives, n4)]
    flipped: set[tuple[str, str]] = set()
    if n12 is not None:
        levels.append(_scores(n12, objectives, n4))
        flipped = _flips(levels[0], levels[1])
    ids = sorted(n4)
    dominated: set[str] = set()
    ties: list[Tie] = []
    for a, b in combinations(ids, 2):
        if (a, b) in flipped:
            ties.append(Tie(a, b, "n12_rank_flip"))
            continue
        if any(
            level[a][k].overlaps(level[b][k]) for level in levels for k in objectives
        ):
            ties.append(Tie(a, b, "uncertainty_overlap"))
            continue
        winners = [
            {
                a if level[a][k].center > level[b][k].center else b
                for k in objectives
                if level[a][k].center != level[b][k].center
            }
            for level in levels
        ]
        if not all(winners):
            ties.append(Tie(a, b, "identical_score"))
        elif all(w == {a} for w in winners):
            dominated.add(b)
        elif all(w == {b} for w in winners):
            dominated.add(a)
    return FitFront(
        tuple(i for i in ids if i not in dominated), tuple(ties), n12 is not None
    )
