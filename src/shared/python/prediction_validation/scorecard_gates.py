"""Gates of a scorecard and the result of one quantity (epic #17175, MPL-10).

Each gate is one comparison of a measured number with a limit the pre-registration
fixed. A :class:`QuantityResult` recomputes its verdict and compares every gate with
the metrics beside it, so an edited document is refused when it is read.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Final, Self

from src.shared.python.prediction_validation.baselines import (
    DERIVED_BASELINES,
    REQUIRED_BASELINES,
)
from src.shared.python.prediction_validation.errors import (
    ContractError,
)
from src.shared.python.prediction_validation.scoring import (
    CONSISTENCY_TOLERANCE,
    QuantityMetrics,
)
from src.shared.python.prediction_validation.vocabulary import (
    ContractRecord,
    ScorecardVerdict,
    require_count,
    require_enum,
    require_finite,
    require_pair,
    require_records,
    require_scored_unit,
    require_text,
)

__all__ = [
    "ACCURACY",
    "BEATS_PREFIX",
    "INTERVAL_COVERAGE",
    "INTERVAL_SHARPNESS",
    "MIN_CLUSTERS",
    "MIN_UNITS",
    "MIN_YIELD",
    "RATIO_UNIT",
    "SHARE_UNIT",
    "GateResult",
    "QuantityResult",
]

MIN_UNITS: Final = "min_units"
MIN_CLUSTERS: Final = "min_clusters"
MIN_YIELD: Final = "min_yield"
ACCURACY: Final = "accuracy"
INTERVAL_COVERAGE: Final = "interval_coverage"
INTERVAL_SHARPNESS: Final = "interval_sharpness"
BEATS_PREFIX: Final = "beats_"
_SAMPLE_SIZE_GATES: Final = frozenset({MIN_UNITS, MIN_CLUSTERS})
#: Gates that decide whether there is enough data. The yield is judged only where
#: a study plan states how many targets there should have been.
_ENOUGH_DATA_GATES: Final = _SAMPLE_SIZE_GATES | {MIN_YIELD}
_JUDGED_GATES: Final = (
    _SAMPLE_SIZE_GATES
    | {ACCURACY, INTERVAL_COVERAGE, INTERVAL_SHARPNESS}
    | {f"{BEATS_PREFIX}{name}" for name in (*REQUIRED_BASELINES, *DERIVED_BASELINES)}
)
_UPPER_LIMIT_GATES: Final = frozenset({ACCURACY, INTERVAL_SHARPNESS})
#: Unit of a ratio of two widths.
RATIO_UNIT: Final = "times"
#: Unit of a share of planned targets.
SHARE_UNIT: Final = "of planned"


def _gate_holds(
    name: str, threshold: float | tuple[float, float], measured: float
) -> bool:
    """Apply the comparison that belongs to the gate ``name``."""
    if isinstance(threshold, tuple):
        return threshold[0] <= measured <= threshold[1]
    if name in _ENOUGH_DATA_GATES:
        return measured >= threshold
    if name in _UPPER_LIMIT_GATES:
        return measured <= threshold
    return measured > threshold


@dataclass(frozen=True)
class GateResult(ContractRecord):
    """One pre-registered rule applied to one quantity.

    Attributes:
        name: ``min_units``, ``min_clusters``, ``min_yield``, ``accuracy``,
            ``interval_coverage``, ``interval_sharpness`` or
            ``beats_<baseline>``, ``beats_doubled_prediction`` included.
        threshold: Limit; an inclusive ``(low, high)`` band for
            ``interval_coverage``.
        measured: Value compared with the limit.
        passed: Whether the rule holds; checked against the two values.
        unit: Unit of ``threshold`` and ``measured``.
        reason: The rule in words.
    """

    name: str
    threshold: float | tuple[float, float]
    measured: float
    passed: bool
    unit: str
    reason: str

    def __post_init__(self) -> None:
        """Validate the fields and the stated outcome."""
        require_text(self.name, "name")
        is_beats_gate = self.name.removeprefix(BEATS_PREFIX) not in ("", self.name)
        known = _JUDGED_GATES | _ENOUGH_DATA_GATES
        if self.name not in known and not is_beats_gate:
            raise ContractError(f"unknown gate {self.name!r}")
        require_text(self.unit, "unit")
        require_text(self.reason, "reason")
        threshold: float | tuple[float, float] = (
            require_pair(self.threshold, "threshold")
            if self.name == INTERVAL_COVERAGE
            else require_finite(self.threshold, "threshold")
        )
        measured = require_finite(self.measured, "measured")
        if self.passed is not _gate_holds(self.name, threshold, measured):
            raise ContractError(f"{self.name}: passed contradicts its own numbers")
        self._normalise(threshold=threshold, measured=measured)

    @classmethod
    def judge(
        cls,
        name: str,
        threshold: float | tuple[float, float],
        measured: float,
        unit: str,
        reason: str,
    ) -> Self:
        """Return the gate with ``passed`` computed from the two values."""
        holds = _gate_holds(name, threshold, measured)
        return cls(name, threshold, measured, holds, unit, reason)


@dataclass(frozen=True)
class QuantityResult(ContractRecord):
    """Verdict, gates and metrics of one scored quantity.

    ``insufficient_data`` carries the sample-size gates and no metrics. Every gate
    must state the numbers of the metrics and counts beside it. ``n_planned`` is
    the number of held-out targets in the study plan, or ``None`` without a plan;
    the yield ``n_units / n_planned`` is judged exactly when it is given.
    """

    quantity: str
    unit: str
    verdict: ScorecardVerdict
    n_units: int
    n_clusters: int
    n_planned: int | None
    gates: tuple[GateResult, ...]
    metrics: QuantityMetrics | None

    def __post_init__(self) -> None:
        """Validate the fields and that the verdict follows from the gates."""
        require_scored_unit(self.quantity, self.unit)
        gates = require_records(self.gates, GateResult, "gates")
        self._normalise(
            verdict=require_enum(ScorecardVerdict, self.verdict, "verdict"),
            n_units=require_count(self.n_units, "n_units", 0),
            n_clusters=require_count(self.n_clusters, "n_clusters", 0),
            gates=gates,
        )
        sample_gates = _SAMPLE_SIZE_GATES
        if self.n_planned is not None:
            self._normalise(n_planned=require_count(self.n_planned, "n_planned", 1))
            sample_gates = _ENOUGH_DATA_GATES
        names = {gate.name for gate in gates}
        if len(names) != len(gates) or names & _ENOUGH_DATA_GATES != sample_gates:
            raise ContractError(f"{self.quantity}: gates are repeated or missing")
        enough = all(g.passed for g in gates if g.name in sample_gates)
        if not enough:
            expected = ScorecardVerdict.INSUFFICIENT_DATA
            if names != sample_gates or self.metrics is not None:
                raise ContractError(
                    f"{self.quantity}: insufficient data carries no metrics"
                )
        else:
            if not names >= _JUDGED_GATES or not isinstance(
                self.metrics, QuantityMetrics
            ):
                raise ContractError(
                    f"{self.quantity}: a judged quantity needs all gates and metrics"
                )
            expected = (
                ScorecardVerdict.PASSED
                if all(gate.passed for gate in gates)
                else ScorecardVerdict.FAILED
            )
        self._check_gate_numbers()
        if self.verdict is not expected:
            raise ContractError(
                f"{self.quantity}: verdict {self.verdict.value!r} contradicts its "
                f"gates, which give {expected.value!r}"
            )

    def _check_gate_numbers(self) -> None:
        """Refuse a gate that was judged on other numbers than the metrics."""
        stated: dict[str, tuple[float, ...]] = {
            MIN_UNITS: (self.n_units,),
            MIN_CLUSTERS: (self.n_clusters,),
        }
        if self.n_planned is not None:
            stated[MIN_YIELD] = (self.n_units / self.n_planned,)
        metrics = self.metrics
        if metrics is not None:
            if metrics.coverage.n_units != self.n_units or any(
                item.mse_reduction.n_clusters != self.n_clusters
                for item in metrics.comparisons
            ):
                raise ContractError(f"{self.quantity}: metrics are for other counts")
            stated |= _judged_numbers(metrics)
        for gate in self.gates:
            if gate.name not in stated:
                raise ContractError(f"{self.quantity}: {gate.name} has no metric")
            limit = gate.threshold
            numbers = (
                gate.measured,
                *(limit if isinstance(limit, tuple) else (limit,)),
            )
            for number, metric in zip(numbers, stated[gate.name], strict=False):
                if not math.isclose(number, metric, rel_tol=CONSISTENCY_TOLERANCE):
                    raise ContractError(
                        f"{self.quantity}: gate {gate.name} contradicts the metrics"
                    )

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        return {
            **values,
            "gates": GateResult._decode_many(values["gates"], "gates"),
            "metrics": QuantityMetrics._decode_optional(values["metrics"]),
        }

    def gate(self, name: str) -> GateResult:
        """Return the gate called ``name``.

        Raises:
            ContractError: If this quantity was not judged on it.
        """
        for gate in self.gates:
            if gate.name == name:
                return gate
        raise ContractError(f"{self.quantity} has no gate {name!r}")


def _judged_numbers(metrics: QuantityMetrics) -> dict[str, tuple[float, ...]]:
    """Return ``(measured, limits...)`` per gate, as far as the metrics fix them."""
    coverage = metrics.coverage
    return {
        ACCURACY: (metrics.rmse, metrics.accuracy_multiplier * metrics.noise_floor),
        INTERVAL_COVERAGE: (coverage.n_covered, coverage.band_low, coverage.band_high),
        # The limit is a registered ratio, which the metrics do not repeat.
        INTERVAL_SHARPNESS: (metrics.interval_sharpness,),
        **{
            f"{BEATS_PREFIX}{item.baseline}": (item.mse_reduction.low, 0.0)
            for item in metrics.comparisons
        },
    }
