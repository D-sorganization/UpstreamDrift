"""Resolved scoring protocol shared by the pre-registration and the scorecard.

The pre-registration document states *rules*. Before any held-out unit is
scored those rules are resolved into the plain values in this module, using
calibration data only, so a threshold can never be chosen after the held-out
result has been seen (epic #17175, MPL-2). The scorecard resolves the rules
itself and does not accept a protocol from its caller.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

from src.shared.python.prediction_validation.errors import (
    ContractError,
    PreRegistrationError,
)
from src.shared.python.prediction_validation.gate_statistics import (
    family_wise_confidence,
    minimum_draws,
)
from src.shared.python.prediction_validation.vocabulary import (
    EvidenceRung,
    require_count,
    require_enum,
    require_finite,
    require_open_fraction,
    require_positive,
    require_text,
)

__all__ = [
    "BONFERRONI",
    "CALIBRATION_SD",
    "DECLARED_SD",
    "MIN_BAND_DRAWS",
    "MIN_CLUSTERS_FLOOR",
    "MIN_UNITS_FLOOR",
    "MIN_WIDTH_RATIO",
    "PER_QUANTITY",
    "REPEATABILITY_SOURCES",
    "REPEAT_BLOCK_SD",
    "SYNTHETIC_SD",
    "GateSettings",
    "ResolvedThreshold",
    "ScoringProtocol",
    "require_correlation",
    "require_resolved_tails",
    "require_test_family",
    "require_width_ratio",
    "require_yield",
]

#: Pooled within-cell spread of the calibration shots.
CALIBRATION_SD: Final = "calibration_within_subject_sd"
#: A value written in the pre-registration.
DECLARED_SD: Final = "declared"
#: Spread between calibration blocks on the reference shaft (paired rung only).
REPEAT_BLOCK_SD: Final = "same_shaft_repeat_blocks"
#: The noise a manufactured study was generated with.
SYNTHETIC_SD: Final = "synthetic_known"
#: Where a repeatability standard deviation may come from.
REPEATABILITY_SOURCES: Final[frozenset[str]] = frozenset(
    {CALIBRATION_SD, DECLARED_SD, REPEAT_BLOCK_SD, SYNTHETIC_SD}
)

#: Every quantity is tested against a baseline at the registered confidence.
PER_QUANTITY: Final = "per_quantity"
#: The registered confidence holds for all scored quantities together.
BONFERRONI: Final = "bonferroni_across_quantities"
_TEST_FAMILIES: Final[frozenset[str]] = frozenset({PER_QUANTITY, BONFERRONI})

# The smallest value of each count. The document, its JSON schema and the
# resolved protocol use the same ones, so a document that can be signed can also
# be resolved.
MIN_UNITS_FLOOR: Final = 1
#: One cluster has no spread between clusters.
MIN_CLUSTERS_FLOOR: Final = 2
#: Enough to resolve a 95 percent band for one quantity. More quantities need
#: more, see :func:`require_resolved_tails`.
MIN_BAND_DRAWS: Final = 4000
#: Intervals narrower than the measurement noise cannot be calibrated.
MIN_WIDTH_RATIO: Final = 1.0


def require_correlation(value: object, name: str) -> float:
    """Return ``value`` as a float in ``[0, 1]``."""
    number = require_finite(value, name)
    if not 0.0 <= number <= 1.0:
        raise ContractError(f"{name} must lie in [0, 1], got {number!r}")
    return number


def require_width_ratio(value: object, name: str) -> float:
    """Return ``value`` as a float of at least :data:`MIN_WIDTH_RATIO`."""
    number = require_finite(value, name)
    if number < MIN_WIDTH_RATIO:
        raise ContractError(f"{name} must be at least {MIN_WIDTH_RATIO}, got {number}")
    return number


def require_test_family(value: object) -> str:
    """Return ``value`` if it is :data:`PER_QUANTITY` or :data:`BONFERRONI`."""
    if not isinstance(value, str) or value not in _TEST_FAMILIES:
        raise ContractError(
            f"baseline_test_family must be one of {sorted(_TEST_FAMILIES)}, "
            f"got {value!r}"
        )
    return value


def require_yield(value: object, name: str) -> float:
    """Return ``value`` as a float in ``(0, 1]``."""
    number = require_finite(value, name)
    if not 0.0 < number <= 1.0:
        raise ContractError(f"{name} must lie in (0, 1], got {number!r}")
    return number


def require_resolved_tails(draws: int, confidence: float, n_quantities: int) -> None:
    """Refuse too few draws for the coverage bands of ``n_quantities``.

    Raises:
        ContractError: If the simulated tails would rest on too few studies.
    """
    needed = minimum_draws(family_wise_confidence(confidence, n_quantities))
    if draws < needed:
        raise ContractError(
            f"coverage_band_draws is {draws}; {n_quantities} scored quantities at "
            f"confidence {confidence:g} need at least {needed}"
        )


@dataclass(frozen=True)
class ResolvedThreshold:
    """Accuracy rule for one quantity after resolution against calibration data.

    Attributes:
        quantity: Scored quantity name.
        repeatability_sd: Shot-to-shot standard deviation in SI units.
        repeatability_source: One of :data:`REPEATABILITY_SOURCES`.
        accuracy_multiplier: The model's root-mean-square error may be at most
            this multiple of the noise floor of the measured changes.
    """

    quantity: str
    repeatability_sd: float
    repeatability_source: str
    accuracy_multiplier: float

    def __post_init__(self) -> None:
        """Validate the resolved rule; equal rules get equal digests."""
        require_text(self.quantity, "quantity")
        for name in ("repeatability_sd", "accuracy_multiplier"):
            object.__setattr__(self, name, require_positive(getattr(self, name), name))
        if self.repeatability_source not in REPEATABILITY_SOURCES:
            raise ContractError(
                f"unknown repeatability_source {self.repeatability_source!r}"
            )

    def change_noise_sd(self, n_baseline: int, n_intervention: int) -> float:
        """Standard error of a measured mean difference under this repeatability.

        Args:
            n_baseline: Shots averaged in the baseline condition.
            n_intervention: Shots averaged in the intervention condition.

        Returns:
            ``sd * sqrt(1 / n_baseline + 1 / n_intervention)``.
        """
        if n_baseline < 1 or n_intervention < 1:
            raise ContractError("shot counts must be at least one per condition")
        return self.repeatability_sd * math.sqrt(1 / n_baseline + 1 / n_intervention)


@dataclass(frozen=True, kw_only=True)
class GateSettings:
    """Sample-size and statistical settings fixed by the pre-registration.

    Attributes:
        min_units: Fewest scored units per quantity for a verdict other than
            ``insufficient_data``.
        min_clusters: Fewest independent clusters (subjects, or blocks when a
            study has one subject).
        baseline_test_confidence: Two-sided confidence of the interval on the
            squared-error reduction against each baseline.
        coverage_band_confidence: Confidence of the coverage bands of all scored
            quantities together.
        coverage_band_draws: Simulated studies behind each band.
        coverage_band_seed: Seed of that simulation.
        within_cluster_correlation: Correlation of the errors of two units of one
            cluster under a calibrated model.
        max_interval_width_ratio: Largest accepted median width of the predictive
            intervals, in multiples of the width that shot noise alone requires.
        baseline_test_family: Whether ``baseline_test_confidence`` holds per
            quantity or for all scored quantities together.
        min_yield: Smallest share of the planned held-out targets of a quantity
            that must be scored. Applied where a study plan states the targets.
    """

    min_units: int
    min_clusters: int
    baseline_test_confidence: float
    coverage_band_confidence: float
    coverage_band_draws: int
    coverage_band_seed: int
    within_cluster_correlation: float
    max_interval_width_ratio: float
    baseline_test_family: str
    min_yield: float

    def __post_init__(self) -> None:
        """Validate and normalise the settings."""
        checked = {
            "min_units": require_count(self.min_units, "min_units", MIN_UNITS_FLOOR),
            "min_clusters": require_count(
                self.min_clusters, "min_clusters", MIN_CLUSTERS_FLOOR
            ),
            "baseline_test_confidence": require_open_fraction(
                self.baseline_test_confidence, "baseline_test_confidence"
            ),
            "coverage_band_confidence": require_open_fraction(
                self.coverage_band_confidence, "coverage_band_confidence"
            ),
            "coverage_band_draws": require_count(
                self.coverage_band_draws, "coverage_band_draws", MIN_BAND_DRAWS
            ),
            "coverage_band_seed": require_count(
                self.coverage_band_seed, "coverage_band_seed", 0
            ),
            "within_cluster_correlation": require_correlation(
                self.within_cluster_correlation, "within_cluster_correlation"
            ),
            "max_interval_width_ratio": require_width_ratio(
                self.max_interval_width_ratio, "max_interval_width_ratio"
            ),
            "baseline_test_family": require_test_family(self.baseline_test_family),
            "min_yield": require_yield(self.min_yield, "min_yield"),
        }
        for name, value in checked.items():
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class ScoringProtocol:
    """Every rule of one scoring run, resolved before held-out data is read.

    Attributes:
        protocol_id: Identifier of the pre-registered protocol.
        preregistration_digest: Body digest of the pre-registration document.
        signed: True only when the document is signed and its pin was verified.
        evidence_rung: The rung this scoring run belongs to.
        scored_quantities: Quantities that will be scored.
        interval_level: Nominal level of the predictive intervals.
        baselines: Baseline names that the model must beat.
        ridge_lambda: Penalty of the kinematic-regression baseline.
        thresholds: One resolved accuracy rule per scored quantity.
        gates: Sample-size and statistical settings.
        split_digest: Digest of the split plan the held-out units come from.
        scored_unit: What counts as one unit on this rung.
        cluster: What counts as one independent cluster on this rung.

    Raises:
        ContractError: On inconsistent rules, or ``synthetic_known``
            repeatability outside the synthetic rung.
    """

    protocol_id: str
    preregistration_digest: str
    signed: bool
    evidence_rung: EvidenceRung
    scored_quantities: tuple[str, ...]
    interval_level: float
    baselines: tuple[str, ...]
    ridge_lambda: float
    thresholds: tuple[ResolvedThreshold, ...]
    gates: GateSettings
    split_digest: str
    scored_unit: str
    cluster: str

    def __post_init__(self) -> None:
        """Validate internal consistency."""
        for name in (
            "protocol_id",
            "preregistration_digest",
            "split_digest",
            "scored_unit",
            "cluster",
        ):
            require_text(getattr(self, name), name)
        rung = require_enum(EvidenceRung, self.evidence_rung, "evidence_rung")
        if not self.scored_quantities:
            raise ContractError("at least one scored quantity is required")
        ridge_lambda = require_finite(self.ridge_lambda, "ridge_lambda")
        if ridge_lambda < 0.0:
            raise ContractError("ridge_lambda must be a finite non-negative number")
        level = require_open_fraction(self.interval_level, "interval_level")
        object.__setattr__(self, "evidence_rung", rung)
        object.__setattr__(self, "ridge_lambda", ridge_lambda)
        object.__setattr__(self, "interval_level", level)
        covered = [threshold.quantity for threshold in self.thresholds]
        if sorted(covered) != sorted(self.scored_quantities):
            raise ContractError(
                "thresholds must cover each scored quantity exactly once: "
                f"quantities={sorted(self.scored_quantities)} thresholds={sorted(covered)}"
            )
        if rung is not EvidenceRung.SYNTHETIC and any(
            item.repeatability_source == SYNTHETIC_SD for item in self.thresholds
        ):
            raise ContractError(
                f"{SYNTHETIC_SD} repeatability exists on the synthetic rung only, "
                f"not on {rung.value}"
            )
        if any(
            (item.repeatability_source == REPEAT_BLOCK_SD)
            is not (rung is EvidenceRung.PAIRED_STUDY)
            for item in self.thresholds
        ):
            raise ContractError(
                f"{REPEAT_BLOCK_SD} repeatability belongs to the paired-study rung "
                f"and to no other; the rung is {rung.value}"
            )
        require_resolved_tails(
            self.gates.coverage_band_draws,
            self.gates.coverage_band_confidence,
            len(self.scored_quantities),
        )

    @property
    def quantity_band_confidence(self) -> float:
        """Confidence of one quantity's coverage band.

        A correct model then fails the coverage gate of any quantity at all with
        at most the registered probability.
        """
        return family_wise_confidence(
            self.gates.coverage_band_confidence, len(self.scored_quantities)
        )

    @property
    def quantity_baseline_confidence(self) -> float:
        """Confidence of one quantity's interval against a baseline."""
        confidence = self.gates.baseline_test_confidence
        if self.gates.baseline_test_family == PER_QUANTITY:
            return confidence
        return family_wise_confidence(confidence, len(self.scored_quantities))

    def threshold_for(self, quantity: str) -> ResolvedThreshold:
        """Return the resolved accuracy rule for ``quantity``.

        Raises:
            ContractError: If the quantity is not part of this protocol.
        """
        for threshold in self.thresholds:
            if threshold.quantity == quantity:
                return threshold
        raise ContractError(f"quantity {quantity!r} is not part of this protocol")

    def scoring_blockers(self) -> tuple[str, ...]:
        """Reasons this protocol may not be used to score measured data.

        A synthetic run may proceed on an unsigned draft because nothing it
        produces can support a claim. Every other rung needs the owner's
        signature and a verified pin.
        """
        if self.evidence_rung is EvidenceRung.SYNTHETIC or self.signed:
            return ()
        return (
            f"pre-registration {self.protocol_id} is not signed and pinned; "
            f"rung {self.evidence_rung.value} cannot be scored",
        )

    def require_scorable(self) -> None:
        """Raise :class:`PreRegistrationError` if :meth:`scoring_blockers` is non-empty."""
        blockers = self.scoring_blockers()
        if blockers:
            raise PreRegistrationError("; ".join(blockers))
