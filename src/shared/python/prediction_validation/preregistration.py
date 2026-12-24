"""Pre-registration of the Measured Prediction Loop (MPL-2, issue #17177).

The document fixes thresholds, metrics, split and exclusions before held-out
data is read. Its sign-off block pins the digest of everything else, so an edit
after signing is detected. :meth:`PreRegistration.resolve` turns the rules into
the plain values of a :class:`ScoringProtocol`, using calibration data only.

The committed document is signed by the repository owner. Nothing in this
repository may sign it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Final, Self

from src.shared.python.prediction_validation.errors import (
    ContractError,
    PreRegistrationError,
)
from src.shared.python.prediction_validation.gate_statistics import (
    shared_baseline_correlation,
)
from src.shared.python.prediction_validation.measurement import (
    MIN_SHOTS_PER_CONDITION,
)
from src.shared.python.prediction_validation.plausible_values import (
    PlausibleRange,
    require_ceilings,
    require_ranges,
)
from src.shared.python.prediction_validation.protocol import (
    CALIBRATION_SD,
    DECLARED_SD,
    MIN_BAND_DRAWS,
    MIN_CLUSTERS_FLOOR,
    MIN_UNITS_FLOOR,
    NULL_CHANGE_SD,
    REPEAT_BLOCK_SD,
    STUDENT_T,
    SYNTHETIC_SD,
    GateSettings,
    ResolvedThreshold,
    ScoringProtocol,
    require_coherent_promotion,
    require_correlation,
    require_derived_comparisons,
    require_resolved_tails,
    require_test_family,
    require_width_ratio,
    require_yield,
)
from src.shared.python.prediction_validation.schema_validation import (
    validate_document,
)
from src.shared.python.prediction_validation.sign_off import (
    SignedRecord,
    SignOff,
    SignOffStatus,
    read_signed_document,
    with_signature,
)
from src.shared.python.prediction_validation.vocabulary import (
    ContractRecord,
    EvidenceRung,
    SplitMode,
    is_scorable_quantity,
    require_count,
    require_enum,
    require_finite,
    require_open_fraction,
    require_positive,
    require_sha256,
    require_text,
    require_text_tuple,
    require_unit_mapping,
)

__all__ = [
    "BASELINES",
    "DEFAULT_PREREGISTRATION_PATH",
    "METRICS",
    "MIN_FREEDOM_FLOOR",
    "PREREGISTRATION_SCHEMA_NAME",
    "SHARED_CALIBRATION_MEAN",
    "ExclusionRule",
    "GateRules",
    "KinematicRegressionRule",
    "PairedStudyRules",
    "PreRegistration",
    "RungRule",
    "SignOff",
    "SignOffStatus",
    "SplitRule",
    "ThresholdRule",
    "load_preregistration",
    "signed_document",
]

DEFAULT_PREREGISTRATION_PATH: Final = (
    Path(__file__).resolve().parents[3]
    / "config"
    / "prediction_validation_preregistration.json"
)
PREREGISTRATION_SCHEMA_NAME: Final = "prediction-preregistration-v1"

#: Every prediction must beat exactly these on the same held-out units.
BASELINES: Final[frozenset[str]] = frozenset({"no_change", "kinematic_regression"})
METRICS: Final[frozenset[str]] = frozenset(
    {
        "rmse",
        "mae",
        "bias",
        "sign_agreement",
        "interval_coverage",
        "skill_vs_no_change",
        "skill_vs_kinematic_regression",
    }
)

#: Correlation rule for changes measured from one calibration mean: with ``n``
#: shots behind the smallest mean, single shots share ``1 / (1 + n)``.
SHARED_CALIBRATION_MEAN: Final = "shared_calibration_mean"

#: One null change alone gives a noise that is off by any factor.
MIN_FREEDOM_FLOOR: Final = 2

_FIT_ON_CALIBRATION: Final = "calibration_only"
_REPEATABILITY_RULES: Final[frozenset[str]] = frozenset({CALIBRATION_SD, DECLARED_SD})
#: The bench rung checks a component, so it has no scored change to register.
_REGISTERED_RUNGS: Final[frozenset[str]] = frozenset(
    {EvidenceRung.SYNTHETIC, EvidenceRung.OPEN_DATA, EvidenceRung.PAIRED_STUDY}
)
_RATIONALE_GROUPS: Final[frozenset[str]] = frozenset(
    {
        "scored_quantities",
        "plausible_ranges",
        "interval_level",
        "metrics",
        "baselines",
        "kinematic_regression",
        "split",
        "exclusions",
        "thresholds",
        "gates",
        "rungs",
        "paired_study",
    }
)


def _require_unique_names(value: Iterable[str], name: str) -> tuple[str, ...]:
    names = require_text_tuple(value, name)
    if not names:
        raise ContractError(f"{name} must not be empty")
    if len(set(names)) != len(names):
        raise ContractError(f"{name} repeats an entry: {names}")
    return names


def _require_exact_keys(value: object, expected: Iterable[str], name: str) -> None:
    wanted = set(expected)
    if not isinstance(value, Mapping) or set(value) != wanted:
        raise ContractError(f"{name} must have exactly the keys {sorted(wanted)}")


def _refuse_retired_noise_rule(document: object) -> None:
    """Say why the earlier noise rule is gone, which the JSON schema cannot."""
    rules = document.get("paired_study") if isinstance(document, Mapping) else None
    if isinstance(rules, Mapping) and rules.get("noise_rule") == REPEAT_BLOCK_SD:
        raise ContractError(
            f"noise_rule {REPEAT_BLOCK_SD!r} is retired on the paired rung: it counts "
            "offsets between blocks, which cancel in a change measured inside a block, "
            "so drift loosened the accuracy limit and widened the intervals; register "
            f"{NULL_CHANGE_SD!r}"
        )


@dataclass(frozen=True)
class KinematicRegressionRule(ContractRecord):
    """Settings of the kinematic-regression baseline.

    Attributes:
        ridge_lambda: Ridge penalty on standardised features.
        fit_on: Always ``calibration_only``.
        features: Declared feature names.
        feature_units: Unit of every feature. This is the only place that states it;
            records in another unit are refused.
        feature_ranges: Plausible range of every feature in that unit; a study file
            with a value outside is refused.
        peak_prominence_fraction: Smallest prominence of a hand-speed peak, as a
            fraction of the largest speed, for the feature extraction to accept it.
    """

    ridge_lambda: float
    fit_on: str
    features: tuple[str, ...]
    feature_units: Mapping[str, str] = field(hash=False)
    feature_ranges: Mapping[str, PlausibleRange] = field(hash=False)
    peak_prominence_fraction: float

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        penalty = require_finite(self.ridge_lambda, "ridge_lambda")
        if penalty < 0.0:
            raise ContractError("ridge_lambda must not be negative")
        if self.fit_on != _FIT_ON_CALIBRATION:
            raise ContractError(
                f"fit_on must be {_FIT_ON_CALIBRATION!r}, got {self.fit_on!r}"
            )
        features = _require_unique_names(self.features, "features")
        self._normalise(
            ridge_lambda=penalty,
            features=features,
            feature_units=require_unit_mapping(
                self.feature_units, features, "feature_units"
            ),
            feature_ranges=require_ranges(
                self.feature_ranges, features, "feature_ranges"
            ),
            peak_prominence_fraction=require_open_fraction(
                self.peak_prominence_fraction, "peak_prominence_fraction"
            ),
        )


@dataclass(frozen=True)
class SplitRule(ContractRecord):
    """Settings of the seeded hash split; each rung names its split mode."""

    held_out_fraction: float
    seed: int

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        self._normalise(
            held_out_fraction=require_open_fraction(
                self.held_out_fraction, "split.held_out_fraction"
            ),
            seed=require_count(self.seed, "split.seed", 0),
        )


@dataclass(frozen=True)
class ExclusionRule(ContractRecord):
    """One mechanical exclusion rule, decided before data is seen."""

    id: str
    rule: str

    def __post_init__(self) -> None:
        """Validate the fields."""
        require_text(self.id, "exclusion id")
        require_text(self.rule, "exclusion rule")


@dataclass(frozen=True)
class ThresholdRule(ContractRecord):
    """Accuracy rule of one quantity.

    Attributes:
        repeatability_source: ``calibration_within_subject_sd`` or ``declared``.
        repeatability_sd: Declared standard deviation in SI units. Null when it
            comes from calibration data, so no number looks registered that is
            not used.
        accuracy_multiplier: Largest allowed ratio of the model's RMS error to
            the noise floor of the measured changes.
    """

    repeatability_source: str
    repeatability_sd: float | None
    accuracy_multiplier: float

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        if self.repeatability_source not in _REPEATABILITY_RULES:
            raise ContractError(
                f"repeatability_source must be one of {sorted(_REPEATABILITY_RULES)}, "
                f"got {self.repeatability_source!r}"
            )
        if self.repeatability_source == DECLARED_SD:
            self._normalise(
                repeatability_sd=require_positive(
                    self.repeatability_sd, "declared repeatability_sd"
                )
            )
        elif self.repeatability_sd is not None:
            raise ContractError(f"repeatability_sd must be null for {CALIBRATION_SD}")
        self._normalise(
            accuracy_multiplier=require_positive(
                self.accuracy_multiplier, "accuracy_multiplier"
            )
        )


@dataclass(frozen=True)
class PairedStudyRules(ContractRecord):
    """Smallest study plan the paired-study rung accepts, and its noise rule.

    Attributes:
        noise_rule: Always :data:`~.protocol.NULL_CHANGE_SD`: on this rung the noise
            of every quantity comes from changes between two visits to the reference
            shaft inside one repeat block, whatever ``thresholds`` says for the
            others.
        min_null_change_degrees_of_freedom: Fewest degrees of freedom of that noise.
            Every repeat block with two valid visits gives one.
        noise_interval_rule: Always :data:`~.protocol.STUDENT_T`: intervals allow for
            a noise estimated from so few.
        min_scored_shots: Fewest scored shots in one visit to a shaft.
        min_repeat_block_yield: Smallest share of the planned repeat blocks that must
            give a null change for a quantity. Below it the quantity is blocked, so
            that calm repeat blocks cannot be left out at will.
        max_noise_sd: Noise ceiling by scored quantity: the largest admitted standard
            deviation of a null change, in SI units. Every limit is a multiple of the
            noise the calibration files show, so above this the quantity is blocked.
            Null until the owner decides, and no document with a null is signed.
        max_feature_distance: How far the mean of a kinematic feature over one
            held-out visit may lie from the golfer's calibration mean, in standard
            deviations of the golfer's calibration shots, robustly estimated. Beyond it
            the regression baseline says nothing, and the quantity is blocked.
        min_linearity_probe_sds: Smallest probe distance a study may use in the
            design check of the golfer fits.
        max_linearity_design_tolerance: Largest tolerance it may use there.
    """

    noise_rule: str
    min_null_change_degrees_of_freedom: int
    noise_interval_rule: str
    min_scored_shots: int
    min_repeat_block_yield: float
    max_noise_sd: Mapping[str, float | None] = field(hash=False)
    max_feature_distance: float
    min_linearity_probe_sds: float
    max_linearity_design_tolerance: float

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        for name, expected in (
            ("noise_rule", NULL_CHANGE_SD),
            ("noise_interval_rule", STUDENT_T),
        ):
            if getattr(self, name) != expected:
                raise ContractError(
                    f"{name} must be {expected!r}, got {getattr(self, name)!r}"
                )
        self._normalise(
            min_null_change_degrees_of_freedom=require_count(
                self.min_null_change_degrees_of_freedom,
                "min_null_change_degrees_of_freedom",
                MIN_FREEDOM_FLOOR,
            ),
            min_scored_shots=require_count(
                self.min_scored_shots, "min_scored_shots", MIN_SHOTS_PER_CONDITION
            ),
            min_repeat_block_yield=require_yield(
                self.min_repeat_block_yield, "min_repeat_block_yield"
            ),
            max_noise_sd=require_ceilings(self.max_noise_sd, "max_noise_sd"),
            **{
                name: require_positive(getattr(self, name), name)
                for name in (
                    "max_feature_distance",
                    "min_linearity_probe_sds",
                    "max_linearity_design_tolerance",
                )
            },
        )


@dataclass(frozen=True)
class GateRules(ContractRecord):
    """Statistical settings shared by every rung; see :class:`GateSettings`."""

    baseline_test_confidence: float
    coverage_band_confidence: float
    coverage_band_draws: int
    coverage_band_seed: int
    max_interval_width_ratio: float
    baseline_test_family: str
    min_yield: float
    promotion_rule: str
    derived_comparisons: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        self._normalise(
            baseline_test_confidence=require_open_fraction(
                self.baseline_test_confidence, "baseline_test_confidence"
            ),
            coverage_band_confidence=require_open_fraction(
                self.coverage_band_confidence, "coverage_band_confidence"
            ),
            coverage_band_draws=require_count(
                self.coverage_band_draws, "coverage_band_draws", MIN_BAND_DRAWS
            ),
            coverage_band_seed=require_count(
                self.coverage_band_seed, "coverage_band_seed", 0
            ),
            max_interval_width_ratio=require_width_ratio(
                self.max_interval_width_ratio, "max_interval_width_ratio"
            ),
            baseline_test_family=require_test_family(self.baseline_test_family),
            min_yield=require_yield(self.min_yield, "min_yield"),
            promotion_rule=require_coherent_promotion(
                self.promotion_rule, self.baseline_test_family
            ),
            derived_comparisons=require_derived_comparisons(self.derived_comparisons),
        )


@dataclass(frozen=True)
class RungRule(ContractRecord):
    """What counts as a unit and as an independent cluster on one rung.

    Attributes:
        scored_unit: What one scored unit is.
        cluster: What one independent cluster is.
        min_units: Fewest units per quantity for a verdict.
        min_clusters: Fewest clusters per quantity for a verdict.
        within_cluster_correlation: Correlation of the errors of two units of one
            cluster under a calibrated model, or
            :data:`SHARED_CALIBRATION_MEAN` to compute it from the calibration
            shot counts.
        split_mode: How this rung separates calibration from held-out units.
        split_digest: Digest of the declared split plan. Null for a hash split,
            which follows from the ``split`` settings, and until the plan of a
            declared split is recorded; a measured rung is not scored without it.
    """

    scored_unit: str
    cluster: str
    min_units: int
    min_clusters: int
    within_cluster_correlation: float | str
    split_mode: SplitMode
    split_digest: str | None

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        require_text(self.scored_unit, "scored_unit")
        require_text(self.cluster, "cluster")
        self._normalise(
            min_units=require_count(self.min_units, "min_units", MIN_UNITS_FLOOR),
            min_clusters=require_count(
                self.min_clusters, "min_clusters", MIN_CLUSTERS_FLOOR
            ),
            split_mode=require_enum(SplitMode, self.split_mode, "split_mode"),
        )
        if self.within_cluster_correlation != SHARED_CALIBRATION_MEAN:
            self._normalise(
                within_cluster_correlation=require_correlation(
                    self.within_cluster_correlation, "within_cluster_correlation"
                )
            )
        if self.split_digest is not None:
            require_sha256(self.split_digest, "split_digest")
            if self.split_mode is not SplitMode.DECLARED_BY_DESIGN:
                raise ContractError(
                    f"split_digest must be null for the {self.split_mode} split"
                )

    def resolved_correlation(self, smallest_reference_count: int | None) -> float:
        """Return the correlation as a number.

        Raises:
            PreRegistrationError: If the rule needs a shot count and has none.
        """
        value = self.within_cluster_correlation
        if value != SHARED_CALIBRATION_MEAN:
            return require_correlation(value, "within_cluster_correlation")
        if smallest_reference_count is None:
            raise PreRegistrationError(
                f"{SHARED_CALIBRATION_MEAN} needs the smallest calibration shot count"
            )
        return shared_baseline_correlation(smallest_reference_count, 1)


@dataclass(frozen=True)
class PreRegistration(SignedRecord):
    """Rules fixed before any held-out unit is scored.

    Attributes:
        protocol_id: Identifier of the protocol.
        status_note: What the owner should know before signing.
        scored_quantities: Measurable outcomes that will be scored.
        plausible_ranges: Lowest and highest value of every scored quantity that a
            study file may hold, in SI units.
        interval_level: Nominal level of the predictive intervals.
        metrics: Reported metrics, from :data:`METRICS`.
        baselines: Exactly :data:`BASELINES`.
        kinematic_regression: Settings of the regression baseline.
        split: Hash-split settings.
        exclusions: Exclusion rules.
        thresholds: One accuracy rule per scored quantity.
        gates: Statistical settings.
        rungs: Unit, cluster and sample-size rules per evidence rung.
        paired_study: Smallest accepted study plan and its noise rule.
        rationale: Reasons and limits of every rule group.
        sign_off: The only block outside :meth:`body_digest`.
    """

    schema: ClassVar[str] = "ud-prediction-preregistration/v1"
    document_kind: ClassVar[str] = "pre-registration"
    name_field: ClassVar[str] = "protocol_id"

    protocol_id: str
    status_note: str
    scored_quantities: tuple[str, ...]
    plausible_ranges: Mapping[str, PlausibleRange]
    interval_level: float
    metrics: tuple[str, ...]
    baselines: tuple[str, ...]
    kinematic_regression: KinematicRegressionRule
    split: SplitRule
    exclusions: tuple[ExclusionRule, ...]
    thresholds: Mapping[str, ThresholdRule]
    gates: GateRules
    rungs: Mapping[str, RungRule]
    paired_study: PairedStudyRules
    rationale: Mapping[str, str]

    def __post_init__(self) -> None:
        """Validate the rules against each other."""
        require_text(self.protocol_id, "protocol_id")
        require_text(self.status_note, "status_note")
        quantities = _require_unique_names(self.scored_quantities, "scored_quantities")
        refused = [name for name in quantities if not is_scorable_quantity(name)]
        if refused:
            raise ContractError(f"not scored quantities: {refused}")
        metrics = _require_unique_names(self.metrics, "metrics")
        if not METRICS.issuperset(metrics):
            raise ContractError(f"metrics must be among {sorted(METRICS)}")
        baselines = _require_unique_names(self.baselines, "baselines")
        if set(baselines) != BASELINES:
            raise ContractError(f"baselines must be exactly {sorted(BASELINES)}")
        require_resolved_tails(
            self.gates.coverage_band_draws,
            self.gates.coverage_band_confidence,
            len(quantities),
        )
        exclusions = tuple(self.exclusions)
        _require_unique_names([item.id for item in exclusions], "exclusion ids")
        _require_exact_keys(self.thresholds, quantities, "thresholds")
        ceilings = self.paired_study.max_noise_sd
        _require_exact_keys(ceilings, quantities, "paired_study.max_noise_sd")
        _require_exact_keys(self.rungs, _REGISTERED_RUNGS, "rungs")
        _require_exact_keys(self.rationale, _RATIONALE_GROUPS, "rationale")
        for group, sentence in self.rationale.items():
            require_text(sentence, f"rationale[{group!r}]")
        self._normalise(
            scored_quantities=quantities,
            plausible_ranges=require_ranges(
                self.plausible_ranges, quantities, "plausible_ranges"
            ),
            interval_level=require_open_fraction(self.interval_level, "interval_level"),
            metrics=metrics,
            baselines=baselines,
            exclusions=exclusions,
            thresholds=MappingProxyType(dict(self.thresholds)),
            rungs=MappingProxyType(dict(self.rungs)),
            rationale=MappingProxyType(dict(self.rationale)),
        )

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> Self:
        """Build the record from a JSON document.

        The sign-off is parsed but not verified; see :meth:`verify_pin`.

        Raises:
            PreRegistrationError: If the document violates the JSON schema or
                any rule of this class.
        """
        try:
            _refuse_retired_noise_rule(document)
            validate_document(PREREGISTRATION_SCHEMA_NAME, document)
            return super().from_dict(document)
        except ContractError as exc:
            raise PreRegistrationError(f"malformed pre-registration: {exc}") from exc

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        return values | {
            "kinematic_regression": KinematicRegressionRule.from_dict(
                values["kinematic_regression"]
            ),
            "split": SplitRule.from_dict(values["split"]),
            "exclusions": ExclusionRule._decode_many(
                values["exclusions"], "exclusions"
            ),
            "thresholds": {
                name: ThresholdRule.from_dict(rule)
                for name, rule in values["thresholds"].items()
            },
            "gates": GateRules.from_dict(values["gates"]),
            "rungs": {
                name: RungRule.from_dict(rule) for name, rule in values["rungs"].items()
            },
            "paired_study": PairedStudyRules.from_dict(values["paired_study"]),
            "sign_off": SignOff.from_dict(values["sign_off"]),
        }

    @property
    def open_noise_ceilings(self) -> tuple[str, ...]:
        """Quantities whose noise ceiling the owner has not decided, sorted."""
        ceilings = self.paired_study.max_noise_sd
        return tuple(name for name, value in ceilings.items() if value is None)

    def _sign_off_problem(self) -> str | None:
        """Also refuse a signature over an open noise ceiling."""
        problem = super()._sign_off_problem()
        if problem is None and self.sign_off.status is SignOffStatus.SIGNED:
            return self.ceiling_problem()
        return problem

    def ceiling_problem(self) -> str | None:
        """Return which noise ceilings are missing or useless before signing.

        A ceiling at or above the width of its plausible range can never
        block a quantity, because no null change of values inside the range
        has a standard deviation that large.
        """
        if self.open_noise_ceilings:
            return (
                "paired_study.max_noise_sd is null for "
                f"{', '.join(self.open_noise_ceilings)}; decide every noise ceiling "
                "before signing (step 3 of the paired study runbook)"
            )
        for name, ceiling in self.paired_study.max_noise_sd.items():
            if ceiling is None:
                continue
            allowed = self.plausible_ranges[name]
            width = allowed.highest - allowed.lowest
            if ceiling >= width:
                return (
                    f"paired_study.max_noise_sd[{name!r}] {ceiling:g} is at or "
                    f"above the width {width:g} of its plausible range, so it "
                    "can never block a quantity"
                )
        return None

    def resolve(
        self,
        rung: EvidenceRung | str,
        split_digest: str,
        repeatability: Mapping[str, float],
        *,
        smallest_reference_count: int | None = None,
        degrees_of_freedom: Mapping[str, int] | None = None,
    ) -> ScoringProtocol:
        """Resolve the rules into the values the scorecard may use.

        A draft resolves to an unsigned protocol, whose ``scoring_blockers``
        stop every rung except the synthetic one.

        Args:
            rung: Evidence rung of the scoring run.
            split_digest: Digest of the split plan.
            repeatability: Standard deviation per quantity in SI units, from
                calibration data, or the known noise of a synthetic study.
            smallest_reference_count: Fewest calibration shots behind a reference
                mean; needed only by a rung whose correlation is computed.
            degrees_of_freedom: Of each repeatability; needed by the paired-study
                rung, whose noise is an estimate, and by no other.

        Raises:
            PreRegistrationError: If the sign-off is invalid, the rung is not
                registered, the split digest is malformed, or a needed
                repeatability is missing, non-finite or not positive.
        """
        self.verify_pin()
        try:
            evidence_rung = require_enum(EvidenceRung, rung, "rung")
            require_sha256(split_digest, "split_digest")
        except ContractError as exc:
            raise PreRegistrationError(str(exc)) from exc
        rung_rule = self.rungs.get(evidence_rung.value)
        if rung_rule is None:
            raise PreRegistrationError(f"rung {evidence_rung.value} is not registered")
        return ScoringProtocol(
            protocol_id=self.protocol_id,
            preregistration_digest=self.body_digest(),
            signed=self.is_signed,
            evidence_rung=evidence_rung,
            scored_quantities=self.scored_quantities,
            interval_level=self.interval_level,
            baselines=self.baselines,
            ridge_lambda=self.kinematic_regression.ridge_lambda,
            thresholds=tuple(
                self._resolve_threshold(
                    name, evidence_rung, repeatability, degrees_of_freedom or {}
                )
                for name in self.scored_quantities
            ),
            gates=GateSettings(
                min_units=rung_rule.min_units,
                min_clusters=rung_rule.min_clusters,
                baseline_test_confidence=self.gates.baseline_test_confidence,
                coverage_band_confidence=self.gates.coverage_band_confidence,
                coverage_band_draws=self.gates.coverage_band_draws,
                coverage_band_seed=self.gates.coverage_band_seed,
                within_cluster_correlation=rung_rule.resolved_correlation(
                    smallest_reference_count
                ),
                max_interval_width_ratio=self.gates.max_interval_width_ratio,
                baseline_test_family=self.gates.baseline_test_family,
                min_yield=self.gates.min_yield,
                promotion_rule=self.gates.promotion_rule,
                derived_comparisons=self.gates.derived_comparisons,
            ),
            split_digest=split_digest,
            scored_unit=rung_rule.scored_unit,
            cluster=rung_rule.cluster,
        )

    def _resolve_threshold(
        self,
        quantity: str,
        rung: EvidenceRung,
        repeatability: Mapping[str, float],
        degrees_of_freedom: Mapping[str, int],
    ) -> ResolvedThreshold:
        rule = self.thresholds[quantity]
        source = rule.repeatability_source
        value: object = rule.repeatability_sd
        if rung is EvidenceRung.SYNTHETIC:
            source = SYNTHETIC_SD
        elif rung is EvidenceRung.PAIRED_STUDY:
            source = self.paired_study.noise_rule
        if source != DECLARED_SD:
            value = repeatability.get(quantity)
        try:
            deviation = require_positive(value, f"{source} repeatability")
        except ContractError as exc:
            raise PreRegistrationError(f"{quantity}: {exc}") from exc
        return ResolvedThreshold(
            quantity=quantity,
            repeatability_sd=deviation,
            repeatability_source=source,
            accuracy_multiplier=rule.accuracy_multiplier,
            degrees_of_freedom=degrees_of_freedom.get(quantity),
        )


def load_preregistration(path: Path | None = None) -> PreRegistration:
    """Load a pre-registration and verify its sign-off block.

    Args:
        path: Document location; defaults to
            :data:`DEFAULT_PREREGISTRATION_PATH`.

    Raises:
        PreRegistrationError: If the file cannot be read, is malformed, or its
            sign-off block is invalid.
    """
    source = DEFAULT_PREREGISTRATION_PATH if path is None else path
    record = PreRegistration.from_dict(
        read_signed_document(source, PreRegistration.document_kind)
    )
    record.verify_pin()
    return record


def signed_document(
    document: Mapping[str, Any], *, signed_by: str, signed_on: str
) -> dict[str, Any]:
    """Return a signed and pinned copy; any earlier sign-off is replaced.

    For the repository owner, and for building signed fixtures in tests. No
    code in this repository may apply it to the committed document.

    Args:
        document: Pre-registration document.
        signed_by: Who accepts the rules.
        signed_on: Date of acceptance, ``YYYY-MM-DD``.

    Raises:
        PreRegistrationError: If the document, signer or date is invalid.
    """
    signed = with_signature(
        document,
        PreRegistration.from_dict(document).body_digest(),
        signed_by=signed_by,
        signed_on=signed_on,
    )
    PreRegistration.from_dict(signed).verify_pin()
    return signed
