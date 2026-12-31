"""Prediction receipts: predicted outcome changes, or the reasons there are none.

The two receipt states exclude each other. A ``blocked`` receipt has blockers
and no number that a run would have produced. A ``predicted`` receipt has
changes, exactly one claim per change, and no blocker. A ``validated`` claim is
refused unless the receipt also names the promoting scorecard, so an ordinary
prediction path cannot publish one by accident.

A receipt object or document proves nothing about its tier: both can be written by
hand. Only :func:`~.scorecard.promote_receipt` decides a tier, and whoever doubts a
validated receipt runs it again on the study's records.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar, Final, Self

from src.shared.python.prediction_validation.claim_record import ClaimRecord
from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.intervention import InterventionSpec
from src.shared.python.prediction_validation.vocabulary import (
    ADMITTED_ADAPTATION_ASSUMPTIONS,
    LEAST_SQUARES_FIT,
    PROMOTING_RUNGS,
    AdaptationAssumption,
    ClaimTier,
    ContractRecord,
    EvidenceRung,
    PredictionStatus,
    is_scorable_quantity,
    require_count,
    require_enum,
    require_finite,
    require_finite_mapping,
    require_pair,
    require_parameter_source,
    require_records,
    require_scored_unit,
    require_sha256,
    require_text,
    require_text_tuple,
)

__all__ = [
    "HistoricalError",
    "NoiseModel",
    "PredictedChange",
    "PredictionReceipt",
    "PromotionEvidence",
    "StageProvenance",
    "require_fit_quality",
]

#: Rounding allowance when checking ``change`` against the two values.
_CHANGE_TOLERANCE: Final = 1e-9
_ZERO_INTERVAL: Final = (0.0, 0.0)
#: Description of a fit; documents written before it existed do not carry it.
_FIT_FIELDS: Final = (
    "n_calibration_units",
    "reduced_chi_square",
    "scale_degrees_of_freedom",
)


@dataclass(frozen=True)
class StageProvenance(ContractRecord):
    """Model identity and input digest of one stage of the outcome chain."""

    stage: str
    model_id: str
    model_version: str
    inputs_digest: str
    notes: str = ""

    def __post_init__(self) -> None:
        """Validate the fields."""
        for name in ("stage", "model_id", "model_version"):
            require_text(getattr(self, name), name)
        require_sha256(self.inputs_digest, "inputs_digest")
        if not isinstance(self.notes, str):
            raise ContractError(f"notes must be a string, got {self.notes!r}")


@dataclass(frozen=True)
class HistoricalError(ContractRecord):
    """Error a past scorecard measured for the same quantity."""

    scorecard_digest: str
    evidence_rung: EvidenceRung
    rmse: float
    n_units: int

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        require_sha256(self.scorecard_digest, "scorecard_digest")
        rmse = require_finite(self.rmse, "rmse")
        if rmse < 0.0:
            raise ContractError(f"rmse must not be negative, got {rmse}")
        self._normalise(
            evidence_rung=require_enum(
                EvidenceRung, self.evidence_rung, "evidence_rung"
            ),
            rmse=rmse,
            n_units=require_count(self.n_units, "n_units", 1),
        )


@dataclass(frozen=True)
class PromotionEvidence(ContractRecord):
    """Scorecard that supports the ``validated`` claims on a receipt.

    Raises:
        ContractError: If the evidence rung cannot promote a claim.
    """

    scorecard_digest: str
    evidence_rung: EvidenceRung

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        require_sha256(self.scorecard_digest, "scorecard_digest")
        rung = require_enum(EvidenceRung, self.evidence_rung, "evidence_rung")
        if rung not in PROMOTING_RUNGS:
            raise ContractError(f"evidence rung {rung.value!r} cannot promote a claim")
        self._normalise(evidence_rung=rung)


@dataclass(frozen=True)
class NoiseModel(ContractRecord):
    """Shot counts and per-shot repeatability behind a predictive interval.

    Attributes:
        shots_baseline: Shots averaged in the baseline condition.
        shots_intervention: Shots averaged in the intervention condition.
        repeatability_sd: Per-shot standard deviation by quantity, in SI units.
        degrees_of_freedom: Of each of these numbers if they were estimated;
            ``None`` if they count as known. Documents leave ``None`` out.
    """

    shots_baseline: int
    shots_intervention: int
    repeatability_sd: Mapping[str, float] = field(hash=False)
    degrees_of_freedom: Mapping[str, int] | None = field(default=None, hash=False)

    def __post_init__(self) -> None:
        """Validate and freeze the fields."""
        spread = require_finite_mapping(self.repeatability_sd, "repeatability_sd")
        for name, value in spread.items():
            if not is_scorable_quantity(name):
                raise ContractError(f"repeatability_sd names unscored {name!r}")
            if value < 0.0:
                raise ContractError(f"repeatability_sd[{name!r}] must not be negative")
        self._normalise(
            shots_baseline=require_count(self.shots_baseline, "shots_baseline", 1),
            shots_intervention=require_count(
                self.shots_intervention, "shots_intervention", 1
            ),
            repeatability_sd=spread,
        )
        if self.degrees_of_freedom is not None:
            self._normalise(degrees_of_freedom=self._checked_freedom(set(spread)))

    def _checked_freedom(self, quantities: set[str]) -> Mapping[str, int]:
        freedom = self.degrees_of_freedom
        if not isinstance(freedom, Mapping) or set(freedom) != quantities:
            raise ContractError(
                "degrees_of_freedom must cover exactly the quantities of "
                "repeatability_sd"
            )
        return MappingProxyType(
            {
                name: require_count(freedom[name], f"degrees_of_freedom[{name!r}]", 1)
                for name in freedom
            }
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the record as plain JSON types, without unset fields."""
        document = super().to_dict()
        if self.degrees_of_freedom is None:
            del document["degrees_of_freedom"]
        return document

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> Self:
        """Build the record; ``degrees_of_freedom`` may be absent.

        Raises:
            ContractError: As for the base record.
        """
        if isinstance(document, Mapping):
            document = {"degrees_of_freedom": None, **document}
        return super().from_dict(document)


def _level(value: object) -> float:
    level = require_finite(value, "interval_level")
    if not 0.0 < level < 1.0:
        raise ContractError(f"interval_level must be inside (0, 1), got {level}")
    return level


@dataclass(frozen=True)
class PredictedChange(ContractRecord):
    """Predicted change of one scored quantity, in SI units.

    Attributes:
        quantity: Scored quantity name.
        unit: Its canonical SI unit.
        baseline_value: Outcome under the baseline condition.
        predicted_value: Outcome under the intervention condition.
        change: ``predicted_value - baseline_value``.
        expected_interval: ``(low, high)`` from parameter uncertainty alone.
        predictive_interval: ``(low, high)`` that also covers shot-to-shot noise
            in a measured mean difference; ``None`` without a noise model.
        interval_level: Coverage level of both intervals.
        historical_error: Past measured error, if a scorecard exists.
    """

    quantity: str
    unit: str
    baseline_value: float
    predicted_value: float
    change: float
    expected_interval: tuple[float, float]
    predictive_interval: tuple[float, float] | None
    interval_level: float
    historical_error: HistoricalError | None

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        require_scored_unit(self.quantity, self.unit)
        baseline = require_finite(self.baseline_value, "baseline_value")
        predicted = require_finite(self.predicted_value, "predicted_value")
        change = require_finite(self.change, "change")
        allowance = _CHANGE_TOLERANCE * max(1.0, abs(baseline), abs(predicted))
        if not math.isclose(change, predicted - baseline, abs_tol=allowance):
            raise ContractError(
                f"{self.quantity}: change {change} is not predicted minus baseline "
                f"({predicted} - {baseline})"
            )
        if self.historical_error is not None and not isinstance(
            self.historical_error, HistoricalError
        ):
            raise ContractError("historical_error must be a HistoricalError or None")
        predictive = self.predictive_interval
        self._normalise(
            baseline_value=baseline,
            predicted_value=predicted,
            change=change,
            expected_interval=require_pair(self.expected_interval, "expected_interval"),
            predictive_interval=None
            if predictive is None
            else require_pair(predictive, "predictive_interval"),
            interval_level=_level(self.interval_level),
        )

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        history = HistoricalError._decode_optional(values["historical_error"])
        return {**values, "historical_error": history}


def require_fit_quality(
    reduced_chi_square: object, scale_degrees_of_freedom: object
) -> tuple[float | None, int | None]:
    """Return the validated quality of a fit; either value may be ``None``."""
    reduced, freedom = None, None
    if reduced_chi_square is not None:
        reduced = require_finite(reduced_chi_square, "reduced_chi_square")
        if reduced < 0.0:
            raise ContractError(
                f"reduced_chi_square must not be negative, got {reduced}"
            )
    if scale_degrees_of_freedom is not None:
        freedom = require_count(scale_degrees_of_freedom, "scale_degrees_of_freedom", 1)
    return reduced, freedom


@dataclass(frozen=True)
class PredictionReceipt(ContractRecord):
    """Result of asking a plant for the effect of one intervention.

    Attributes:
        status: ``predicted`` or ``blocked``.
        intervention: The question that was asked.
        plant_id: Plant that answered, or would have.
        plant_version: Version of that plant.
        adaptation_assumption: Same as the intervention's.
        parameter_source: ``least_squares_fit`` or ``declared_prior``; may be
            ``None`` only when blocked.
        calibration_digest: Calibration set behind a fit; ``None`` for a prior.
        changes: One entry per predicted quantity.
        claims: Exactly one claim per change.
        blockers: Reasons there is no prediction.
        stages: Provenance of the outcome chain.
        seed: Sampling seed; ``None`` when blocked.
        n_samples: Number of parameter draws; ``None`` when blocked.
        interval_level: Coverage level of all intervals; ``None`` when blocked.
        noise_model: Shot-noise model behind predictive intervals, if any.
        promotion: Scorecard behind ``validated`` claims, set by
            :func:`~.scorecard.promote_receipt`.
        n_calibration_units: Distinct shots behind a fit. This field and the next
            two are ``None`` for a prior, when blocked and in older documents.
        reduced_chi_square: Agreement of the fit with its noise; near one is good.
        scale_degrees_of_freedom: Degrees of freedom of a noise scale estimated
            from the calibration shots; ``None`` when the noise was declared.

    Raises:
        ContractError: If the fields contradict the status or each other.
    """

    schema: ClassVar[str] = "ud-prediction-receipt/v1"

    status: PredictionStatus
    intervention: InterventionSpec
    plant_id: str
    plant_version: str
    adaptation_assumption: AdaptationAssumption
    parameter_source: str | None
    calibration_digest: str | None
    changes: tuple[PredictedChange, ...]
    claims: tuple[ClaimRecord, ...]
    blockers: tuple[str, ...]
    stages: tuple[StageProvenance, ...]
    seed: int | None
    n_samples: int | None
    interval_level: float | None
    noise_model: NoiseModel | None
    promotion: PromotionEvidence | None = None
    n_calibration_units: int | None = None
    reduced_chi_square: float | None = None
    scale_degrees_of_freedom: int | None = None

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> Self:
        """Build the receipt; the description of the fit may be absent.

        Raises:
            ContractError: As for the base record.
        """
        if isinstance(document, Mapping):
            document = {**dict.fromkeys(_FIT_FIELDS), **document}
        return super().from_dict(document)

    def __post_init__(self) -> None:
        """Validate, normalise and enforce the status invariants."""
        if not isinstance(self.intervention, InterventionSpec):
            raise ContractError("intervention must be an InterventionSpec")
        require_text(self.plant_id, "plant_id")
        require_text(self.plant_version, "plant_version")
        self._normalise(
            status=require_enum(PredictionStatus, self.status, "status"),
            adaptation_assumption=require_enum(
                AdaptationAssumption,
                self.adaptation_assumption,
                "adaptation_assumption",
            ),
            changes=require_records(self.changes, PredictedChange, "changes"),
            claims=require_records(self.claims, ClaimRecord, "claims"),
            blockers=require_text_tuple(self.blockers, "blockers"),
            stages=require_records(self.stages, StageProvenance, "stages"),
        )
        if self.adaptation_assumption != self.intervention.adaptation_assumption:
            raise ContractError("adaptation_assumption differs from the intervention's")
        self._check_parameter_source()
        if self.status is PredictionStatus.BLOCKED:
            self._check_blocked()
        else:
            self._check_predicted()

    @classmethod
    def blocked(
        cls,
        *,
        intervention: InterventionSpec,
        plant_id: str,
        plant_version: str,
        blockers: Sequence[str],
        parameter_source: str | None = None,
        calibration_digest: str | None = None,
        stages: Sequence[StageProvenance] = (),
    ) -> Self:
        """Return a receipt that states why there is no prediction."""
        return cls(
            status=PredictionStatus.BLOCKED,
            intervention=intervention,
            plant_id=plant_id,
            plant_version=plant_version,
            adaptation_assumption=intervention.adaptation_assumption,
            parameter_source=parameter_source,
            calibration_digest=calibration_digest,
            changes=(),
            claims=(),
            blockers=require_text_tuple(blockers, "blockers"),
            stages=tuple(stages),
            seed=None,
            n_samples=None,
            interval_level=None,
            noise_model=None,
        )

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        return {
            **values,
            "intervention": InterventionSpec.from_dict(values["intervention"]),
            "changes": PredictedChange._decode_many(values["changes"], "changes"),
            "claims": ClaimRecord._decode_many(values["claims"], "claims"),
            "stages": StageProvenance._decode_many(values["stages"], "stages"),
            "noise_model": NoiseModel._decode_optional(values["noise_model"]),
            "promotion": PromotionEvidence._decode_optional(values["promotion"]),
        }

    def _check_parameter_source(self) -> None:
        source = self.parameter_source
        if source is None:
            if self.status is PredictionStatus.PREDICTED:
                raise ContractError("a predicted receipt needs a parameter_source")
        else:
            require_parameter_source(source, "parameter_source")
        if source == LEAST_SQUARES_FIT:
            require_sha256(self.calibration_digest, "calibration_digest")
        elif self.calibration_digest is not None:
            raise ContractError("only a least_squares_fit has a calibration_digest")
        self._check_fit()

    def _check_fit(self) -> None:
        """Validate the description of the fit; only a predicted fit has one."""
        present = [name for name in _FIT_FIELDS if getattr(self, name) is not None]
        if not present:
            return
        if (
            self.parameter_source != LEAST_SQUARES_FIT
            or self.status is PredictionStatus.BLOCKED
        ):
            raise ContractError(f"only a predicted least_squares_fit has {present}")
        units = require_count(self.n_calibration_units, "n_calibration_units", 1)
        reduced, freedom = require_fit_quality(
            self.reduced_chi_square, self.scale_degrees_of_freedom
        )
        self._normalise(
            n_calibration_units=units,
            reduced_chi_square=reduced,
            scale_degrees_of_freedom=freedom,
        )

    def _check_blocked(self) -> None:
        if not self.blockers:
            raise ContractError("a blocked receipt needs at least one blocker")
        if self.changes or self.claims:
            raise ContractError("a blocked receipt carries no changes and no claims")
        for name in (
            "seed",
            "n_samples",
            "interval_level",
            "noise_model",
            "promotion",
        ):
            if getattr(self, name) is not None:
                raise ContractError(f"a blocked receipt carries no {name}")

    def _check_predicted(self) -> None:
        if self.blockers:
            raise ContractError("a predicted receipt carries no blockers")
        if not self.changes:
            raise ContractError("a predicted receipt needs at least one change")
        if self.adaptation_assumption not in ADMITTED_ADAPTATION_ASSUMPTIONS:
            raise ContractError(
                f"{self.adaptation_assumption.value!r} is not admitted for prediction"
            )
        if self.noise_model is not None and not isinstance(
            self.noise_model, NoiseModel
        ):
            raise ContractError("noise_model must be a NoiseModel or None")
        self._normalise(
            seed=require_count(self.seed, "seed", 0),
            n_samples=require_count(self.n_samples, "n_samples", 1),
            interval_level=_level(self.interval_level),
        )
        for change in self.changes:
            self._check_change(change)
        self._check_claims()

    def _check_change(self, change: PredictedChange) -> None:
        name = change.quantity
        if change.interval_level != self.interval_level:
            raise ContractError(f"{name}: interval_level differs from the receipt's")
        noise = self.noise_model
        has_noise = noise is not None and name in noise.repeatability_sd
        if has_noise != (change.predictive_interval is not None):
            raise ContractError(
                f"{name}: a predictive_interval is given exactly when the noise "
                "model covers the quantity"
            )
        if self.intervention.is_no_op and (
            change.change != 0.0 or change.expected_interval != _ZERO_INTERVAL
        ):
            raise ContractError(f"{name}: a no-op intervention must change nothing")

    def _check_claims(self) -> None:
        predicted = Counter(change.quantity for change in self.changes)
        if max(predicted.values()) > 1:
            raise ContractError("each quantity may be predicted only once")
        if Counter(claim.quantity for claim in self.claims) != predicted:
            raise ContractError(
                "a predicted receipt needs exactly one claim per change"
            )
        for claim in self.claims:
            if claim.adaptation_assumption != self.adaptation_assumption:
                raise ContractError(
                    f"{claim.quantity}: claim has another adaptation_assumption"
                )
            if not claim.attachable_to_scorecard:
                raise ContractError(
                    f"{claim.quantity}: {claim.tier} claim on a receipt"
                )
        self._check_promotion()

    def _check_promotion(self) -> None:
        if self.promotion is not None and not isinstance(
            self.promotion, PromotionEvidence
        ):
            raise ContractError("promotion must be a PromotionEvidence or None")
        validated = [c.quantity for c in self.claims if c.tier is ClaimTier.VALIDATED]
        if validated and self.promotion is None:
            raise ContractError(
                f"validated claims need promotion evidence: {sorted(validated)}"
            )
        if self.promotion is not None and not validated:
            raise ContractError("promotion evidence without a validated claim")
