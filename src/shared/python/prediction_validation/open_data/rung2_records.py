"""Records and inputs of the open-data rung (MPL-9/10).

The driver is in ``rung2.py``. This module holds what goes in, what is sealed
before a held-out outcome is read, and what comes out.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Final

from src.shared.python.prediction_validation.baselines import (
    REQUIRED_BASELINES,
)
from src.shared.python.prediction_validation.errors import (
    ContractError,
    SplitLeakError,
)
from src.shared.python.prediction_validation.measurement import (
    MIN_SHOTS_PER_CONDITION,
    MeasuredChange,
    OutcomeMeasurement,
)
from src.shared.python.prediction_validation.open_data.manifest import (
    DatasetManifest,
)
from src.shared.python.prediction_validation.preregistration import PreRegistration
from src.shared.python.prediction_validation.protocol import ScoringProtocol
from src.shared.python.prediction_validation.scorecard import Scorecard
from src.shared.python.prediction_validation.scoring import (
    BaselineBenchmark,
    BaselineUnit,
)
from src.shared.python.prediction_validation.split import SplitPlan
from src.shared.python.prediction_validation.vocabulary import (
    ContractRecord,
    ScorecardVerdict,
    SplitRole,
    is_scorable_quantity,
    require_count,
    require_finite,
    require_finite_mapping,
    require_sha256,
    require_text,
    require_text_tuple,
)

__all__ = [
    "CAPTURE_NOT_ADMITTED",
    "MISSING_QUANTITY",
    "NO_OUTCOME_TRIMMING",
    "TOO_FEW_CALIBRATION_VALUES",
    "UNREGISTERED_SHOT",
    "WHOLE_SWING_RULES",
    "FeatureTable",
    "HeldOutPrediction",
    "HeldOutSwingChange",
    "HeldOutSwingUnit",
    "PredictionManifest",
    "Rung2Inputs",
    "Rung2Result",
]

MISSING_QUANTITY: Final = "missing_quantity"
UNREGISTERED_SHOT: Final = "unregistered_shot"
CAPTURE_NOT_ADMITTED: Final = "capture_not_admitted"
NO_OUTCOME_TRIMMING: Final = "no_outcome_trimming"
TOO_FEW_CALIBRATION_VALUES: Final = "too_few_calibration_values"
#: Rules that remove a whole swing. The caller applies them, without looking at
#: any outcome value, because the evidence for them is not in the records.
WHOLE_SWING_RULES: Final = (UNREGISTERED_SHOT, CAPTURE_NOT_ADMITTED)
_LISTED: Final = 5

#: Kinematic features by swing id, then by feature name.
FeatureTable = Mapping[str, Mapping[str, float]]


@dataclass(frozen=True)
class HeldOutSwingChange(MeasuredChange):
    """One held-out swing minus its participant's calibration mean.

    ``measured_change`` and :class:`MeasuredChange` need two shots per side
    because they take the standard error from each side's sample variance. Here
    one side is a single swing by design and the standard error comes from the
    calibration repeatability, ``sd * sqrt(1 + 1 / n_baseline)``. This type
    states the true count of one instead of inflating it; every other rule of
    the parent still applies.

    The role is held-out because the swing is held out and it alone decides the
    unit. The calibration mean is the reference that any prediction may know.
    """

    #: Tells a one-shot document apart from a two-sided ``MeasuredChange``.
    schema: ClassVar[str] = "ud-held-out-swing-change/v1"

    def __post_init__(self) -> None:
        """Validate the parent's rules, with exactly one intervention shot."""
        if require_count(self.n_intervention, "n_intervention", 1) != 1:
            raise ContractError("a held-out swing is exactly one shot")
        # The parent checks everything else; its minimum does not apply here.
        self._normalise(n_intervention=MIN_SHOTS_PER_CONDITION)
        super().__post_init__()
        self._normalise(n_intervention=1)
        if self.split_role is not SplitRole.HELD_OUT:
            raise SplitLeakError(f"{self.unit_id} is not held out")


@dataclass(frozen=True)
class HeldOutSwingUnit(BaselineUnit):
    """A baseline unit whose measurement is a :class:`HeldOutSwingChange`.

    :class:`BaselineUnit` decodes its measurement as a two-sided change, which
    refuses a single shot. The schema keeps the two documents apart.
    """

    schema: ClassVar[str] = "ud-held-out-swing-unit/v1"

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        measured = HeldOutSwingChange.from_dict(values["measured"])
        return {**values, "measured": measured}


@dataclass(frozen=True)
class HeldOutPrediction(ContractRecord):
    """What the baselines predict for one held-out swing and quantity.

    It is computed from calibration data and the swing's own kinematics, never
    from its outcome.

    Attributes:
        unit_id: Held-out swing.
        subject_id: Participant.
        quantity: Scored quantity.
        reference_mean: The participant's calibration mean, in SI units. The
            measured change will be the held-out outcome minus this value.
        n_reference: Calibration swings behind the mean.
        baseline_changes: Predicted change per baseline name.
    """

    schema: ClassVar[str] = "ud-held-out-prediction/v1"

    unit_id: str
    subject_id: str
    quantity: str
    reference_mean: float
    n_reference: int
    baseline_changes: Mapping[str, float] = field(hash=False)

    def __post_init__(self) -> None:
        """Validate and freeze the fields."""
        require_text(self.unit_id, "unit_id")
        require_text(self.subject_id, "subject_id")
        if not is_scorable_quantity(self.quantity):
            raise ContractError(f"quantity {self.quantity!r} is not a scored quantity")
        changes = require_finite_mapping(self.baseline_changes, "baseline_changes")
        if set(changes) != set(REQUIRED_BASELINES):
            raise ContractError(f"baseline_changes must be {list(REQUIRED_BASELINES)}")
        self._normalise(
            reference_mean=require_finite(self.reference_mean, "reference_mean"),
            n_reference=require_count(
                self.n_reference, "n_reference", MIN_SHOTS_PER_CONDITION
            ),
            baseline_changes=changes,
        )


@dataclass(frozen=True)
class PredictionManifest(ContractRecord):
    """Seal over every held-out prediction, made before an outcome is read.

    Its :meth:`digest` is the manifest digest.

    Attributes:
        preregistration_digest: Body digest of the rules in force.
        split_digest: Digest of the split plan.
        calibration_digest: Identity of the calibration records used.
        prediction_digests: Digest of each :class:`HeldOutPrediction`, sorted.
    """

    schema: ClassVar[str] = "ud-held-out-prediction-manifest/v1"

    preregistration_digest: str
    split_digest: str
    calibration_digest: str
    prediction_digests: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validate the digests and fix their order."""
        for name in ("preregistration_digest", "split_digest", "calibration_digest"):
            require_sha256(getattr(self, name), name)
        digests = require_text_tuple(self.prediction_digests, "prediction_digests")
        for digest in digests:
            require_sha256(digest, "prediction digest")
        if not digests or len(set(digests)) != len(digests):
            raise ContractError("prediction_digests must be non-empty and unique")
        self._normalise(prediction_digests=tuple(sorted(digests)))


@dataclass(frozen=True, kw_only=True)
class Rung2Inputs:
    """Everything one rung-2 run may use.

    Held-out kinematics and outcomes are functions, not data. The driver calls
    them only after every check that can be made without them.

    Attributes:
        preregistration: Rules fixed beforehand.
        split: Split plan of the swings.
        swings_by_participant: The swing ids the plan was built from. The plan
            is rebuilt from them, so a hand-picked membership is refused.
        manifest: Manifest of the dataset copy. Every record must come from one
            of its files.
        content_digest_by_swing: ``stream_content_digest`` of every swing in the
            plan. A digest reveals only whether two swings are equal, so it is
            supplied for held-out swings too. An excluded swing needs one as
            well; if its stream cannot be adapted, use the SHA-256 of its file,
            because the swing is neither fitted nor scored.
        calibration_features: Kinematic features of calibration swings only.
        load_calibration: Returns the calibration records only.
        load_held_out_features: Returns the features of the held-out swings.
        load_held_out: Returns the held-out records. It receives the seal over
            the predictions, which therefore exists before any outcome is read.
        run_directory: Existing directory of this run. Every reading of held-out
            outcomes is logged in it, so keep it for all reruns.
        declared_exclusions: Swing ids per whole-swing exclusion rule
            (``unregistered_shot``, ``capture_not_admitted``), decided without
            reference to any outcome value. Each id is in the plan and under one
            rule only.
        required_prerequisites: Audit findings on the path of these data. Any
            that is open or untracked in the committed ledger blocks the run.
    """

    preregistration: PreRegistration
    split: SplitPlan
    swings_by_participant: Mapping[str, Sequence[str]]
    manifest: DatasetManifest
    content_digest_by_swing: Mapping[str, str]
    calibration_features: FeatureTable
    load_calibration: Callable[[], Iterable[OutcomeMeasurement]]
    load_held_out_features: Callable[[], FeatureTable]
    load_held_out: Callable[[PredictionManifest], Iterable[OutcomeMeasurement]]
    run_directory: Path
    declared_exclusions: Mapping[str, Iterable[str]] = field(default_factory=dict)
    required_prerequisites: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate the manifest, the run directory and the exclusions."""
        if not isinstance(self.manifest, DatasetManifest):
            raise ContractError("manifest must be a DatasetManifest")
        if not (isinstance(self.run_directory, Path) and self.run_directory.is_dir()):
            raise ContractError(
                f"run_directory must be an existing directory: {self.run_directory!r}"
            )
        required = require_text_tuple(
            self.required_prerequisites, "required_prerequisites"
        )
        object.__setattr__(self, "required_prerequisites", required)
        unknown = sorted(set(self.declared_exclusions) - set(WHOLE_SWING_RULES))
        if unknown:
            raise ContractError(
                f"only {sorted(WHOLE_SWING_RULES)} remove whole swings, got {unknown}"
            )
        declared = {
            rule: frozenset(swings) for rule, swings in self.declared_exclusions.items()
        }
        object.__setattr__(self, "declared_exclusions", MappingProxyType(declared))
        self._check_excluded_swings()

    def _check_excluded_swings(self) -> None:
        """Refuse an exclusion that removes nothing or counts a swing twice."""
        unregistered = self.excluded(UNREGISTERED_SHOT)
        unadmitted = self.excluded(CAPTURE_NOT_ADMITTED)
        planned = {*self.split.calibration_ids, *self.split.held_out_ids}
        absent = sorted((unregistered | unadmitted) - planned)
        if absent:
            raise ContractError(
                f"excluded swings that are not in the split plan: {absent[:_LISTED]}"
            )
        twice = sorted(unregistered & unadmitted)
        if twice:
            raise ContractError(
                f"swings excluded under two rules: {twice[:_LISTED]}; declare each once"
            )

    def excluded(self, rule: str) -> frozenset[str]:
        """Return the swings declared under one whole-swing rule."""
        return frozenset(self.declared_exclusions.get(rule, ()))


@dataclass(frozen=True, kw_only=True)
class Rung2Result:
    """Outcome of one rung-2 run.

    Attributes:
        model_scorecard: Always blocked, without numbers.
        baseline_benchmark: One comparison of the baselines per quantity that
            could be compared; ``None`` when held-out data was not read.
        benchmark_refusals: Reason per quantity that could not be compared.
        noise_floors: Per compared quantity, the root-mean-square standard error
            of the measured changes, in SI units. Each is one held-out shot
            against a mean of ``n`` calibration shots, so it is
            ``sd * sqrt(1 + 1 / n)`` with the registered repeatability ``sd``.
            That spread includes real differences between a golfer's swings, so
            it is the error expected of ``no_change``, and a baseline that
            predicts such differences may fall below it.
        held_out_blockers: Why held-out data was not read; empty when it was.
        sealed_predictions: Seal made before the held-out outcomes were read, or
            ``None`` when they were not read.
        protocol: Rules resolved from calibration data.
        calibration_swings: Admitted calibration swings per participant.
        held_out_swings: Admitted held-out swings per participant. They follow
            from the split plan, so they are known even when no held-out record
            was read.
        excluded_shots: Count per pre-registered rule id. Whole-swing rules
            count the swings removed from both roles. ``missing_quantity`` counts
            pairs of swing and quantity, over calibration swings only while
            held-out data has not been read. ``too_few_calibration_values``
            counts pairs of participant and quantity.
        preregistration_digest: Body digest of the pre-registration.
        split_digest: Digest of the split plan.
        manifest_digest: Digest of the dataset manifest that the source file of
            every record was checked against.
        calibration_digest: Identity of the admitted calibration records.
        held_out_digest: Identity of the admitted held-out records, or ``None``
            when they were not read.
        exclusion_digest: Digest of the declared whole-swing exclusions.
        earlier_other_readings: Readings logged in the run directory under
            another dataset manifest, exclusion list or prediction seal. Any
            makes this result exploratory.
    """

    model_scorecard: Scorecard
    baseline_benchmark: tuple[BaselineBenchmark, ...] | None
    benchmark_refusals: Mapping[str, str]
    noise_floors: Mapping[str, float]
    held_out_blockers: tuple[str, ...]
    sealed_predictions: PredictionManifest | None
    protocol: ScoringProtocol
    calibration_swings: Mapping[str, int]
    held_out_swings: Mapping[str, int]
    excluded_shots: Mapping[str, int]
    preregistration_digest: str
    split_digest: str
    manifest_digest: str
    calibration_digest: str
    held_out_digest: str | None
    exclusion_digest: str
    earlier_other_readings: int

    @property
    def exploratory(self) -> bool:
        """True when the outcomes had been read under another list or seal."""
        return self.earlier_other_readings > 0

    def __post_init__(self) -> None:
        """Refuse a result that states more than this rung can support."""
        if self.model_scorecard.verdict is not ScorecardVerdict.BLOCKED:
            raise ContractError("the rung-2 model scorecard must be blocked")
        read = self.held_out_digest is not None
        if (
            read is (self.baseline_benchmark is None)
            or read is (self.sealed_predictions is None)
            or read is bool(self.held_out_blockers)
        ):
            raise ContractError(
                "a benchmark and a prediction seal exist, and no blocker does, "
                "exactly when held-out data was read"
            )
        if read:
            self.protocol.require_scorable()
        require_sha256(self.exclusion_digest, "exclusion_digest")
        if require_count(self.earlier_other_readings, "earlier_other_readings", 0):
            if not read:
                raise ContractError(
                    "held-out data was not read, so no reading can be exploratory"
                )
        compared = {item.quantity for item in self.baseline_benchmark or ()}
        if set(self.noise_floors) != compared:
            raise ContractError("every compared quantity needs its noise floor")
        self._check_seal()
        for name in (
            "benchmark_refusals",
            "noise_floors",
            "calibration_swings",
            "held_out_swings",
            "excluded_shots",
        ):
            frozen = MappingProxyType(dict(getattr(self, name)))
            object.__setattr__(self, name, frozen)

    def _check_seal(self) -> None:
        """Refuse a seal made under other rules, another split or other data."""
        if self.sealed_predictions is None:
            return
        for name in ("preregistration_digest", "split_digest", "calibration_digest"):
            if getattr(self.sealed_predictions, name) != getattr(self, name):
                raise ContractError(f"the sealed predictions have another {name}")
