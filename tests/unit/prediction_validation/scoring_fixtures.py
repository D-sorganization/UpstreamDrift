"""Shared builders for scoring tests: a fixture registration, receipts and units.

Nothing here reads the committed pre-registration, so the owner can change a
proposed value or sign the document without breaking a test. All numbers are
generated; none is a measurement.
"""

from __future__ import annotations

import copy
import functools
import math
from typing import Any

import numpy as np

from src.shared.python.prediction_validation.intervention import InterventionSpec
from src.shared.python.prediction_validation.manufactured_plant import ManufacturedPlant
from src.shared.python.prediction_validation.measurement import (
    MeasuredChange,
    OutcomeMeasurement,
)
from src.shared.python.prediction_validation.preregistration import (
    PreRegistration,
    signed_document,
)
from src.shared.python.prediction_validation.protocol import ScoringProtocol
from src.shared.python.prediction_validation.receipt import (
    NoiseModel,
    PredictionReceipt,
)
from src.shared.python.prediction_validation.scorecard import (
    Scorecard,
    ScorecardInputs,
    build_scorecard,
)
from src.shared.python.prediction_validation.scoring import ScoredUnit
from src.shared.python.prediction_validation.sealing import (
    SealedPredictions,
    UnblindingRecord,
)
from src.shared.python.prediction_validation.split import declared_split
from src.shared.python.prediction_validation.study_plan import StudyPlan
from src.shared.python.prediction_validation.vocabulary import (
    SCORED_QUANTITIES,
    SYNTHETIC_DATASET_ID,
    EvidenceRung,
)
from tests.unit.prediction_validation.study_fixtures import plan_document, sign_plan
from tests.unit.prediction_validation.test_claim_record import claim
from tests.unit.prediction_validation.test_intervention import spec
from tests.unit.prediction_validation.test_receipt import change, predicted

REPEATABILITY = 0.5
SHOTS = 10
#: Standard error of a measured change: 0.5 * sqrt(1/10 + 1/10).
NOISE = REPEATABILITY * math.sqrt(2 / SHOTS)
#: Two-sided 90 % normal quantile.
Z90 = 1.6449
BASELINE_VALUE = 45.0
REFERENCE = "stiff"
#: Eight blocks on five held-out shafts give the forty default units.
HELD_OUT_SHAFTS = ("regular", "shaft-2", "shaft-3", "shaft-4", "shaft-5")
N_BLOCKS = 8
#: Subject S1 is calibrated on the stiff shaft; every other one is held out.
SPLIT = declared_split(
    [f"S1:{REFERENCE}"], [f"S1:{shaft}" for shaft in HELD_OUT_SHAFTS]
)
DATASET = "fixture_study"
SHAFTS = {REFERENCE: "reference", **dict.fromkeys(HELD_OUT_SHAFTS, "held_out")}


def study_plan(rules: PreRegistration) -> StudyPlan:
    """Return the signed plan of the default units under ``rules``."""
    return _study_plan(rules.body_digest(), rules.scored_quantities)


@functools.cache
def _study_plan(digest: str, quantities: tuple[str, ...]) -> StudyPlan:
    document = plan_document(
        digest,
        quantities,
        shafts=SHAFTS,
        scored_blocks=[("S1", f"block-{index}") for index in range(N_BLOCKS)],
        calibration_blocks=[("S1", "cal-0"), ("S1", "cal-1")],
        shots=SHOTS,
        warm_up=0,
        protocol_id="fixture-shaft-v1",
    )
    return StudyPlan.from_dict(sign_plan(document))


def _make_seal(
    study_id: str,
    plan_digest: str,
    preregistration_digest: str,
    receipt_digests: Any,
) -> SealedPredictions:
    """Return a seal over the given digests, with fixed filler digests."""
    return SealedPredictions.seal(
        study_id=study_id,
        plan_digest=plan_digest,
        preregistration_digest=preregistration_digest,
        software_rung_digest="33" * 32,
        data_manifest_digest="44" * 32,
        calibration_digest="55" * 32,
        receipt_digests=tuple(sorted(set(receipt_digests) or {"66" * 32})),
        prior_unblinding_digest=None,
    )


def seal(
    rules: PreRegistration, scored_units: Any = None, **changes: Any
) -> SealedPredictions:
    """Return the seal of the default units (or ``scored_units``) under ``rules``."""
    chosen = units() if scored_units is None else scored_units
    fields: dict[str, Any] = {
        "study_id": "fixture-study",
        "plan_digest": study_plan(rules).body_digest(),
        "preregistration_digest": rules.body_digest(),
        "receipt_digests": {unit.receipt.digest() for unit in chosen},
    }
    fields |= changes
    return _make_seal(
        fields["study_id"],
        fields["plan_digest"],
        fields["preregistration_digest"],
        fields["receipt_digests"],
    )


def unblinding(rules: PreRegistration, **changes: Any) -> UnblindingRecord:
    """Return a confirmatory log entry naming the fixture seal."""
    fields: dict[str, Any] = {
        "study_id": "fixture-study",
        "manifest_digest": seal(rules).manifest_digest,
        "plan_digest": study_plan(rules).body_digest(),
        "preregistration_digest": rules.body_digest(),
        "held_out_digest": "22" * 32,
        "held_out_sources": ("ab" * 32,),
        "evidence_use": "confirmatory",
    }
    return UnblindingRecord(**(fields | changes))


_RUNG: dict[str, Any] = {
    "scored_unit": "block_by_held_out_shaft",
    "cluster": "block",
    "min_units": 20,
    "min_clusters": 5,
    "within_cluster_correlation": 0.0,
    "split_mode": "declared_by_design",
    "split_digest": SPLIT.split_digest,
}
_GROUPS = (
    "scored_quantities",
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
)


def registration_document(
    quantities: tuple[str, ...] = ("club_speed",), **edits: Any
) -> dict[str, Any]:
    """Return an unsigned document; ``edits`` maps ``a__b`` paths to values."""
    document: dict[str, Any] = {
        "schema": "ud-prediction-preregistration/v1",
        "protocol_id": "fixture-shaft-v1",
        "status_note": "Test fixture.",
        "scored_quantities": list(quantities),
        "interval_level": 0.9,
        "metrics": ["rmse", "interval_coverage"],
        "baselines": ["no_change", "kinematic_regression"],
        "kinematic_regression": {
            "ridge_lambda": 1.0,
            "fit_on": "calibration_only",
            "features": ["lead_hand_speed_at_impact"],
            "peak_prominence_fraction": 0.2,
        },
        "split": {"held_out_fraction": 0.3, "seed": 7},
        "exclusions": [
            {"id": "missing", "rule": "Exclude a missing value."},
            {"id": "no_trimming", "rule": "Never exclude by outcome."},
        ],
        "thresholds": {
            name: {
                "repeatability_source": "calibration_within_subject_sd",
                "repeatability_sd": None,
                "accuracy_multiplier": 1.5,
            }
            for name in quantities
        },
        "gates": {
            "baseline_test_confidence": 0.95,
            "coverage_band_confidence": 0.95,
            "coverage_band_draws": 20000,
            "coverage_band_seed": 7,
            "max_interval_width_ratio": 3.0,
            "baseline_test_family": "per_quantity",
            "min_yield": 0.01,
        },
        "paired_study": {
            "noise_rule": "same_shaft_repeat_blocks",
            "min_repeat_blocks": 2,
            "min_scored_shots": SHOTS,
        },
        "rungs": {
            name: copy.deepcopy(_RUNG)
            for name in ("synthetic", "open_data", "paired_study")
        },
        "rationale": dict.fromkeys(_GROUPS, "Fixture."),
        "sign_off": {
            "status": "draft",
            "signed_by": None,
            "signed_on": None,
            "pinned_digest": None,
        },
    }
    for path, value in edits.items():
        node = document
        *parents, last = path.split("__")
        for key in parents:
            node = node[key]
        node[last] = value
    return document


def registration(
    quantities: tuple[str, ...] = ("club_speed",),
    *,
    signed: bool = True,
    **edits: Any,
) -> PreRegistration:
    """Return the fixture registration, signed in memory unless told otherwise."""
    document = registration_document(quantities, **edits)
    if signed:
        document = signed_document(
            document, signed_by="Test Fixture", signed_on="2026-12-24"
        )
    return PreRegistration.from_dict(document)


def protocol(**edits: Any) -> ScoringProtocol:
    """Return the fixture rules resolved for the paired-study rung."""
    rules = registration(**edits)
    noise = dict.fromkeys(rules.scored_quantities, REPEATABILITY)
    return rules.resolve("paired_study", SPLIT.split_digest, noise)


POPULATION = study_plan(registration()).population


class FixturePlant(ManufacturedPlant):
    """Plant identity that matches :func:`receipt`."""

    plant_id = "manufactured"
    plant_version = "1"

    def __init__(self, *required: str) -> None:
        self.required_prerequisites = required


def calibration(
    dataset_id: str = DATASET, quantity: str = "club_speed", **changes: Any
) -> tuple[OutcomeMeasurement, ...]:
    """Return two repeat blocks of two shots with spread ``REPEATABILITY``.

    The mean squares within and between the blocks both equal its square, so the
    plain sample standard deviation and the repeat-block rule agree.
    """
    half = REPEATABILITY / math.sqrt(2.0)
    centre = 45.0
    fields: dict[str, Any] = {
        "subject_id": "S1",
        "condition_id": "stiff",
        "quantity": quantity,
        "unit": SCORED_QUANTITIES[quantity],
        "split_role": "calibration",
        "source_sha256": "ab" * 32,
        "dataset_id": dataset_id,
        "rights_status": "test fixture",
    }
    return tuple(
        OutcomeMeasurement(
            measurement_id=f"cal-{block}-{index}#{quantity}",
            value=centre + block * REPEATABILITY + sign * half,
            block_id=f"cal-{block}",
            epoch_id="epoch-1",
            instrument_id="monitor",
            **(fields | changes),
        )
        for block in (0, 1)
        for index, sign in enumerate((-1.0, 1.0))
    )


def measured(unit_id: str, change_value: float, **changes: Any) -> MeasuredChange:
    """Return a held-out club-speed change with ``changes`` applied."""
    fields: dict[str, Any] = {
        "unit_id": unit_id,
        "subject_id": "S1",
        "quantity": "club_speed",
        "baseline_condition_id": "stiff",
        "intervention_condition_id": "regular",
        "change": change_value,
        "standard_error": 0.1,
        "n_baseline": 10,
        "n_intervention": 10,
        "split_role": "held_out",
        "dataset_id": DATASET,
        "rights_status": "test fixture",
    }
    return MeasuredChange(**(fields | changes))


def receipt(
    model: float,
    interval: tuple[float, float] | None,
    quantity: str = "club_speed",
    **changes: Any,
) -> PredictionReceipt:
    """Return a receipt that predicts a change of ``model``."""
    noise = None if interval is None else NoiseModel(SHOTS, SHOTS, {quantity: 0.5})
    fields: dict[str, Any] = {
        "changes": (
            change(
                quantity=quantity,
                unit=SCORED_QUANTITIES[quantity],
                baseline_value=BASELINE_VALUE,
                predicted_value=BASELINE_VALUE + model,
                change=model,
                expected_interval=(model, model),
                predictive_interval=interval,
                interval_level=changes.get("interval_level", 0.9),
                historical_error=None,
            ),
        ),
        "claims": (claim(quantity=quantity, population=POPULATION),),
        "noise_model": noise,
    }
    return predicted(**(fields | changes))


def scored(
    unit_id: str,
    change_value: float,
    model: float,
    *,
    cluster: str = "S1",
    regression: float = 0.0,
    half_width: float = 1.0,
    receipt_changes: dict[str, Any] | None = None,
    **changes: Any,
) -> ScoredUnit:
    """Return a unit with an interval of ``model`` plus or minus ``half_width``."""
    record = measured(unit_id, change_value, **changes)
    interval = (model - half_width, model + half_width)
    return ScoredUnit(
        receipt=receipt(model, interval, record.quantity, **(receipt_changes or {})),
        measured=record,
        cluster_id=cluster,
        baseline_changes={"no_change": 0.0, "kinematic_regression": regression},
    )


def question(shaft: str) -> InterventionSpec:
    """Return the intervention that replaces the reference shaft by ``shaft``."""
    return spec() if shaft == "regular" else spec(intervention_id=f"S1:{shaft}")


def units(
    *,
    offset: float = 0.0,
    model_scale: float = 1.0,
    regression_scale: float = 0.3,
    half_width: float = Z90 * NOISE,
    n_units: int = 40,
    n_clusters: int = 8,
    quantity: str = "club_speed",
    **changes: Any,
) -> tuple[ScoredUnit, ...]:
    """Return units whose model is ``model_scale * truth + offset``."""
    rng = np.random.default_rng(2024)
    truth = rng.normal(1.0, 0.5, n_units)
    observed = truth + rng.normal(0.0, NOISE, n_units)
    receipt_changes = changes.pop("receipt_changes", {})
    return tuple(
        scored(
            f"{quantity}-{index}",
            float(observed[index]),
            float(model_scale * truth[index] + offset),
            cluster=f"block-{index % n_clusters}",
            regression=float(regression_scale * truth[index]),
            half_width=half_width,
            standard_error=NOISE,
            quantity=quantity,
            block_id=f"block-{index % n_clusters}",
            intervention_condition_id=HELD_OUT_SHAFTS[index // n_clusters],
            receipt_changes={
                "intervention": question(HELD_OUT_SHAFTS[index // n_clusters])
            }
            | receipt_changes,
            **changes,
        )
        for index in range(n_units)
    )


def inputs(**changes: Any) -> ScorecardInputs:
    """Return inputs that pass every gate, with ``changes`` applied."""
    fields: dict[str, Any] = {
        "preregistration": registration(),
        "evidence_rung": "paired_study",
        "split": SPLIT,
        "units": units(),
        "calibration": calibration(),
        "plant": FixturePlant(),
        "population": POPULATION,
    }
    fields |= changes
    rules = fields["preregistration"]
    if fields["evidence_rung"] == EvidenceRung.PAIRED_STUDY and rules is not None:
        fields = _paired_fields(fields, changes, rules)
    return ScorecardInputs(**fields)


def _paired_fields(
    fields: dict[str, Any], changes: dict[str, Any], rules: Any
) -> dict[str, Any]:
    """Fill the plan, seal and log entry the paired rung needs."""
    if "plan" not in changes:
        fields["plan"] = study_plan(rules)
    digests = {
        unit.receipt.digest()
        for unit in fields["units"]
        if isinstance(unit, ScoredUnit)
    }
    if "seal" in changes and "unblinding" in changes:
        return fields
    if "seal" in changes and isinstance(fields["seal"], SealedPredictions):
        chosen = fields["seal"]
        fields["unblinding"] = UnblindingRecord(
            study_id=chosen.study_id,
            manifest_digest=chosen.manifest_digest,
            plan_digest=chosen.plan_digest,
            preregistration_digest=chosen.preregistration_digest,
            held_out_digest="22" * 32,
            held_out_sources=("ab" * 32,),
            evidence_use="confirmatory",
        )
        return fields
    if "unblinding" in changes and isinstance(fields["unblinding"], UnblindingRecord):
        entry = fields["unblinding"]
        fields["seal"] = _make_seal(
            entry.study_id, entry.plan_digest, entry.preregistration_digest, digests
        )
        return fields
    if "seal" in changes or "unblinding" in changes:
        return fields  # a bogus value; ScorecardInputs refuses it by name
    plan = fields["plan"]
    plan_digest = plan.body_digest() if isinstance(plan, StudyPlan) else "77" * 32
    built = _make_seal("fixture-study", plan_digest, rules.body_digest(), digests)
    fields["seal"] = built
    fields["unblinding"] = UnblindingRecord(
        study_id="fixture-study",
        manifest_digest=built.manifest_digest,
        plan_digest=plan_digest,
        preregistration_digest=rules.body_digest(),
        held_out_digest="22" * 32,
        held_out_sources=("ab" * 32,),
        evidence_use="confirmatory",
    )
    return fields


def synthetic(**changes: Any) -> dict[str, Any]:
    """Return changes that turn :func:`inputs` into a clean synthetic run."""
    return {
        "evidence_rung": EvidenceRung.SYNTHETIC,
        "units": units(dataset_id=SYNTHETIC_DATASET_ID),
        "calibration": calibration(SYNTHETIC_DATASET_ID),
        "known_noise": {"club_speed": REPEATABILITY},
    } | changes


def card(**changes: Any) -> Scorecard:
    """Return the scorecard of :func:`inputs`."""
    return build_scorecard(inputs(**changes))
