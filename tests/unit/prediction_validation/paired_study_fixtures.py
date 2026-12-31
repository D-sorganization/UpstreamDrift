"""Generated paired studies that carry a FORGED measured provenance.

The records are drawn from a manufactured plant, but their dataset id, export
digests and bench records claim to be measurements. Software cannot tell; that is
the documented limit of the paired-study rung. The forgery is needed to run the
rung end to end before any real study exists. Nothing here may leave the tests.
"""

from __future__ import annotations

import functools
import hashlib
import json
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from src.shared.python.prediction_validation import prerequisites
from src.shared.python.prediction_validation.bench_record import ShaftBenchRecord
from src.shared.python.prediction_validation.calibration import CalibrationSettings
from src.shared.python.prediction_validation.manufactured_plant import (
    HAND_SPEED_FEATURE,
    REFERENCE_CONDITION,
    SUBJECT_PARAMETERS,
    ManufacturedPlant,
)
from src.shared.python.prediction_validation.measurement import OutcomeMeasurement
from src.shared.python.prediction_validation.paired_study import (
    DEFAULT_SAMPLES,
    PairedStudyInputs,
    SealingResult,
    StudyResult,
    score_study,
    seal_predictions,
)
from src.shared.python.prediction_validation.plant import PredictionPlant
from src.shared.python.prediction_validation.preregistration import PreRegistration
from src.shared.python.prediction_validation.scorecard import (
    Scorecard,
    ScorecardInputs,
    build_scorecard,
)
from src.shared.python.prediction_validation.study_plan import (
    ShaftPlan,
    StudyPlan,
    paired_split,
)
from src.shared.python.prediction_validation.study_records import (
    RawExport,
    RelocatedVisit,
    ShotExclusion,
    StudyDataManifest,
    StudyRecords,
)
from src.shared.python.prediction_validation.vocabulary import (
    SCORED_QUANTITIES,
    SplitRole,
)

from tests.unit.prediction_validation.scoring_fixtures import registration
from tests.unit.prediction_validation.study_fixtures import plan_document, sign_plan
from tests.unit.prediction_validation.test_bench_record import (
    CLAMP,
    EI,
    MASS,
    TIP_MASS,
    at,
    exact_frequency,
    profile,
)
from tests.unit.prediction_validation.test_bench_record import document as bench

FORGED_DATASET = "forged-measured-dataset"
QUANTITIES = ("club_speed", "ball_speed", "launch_angle", "back_spin")
#: Launch-monitor-like per-shot spreads, the same as the software rung uses.
NOISE = {
    "club_speed": 0.5,
    "ball_speed": 0.8,
    "launch_angle": 0.015,
    "back_spin": 15.0,
}
HAND_SPEED_NOISE = 0.1
#: The proposals of the committed draft, repeated so that the owner may change them.
RANGES = {
    "club_speed": {"lowest": 15.0, "highest": 60.0},
    "ball_speed": {"lowest": 10.0, "highest": 90.0},
    "launch_angle": {"lowest": -0.35, "highest": 0.9},
    "back_spin": {"lowest": 50.0, "highest": 1000.0},
}
HAND_SPEED_RANGE = {"lowest": 2.0, "highest": 14.0}
GOLFER = dict(zip(SUBJECT_PARAMETERS, (9.5, 4.0, 0.01), strict=True))
SHAFTS = {
    "ref": "reference",
    "short": "calibration",
    "long": "held_out",
    "longer": "held_out",
}
CONDITIONS: dict[str, dict[str, float]] = {
    "ref": dict(REFERENCE_CONDITION),
    "short": {
        "club_length_m": 1.0,
        "head_mass_kg": 0.2,
        "shaft_stiffness_scale": 0.5,
        "static_loft_rad": 0.3,
    },
    "long": {
        "club_length_m": 1.22,
        "head_mass_kg": 0.19,
        "shaft_stiffness_scale": 0.7,
        "static_loft_rad": 0.23,
    },
    "longer": {
        "club_length_m": 1.25,
        "head_mass_kg": 0.205,
        "shaft_stiffness_scale": 1.3,
        "static_loft_rad": 0.13,
    },
}
N_BLOCKS = 12
SHOTS = 10
SPARE = 2
WARM_UP = 1
#: True standard deviation of a null change between two visits of ``SHOTS`` shots.
NULL_CHANGE_SD = {name: sd * (2 / SHOTS) ** 0.5 for name, sd in NOISE.items()}
#: Noise ceiling of the fixture over that. An honest study of 12 repeat blocks exceeds
#: it three times in a million.
CEILING_MULTIPLE = 2.0
EXPORT = b"forged launch-monitor export"
EXPORT_SHA = hashlib.sha256(EXPORT).hexdigest()
SETTINGS = CalibrationSettings(
    initial_guess=dict(zip(SUBJECT_PARAMETERS, (7.0, 3.5, 0.0), strict=True)),
    bounds=dict(
        zip(
            SUBJECT_PARAMETERS,
            ((2.0, 20.0), (0.5, 10.0), (-0.4, 0.4)),
            strict=True,
        )
    ),
)


class FourQuantityPlant(ManufacturedPlant):
    """Manufactured plant that predicts the registered quantities and no carry."""

    plant_version = "four-quantities"
    outcome_quantities = QUANTITIES


def install_forged_ledger(directory: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the manufactured plant through as if it were a real one.

    The committed ledger says that it can never support a physical claim, so no
    paired study can pass before a real plant is free of open findings. This is the
    one place where tests replace that ledger; everything else in it is kept.
    """
    committed = prerequisites.DEFAULT_LEDGER_PATH.read_text(encoding="utf-8")
    ledger = json.loads(committed)
    reason = ledger["refused_plants"].pop("manufactured-test-plant")
    ledger["refused_plants"]["some-other-plant"] = reason
    ledger["plant_findings"]["manufactured-test-plant"] = ["UD-A-02"]
    path = directory / "forged-ledger.json"
    path.write_text(json.dumps(ledger), encoding="utf-8")
    monkeypatch.setattr(prerequisites, "DEFAULT_LEDGER_PATH", path)


def forged_bench(
    shaft: str, conditions: Mapping[str, Mapping[str, float]] = CONDITIONS
) -> ShaftBenchRecord:
    """Return a bench record of a club in ``conditions`` that claims to be measured.

    A uniform shaft whose bending stiffness is the stiffness scale times ``EI``.
    """
    length = conditions[shaft]["club_length_m"]
    stiffness = EI * conditions[shaft]["shaft_stiffness_scale"]
    free = length - CLAMP
    frequency = exact_frequency(stiffness, free, MASS * free / length, TIP_MASS)
    document = bench(
        at("shaft_id", value=shaft),
        at("length", "value", value=length),
        at("balance_point", "value", value=length / 2),
        at("clamped_frequency", "frequency", "value", value=frequency),
        at(
            "bending_stiffness",
            value=profile(dict.fromkeys((CLAMP, 0.6, length), stiffness)),
        ),
    )
    return ShaftBenchRecord.from_dict(document)


BENCH = tuple(forged_bench(shaft) for shaft in SHAFTS)


@functools.cache
def rules(golfers: tuple[str, ...] = ("G1",), signed: bool = True) -> PreRegistration:
    """Return a signed document for a study with ``golfers``."""
    shafts = [
        ShaftPlan(shaft, role, "ab" * 32)  # the split ignores bench digests
        for shaft, role in SHAFTS.items()
    ]
    rung = {
        "scored_unit": "block_by_held_out_shaft",
        "cluster": "block" if len(golfers) == 1 else "subject",
        "min_units": 24,
        "min_clusters": 12 if len(golfers) == 1 else len(golfers),
        "within_cluster_correlation": 0.5,
        "split_mode": "declared_by_design",
        "split_digest": paired_split(golfers, shafts).split_digest,
    }
    exclusions = [
        {"id": name, "rule": "Fixture rule."}
        for name in ("missing_quantity", "unregistered_shot", "capture_not_admitted")
    ]
    return registration(
        QUANTITIES,
        signed=signed,
        rungs__paired_study=rung,
        rungs__synthetic={
            **rung,
            "scored_unit": "subject_by_held_out_condition",
            "cluster": "subject",
            "min_units": 12,
            "min_clusters": 6,
            "split_digest": None,
        },
        exclusions=exclusions,
        plausible_ranges=RANGES,
        kinematic_regression__feature_ranges={HAND_SPEED_FEATURE: HAND_SPEED_RANGE},
        paired_study__max_noise_sd={
            name: CEILING_MULTIPLE * sd for name, sd in NULL_CHANGE_SD.items()
        },
        gates__min_yield=0.8,
        gates__baseline_test_family="bonferroni_across_quantities",
        paired_study__min_null_change_degrees_of_freedom=N_BLOCKS,
        thresholds={
            name: {
                "repeatability_source": "calibration_within_subject_sd",
                "repeatability_sd": None,
                "accuracy_multiplier": 2.0,
            }
            for name in QUANTITIES
        },
    )


def plan_for(
    document: PreRegistration,
    edit: Callable[[dict[str, Any]], object] | None = None,
    benched: Sequence[ShaftBenchRecord] = BENCH,
) -> StudyPlan:
    """Return the signed plan under ``document``, with ``edit`` applied first."""
    golfers = _golfers(document)
    share = N_BLOCKS // len(golfers)
    blocks = [(g, f"{g}-{i}") for g in golfers for i in range(share)]
    draft = plan_document(
        document.body_digest(),
        QUANTITIES,
        shafts=SHAFTS,
        scored_blocks=[(g, f"scored-{name}") for g, name in blocks],
        calibration_blocks=[(g, f"cal-{name}") for g, name in blocks],
        shots=SHOTS + SPARE,
        warm_up=WARM_UP,
        protocol_id=document.protocol_id,
        bench_digests={record.shaft_id: record.digest() for record in benched},
    )
    draft["scored_shots_per_shaft"] = SHOTS
    if edit is not None:
        edit(draft)
    return StudyPlan.from_dict(sign_plan(draft))


def _golfers(document: PreRegistration) -> tuple[str, ...]:
    """Return the golfers whose split the document pins."""
    count = document.rungs["paired_study"].min_clusters
    one = document.rungs["paired_study"].cluster == "block"
    return ("G1",) if one else tuple(f"G{i + 1}" for i in range(count))


def draw(
    plan: StudyPlan,
    role: SplitRole,
    truth: PredictionPlant,
    seed: int,
    conditions: Mapping[str, Mapping[str, float]] = CONDITIONS,
    dataset_id: str = FORGED_DATASET,
) -> StudyRecords:
    """Draw every planned shot of one role with independent normal noise."""
    rng = np.random.default_rng([seed, list(SplitRole).index(role)])
    records, kinematics = [], {}
    for block in plan.blocks_of(role):
        for shaft, visit in block.visits:
            outcomes = truth.simulate(GOLFER, conditions[shaft])
            for shot in block.shot_ids(shaft, visit):
                kinematics[shot] = {
                    HAND_SPEED_FEATURE: GOLFER["hand_speed_mps"]
                    + HAND_SPEED_NOISE * rng.normal()
                }
                for quantity in QUANTITIES:
                    records.append(
                        OutcomeMeasurement(
                            measurement_id=f"{shot}#{quantity}",
                            subject_id=block.golfer_id,
                            condition_id=shaft,
                            quantity=quantity,
                            value=outcomes[quantity] + NOISE[quantity] * rng.normal(),
                            unit=SCORED_QUANTITIES[quantity],
                            split_role=role,
                            source_sha256=EXPORT_SHA,
                            dataset_id=dataset_id,
                            rights_status="test fixture",
                            block_id=block.block_id,
                            epoch_id=block.epoch_id,
                            instrument_id="monitor",
                        )
                    )
    units = {HAND_SPEED_FEATURE: "m/s"}
    return StudyRecords(tuple(records), kinematics, units)


@dataclass
class ForgedStudy:
    """One generated study whose provenance claims it was measured."""

    inputs: PairedStudyInputs
    held_out: StudyRecords
    directory: Path
    bench: Sequence[ShaftBenchRecord] = BENCH
    loads: int = 0

    def load(self) -> StudyRecords:
        """Return the held-out records and count the call."""
        self.loads += 1
        return self.held_out

    def seal(self, **changes: Any) -> SealingResult:
        """Seal the predictions; ``changes`` replace arguments or shared inputs."""
        shared = {"conditions", "settings", "n_samples"} & set(changes)
        if shared:
            self.change(**{name: changes.pop(name) for name in shared})
        arguments: dict[str, Any] = {
            "study": self.inputs,
            "bench_records": self.bench,
            "directory": self.directory,
        }
        return seal_predictions(**(arguments | changes))

    def score(self, sealed: SealingResult, **changes: Any) -> StudyResult:
        """Score against ``sealed``; ``changes`` replace arguments."""
        arguments: dict[str, Any] = {
            "study": self.inputs,
            "manifest": sealed.manifest,
            "receipts": sealed.receipts,
            "load_held_out": self.load,
            "directory": self.directory,
        }
        return score_study(**(arguments | changes))

    def change(self, **changes: Any) -> None:
        """Replace fields of the shared inputs."""
        self.inputs = replace(self.inputs, **changes)


def forged_study(
    directory: Path,
    *,
    truth: PredictionPlant | None = None,
    model: PredictionPlant | None = None,
    seed: int = 17187,
    document: PreRegistration | None = None,
    plan: StudyPlan | None = None,
    exclusions: Sequence[ShotExclusion] = (),
    relocated_visits: Sequence[RelocatedVisit] = (),
    ambiguous_shots: Sequence[str] = (),
    true_conditions: Mapping[str, Mapping[str, float]] = CONDITIONS,
    dataset_id: str = FORGED_DATASET,
) -> ForgedStudy:
    """Generate a study from ``truth`` that ``model`` has to predict."""
    document = rules() if document is None else document
    plan = plan_for(document) if plan is None else plan
    truth = ManufacturedPlant() if truth is None else truth
    calibration, held_out = (
        draw(plan, role, truth, seed, true_conditions, dataset_id)
        for role in (SplitRole.CALIBRATION, SplitRole.HELD_OUT)
    )
    manifest = StudyDataManifest(
        plan_digest=plan.body_digest(),
        exports=(RawExport("monitor.csv", EXPORT_SHA),),
        exclusions=tuple(exclusions),
        relocated_visits=tuple(relocated_visits),
        ambiguous_shots=tuple(ambiguous_shots),
    )
    inputs = PairedStudyInputs(
        plan=plan,
        preregistration=document,
        plant=ManufacturedPlant() if model is None else model,
        data_manifest=manifest,
        calibration=calibration,
        conditions=CONDITIONS,
        settings=SETTINGS,
        n_samples=DEFAULT_SAMPLES,
    )
    return ForgedStudy(inputs, held_out, directory)


_KEPT: list[tempfile.TemporaryDirectory[str]] = []


@functools.cache
def forged_and_scored() -> tuple[ForgedStudy, SealingResult, StudyResult]:
    """Return one forged study with its real seal and its real log on disk."""
    _KEPT.append(tempfile.TemporaryDirectory(prefix="forged-study-"))
    study = forged_study(
        Path(_KEPT[-1].name), truth=ManufacturedPlant(), model=FourQuantityPlant()
    )
    sealed = study.seal()
    return study, sealed, study.score(sealed)


def paired_inputs(**changes: Any) -> ScorecardInputs:
    """Return the inputs of :func:`forged_and_scored` with ``changes`` applied."""
    return replace(forged_and_scored()[2].scorecard_inputs, **changes)


def paired_card(**changes: Any) -> Scorecard:
    """Return the scorecard of :func:`paired_inputs`."""
    return build_scorecard(paired_inputs(**changes))
