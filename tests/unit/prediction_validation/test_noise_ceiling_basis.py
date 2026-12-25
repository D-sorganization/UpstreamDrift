"""Where the noise ceilings come from, and which mistakes in them are found (#17187).

Every study here is generated and carries a FORGED measured provenance, see
:mod:`paired_study_fixtures`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.prediction_validation.errors import (
    ContractError,
    PreRegistrationError,
)
from src.shared.python.prediction_validation.manufactured_plant import (
    ManufacturedPlant,
)
from src.shared.python.prediction_validation.noise_basis import (
    ceiling_comparison,
    noise_floor_lines,
    pilot_basis,
)
from src.shared.python.prediction_validation.noise_ceilings import (
    MAX_CEILING_FACTOR,
    PILOT,
    NoiseCeilingBasis,
    ceiling_lines,
)
from src.shared.python.prediction_validation.preregistration import (
    PreRegistration,
    load_preregistration,
    signed_document,
)
from src.shared.python.prediction_validation.study_plan import StudyPlan
from src.shared.python.prediction_validation.study_records import ShotExclusion
from src.shared.python.prediction_validation.synthetic_validation import (
    restrict_preregistration,
)
from src.shared.python.prediction_validation.vocabulary import (
    SCORED_QUANTITIES,
    ClaimTier,
)
from tests.unit.prediction_validation.paired_study_fixtures import (
    NULL_CHANGE_SD,
    QUANTITIES,
    RANGES,
    ForgedStudy,
    FourQuantityPlant,
    forged_study,
    plan_for,
    rules,
)
from tests.unit.prediction_validation.study_fixtures import pilot_edit

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("forged_plant_ledger")]

#: One rad/s in rpm: the mistake of typing a back spin in the unit of the monitor.
RPM = 60.0 / (2.0 * math.pi)
FACTOR = 1.5
UNDECIDED = {
    "source": "undecided",
    "factor": None,
    "pilot_noise_sd": None,
    "pilot_digest": None,
}


def _draft(**paired: Any) -> dict[str, Any]:
    """Return the fixture rules unsigned, under the easier promotion rule."""
    body = rules().to_dict()
    body["gates"] |= {"promotion_rule": "each_quantity"}
    body["paired_study"] |= paired
    body["sign_off"] = dict.fromkeys(("signed_by", "signed_on", "pinned_digest")) | {
        "status": "draft"
    }
    return body


def _signed(**paired: Any) -> PreRegistration:
    return PreRegistration.from_dict(
        signed_document(
            _draft(**paired), signed_by="Rowan Achterberg", signed_on="2026-12-24"
        )
    )


def _typed(back_spin: float) -> dict[str, float]:
    """Return ceilings of the usual multiple, with this one for the back spin."""
    right = {name: FACTOR * sd for name, sd in NULL_CHANGE_SD.items()}
    return right | {"back_spin": back_spin}


def _pilot(directory: Path) -> ForgedStudy:
    """Return a pilot of the same golfer, instrument and number of shots."""
    document = rules()
    plan = plan_for(document, pilot_edit)
    return forged_study(directory, seed=5, document=document, plan=plan)


def _basis_of(pilot: ForgedStudy, factor: float = FACTOR) -> NoiseCeilingBasis:
    basis, freedom = pilot_basis(
        pilot.inputs.plan,
        PreRegistration.from_dict(_draft()),
        pilot.inputs.data_manifest,
        pilot.inputs.calibration,
        study=plan_for(rules()),
        factor=factor,
    )
    assert set(freedom.values()) == {12}
    return basis


# --- A ceiling that bounds nothing ---------------------------------------------------


@pytest.mark.parametrize("name", QUANTITIES)
def test_a_ceiling_as_wide_as_the_range_cannot_be_signed(name: str) -> None:
    width = RANGES[name]["highest"] - RANGES[name]["lowest"]
    ceilings = _typed(1.0)
    just_below = ceilings | {name: 0.999 * width}
    assert _signed(max_noise_sd=just_below).is_signed
    for value in (width, 2.0 * width):
        body = _draft(max_noise_sd=ceilings | {name: value})
        with pytest.raises(PreRegistrationError, match="can never be exceeded") as why:
            signed_document(body, signed_by="Rowan Achterberg", signed_on="2026-12-24")
        assert name in str(why.value) and "SI units" in str(why.value)


# --- A back spin ceiling in revolutions per minute -----------------------------------


class OffByTwo(ManufacturedPlant):
    """A wrong model: off by two standard deviations of a measured change."""

    plant_version = "off-by-two"
    outcome_quantities = QUANTITIES

    def simulate(
        self, subject: Mapping[str, float], condition: Mapping[str, float]
    ) -> dict[str, float]:
        """Return the outcomes, shifted on the two held-out shafts."""
        own = super().simulate(subject, condition)
        held_out = condition["club_length_m"] > 1.15
        shift = 2.0 if held_out else 0.0
        return {q: own[q] + shift * NULL_CHANGE_SD[q] for q in QUANTITIES}


def with_one_slip(directory: Path, document: PreRegistration) -> ForgedStudy:
    """Return a study of the wrong model with one wrong back spin inside its range."""
    plan = plan_for(document)
    directory.mkdir()
    study = forged_study(
        directory, model=OffByTwo(), seed=81000, document=document, plan=plan
    )
    hit = f"{plan.repeat_blocks[0].shot_ids('ref', 0)[3]}#back_spin"
    records = study.inputs.calibration
    shots = tuple(
        replace(m, value=1000.0) if m.measurement_id == hit else m
        for m in records.measurements
    )
    study.change(calibration=replace(records, measurements=shots))
    return study


def test_forged_measured_provenance_with_a_ceiling_in_rpm_is_still_validated(
    tmp_path: Path,
) -> None:
    """A FORGED measured provenance gives a claim here; no real study is behind it.

    The software cannot know the noise of an instrument before it is measured, so it
    shows the ceiling and does not refuse it. Computed from a pilot, the ceiling blocks
    the same study.
    """
    right = FACTOR * NULL_CHANGE_SD["back_spin"]
    document = _signed(max_noise_sd=_typed(right * RPM))
    lines = _lines_of(document)
    assert "entered by hand" in lines[0]
    line = next(item for item in lines if "back_spin" in item)
    assert "96.09 rad/s (917.6 rpm), 10 % of the width" in line
    study = with_one_slip(tmp_path / "typed", document)
    sealed = study.seal()
    ceilings = document.paired_study.max_noise_sd
    beside = ceiling_comparison(sealed.repeat_blocks, ceilings)
    line = next(item for item in beside if item.startswith("back_spin"))
    assert "rpm" in line and "times the noise" in line
    card = study.score(sealed).scorecard
    assert "back_spin" not in card.quantity_blockers
    assert card.tier_decision.tier is ClaimTier.VALIDATED

    (tmp_path / "pilot").mkdir()
    basis = _basis_of(_pilot(tmp_path / "pilot"))
    document = _signed(
        max_noise_sd=basis.ceilings(), noise_ceiling_basis=basis.to_dict()
    )
    study = with_one_slip(tmp_path / "computed", document)
    card = study.score(study.seal()).scorecard
    assert "above the registered ceiling" in card.quantity_blockers["back_spin"]


def test_a_ceiling_in_rpm_stands_out_beside_an_honest_noise(tmp_path: Path) -> None:
    right = FACTOR * NULL_CHANGE_SD["back_spin"]
    document = _signed(max_noise_sd=_typed(right * RPM))
    study = forged_study(
        tmp_path, model=FourQuantityPlant(), document=document, plan=plan_for(document)
    )
    beside = ceiling_comparison(
        study.seal().repeat_blocks, document.paired_study.max_noise_sd
    )
    flagged = [line.split(":")[0] for line in beside if "CHECK THIS CEILING" in line]
    assert flagged == ["back_spin"]


def _lines_of(document: PreRegistration) -> list[str]:
    study = document.paired_study
    return ceiling_lines(
        study.max_noise_sd, document.plausible_ranges, study.noise_ceiling_basis
    )


# --- Ceilings from a pilot -----------------------------------------------------------


def test_a_pilot_gives_every_ceiling_and_the_document_says_so(tmp_path: Path) -> None:
    pilot = _pilot(tmp_path)
    basis = _basis_of(pilot)
    assert basis.source == PILOT and basis.factor == FACTOR
    assert basis.pilot_digest == pilot.inputs.calibration.digest()
    for name, ceiling in basis.ceilings().items():
        assert ceiling == pytest.approx(FACTOR * NULL_CHANGE_SD[name], rel=0.6)
    document = _signed(
        max_noise_sd=basis.ceilings(), noise_ceiling_basis=basis.to_dict()
    )
    again = PreRegistration.from_dict(document.to_dict())
    assert again.paired_study.noise_ceiling_basis == basis
    assert str(basis.pilot_digest) in _lines_of(again)[0]


def test_the_records_of_the_pilot_cannot_be_those_of_the_study(tmp_path: Path) -> None:
    study = forged_study(tmp_path)
    basis = replace(
        _basis_of(_pilot(tmp_path)), pilot_digest=study.inputs.calibration.digest()
    )
    document = _signed(
        max_noise_sd=basis.ceilings(), noise_ceiling_basis=basis.to_dict()
    )
    reused = forged_study(tmp_path, document=document, plan=plan_for(document))
    assert reused.inputs.calibration.digest() == basis.pilot_digest
    with pytest.raises(ContractError, match="a study needs data of its own"):
        reused.seal()


def test_the_study_is_not_its_own_pilot(tmp_path: Path) -> None:
    pilot = _pilot(tmp_path).inputs
    study = replace(plan_for(rules()), study_id=pilot.plan.study_id)
    with pytest.raises(ContractError, match="not part of the study"):
        pilot_basis(
            pilot.plan, rules(), pilot.data_manifest, pilot.calibration,
            study=study, factor=FACTOR,
        )  # fmt: skip


def test_a_pilot_with_another_number_of_shots_is_refused(tmp_path: Path) -> None:
    pilot = _pilot(tmp_path).inputs
    study = replace(plan_for(rules()), scored_shots_per_shaft=11)
    with pytest.raises(ContractError, match="scored shots per visit: 10, study 11"):
        pilot_basis(
            pilot.plan, rules(), pilot.data_manifest, pilot.calibration,
            study=study, factor=FACTOR,
        )  # fmt: skip


def test_a_pilot_with_another_reference_shaft_is_refused(tmp_path: Path) -> None:
    given = _pilot(tmp_path).inputs
    draft = given.plan.to_dict()
    draft["shafts"][0]["bench_record_digest"] = "cd" * 32
    draft["sign_off"] = dict.fromkeys(draft["sign_off"]) | {"status": "draft"}
    with pytest.raises(ContractError, match="reference shaft and bench record"):
        pilot_basis(
            StudyPlan.from_dict(draft), rules(), given.data_manifest,
            given.calibration, study=plan_for(rules()), factor=FACTOR,
        )  # fmt: skip


def _without_repeat_blocks(pilot: ForgedStudy, lost: int) -> ForgedStudy:
    """Exclude every shot of the first visit in this many repeat blocks."""
    given = pilot.inputs
    shots = {
        shot
        for block in given.plan.repeat_blocks[:lost]
        for shot in block.shot_ids(given.plan.reference_shaft_id, 0)
    }
    exclusions = tuple(
        ShotExclusion(shot, None, "capture_not_admitted") for shot in sorted(shots)
    )
    kept = replace(
        given.calibration,
        measurements=tuple(
            m for m in given.calibration.measurements if m.shot_id not in shots
        ),
        kinematics={
            shot: row
            for shot, row in given.calibration.kinematics.items()
            if shot not in shots
        },
    )
    pilot.change(
        calibration=kept,
        data_manifest=replace(given.data_manifest, exclusions=exclusions),
    )
    return pilot


@pytest.mark.parametrize("lost", [1, 10])
def test_a_pilot_that_lost_repeat_blocks_gives_no_ceiling(
    tmp_path: Path, lost: int
) -> None:
    pilot = _without_repeat_blocks(_pilot(tmp_path), lost)
    minimum = rules().paired_study.min_null_change_degrees_of_freedom
    assert minimum == 12
    with pytest.raises(ContractError, match="too few repeat blocks") as refused:
        _basis_of(pilot)
    text = str(refused.value)
    for name in QUANTITIES:
        assert f"{name}: {12 - lost} of 12 planned repeat blocks gave" in text
    assert "registered minimum is 12" in text
    assert ("less than the registered share" in text) is (lost == 10)
    # The noise can still be looked at, with the same remark.
    given = pilot.inputs
    lines = noise_floor_lines(
        given.plan, rules(), given.data_manifest, given.calibration
    )
    assert "too few repeat blocks for a noise ceiling:" in lines


@pytest.mark.parametrize("factor", [0.99, MAX_CEILING_FACTOR + 0.01, 15.0, math.nan])
def test_a_factor_that_makes_no_ceiling_is_refused(factor: float) -> None:
    noise = dict.fromkeys(QUANTITIES, 1.0)
    with pytest.raises(ContractError, match="ceiling factor"):
        NoiseCeilingBasis.from_pilot(noise, factor, "a" * 64)


# --- What the document says must be so -----------------------------------------------


def _pilot_document(**changes: Any) -> dict[str, Any]:
    basis = NoiseCeilingBasis.from_pilot(dict(NULL_CHANGE_SD), FACTOR, "a" * 64)
    return basis.to_dict() | changes


@pytest.mark.parametrize(
    ("paired", "message"),
    [
        ({"noise_ceiling_basis": UNDECIDED}, "but noise_ceiling_basis says"),
        (
            {"noise_ceiling_basis": _pilot_document(factor=1.6)},
            "is not 1.6 times the noise of the pilot",
        ),
        (
            {
                "noise_ceiling_basis": _pilot_document(
                    pilot_noise_sd={"club_speed": 1.0}
                )
            },
            "name other quantities",
        ),
        ({"noise_ceiling_basis": _pilot_document(pilot_digest=None)}, "pilot_digest"),
        (
            {"noise_ceiling_basis": _pilot_document(source="entered_by_hand")},
            "must be null unless",
        ),
        ({"noise_ceiling_basis": UNDECIDED | {"source": "guess"}}, "guess"),
    ],
)
def test_a_basis_that_contradicts_the_ceilings_is_refused(
    paired: dict[str, Any], message: str
) -> None:
    ceilings = {name: FACTOR * sd for name, sd in NULL_CHANGE_SD.items()}
    body = _draft(max_noise_sd=ceilings, **paired)
    with pytest.raises(PreRegistrationError, match=message):
        PreRegistration.from_dict(body)


def test_the_committed_draft_has_no_basis_yet() -> None:
    committed = load_preregistration().paired_study
    assert committed.noise_ceiling_basis.to_dict() == UNDECIDED
    assert set(committed.max_noise_sd.values()) == {None}


def test_the_software_rung_keeps_the_basis_of_its_quantities() -> None:
    basis = NoiseCeilingBasis.from_pilot(dict(NULL_CHANGE_SD), FACTOR, "a" * 64)
    body = _draft(max_noise_sd=basis.ceilings(), noise_ceiling_basis=basis.to_dict())
    kept = QUANTITIES[:2]
    features = rules().kinematic_regression.features
    view, _ = restrict_preregistration(PreRegistration.from_dict(body), kept, features)
    restricted = view.paired_study.noise_ceiling_basis
    assert set(restricted.ceilings()) == set(kept)
    assert restricted.pilot_digest == basis.pilot_digest


def test_every_scored_quantity_is_shown_in_a_familiar_unit() -> None:
    draft = load_preregistration()
    ranges = draft.plausible_ranges
    ceilings = {name: 0.01 * ranges[name].width for name in ranges}
    basis = NoiseCeilingBasis.without_pilot(decided=True)
    lines = ceiling_lines(ceilings, ranges, basis)[1:]
    assert len(lines) == len(draft.scored_quantities)
    familiar = {"m/s": "mph", "rad": "deg", "rad/s": "rpm", "m": "yd"}
    for name, line in zip(ceilings, lines, strict=True):
        unit = SCORED_QUANTITIES[name]
        assert f" {unit} (" in line and f" {familiar[unit]})" in line
        assert "1 % of the width of its plausible range" in line
