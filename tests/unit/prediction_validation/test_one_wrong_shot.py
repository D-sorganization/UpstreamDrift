"""One wrong shot value must not validate a wrong model (review R5, finding 1).

Every study here is generated and carries a FORGED measured provenance, see
:mod:`paired_study_fixtures`. This module uses only names that existed before the
plausible ranges did, so it can show the fault there: the study below with one zero
was validated.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from functools import cache
from pathlib import Path

import pytest

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.manufactured_plant import (
    ManufacturedPlant,
)
from src.shared.python.prediction_validation.preregistration import (
    PreRegistration,
    signed_document,
)
from src.shared.python.prediction_validation.vocabulary import ClaimTier
from tests.unit.prediction_validation.paired_study_fixtures import (
    CONDITIONS,
    QUANTITIES,
    ForgedStudy,
    forged_study,
    plan_for,
    rules,
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("forged_plant_ledger")]

#: The held-out shafts of the fixture are the clubs longer than this.
_LONGEST_FITTED_CLUB_M = 1.15


class SixtyPercentTooLarge(ManufacturedPlant):
    """A wrong model: every predicted change on a held-out shaft is 1.6 times the true.

    Its version and inputs name the error, as the digest of a plant must.
    """

    plant_version = "sixty-percent-too-large"
    outcome_quantities = QUANTITIES

    def simulate(
        self, subject: Mapping[str, float], condition: Mapping[str, float]
    ) -> dict[str, float]:
        """Return the outcomes with the change from the reference shaft enlarged."""
        own = super().simulate(subject, condition)
        if condition["club_length_m"] <= _LONGEST_FITTED_CLUB_M:
            return {name: own[name] for name in QUANTITIES}
        reference = super().simulate(subject, CONDITIONS["ref"])
        return {q: own[q] + 0.6 * (own[q] - reference[q]) for q in QUANTITIES}


@cache
def each_quantity() -> PreRegistration:
    """Return the fixture rules, signed, under the easier promotion rule."""
    body = rules().to_dict()
    body["gates"] = {**body["gates"], "promotion_rule": "each_quantity"}
    body["sign_off"] = dict.fromkeys(("signed_by", "signed_on", "pinned_digest")) | {
        "status": "draft"
    }
    signed = signed_document(body, signed_by="Rowan Achterberg", signed_on="2026-12-24")
    return PreRegistration.from_dict(signed)


def wrong_model_study(directory: Path, seed: int) -> ForgedStudy:
    """Return a study of the wrong model with correct calibration files."""
    document = each_quantity()
    return forged_study(
        directory,
        model=SixtyPercentTooLarge(),
        seed=seed,
        document=document,
        plan=plan_for(document),
    )


def with_value(study: ForgedStudy, value: float, quantities: tuple[str, ...]) -> str:
    """Enter ``value`` for one reference shot of a repeat block; return the shot."""
    plan, records = study.inputs.plan, study.inputs.calibration
    shot = plan.repeat_blocks[0].shot_ids(plan.reference_shaft_id, 0)[3]
    entered = tuple(
        replace(item, value=value)
        if item.shot_id == shot and item.quantity in quantities
        else item
        for item in records.measurements
    )
    study.change(calibration=replace(records, measurements=entered))
    return shot


@pytest.mark.parametrize("seed", [60000, 60001])
def test_a_model_sixty_percent_too_large_is_not_validated_by_one_zero(
    tmp_path: Path, seed: int
) -> None:
    study = wrong_model_study(tmp_path, seed)
    shot = with_value(study, 0.0, QUANTITIES)
    try:
        result = study.score(study.seal())
    except ContractError as refused:
        assert shot in str(refused) and "club_speed 0 m/s" in str(refused)
        assert not any(tmp_path.glob("prediction-*"))
        return
    tier = result.scorecard.tier_decision.tier
    assert tier is not ClaimTier.VALIDATED
    pytest.fail(f"a shot of zero was read as a measurement; the tier is {tier.value}")


def test_the_same_model_fails_with_the_correct_file(tmp_path: Path) -> None:
    study = wrong_model_study(tmp_path, 60000)
    result = study.score(study.seal())
    assert result.scorecard.tier_decision.tier is not ClaimTier.VALIDATED
