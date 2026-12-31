"""What a factor on the noise of a pilot costs, computed and simulated (#17187).

A ceiling from a pilot is a multiple of the noise that the pilot *estimated*. The study
estimates its own noise again, and both scatter. An honest quantity is blocked if the
study's squared noise is more than ``factor ** 2`` times that of the pilot. The ratio of
two such estimates of one true noise follows the F distribution, with one degree of
freedom per repeat block. ``test_documented_noise_ceiling_evidence.py`` has the numbers
for a ceiling that is a known multiple of the *true* noise; they are far smaller.

Every number is written once here, and the page of the costs is checked against it.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

import pytest
from scipy.stats import chi2, f

from src.shared.python.data_io.path_utils import get_repo_root
from src.shared.python.prediction_validation.manufactured_plant import (
    ManufacturedPlant,
)
from src.shared.python.prediction_validation.noise_basis import (
    noise_blockers,
    pilot_basis,
)
from src.shared.python.prediction_validation.noise_ceilings import (
    MAX_CEILING_FACTOR,
    NoiseCeilingBasis,
)
from src.shared.python.prediction_validation.preregistration import PreRegistration
from src.shared.python.prediction_validation.study_plan import StudyPlan
from src.shared.python.prediction_validation.study_records import (
    RawExport,
    StudyDataManifest,
)
from src.shared.python.prediction_validation.vocabulary import SplitRole
from tests.unit.prediction_validation.paired_study_fixtures import (
    EXPORT_SHA,
    QUANTITIES,
    FourQuantityPlant,
    draw,
    plan_for,
    rules,
)
from tests.unit.prediction_validation.study_fixtures import pilot_edit

pytestmark = pytest.mark.unit

COSTS: Final = "docs/prediction_validation/noise_ceiling_costs.md"
RUNBOOK: Final = "docs/prediction_validation/paired_study_runbook.md"
#: Scored quantities of the draft pre-registration.
REGISTERED: Final = 7
FACTORS: Final = (1.25, 1.5, 1.75, 2.0, 2.5, 3.0)
#: Percent of honest studies in which one quantity, and in which any of seven
#: independent ones, is blocked, by repeat blocks of the pilot and of the study.
PILOT_FACTOR_COSTS: Final[Mapping[tuple[int, int], tuple[tuple[float, float], ...]]] = {
    (12, 12): ((22.5, 83.3), (8.7, 47.2), (3.2, 20.3), (1.2, 7.9), (0.2, 1.2), (0.0, 0.2)),
    (12, 24): ((21.2, 81.1), (7.2, 40.9), (2.4, 15.4), (0.8, 5.4), (0.1, 0.7), (0.0, 0.1)),
    (24, 24): ((14.1, 65.4), (2.6, 17.0), (0.4, 2.8), (0.1, 0.4), (0.0, 0.0), (0.0, 0.0)),
}  # fmt: skip
#: Range that holds the noise of a pilot over the true noise in 95 % of pilots.
PILOT_NOISE_RANGE: Final = {12: (0.61, 1.39), 24: (0.72, 1.28)}
#: Pairs of a pilot and a study that are simulated for every design.
SIMULATED: Final = 150


def _blocked(pilot: int, study: int, factor: float) -> tuple[float, float]:
    """Return the exact shares for one quantity and for any of seven."""
    one = float(f.sf(factor**2, study, pilot))
    return one, 1.0 - (1.0 - one) ** REGISTERED


def _read(path: str) -> str:
    return " ".join((get_repo_root() / Path(path)).read_text("utf-8").split())


@pytest.mark.parametrize(("pilot", "study"), sorted(PILOT_FACTOR_COSTS))
def test_the_documented_costs_of_a_pilot_factor_are_exact(
    pilot: int, study: int
) -> None:
    rows = PILOT_FACTOR_COSTS[pilot, study]
    for factor, documented in zip(FACTORS, rows, strict=True):
        exact = [100.0 * share for share in _blocked(pilot, study, factor)]
        assert exact == pytest.approx(documented, abs=0.0501), factor


@pytest.mark.parametrize("blocks", sorted(PILOT_NOISE_RANGE))
def test_the_documented_scatter_of_a_pilot_is_exact(blocks: int) -> None:
    low, high = (math.sqrt(chi2.ppf(q, blocks) / blocks) for q in (0.025, 0.975))
    assert (low, high) == pytest.approx(PILOT_NOISE_RANGE[blocks], abs=0.0051)


def test_the_page_of_the_costs_states_these_numbers() -> None:
    page = _read(COSTS)
    for index, factor in enumerate(FACTORS):
        cells = " | ".join(
            f"{one:.1f} % | {every:.1f} %"
            for one, every in (
                PILOT_FACTOR_COSTS[design][index]
                for design in sorted(PILOT_FACTOR_COSTS)
            )
        )
        assert f"| {factor:g} | {cells} |" in page
    for blocks, (low, high) in PILOT_NOISE_RANGE.items():
        ends = " | ".join(
            f"{factor * low:.1f} to {factor * high:.1f}" for factor in FACTORS
        )
        assert f"| {blocks} | {low} to {high} | {ends} |" in page
    assert FACTORS[-1] == MAX_CEILING_FACTOR


def test_the_manual_and_the_draft_state_these_numbers() -> None:
    manual = _read("manuals/upstreamdrift/chapters/71-prediction-validation.qmd")
    for index, factor in enumerate(FACTORS):
        few, many = PILOT_FACTOR_COSTS[12, 12][index], PILOT_FACTOR_COSTS[24, 24][index]
        cells = " | ".join(f"{share:.1f}" for share in (*few, *many))
        assert f"| {factor:g} | {cells} |" in manual
    draft = _read("src/config/prediction_validation_preregistration.json")
    for text in (manual, draft):
        for low, high in PILOT_NOISE_RANGE.values():
            assert f"{low} to {high}" in text or f"{low} and {high}" in text
    for design, factor in (((12, 12), 1.5), ((12, 12), 2.5), ((24, 24), 1.75)):
        share = PILOT_FACTOR_COSTS[design][FACTORS.index(factor)][1]
        assert f"{share:.1f} percent" in draft


def test_the_runbook_states_the_factor_that_follows() -> None:
    # "A few percent" for any of seven, and the two numbers the runbook repeats.
    text = _read(RUNBOOK)
    assert _blocked(12, 12, 2.5)[1] < 0.03 < _blocked(12, 12, 2.0)[1]
    assert _blocked(24, 24, 1.75)[1] < 0.03 < _blocked(24, 24, 1.5)[1]
    for pilot, study, factor in ((12, 12, 1.5), (12, 12, 2.5), (24, 24, 1.75)):
        share = PILOT_FACTOR_COSTS[pilot, study][FACTORS.index(factor)][1]
        assert f"{share:.1f} %" in text


# --- The same through the software ---------------------------------------------------


def _with_repeat_blocks(
    document: PreRegistration, count: int, pilot: bool
) -> StudyPlan:
    """Return a plan with 12 or 24 repeat blocks."""

    def edit(draft: dict[str, Any]) -> None:
        extra = [
            copy.deepcopy(block) | {"block_id": f"{block['block_id']}-again"}
            for block in draft["blocks"]
            if len(set(block["shaft_sequence"])) < len(block["shaft_sequence"])
        ]
        assert len(extra) == 12
        draft["blocks"] += extra[: count - 12]
        if pilot:
            pilot_edit(draft)

    plan = plan_for(document, edit)
    assert len(plan.repeat_blocks) == count
    return plan


def _manifest(plan: StudyPlan) -> StudyDataManifest:
    return StudyDataManifest(
        plan_digest=plan.body_digest(),
        exports=(RawExport("monitor.csv", EXPORT_SHA),),
        exclusions=(),
        relocated_visits=(),
        ambiguous_shots=(),
    )


@pytest.mark.slow
@pytest.mark.parametrize(("pilot", "study"), sorted(PILOT_FACTOR_COSTS))
def test_the_software_blocks_honest_studies_that_often(pilot: int, study: int) -> None:
    document = rules()
    truth: ManufacturedPlant = FourQuantityPlant()
    before = _with_repeat_blocks(document, pilot, pilot=True)
    after = _with_repeat_blocks(document, study, pilot=False)
    warm_up = after.warm_up_ids
    blocked = dict.fromkeys(FACTORS, 0)
    for index in range(SIMULATED):
        known = draw(before, SplitRole.CALIBRATION, truth, 100_000 + index)
        own = draw(after, SplitRole.CALIBRATION, truth, 200_000 + index)
        shots = tuple(m for m in own.measurements if m.shot_id not in warm_up)
        basis, freedom = pilot_basis(
            before, document, _manifest(before), known, study=after, factor=FACTORS[0]
        )
        assert set(freedom.values()) == {pilot}
        assert basis.pilot_noise_sd is not None and basis.pilot_digest is not None
        for factor in FACTORS:
            basis = NoiseCeilingBasis.from_pilot(
                basis.pilot_noise_sd, factor, basis.pilot_digest
            )
            paired = replace(
                document.paired_study,
                max_noise_sd=basis.ceilings(),
                noise_ceiling_basis=basis,
            )
            registered = replace(document, paired_study=paired)
            blocked[factor] += len(
                noise_blockers(after, shots, _manifest(after), registered)
            )
    drawn = SIMULATED * len(QUANTITIES)
    for factor, count in blocked.items():
        share = _blocked(pilot, study, factor)[0]
        # Four standard errors, and one study for shares near zero.
        allowed = 4.0 * math.sqrt(share * (1.0 - share) / drawn) + 1.0 / drawn
        assert count / drawn == pytest.approx(share, abs=allowed), factor
