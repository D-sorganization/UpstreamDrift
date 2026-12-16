"""NSX-95 (#12724): the served strategy section carries reversals and hold-out.

The sensitivity stage composes :func:`rank_under_priors` over the engine's
declared prior contexts and serialises it with :func:`ranking_stability_dict`, so
the report a surface draws lists all twelve catalogue strategies per prior, the
reversals between priors and the hold-out status.  Without priors the ranking
block is ``not_run`` with a reason, never silently absent.
"""

from __future__ import annotations

import dataclasses
import json

import pytest

pytest.importorskip("highspy")
pytest.importorskip("clarabel")

from src.shared.python.loop_nullspace.facade import (  # noqa: E402
    AnalysisOptions,
    analyze,
)
from src.shared.python.loop_nullspace.sensitivity_stage import (  # noqa: E402
    SensitivityInputs,
    SensitivityRequest,
)
from src.shared.python.loop_nullspace.strategy_spec import CATALOGUE  # noqa: E402
from src.shared.python.loop_nullspace.strategy_stability import (  # noqa: E402
    HeldOutCheck,
    PairCheck,
    StabilityStatus,
)
from tests.unit.loop_nullspace import sensitivity_support as ss  # noqa: E402
from tests.unit.loop_nullspace.report_support import (  # noqa: E402
    planar_trajectory,
)

pytestmark = pytest.mark.unit

PRESET = "envelope_only"


def _strategies(**provider_kw) -> dict:
    out = analyze(
        planar_trajectory(),
        ss.sensitivity_engine(**provider_kw),
        PRESET,
        AnalysisOptions(disturbance_spec=ss.disturbance()),
    )
    return json.loads(json.dumps(out))["strategies"]


def _holdout() -> HeldOutCheck:
    pair = PairCheck(
        "S1 free", "S2 impedance", -0.2, 0.1, False, StabilityStatus.REVERSED
    )
    return HeldOutCheck(
        outcome="face_angle",
        pairs=(pair,),
        failure_rates={"S1 free": 0.0, "S2 impedance": 0.25},
        flags=(),
    )


def test_served_strategy_section_reports_reversals_and_all_twelve_strategies() -> None:
    section = _strategies(priors=True)
    assert section["status"] == "complete"
    ranking = section["ranking"]
    assert ranking["status"] == "complete"
    priors = [c.label for c in ss.prior_contexts()]
    assert list(ranking["priors"]) == priors
    assert isinstance(ranking["reversals"], list)
    assert ranking["stable_under_priors"] is (not ranking["reversals"])
    assert [row["id"] for row in ranking["catalogue"]] == list(CATALOGUE)
    for row in ranking["catalogue"]:
        assert list(row["by_prior"]) == priors
        for cell in row["by_prior"].values():
            assert cell["outcome"] == "ranked" or cell["reason"], (row["id"], cell)
    assert ranking["holdout"]["status"] == "not_run"
    assert ranking["holdout"]["reason"]
    assert set(ranking["failure_rate_by_prior"]) == set(priors)
    assert ranking["non_claim"]


def test_served_holdout_reversal_reaches_the_report() -> None:
    ranking = _strategies(priors=True, holdout=_holdout())["ranking"]
    assert ranking["holdout"]["status"] == "unstable"
    assert ranking["holdout"]["reversed_pairs"] == [["S1 free", "S2 impedance"]]


def test_without_priors_the_ranking_block_is_not_run_with_a_reason() -> None:
    ranking = _strategies()["ranking"]
    assert ranking["status"] == "not_run"
    assert "prior" in ranking["reason"]


def _base_inputs() -> SensitivityInputs:
    engine = ss.sensitivity_engine()
    request = SensitivityRequest(
        spec=AnalysisOptions(disturbance_spec=ss.disturbance()).sensitivity(),
        preset=PRESET,
        engine_name=engine.name,
        snapshots=(),
        times_s=(),
        frame_indices=(),
    )
    return ss.inputs(request)


def test_a_single_prior_is_rejected() -> None:
    base = _base_inputs()
    with pytest.raises(ValueError, match="two prior"):
        dataclasses.replace(base, priors=ss.prior_contexts()[:1])


def test_duplicate_prior_labels_are_rejected() -> None:
    base = _base_inputs()
    first = ss.prior_contexts()[0]
    with pytest.raises(ValueError, match="prior labels"):
        dataclasses.replace(base, priors=(first, first))


def test_a_holdout_without_priors_is_rejected() -> None:
    with pytest.raises(ValueError, match="hold-out"):
        dataclasses.replace(_base_inputs(), holdout=_holdout())


def test_a_holdout_of_the_wrong_type_is_rejected() -> None:
    base = _base_inputs()
    with pytest.raises(TypeError, match="HeldOutCheck"):
        dataclasses.replace(base, priors=ss.prior_contexts(), holdout="stable")
