"""The WP-4 qualification bounds must come from the recorded budget, not literals.

The #16031 review measured that telemetry failing under the defaults (999 J
residual, 99 % attrition, kappa CV 5.0, 0.5 J work) still returned
``passed=True`` under ``QB(1e18, 1.0, 1e18, 1e-9)``: the four thresholds in
``QualificationBounds`` were inline literals, so a caller who wanted a
qualification could buy one, and the exported payload could not say which
contract judged it. #16049 put the recorded budgets behind
``src/config/parity_tolerances_loader.py``; these tests pin that WP-4 now reads
that record and refuses a loosened bound instead of accepting it.
"""

from __future__ import annotations

import pytest
import yaml

from src.config.parity_tolerances_loader import (
    ParityToleranceError,
    TOLERANCES_PATH,
    registered_maximum,
)
from src.shared.python.biomechanics.cf_cp_perturbation import (
    CF_CP_BUDGET,
    QualificationBounds,
    QualificationGateResult,
    QualificationInput,
    evaluate_wp2_qualification_gate,
)

pytestmark = pytest.mark.unit


def test_registered_budget_records_the_cf_cp_qualification_bound() -> None:
    """The thresholds live in parity_tolerances.yaml, not only in this module."""
    document = yaml.safe_load(TOLERANCES_PATH.read_text(encoding="utf-8"))
    assert CF_CP_BUDGET in document["regimes"], f"{CF_CP_BUDGET} regime missing"
    bounds = document["regimes"][CF_CP_BUDGET]["bounds"]
    for name in (
        "power_residual_j",
        "attrition_rate",
        "kappa_cv",
        "work_denominator_floor_j",
    ):
        assert name in bounds, f"{CF_CP_BUDGET}.{name} unrecorded"
    assert document["regimes"][CF_CP_BUDGET]["issues"] == [16013, 16014]


def test_defaults_are_the_recorded_maxima() -> None:
    """Each default equals the registered number, so the two cannot drift."""
    active = QualificationBounds()
    assert active.max_power_residual_j == pytest.approx(
        registered_maximum(CF_CP_BUDGET, "power_residual_j")
    )
    assert active.max_attrition_rate == pytest.approx(
        registered_maximum(CF_CP_BUDGET, "attrition_rate")
    )
    assert active.max_kappa_cv == pytest.approx(
        registered_maximum(CF_CP_BUDGET, "kappa_cv")
    )
    assert active.min_work_denominator_j == pytest.approx(
        registered_maximum(CF_CP_BUDGET, "work_denominator_floor_j")
    )


def test_the_review_bought_bounds_are_now_refused() -> None:
    """QB(1e18, 1.0, 1e18, 1e-9) from the review must not construct."""
    with pytest.raises(ParityToleranceError, match=CF_CP_BUDGET):
        QualificationBounds(1e18, 1.0, 1e18, 1e-9)


@pytest.mark.parametrize(
    ("kwargs", "bound"),
    [
        ({"max_power_residual_j": 15.1}, "power_residual_j"),
        ({"max_attrition_rate": 0.16}, "attrition_rate"),
        ({"max_kappa_cv": 0.26}, "kappa_cv"),
        ({"min_work_denominator_j": 9.99}, "work_denominator_floor_j"),
    ],
)
def test_a_bound_looser_than_the_record_is_refused(
    kwargs: dict[str, float], bound: str
) -> None:
    """Loosening in the permissive direction of each criterion is refused."""
    with pytest.raises(ParityToleranceError, match=bound):
        QualificationBounds(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "key"),
    [
        ({"max_power_residual_j": 5.0}, "max_power_residual_j"),
        ({"max_attrition_rate": 0.05}, "max_attrition_rate"),
        ({"max_kappa_cv": 0.10}, "max_kappa_cv"),
        ({"min_work_denominator_j": 50.0}, "min_work_denominator_j"),
    ],
)
def test_a_tighter_bound_is_still_accepted(kwargs: dict[str, float], key: str) -> None:
    """The record is a ceiling on permissiveness, not a fixed value."""
    active = QualificationBounds(**kwargs)  # type: ignore[arg-type]
    assert getattr(active, key) == pytest.approx(next(iter(kwargs.values())))


def test_exported_verdict_names_the_record_it_was_judged_against() -> None:
    """A reader can see the bound came from the versioned record."""
    gate = evaluate_wp2_qualification_gate(
        QualificationInput(2.0, 0.05, 0.10, 120.0, "resolved"),
        QualificationBounds(),
    )
    provenance = gate.to_dict()["bounds_source"]
    assert provenance["record"] == "parity_tolerances.yaml"
    assert provenance["budget"] == CF_CP_BUDGET


#: The denominator floor #16014 registered. This bound is stored under the
#: schema's ``max`` key and read back as a minimum, so the permissive move is
#: *downward* — the one direction ``_check_drift`` cannot see (it skips any
#: ``new_max <= old_max``, and ``validate_paths`` passes no baseline at all, so
#: the live ``test_committed_parity_package_matches_epic_gates`` never runs it).
_MIN_RECORDED_WORK_DENOMINATOR_J = 10.0


def test_the_recorded_work_denominator_floor_can_only_rise() -> None:
    """Pin the direction of the one bound the drift gate reads backwards.

    ``work_denominator_floor_j`` is a minimum recorded as a ``max``, so a drop
    from 10.0 to 2.0 would widen the qualification while the diff still looks
    like a tightening. A material drop is caught today only by accident:
    ``test_a_bound_looser_than_the_record_is_refused`` feeds 9.99 and goes red
    once the record falls to it, so it trips for the wrong reason and would
    have to be edited alongside any legitimate tightening. This states the
    invariant on its own terms, so lowering the floor takes a deliberate edit
    here plus a ``parity_capability_changelog.yaml`` entry instead of a silent
    one-line change in the YAML.
    """
    recorded = registered_maximum(CF_CP_BUDGET, "work_denominator_floor_j")
    assert recorded >= _MIN_RECORDED_WORK_DENOMINATOR_J
    assert QualificationBounds().min_work_denominator_j == pytest.approx(recorded)


def test_a_qualification_that_names_no_thresholds_cannot_be_built() -> None:
    """An unattributed verdict is the last way to buy a qualification.

    ``test_exported_verdict_names_the_record_it_was_judged_against`` pins the
    provenance of a gate that ran. The guard in ``QualificationGateResult`` was
    conditioned on ``applied_bounds`` being non-empty, so the way round it is to
    publish nothing: ``QualificationGateResult(True, "qualified", ())`` built
    cleanly, could be handed to ``H2PerturbationSweepReport`` and exported with
    ``sweep_executed=True`` while naming no bound and no record — review finding
    1's "a qualified payload can be produced without the ledger ever having run",
    surviving one object further downstream. Every verdict now carries the
    contract that judged it, or it is not a verdict.
    """
    with pytest.raises(ValueError, match="name the thresholds"):
        QualificationGateResult(True, "qualified", ())
    with pytest.raises(ValueError, match="name the thresholds"):
        QualificationGateResult(False, "blocked_unqualified", ("residual exceeded",))


def test_a_verdict_with_bounds_must_name_their_record() -> None:
    """Bounds without provenance are as unattributable as no bounds at all."""
    with pytest.raises(ValueError, match="must name the thresholds"):
        QualificationGateResult(
            False,
            "blocked_unqualified",
            ("residual exceeded",),
            {"max_power_residual_j": 15.0},
            {},
            {"budget": CF_CP_BUDGET},
        )
