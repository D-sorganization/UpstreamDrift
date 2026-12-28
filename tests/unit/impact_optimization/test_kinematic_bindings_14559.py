"""SHOW-C3 (#14559): the matched-model verdict names its ROM and velocity bindings.

Acceptance line 2 of #14559 asks for "deviation-from-fit **and binding
constraints** reported".  The guarded ladder already treats range of motion and
joint rate as hard constraints on an accepted rung (D29) through
:mod:`~src.shared.python.impact_optimization.kinematic_binding`, whose module
docstring states that ``speed_continuation.binding_report`` names only *torque*
limits.  The matched-model verdict -- the one ``--acceptance`` writes into
``acceptance.json`` to score acceptance line 1 -- named only
``trust_region_radius`` and ``envelope:<joint>``: a solved swing that
over-rotates past a declared range or breaks a cited rate limit reached the
receipt with an empty binding list, so the one artifact that is supposed to be
auditable could report a clean verdict on a kinematically impossible swing.

These tests pin the missing report.  They deliberately do **not** let a kinematic
breach change ``tolerances_met``: whether such a breach should void a #14559
acceptance verdict is a tolerance ruling (the ladder's D29 covers rungs, not this
gate) that the owner has not made, so the slice reports it with its evidence.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.shared.python.contracts import ContractViolationError
from src.shared.python.impact_optimization.kinematic_binding import binding_label
from src.shared.python.impact_optimization.physiological_envelope import (
    PhysiologicalEnvelope,
)
from src.shared.python.impact_optimization.trust_region_acceptance import (
    MatchedSwingAcceptanceReport,
    optimize_impact_targets_on_matched_swing,
)
from tests.unit.impact_optimization.test_matched_swing_acceptance_14559 import (
    BASE,
    NAMES,
    TIMES,
    _spec,
    matched_rollout,
)

pytestmark = pytest.mark.unit

#: Labels of the limit kind that acceptance line 2 must never leave unnamed.
_KINEMATIC = ("ROM:", "velocity:")


def _envelope_with(
    rom: tuple[float, float],
    vel: float,
    assumed_velocity: tuple[str, ...] = (),
) -> PhysiologicalEnvelope:
    """Torque-only envelope whose ROM and rate limits are set by the test."""
    return PhysiologicalEnvelope(
        names=NAMES,
        tau_max_negative_nm=np.full(len(NAMES), 5000.0),
        tau_max_positive_nm=np.full(len(NAMES), 5000.0),
        rom_deg=np.tile(np.array(rom, dtype=float), (len(NAMES), 1)),
        vel_max_deg_s=np.full(len(NAMES), vel),
        assumed_torque_slots=(),
        assumed_velocity_slots=assumed_velocity,
    )


def _open(rom: tuple[float, float] = (-np.inf, np.inf)) -> PhysiologicalEnvelope:
    """Envelope whose kinematic limits cannot be reached by this swing."""
    return _envelope_with(rom=rom, vel=1.0e9)


def _run(envelope: PhysiologicalEnvelope) -> MatchedSwingAcceptanceReport:
    return optimize_impact_targets_on_matched_swing(
        matched_rollout, BASE, TIMES, _spec(envelope=envelope)
    )


def _kinematic_labels(rep: MatchedSwingAcceptanceReport) -> set[str]:
    return {b for b in rep.binding_constraints if b.startswith(_KINEMATIC)}


def test_a_breached_range_of_motion_is_named_with_its_joint_and_side() -> None:
    """Acceptance line 2: an over-rotated swing names the joint and the bound.

    Which bound binds is the solver's answer, not the fixture's, so the side is
    read back from the report instead of being asserted as a constant.
    """
    rep = _run(_envelope_with(rom=(-30.0, 30.0), vel=1.0e9))
    hit = next(h for h in rep.kinematic_bindings if (h.joint, h.kind) == ("J0", "ROM"))
    assert hit.side in ("lower", "upper") and hit.limit == pytest.approx(
        -30.0 if hit.side == "lower" else 30.0
    )  # fmt: skip
    assert abs(hit.peak) > 30.0 and hit.utilisation > 1.0
    assert f"ROM:J0:{hit.side}" in rep.binding_constraints
    assert rep.over_kinematic_limit is True


def test_a_breached_velocity_limit_is_named() -> None:
    """A rate above the cited limit is a binding constraint, never a silent pass."""
    rep = _run(_envelope_with(rom=(-np.inf, np.inf), vel=20.0))
    assert "velocity:J0" in rep.binding_constraints
    assert rep.over_kinematic_limit is True


def test_an_undeclared_range_and_an_unreached_rate_never_bind() -> None:
    """``+-inf`` ROM is not a limit and a generous rate is not a binding (D29)."""
    rep = _run(_open())
    assert _kinematic_labels(rep) == set()
    assert rep.kinematic_bindings == ()
    assert rep.over_kinematic_limit is False


def test_a_limit_reached_but_not_breached_is_binding_yet_not_over() -> None:
    """At the limit stays auditable and still reads as feasible (D29 wording)."""
    deg = np.degrees(_run(_open()).outcome.trajectory)
    row, col = (
        int(i) for i in np.unravel_index(int(np.argmax(np.abs(deg))), deg.shape)
    )
    joint, value = NAMES[col], float(deg[row, col])
    rep = _run(_envelope_with(rom=(-abs(value), abs(value)), vel=1.0e9))
    assert (
        f"ROM:{joint}:{'upper' if value >= 0 else 'lower'}" in rep.binding_constraints
    )
    assert rep.over_kinematic_limit is False


def test_naming_a_kinematic_binding_does_not_change_the_verdict() -> None:
    """The report is not a hidden gate: same search, same ``tolerances_met``."""
    open_rep = _run(_open())
    bound_rep = _run(_envelope_with(rom=(-30.0, 30.0), vel=20.0))
    assert bound_rep.over_kinematic_limit is True
    assert bound_rep.tolerances_met == open_rep.tolerances_met
    np.testing.assert_array_equal(
        bound_rep.optimized_controls, open_rep.optimized_controls
    )
    assert _kinematic_labels(open_rep) == set()


def test_an_assumed_kinematic_limit_is_marked_as_assumption_limited() -> None:
    """A population prior must not read as probable miscalibration (D32)."""
    env = _envelope_with(rom=(-np.inf, np.inf), vel=20.0, assumed_velocity=("J0",))
    rep = _run(env)
    assert "velocity:J0" in rep.binding_constraints
    assert rep.assumed_kinematic_bindings == ("velocity:J0",)


def test_a_sourced_kinematic_limit_is_not_marked_assumed() -> None:
    """Only limits that really are priors get the assumption flag."""
    assert (
        _run(_envelope_with(rom=(-30.0, 30.0), vel=1.0e9)).assumed_kinematic_bindings
        == ()
    )


def test_the_receipt_carries_each_binding_with_its_evidence() -> None:
    """``acceptance.json`` shows the peak against the limit, not only a label."""
    rep = _run(_envelope_with(rom=(-30.0, 30.0), vel=20.0))
    summary = json.loads(json.dumps(rep.to_summary()))
    assert summary["over_kinematic_limit"] is True
    assert summary["assumed_kinematic_bindings"] == []
    assert {binding_label(h) for h in rep.kinematic_bindings} <= set(
        summary["binding_constraints"]
    )  # fmt: skip
    rom = next(h for h in summary["kinematic_bindings"] if h["kind"] == "ROM")
    assert rom["joint"] == "J0" and rom["side"] in ("lower", "upper")
    assert abs(rom["limit"]) == pytest.approx(30.0)
    assert abs(rom["peak"]) > 30.0 and rom["utilisation"] > 1.0
    assert any(
        h["kind"] == "velocity" and h["limit"] == 20.0
        for h in summary["kinematic_bindings"]
    )  # fmt: skip


def test_labels_stay_consistent_with_the_collected_bindings() -> None:
    """The report cannot name a binding it did not collect, nor hide one."""
    rep = _run(_envelope_with(rom=(-30.0, 30.0), vel=20.0))
    assert _kinematic_labels(rep) == {binding_label(h) for h in rep.kinematic_bindings}
    assert set(rep.assumed_kinematic_bindings) <= _kinematic_labels(rep)


def test_a_one_sample_window_is_refused_rather_than_left_unchecked() -> None:
    """A rate needs two samples; skipping the check quietly would fail open."""
    with pytest.raises((ValueError, ContractViolationError), match="two samples"):
        optimize_impact_targets_on_matched_swing(
            matched_rollout, BASE[:1], TIMES[:1], _spec(envelope=_open())
        )
