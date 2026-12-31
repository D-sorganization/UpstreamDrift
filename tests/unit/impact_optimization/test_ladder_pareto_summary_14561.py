"""SHOW-C5 (#14561): the ladder verdict carries the speed / deviation front.

The strict Pareto kernel existed but no run used it, the runner never listed the
ROM slots that cannot bind, and restricting the envelope to the controlled joints
dropped the per-side assumed ROM labels, so a breach of an uncited bound read as
a probable miscalibration of a cited one.
"""

from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.shared.python.impact_optimization.full_body_ladder import LadderRun
from src.shared.python.impact_optimization.full_body_ladder_run import _report_text
from src.shared.python.impact_optimization.full_body_rollout import envelope_subset
from src.shared.python.impact_optimization.ladder_verification import (
    FullFidelityCheck,
    summarise_ladder,
)
from src.shared.python.impact_optimization.physiological_envelope import (
    PhysiologicalEnvelope,
)
from src.shared.python.impact_optimization.speed_continuation import (
    ContinuationPoint,
    ContinuationResult,
)
from src.shared.python.loop_nullspace.capacity import CapacitySubject, capacity_for

pytestmark = pytest.mark.unit

JOINTS = ("LEInput", "LFInput")


def _run(*rungs: tuple[float, float, float, bool]) -> tuple[LadderRun, tuple[Any, ...]]:
    """Ladder from ``(target mph, replay mph, deviation from fit, replay ok)``."""
    points, checks = [], []
    for target, replay, deviation, ok in rungs:
        sol = SimpleNamespace(
            achieved_speed_mph=target,
            binding_joints=(),
            face_to_path_deg=0.0,
            face_error_deg=0.0,
            path_error_deg=0.0,
            aoa_error_deg=0.0,
            deviation=0.0,
            deviation_from_fit=deviation,
            outcome=SimpleNamespace(torque_nm=np.zeros((2, len(JOINTS)))),
        )
        points.append(ContinuationPoint(target, sol, True))  # type: ignore[arg-type]
        checks.append(FullFidelityCheck(target, target, replay, 0.0, 0.0, 0.0, ok))
    impact = SimpleNamespace(speed_mph=110.0, face_deg=0.0, path_deg=0.0, aoa_deg=0.0)
    run = LadderRun(
        impact,  # type: ignore[arg-type]
        ContinuationResult(tuple(points), points[-1].speed_target_mph),
        ((),) * len(points),
        JOINTS,
        (),
    )
    return run, tuple(checks)


def _env(**slots: Any) -> PhysiologicalEnvelope:
    return PhysiologicalEnvelope(
        names=JOINTS,
        tau_max_negative_nm=np.full(2, 50.0),
        tau_max_positive_nm=np.full(2, 50.0),
        rom_deg=np.array([(-90.0, 90.0), (-90.0, 90.0)]),
        vel_max_deg_s=np.full(2, 1.0e6),
        assumed_torque_slots=(),
        assumed_velocity_slots=(),
        **slots,
    )


def test_summary_front_holds_only_undominated_accepted_rungs() -> None:
    """110 is dominated by 115; 125 failed its replay and cannot set the front."""
    run, checks = _run(
        (105.0, 105.1, 0.10, True),
        (110.0, 110.2, 0.30, True),
        (115.0, 115.3, 0.20, True),
        (125.0, 122.0, 0.05, False),
    )
    front = summarise_ladder(run, checks, {})["pareto_front"]
    assert [r["target_mph"] for r in front["rungs"]] == [105.0, 115.0]
    assert [r["full_mph"] for r in front["rungs"]] == [105.1, 115.3]
    assert [r["deviation_from_fit"] for r in front["rungs"]] == [0.10, 0.20]
    assert (front["dominated"], front["not_accepted"]) == (1, 1)
    assert front["max_feasible_mph"] == 115.3


def test_a_diverged_replay_leaves_an_empty_front_not_a_crash() -> None:
    """A non-finite rejected rung is counted; nothing accepted reads as null."""
    run, checks = _run((105.0, float("nan"), 0.1, False))
    front = summarise_ladder(run, checks, {})["pareto_front"]
    assert front["rungs"] == [] and front["max_feasible_mph"] is None
    assert front["not_accepted"] == 1
    assert json.loads(json.dumps(front)) == front


def test_envelope_subset_keeps_the_assumed_rom_sides() -> None:
    """An assumed (uncited) ROM side stays assumed on the controlled subset."""
    env = _env(assumed_rom_sides=(("LEInput", "lower"), ("LFInput", "upper")))
    sub = envelope_subset(env, ("LFInput",))
    assert sub.assumed_rom_sides == (("LFInput", "upper"),)
    assert sub.assumed_limits() == {("LFInput", "ROM:upper")}


def test_run_report_lists_controlled_joints_without_a_rom() -> None:
    """The runner passes the unbounded ROM slots, so the report names them."""
    subject = CapacitySubject(mass_kg=78.0, stature_m=1.71)
    cap = capacity_for(JOINTS, subject)
    env = dataclasses.replace(
        _env(unbounded_rom_slots=("LFInput",)),
        rom_deg=np.array([(-90.0, 90.0), (-np.inf, np.inf)]),
        tau_max_negative_nm=cap.tau_max_negative_nm,
        tau_max_positive_nm=cap.tau_max_positive_nm,
    )
    run, _ = _run((125.0, 125.0, 0.1, True))
    text = _report_text(run, env, JOINTS, subject, {})
    assert "ROM unchecked (no declared range, can never bind): LFInput" in text
