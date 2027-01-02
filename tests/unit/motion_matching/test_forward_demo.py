"""Actuated forward demo on synthetic motion only (#18585)."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from src.shared.python.motion_matching import forward_demo as demo

pytestmark = pytest.mark.unit
EVIDENCE = demo.REPOSITORY / "docs/development/full_body_models/evidence"


def test_allocation_is_least_effort_bounded_and_reports_the_shortfall():
    limit = np.array([10.0, 30.0])
    # Two actuators drive one direction, so their split is free.
    torque, unmet = demo.allocate(np.ones((2, 2)), np.full(2, 8.0), -limit, limit)
    assert torque.sum() == pytest.approx(8.0, abs=1e-3)
    assert torque[1] > torque[0] and unmet < 1e-3
    torque, unmet = demo.allocate(np.eye(2), np.array([16.0, -1.0]), -limit, limit)
    np.testing.assert_allclose(torque, [10.0, -1.0], atol=1e-3)
    assert unmet == pytest.approx(6.0, abs=1e-3)
    lower, upper = np.array([0.0, -3.0]), np.array([0.0, 9.0])
    torque, _ = demo.allocate(np.eye(2), np.array([5.0, -5.0]), lower, upper)
    np.testing.assert_allclose(torque, [0.0, -3.0])


def test_allocation_rejects_invalid_or_unconverged_solves(monkeypatch):
    one = np.ones(2)
    for demand, lower, upper in (
        (one * np.nan, -one, one),
        (one[:1], -one, one),
        (one, one, 2 * one),
        (one, -one, one * np.inf),
    ):
        with pytest.raises(ValueError, match="Allocation"):
            demo.allocate(np.eye(2), demand, lower, upper)
    monkeypatch.setattr(demo, "MAX_ITERATIONS", 1)
    rng = np.random.default_rng(0)
    limit = np.ones(6)
    with pytest.raises(FloatingPointError, match="converge"):
        demo.allocate(rng.normal(size=(6, 6)), 50 * rng.normal(size=6), -limit, limit)


def test_intervention_text_and_outputs_stay_outside_the_repository(tmp_path):
    assert demo.parse_intervention("b,c=0.5") == {"b": 0.5, "c": 0.5}
    for text in ("", "a", "a=", "=1", "a=-1", "a=nan", "a=inf", "a,a=0.5"):
        with pytest.raises(ValueError, match="Intervention"):
            demo.parse_intervention(text)
    with pytest.raises(ValueError, match="outside the repository"):
        demo.output_directory(demo.REPOSITORY / "out")
    assert demo.output_directory(tmp_path / "run").is_dir()


@pytest.fixture
def bundle():
    """A synthetic target: the model stands still in its start posture."""
    pytest.importorskip("mujoco")
    loaded = demo.InputBundle.load(EVIDENCE / "trunk_visuals/driver_v2_bundle.npz")
    rates = np.zeros_like(loaded.reference_v)
    still = np.tile(loaded.q0, (13, 1))
    clock = np.arange(13, dtype=np.float64) * loaded.dt_s
    changes = {"v0": rates[0], "reference_v": rates, "target_q": still}
    return replace(loaded, target_time_s=clock, **changes)


def test_intervention_acts_through_integrated_bounded_torques(bundle):
    base = demo.simulate(bundle, 12)
    np.testing.assert_array_equal(base.q, demo.simulate(bundle, 12).q)
    assert np.all((base.torque >= base.lower) & (base.torque <= base.upper))
    # Integrated states settle into ground contact; a replay would not move.
    assert np.any(base.q[-1] != bundle.target_q[-1])
    row = demo.summarise(base, bundle)
    assert row["reached_impact"] and row["completed_steps"] == 12
    assert row["joint_rms_deg"] < 1.0 and max(row["weld_max_m_rad"]) < 1e-4
    assert row["measured_ground_force"] == "unverified"
    weak = demo.simulate(bundle, 12, intervention={"lumbar_flexion": 0.0})
    column = weak.joints.index("lumbar_flexion")
    assert np.any(base.torque[:, column]) and not np.any(weak.torque[:, column])
    assert np.any(base.q[-1] != weak.q[-1])


def test_divergence_is_reported_and_never_scored(bundle, monkeypatch):
    original = demo.FullBodySimulator.step

    def interrupted(self, t, *args):
        if t >= 0.003:
            raise FloatingPointError
        return original(self, t, *args)

    monkeypatch.setattr(demo.FullBodySimulator, "step", interrupted)
    row = demo.summarise(demo.simulate(bundle, 12), bundle)
    assert not row["reached_impact"] and row["completed_steps"] == 3
    assert row["club_error_at_impact_m"] is None


def test_simulate_rejects_invalid_requests(bundle):
    steps: tuple[Any, ...] = (0, 1, 13, True, 2.0)
    for impact in steps:
        with pytest.raises(ValueError, match="impact"):
            demo.simulate(bundle, impact)
    for strength in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="strength"):
            demo.simulate(bundle, 12, strength=strength)
    with pytest.raises(ValueError, match="unknown"):
        demo.simulate(bundle, 12, intervention={"tail": 0.5})


def test_first_step_failure_is_reported_not_crashed(bundle, monkeypatch):
    refuse = Mock(side_effect=FloatingPointError("no torque"))
    monkeypatch.setattr(demo, "allocate", refuse)
    row = demo.summarise(demo.simulate(bundle, 12), bundle)
    assert not row["reached_impact"] and row["completed_steps"] == 0
    assert row["failure"] == "FloatingPointError: no torque"
    assert row["club_path_rms_m"] is None and row["weld_max_m_rad"] is None
    json.dumps(row, allow_nan=False)


def test_summary_is_labelled_and_workers_are_spawned(bundle, monkeypatch, tmp_path):
    methods = []

    class Inline(ThreadPoolExecutor):
        def __init__(self, workers, mp_context):
            methods.append(mp_context.get_start_method())
            super().__init__(1)

    monkeypatch.setattr(demo, "ProcessPoolExecutor", Inline)
    monkeypatch.setattr(demo.InputBundle, "load", lambda _: bundle)
    monkeypatch.setattr(demo.os, "environ", {})
    source = EVIDENCE / "trunk_visuals/driver_v2_bundle.npz"
    args = [str(source), "2", str(tmp_path), "--intervene", "lumbar_flexion=0.5"]
    assert demo.main(args) == 0
    document = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert methods == ["spawn"]
    for name in ("baseline", "intervention"):
        assert document[name]["method"] == "feedback_tracked_dynamics"
