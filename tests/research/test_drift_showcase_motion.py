"""Exercise both signed phases of the synthetic drift showcase (#18155)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from scripts.research.drift_phase_inputs import SCHEMA, load_phases
from scripts.research.drift_showcase_motion import (
    IMPACT_S,
    STEP_S,
    example,
    horizontal_index,
    lead_height_m,
)
from scripts.research.proximal_distal_energy import two_arm_closed_loop as arm
from scripts.research.proximal_distal_energy.forward_two_arm import ForwardTwoArmTrace
from scripts.research.signed_phase_work import export_phase

Motion = tuple[ForwardTwoArmTrace, arm.TwoArmParams]
pytestmark = [pytest.mark.unit, pytest.mark.scientific]


@pytest.fixture(scope="module")
def motion() -> Motion:
    return example()


def test_achieved_crossing_and_cutoff(motion: Motion) -> None:
    trace, params = motion
    assert trace.counterfactual_kind == "forward_commanded"
    assert trace.time[0] == 0
    assert not trace.qdot[0].any()
    np.testing.assert_allclose(np.diff(trace.time), STEP_S, rtol=0, atol=1e-15)
    assert IMPACT_S - trace.time[-1] == pytest.approx(0.020, abs=1e-12)
    assert np.all(trace.constraint_rank == arm.N_CONSTRAINTS)
    k = horizontal_index(trace, params)
    assert 0 < k < len(trace.time) - 1
    # Use the independently constrained club grip to check the arm event.
    grip_y = trace.q[:, 5] - params.left_grip_offset_m * np.cos(trace.q[:, 6])
    height = grip_y - params.left_shoulder_m[1]
    assert np.all(height[:k] > 0)
    assert -1e-4 < height[k] <= 0
    assert lead_height_m(trace.q[k], params) == pytest.approx(height[k], abs=1e-10)
    assert height[-1] < -0.1


def test_no_usable_interior_crossing(motion: Motion) -> None:
    trace, params = motion
    k = horizontal_index(trace, params)
    for section in (slice(0, k), slice(0, k + 1), slice(k, None)):
        shortened = replace(trace, time=trace.time[section], q=trace.q[section])
        with pytest.raises(ValueError, match="horizontal"):
            horizontal_index(shortened, params)


def test_both_signed_exports_pass_the_pinned_loader(
    motion: Motion, tmp_path: Path
) -> None:
    trace, params = motion
    k = horizontal_index(trace, params)
    phases = [
        export_phase(
            trace.time[s], trace.q[s], trace.qdot[s], trace.controls[s], params
        )
        for s in (slice(0, k + 1), slice(k, None))
    ]
    payload = {
        "schema": SCHEMA,
        "source": "synthetic",
        "impact_s": IMPACT_S,
        "phases": phases,
    }
    raw = json.dumps(payload, allow_nan=False).encode()
    path = tmp_path / "synthetic.json"
    path.write_bytes(raw)
    first, second = load_phases(path, hashlib.sha256(raw).hexdigest())
    assert first["time_s"][-1] == second["time_s"][0] == trace.time[k]
    for phase in (first, second):
        hands = phase["interfaces"]["hands_club"]
        assert hands["total"]["work_j"][-1] > 0
        drift, control = hands["phase_end_drift_control_pct"]
        assert drift < 0 and control > 100
