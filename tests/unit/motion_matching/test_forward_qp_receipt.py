"""Synthetic full-grid traces for the E4 acceptance boundary, not swing fits."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.motion_matching import forward_qp_receipt as receipt
from src.shared.python.motion_matching.canonical_anchor_gate import (
    DEFAULT_REPLAY_CHECKPOINTS,
    verify_canonical_anchor_integrity,
    verify_variant_artifact_dict,
)
from src.shared.python.motion_matching.club_models import DRIVER
from src.shared.python.motion_matching.club_shaft_chain import (
    apply_shaft_chain,
    build_shaft_chain,
)
from src.shared.python.motion_matching.forward_qp import (
    QPRollout,
    QPStep,
    retune_rollout,
)
from src.shared.python.motion_matching.same_input.bundle import InputBundle
from src.shared.python.motion_matching.strength_surface import StrengthSurface

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def model():
    anchor = InputBundle.load(Path(verify_canonical_anchor_integrity().bundle_path))
    flex = apply_shaft_chain(json.loads(anchor.spec_bytes), build_shaft_chain(DRIVER))
    return anchor, flex


@pytest.fixture
def trial(model):
    anchor, flex = model
    order = tuple(flex["coordinate_order"])
    joints = anchor.coordinate_order[6:]
    q = np.zeros((anchor.steps + 1, len(order)))
    u = np.zeros((anchor.steps, len(joints)))
    clock = np.arange(len(q)) * anchor.dt_s
    # Synthetic root rotation raises the lead arm, then returns through address.
    q[:, 4] = 0.5 - 1.2 * (1 - np.cos(np.pi * np.minimum(clock, 1)))
    q[1000:1401, 4] += 2.4 * np.linspace(0, 1, 401) ** 2
    q[1401:, 4] = 0.5 + 0.5 * np.sin(np.linspace(0, np.pi / 2, 251)[1:])
    return receipt.QPTrace(
        json.dumps(flex).encode(),
        joints,
        clock,
        q,
        np.gradient(q, anchor.dt_s, axis=0),
        QPRollout(u.copy(), q[1:, 6:47].copy()),
        u,
        u.copy(),
        u.copy(),
    )


def assess(trial):
    surface = StrengthSurface(
        source="synthetic",
        angle_rad=[-3, 3],
        velocity_rad_s=[-20, 0, 20],
        positive_nm=[[12, 9, 5], [11, 7, 4]],
        negative_nm=[[3, 4, 5], [4, 6, 8]],
    )

    def shoulders(side, names, q):
        turn = Rotation.from_euler("Z", 1 if side == "L" else -1)
        return np.tile(turn.as_matrix(), (len(q), 1, 1))

    return receipt.verify_qp_rollout(
        trial,
        mirrored=True,
        shoulder_fk=shoulders,
        profiles=dict.fromkeys(trial.joints, surface),
        variant_id="synthetic-v1",
        output_path="variants/synthetic-v1.json",
    )


def test_synthetic_rollout_scores_measured_deltas_against_real_anchor(trial):
    # A neutral linear plant at the actuated hinges, with prescribed root motion.
    n = len(trial.joints)
    limits = np.tile([-1.0, 1.0], (n, 1))
    step = QPStep(
        trial.joints,
        "address",
        np.zeros(n),
        np.eye(n),
        np.eye(n),
        np.zeros(n),
        limits,
        limits,
    )
    rollout = retune_rollout(
        [step] * len(trial.active_nm),
        initial_nm=np.zeros(n),
        dt_s=0.001,
        rate_weight=1e-6,
        advance=np.copy,
    )
    result = assess(replace(trial, rollout=rollout))
    artifact = result.artifact
    assert result.anchor.indices == DEFAULT_REPLAY_CHECKPOINTS
    assert result.candidate.indices == tuple(artifact.event_indices.values())
    assert (
        artifact.controller_mode == "constrained_qp_retuned" and artifact.limits_enabled
    )
    assert not artifact.passed
    assert artifact.measured_deltas["max_torque_violation_nm"] == 0
    assert artifact.measured_deltas["max_rom_violation_rad"] == 0
    assert artifact.measured_deltas["joint_angle_rmse_rad"] > 0.08
    assert artifact.measured_deltas["clubhead_speed_delta_ms"] == pytest.approx(
        result.candidate.speed_m_s - result.anchor.speed_m_s
    )
    verify_variant_artifact_dict(json.loads(json.dumps(artifact.to_dict())))


@pytest.mark.parametrize("field", ["qpos", "qvel", "time_s", "grip_nm", "passive_nm"])
def test_truncation_is_not_a_complete_swing(trial, field):
    with pytest.raises(ValueError, match="shape|aligned"):
        assess(replace(trial, **{field: getattr(trial, field)[:-1]}))


def test_identity_grid_and_state_contracts(trial, model):
    anchor, _ = model
    with pytest.raises(ValueError, match="flexible"):
        assess(replace(trial, spec_bytes=anchor.spec_bytes))
    with pytest.raises(ValueError, match="order"):
        assess(replace(trial, joints=trial.joints[::-1]))
    with pytest.raises(ValueError, match="numeric"):
        assess(replace(trial, qvel=trial.qvel.astype(bool)))
    with pytest.raises(ValueError, match="clock"):
        assess(replace(trial, time_s=trial.time_s + 0.001))
    trial.qpos[-1, 6] = 1e-12
    with pytest.raises(ValueError, match="post-step"):
        assess(trial)


def test_terminal_rom_failure_names_phase(trial):
    trial.qpos[-1, 19] = trial.rollout.measured[-1, 13] = 2.0
    with pytest.raises(ValueError, match="infeasible at joint LWInputX, phase impact"):
        assess(trial)


def test_actual_active_must_match_and_pass_at_pre_step_state(trial):
    trial.active_nm[0, 0] = 9
    trial.grip_nm[0, 0] = -9
    with pytest.raises(ValueError, match="active"):
        assess(trial)
    trial.rollout.active_nm[0, 0] = 9
    trial.qvel[0, 6] = 20
    trial.qvel[1, 6] = -20
    with pytest.raises(
        ValueError, match="infeasible at joint lumbar_flexion, phase address"
    ):
        assess(trial)


def test_false_chain_and_malformed_model_fail_closed(trial):
    spec = json.loads(trial.spec_bytes)
    head = next(frame for frame in spec["frames"] if frame["name"] == "Clubhead")
    head["body"] = spec["club"]["shaft"]["club_body"]
    with pytest.raises(ValueError, match="tip"):
        assess(replace(trial, spec_bytes=json.dumps(spec).encode()))
    with pytest.raises(ValueError, match="specification"):
        assess(replace(trial, spec_bytes=b"[]"))


def test_wrapped_impact_direction():
    assert receipt._angle_delta(-179.5, 179.5) == 1
    assert receipt._angle_delta(179.5, -179.5) == -1
