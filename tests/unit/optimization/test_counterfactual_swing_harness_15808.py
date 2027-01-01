"""Unit tests for the #15808 WP-3 paired counterfactual intervention harness.

Zero-mock: the rollout is a real (if small) closed-loop plant -- per-joint
unit-inertia double integrators driven by feedforward + intervention, a PD
balance-correction loop, actuator saturation and common-random-number
process noise -- integrated with semi-implicit Euler.
"""

from __future__ import annotations

from dataclasses import replace
import json
from typing import Any

import numpy as np
import pytest

from src.shared.python.optimization import canonical_baseline_admission as cba
from src.shared.python.optimization import counterfactual_swing_harness as csh
from tests.unit.optimization.test_canonical_baseline_admission_15808 import (
    CAP,
    J,
    N,
    _valid_input,
)

pytestmark = pytest.mark.unit
KP, KD, SEED = 400.0, 40.0, 15808
T = np.linspace(0.0, 1.0, N)
Q_REF = np.outer(0.5 * np.sin(np.pi * T), np.ones(J))
QD_REF = np.outer(0.5 * np.pi * np.cos(np.pi * T), np.ones(J))
FF = np.outer(-0.5 * np.pi**2 * np.sin(np.pi * T), np.ones(J))


def _plant_rollout(req: csh.RolloutRequest) -> cba.BaselineAdmissionInput:
    """Integrate the closed-loop plant and package the WP-1 admission input."""
    dt = float(T[1] - T[0])
    q, qd = req.q0.copy(), req.qd0.copy()
    qs, qds = np.zeros((N, J)), np.zeros((N, J))
    bal, sat = np.zeros((N, J)), np.zeros((N, J))
    for k in range(N):
        qs[k], qds[k] = q, qd
        bal[k] = -KP * (q - Q_REF[k]) - KD * (qd - QD_REF[k])
        raw = req.feedforward_nm[k] + req.intervention_nm[k] + bal[k]
        sat[k] = np.clip(raw, -CAP, CAP) - raw
        qd = qd + dt * (raw + sat[k] + req.crn_noise_nm[k])
        q = q + dt * qd
    ch = (req.feedforward_nm, req.intervention_nm, bal, sat)
    tq = cba.TorqueChannelDecomposition(*ch, ch[0] + ch[1] + ch[2] + ch[3])
    return replace(
        _valid_input(),
        reference_q_rad=Q_REF,
        replay_q_rad=qs,
        qd_rad_s=qds,
        torque_decomposition=tq,
    )


def _spec(iv_amp: float = 0.5, **overrides: Any) -> csh.CounterfactualPairSpec:
    """Build a pair spec with a constant intervention on joint 0."""
    iv = np.zeros((N, J))
    iv[:, 0] = iv_amp
    kw: dict[str, Any] = {
        "q0": Q_REF[0],
        "qd0": QD_REF[0],
        "seed": SEED,
        "feedforward_nm": FF,
        "intervention_nm": iv,
        "noise_std_nm": 0.2,
    }
    kw.update(overrides)
    return csh.CounterfactualPairSpec(**kw)


def test_pair_shares_initial_state_and_crn_and_isolates_intervention() -> None:
    """AC-10: both rollouts get identical (q0, qd0), seed and CRN draws."""
    seen: list[csh.RolloutRequest] = []

    def recording(req: csh.RolloutRequest) -> cba.BaselineAdmissionInput:
        seen.append(req)
        return _plant_rollout(req)

    rec = csh.run_counterfactual_pair(_spec(), recording)
    ctrl, cf = seen
    for name in ("q0", "qd0", "crn_noise_nm", "feedforward_nm"):
        a, b = getattr(ctrl, name), getattr(cf, name)
        assert np.array_equal(a, b) and not a.flags.writeable
    assert ctrl.seed == cf.seed == SEED
    assert not np.any(ctrl.intervention_nm) and np.any(cf.intervention_nm)
    assert np.std(ctrl.crn_noise_nm) > 0.0
    assert rec.schema_version == 2 and rec.seed == SEED
    assert rec.control_admitted and rec.counterfactual_admitted
    assert rec.paired_admitted and not rec.control_blockers
    assert rec.intervention_rms_nm == pytest.approx(0.25)
    assert rec.realized_delta_rms_nm > 0.0
    assert len(rec.receipt_sha256) == 64 and len(rec.crn_sha256) == 64
    assert json.loads(json.dumps(rec.to_dict()))["receipt_sha256"] == rec.receipt_sha256


def test_receipt_is_deterministic_and_seed_sensitive() -> None:
    """Same spec reproduces the receipt digest; a new seed changes CRN draws."""
    a = csh.run_counterfactual_pair(_spec(), _plant_rollout)
    b = csh.run_counterfactual_pair(_spec(), _plant_rollout)
    c = csh.run_counterfactual_pair(_spec(seed=SEED + 1), _plant_rollout)
    assert a.receipt_sha256 == b.receipt_sha256
    assert a.crn_sha256 != c.crn_sha256 and a.receipt_sha256 != c.receipt_sha256


def test_counterfactual_is_re_admitted_and_fails_closed_on_gate_breach() -> None:
    """AC-10: every WP-1 gate is re-verified on the counterfactual rollout."""
    rec = csh.run_counterfactual_pair(_spec(iv_amp=40.0), _plant_rollout)
    assert rec.control_admitted and not rec.counterfactual_admitted
    assert "phase_feedback_rms" in rec.counterfactual_blockers
    assert not rec.paired_admitted


def test_rollout_leaking_intervention_into_control_is_rejected() -> None:
    """A rollout that injects torque into the control intervention channel fails."""

    def leaky(req: csh.RolloutRequest) -> cba.BaselineAdmissionInput:
        iv = np.full((N, J), 0.1)
        return _plant_rollout(replace(req, intervention_nm=iv))

    with pytest.raises(ValueError, match="intervention"):
        csh.run_counterfactual_pair(_spec(), leaky)


def test_rollout_altering_feedforward_is_rejected() -> None:
    """The feedforward channel must be the shared spec feedforward in both arms."""

    def drift(req: csh.RolloutRequest) -> cba.BaselineAdmissionInput:
        return _plant_rollout(replace(req, feedforward_nm=req.feedforward_nm + 0.01))

    with pytest.raises(ValueError, match="feedforward"):
        csh.run_counterfactual_pair(_spec(), drift)


@pytest.mark.parametrize(
    "overrides",
    [
        {"seed": True},
        {"seed": -1},
        {"iv_amp": 0.0},
        {"noise_std_nm": float("nan")},
        {"noise_std_nm": -0.1},
        {"q0": np.full(J, np.nan)},
        {"qd0": np.zeros((J, 1))},
        {"feedforward_nm": np.zeros((N, J + 1))},
        {"intervention_nm": np.ones((N, J), dtype=bool)},
    ],
)
def test_spec_preconditions_fail_closed(overrides: dict[str, Any]) -> None:
    """Bool, negative, non-finite, zero-intervention and mis-shaped inputs fail."""
    with pytest.raises((ValueError, TypeError)):
        _spec(**overrides)
