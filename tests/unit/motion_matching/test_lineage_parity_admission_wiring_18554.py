"""API-only tests for the lineage parity admission gate (#18554).

This module has no production caller; wiring remains open on #18554.
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

import src.shared.python.motion_matching.lineage_parity_admission_gate as gate
from src.shared.python.motion_matching.lineage_parity_admission import (
    admit_engine_fit_submission,
)

pytestmark = pytest.mark.unit

H1, H_TIP, H_TAU = "1" * 64, "4" * 64, "5" * 64
_Z3 = np.zeros((10, 3, 3), dtype=np.float64)
_Q1 = np.full((10, 2), 0.01, dtype=np.float64)


def _anc():
    return gate.LineageChainAnchorV1(H1, H1, H1, H_TIP, 3)


def _tau(err=4e-4):
    return gate.BoundedTorqueSummaryV1(
        True,
        10,
        10,
        10,
        err,
        H_TAU,
        chain_tip_sha256=H_TIP,
        chain_index=3,
        engine_id="drake",
    )


def _sub(engine, q):
    t = np.linspace(0.0, 0.9, q.shape[0], dtype=np.float64)
    return gate.EngineFitSubmissionV1(engine, "z_up_rh", "SI", t, q, _Z3, 0.01, _anc())


def _args(candidate_q):
    return _sub("mujoco", _Q1), _sub("drake", candidate_q), _tau()


def test_api_admits_conforming_candidate():
    receipt = admit_engine_fit_submission(*_args(_Q1 + 5e-4), H_TIP, 3)
    assert receipt.admitted
    assert gate.verify_admission_receipt_sha256(receipt)


def test_api_fails_closed_on_gate_rejection():
    with pytest.raises(
        gate.LineageAdmissionContractError, match="TRAJECTORY_DIVERGENCE"
    ):
        admit_engine_fit_submission(*_args(_Q1 + 0.5), H_TIP, 3)


def test_api_calls_the_gate():
    rejected = gate.evaluate_lineage_parity_admission(*_args(_Q1 + 0.5), H_TIP, 3)
    assert not rejected.admitted
    with patch(
        "src.shared.python.motion_matching.lineage_parity_admission."
        "evaluate_lineage_parity_admission",
        return_value=rejected,
    ) as evaluate:
        with pytest.raises(gate.LineageAdmissionContractError):
            admit_engine_fit_submission(*_args(_Q1), H_TIP, 3)
    evaluate.assert_called_once()


def test_api_forwards_strict_policy():
    strict = gate.AdmissionPolicyV1(max_q_pairwise_rms_rad=1e-4)
    with pytest.raises(gate.LineageAdmissionContractError):
        admit_engine_fit_submission(*_args(_Q1 + 5e-4), H_TIP, 3, policy=strict)


def test_api_forwards_quat_slices():
    q_ref = np.zeros((10, 4), dtype=np.float64)
    q_ref[:, 0] = 1.0
    ref, cand = _sub("mujoco", q_ref), _sub("drake", -q_ref)
    with pytest.raises(gate.LineageAdmissionContractError):
        admit_engine_fit_submission(ref, cand, _tau(), H_TIP, 3)
    receipt = admit_engine_fit_submission(
        ref, cand, _tau(), H_TIP, 3, quat_wxyz_slices=((0, 4),)
    )
    assert receipt.admitted


def test_api_rejects_forged_receipt_seal():
    with patch(
        "src.shared.python.motion_matching.lineage_parity_admission."
        "verify_admission_receipt_sha256",
        return_value=False,
    ):
        with pytest.raises(
            gate.LineageAdmissionContractError,
            match="lineage parity admission rejected",
        ):
            admit_engine_fit_submission(*_args(_Q1 + 5e-4), H_TIP, 3)


def test_api_only_is_documented_as_having_no_production_caller():
    import src.shared.python.motion_matching.lineage_parity_admission as admission

    doc = admission.__doc__ or ""
    assert "API only" in doc
    assert "no production caller" in doc
