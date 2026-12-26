# fmt: off
# ruff: noqa: E301, E302, E305, E306, E701, E702
"""Failing-first TDD & DbC suite for the trust-region step acceptance gate (Refs #14559).

Offline, zero-mock suite for spec band2-upstreamdrift-20261218-2705: AC-01..AC-05,
a forged-record verifier test and an AST assert/print audit.  The spec's
10-parameter call surface is folded around TorqueEnvelopeV1 / ReductionOracleV1
(band2-2908 precedent) for the 8-parameter architecture budget; assertions unchanged.
"""
from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path

import numpy as np
import pytest

import src.shared.python.impact_optimization.trust_region_step_acceptance as gate
from src.shared.python.contracts import ContractViolationError
from src.shared.python.impact_optimization.trust_region_step_acceptance import (
    ReductionOracleV1,
    StepAcceptanceConfigV1,
    TorqueEnvelopeV1,
    TrustRegionStateV1,
    ZtcfZvcfProvenanceV1,
    evaluate_tr_step_and_backtrack,
    verify_step_acceptance_receipt,
)

pytestmark = pytest.mark.unit


def _prov() -> ZtcfZvcfProvenanceV1:
    ztcf = np.array([0.4, -1.2, 0.3]); zvcf = np.array([1.6, 2.2, -0.8])
    return ZtcfZvcfProvenanceV1(frame_id="z_up_rh", units="SI", ztcf_id="ztcf/1", zvcf_id="zvcf/2",
                                a_ztcf_rad_s2=ztcf, a_zvcf_rad_s2=zvcf, a_full_rad_s2=ztcf + zvcf,
                                a_zvcf_zero_torque_rad_s2=np.zeros(3, dtype=np.float64))


def _quad(tau: np.ndarray) -> float:
    return float(0.5 * np.dot(tau, tau))


def _ev(step, curr=(2.0, -2.0, 1.0), lo=None, ub=None, obj=_quad, f=None, pred=2.0, tr=None, cfg=None):
    c = np.asarray(curr, dtype=np.float64)
    lo = np.full(3, -5.0) if lo is None else lo; ub = np.full(3, 5.0) if ub is None else ub
    tr = tr or TrustRegionStateV1(radius=1.0, min_radius=0.1, max_radius=1.5)
    cfg = cfg or StepAcceptanceConfigV1(seed=7)
    return evaluate_tr_step_and_backtrack(
        tau_curr_nm=c, step_nm=np.asarray(step, dtype=np.float64),
        envelope_nm=TorqueEnvelopeV1(tau_min_nm=lo, tau_max_nm=ub),
        reduction=ReductionOracleV1(objective_fn=obj, current_obj=_quad(c) if f is None else f,
                                    predicted_reduction=pred),
        trust_region=tr, provenance=_prov(), config=cfg)


def test_ac01_accept_full_and_expand() -> None:
    res = _ev([-0.6, 0.6, -0.5])  # norm ~0.9849 >= 0.9 * radius
    assert res.accepted is True
    assert res.status == "ACCEPTED_FULL"
    assert res.alpha_accepted == pytest.approx(1.0, abs=1e-15)
    assert res.next_radius == pytest.approx(1.5, abs=1e-15)
    assert verify_step_acceptance_receipt(res) is True


def test_ac01_backtrack_shrinks_radius() -> None:
    res = _ev([-8.0, 8.0, -4.0], lo=np.full(3, -20.0), ub=np.full(3, 20.0),
              tr=TrustRegionStateV1(radius=12.0, min_radius=0.1, max_radius=20.0))
    assert res.accepted is True
    assert res.status == "ACCEPTED_BACKTRACK"
    assert 0.0 < res.alpha_accepted < 1.0
    assert res.next_radius == pytest.approx(3.0, abs=1e-15)


def test_ac01_reject_when_backtracks_exhausted() -> None:
    cfg = StepAcceptanceConfigV1(seed=3)
    res = _ev([1.0, 1.0, 1.0], tr=TrustRegionStateV1(radius=0.3, min_radius=0.1, max_radius=2.0), cfg=cfg)
    assert res.accepted is False  # objective ascends for every alpha
    assert res.status == "REJECTED_BACKTRACK_EXHAUSTED"
    assert res.alpha_accepted == pytest.approx(0.0, abs=1e-15)
    assert res.backtracks_used == cfg.max_backtracks
    assert np.array_equal(res.tau_next_nm, [2.0, -2.0, 1.0])
    assert res.next_radius == pytest.approx(0.1, abs=1e-15)
    assert res.radius_floor_reached is True
    assert verify_step_acceptance_receipt(res) is True


def test_ac01_nonfinite_full_step_still_backtracks() -> None:
    def capped(tau: np.ndarray) -> float:
        return float("inf") if float(np.linalg.norm(tau)) > 5.0 else _quad(tau)

    res = _ev([-8.0, 8.0, -4.0], f=4.5, obj=capped, lo=np.full(3, -20.0), ub=np.full(3, 20.0),
              tr=TrustRegionStateV1(radius=12.0, min_radius=0.1, max_radius=20.0))
    assert res.status == "ACCEPTED_BACKTRACK"
    assert np.isfinite(res.rho) and np.isfinite(res.next_obj)
    assert res.next_obj < 4.5


def test_ac02_ac03_clamping_binding_constraints_and_determinism() -> None:
    cfg = StepAcceptanceConfigV1(seed=42, binding_tol_nm=1e-9)
    tr = TrustRegionStateV1(radius=2.0, min_radius=0.05, max_radius=4.0)
    lb = np.array([0.0, -2.0, -1.0], dtype=np.float64)
    ub = np.array([2.0, 0.0, 1.0], dtype=np.float64)
    tau = np.array([1.5, -1.5, 0.5], dtype=np.float64)
    tau_orig = tau.copy()
    state_before = np.random.get_state()
    kw = {"lo": lb, "ub": ub, "pred": 1.5, "tr": tr, "cfg": cfg}
    r1 = _ev([-2.0, 2.0, -0.2], curr=tau, **kw)
    r2 = _ev([-2.0, 2.0, -0.2], curr=tau, **kw)
    assert np.array_equal(tau, tau_orig)
    assert np.all(r1.tau_next_nm >= lb) and np.all(r1.tau_next_nm <= ub)
    assert r1.tau_next_nm.flags.writeable is False
    assert [(b.index, b.side) for b in r1.binding_constraints] == [(0, "lower"), (1, "upper")]
    assert np.array_equal(r1.tau_next_nm, r2.tau_next_nm)
    assert r1.receipt_sha256 == r2.receipt_sha256
    assert re.fullmatch(r"[0-9a-f]{64}", r1.receipt_sha256)
    assert np.array_equal(np.random.get_state()[1], state_before[1])


def test_ac03_verifier_recomputes_and_rejects_forgery() -> None:
    res = _ev([-0.6, 0.6, -0.5])
    assert verify_step_acceptance_receipt(res) is True
    object.__setattr__(res, "alpha_accepted", 0.5)
    assert verify_step_acceptance_receipt(res) is False
    rej = _ev([1.0, 1.0, 1.0], tr=TrustRegionStateV1(radius=0.3, min_radius=0.1, max_radius=2.0))
    assert rej.accepted is False
    object.__setattr__(rej, "accepted", True)
    assert verify_step_acceptance_receipt(rej) is False


@pytest.mark.parametrize("bad_kwargs", [
    {"radius": True, "min_radius": 0.1, "max_radius": 2.0},
    {"radius": float("nan"), "min_radius": 0.1, "max_radius": 2.0},
    {"radius": float("inf"), "min_radius": 0.1, "max_radius": 2.0},
    {"radius": 0.05, "min_radius": 0.1, "max_radius": 2.0},
    {"radius": "1.0", "min_radius": 0.1, "max_radius": 2.0},
])
def test_ac05_pre_coercion_hygiene_rejects_bool_nan_inf_range_type(bad_kwargs: dict) -> None:
    with pytest.raises((ContractViolationError, TypeError)):
        TrustRegionStateV1(**bad_kwargs)


@pytest.mark.parametrize("bad_kwargs", [
    {"eta_accept": 0.9, "eta_expand": 0.75},
    {"eta_accept": 0.25, "eta_expand": 0.25},
    {"shrink_factor": 1.5},
    {"expand_factor": 0.5},
    {"backtrack_beta": 0.0},
    {"armijo_c1": 0.75},
    {"max_backtracks": 0},
    {"max_backtracks": 2.5},
    {"seed": True},
    {"seed": -1},
])
def test_ac05_config_domain_rejected(bad_kwargs: dict) -> None:
    with pytest.raises((ContractViolationError, TypeError)):
        StepAcceptanceConfigV1(**bad_kwargs)


@pytest.mark.parametrize("bad_step", [None, [1.0, 2.0, 3.0], np.array([np.nan, 0.0, 0.0]), np.array([[1.0]])])
def test_ac05_wrong_typed_inputs_rejected(bad_step: object) -> None:
    with pytest.raises((ContractViolationError, TypeError)):
        evaluate_tr_step_and_backtrack(
            tau_curr_nm=np.array([2.0, -2.0, 1.0]), step_nm=bad_step,
            envelope_nm=TorqueEnvelopeV1(tau_min_nm=np.full(3, -5.0), tau_max_nm=np.full(3, 5.0)),
            reduction=ReductionOracleV1(objective_fn=_quad, current_obj=4.5, predicted_reduction=2.0),
            trust_region=TrustRegionStateV1(radius=1.0), provenance=_prov(), config=StepAcceptanceConfigV1(seed=0))
    with pytest.raises((ContractViolationError, TypeError)):
        TorqueEnvelopeV1(tau_min_nm=np.full(3, -5.0), tau_max_nm=np.full(3, -7.0))
    with pytest.raises((ContractViolationError, TypeError)):
        ReductionOracleV1(objective_fn=_quad, current_obj=4.5, predicted_reduction=0.0)


def test_ac04_ztcf_zvcf_provenance_and_ast_hygiene() -> None:
    a = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    base = {"frame_id": "z_up_rh", "units": "SI", "ztcf_id": "ztcf/1", "zvcf_id": "zvcf/2",
            "a_ztcf_rad_s2": a, "a_zvcf_rad_s2": a, "a_full_rad_s2": 2.0 * a,
            "a_zvcf_zero_torque_rad_s2": np.zeros(3)}
    for over in (
        {"ztcf_id": "ztcf/2"},
        {"a_full_rad_s2": 3.0 * a},
        {"frame_id": "z_up_lh"},
        {"a_zvcf_zero_torque_rad_s2": np.full(3, 1.0e-9)},
    ):
        with pytest.raises(ContractViolationError):
            ZtcfZvcfProvenanceV1(**{**base, **over})
    # tests/conftest.py chdirs every test to tmp_path (#7935); resolve the module.
    tree = ast.parse(Path(inspect.getfile(gate)).read_text(encoding="utf-8"))
    assert not any(isinstance(n, ast.Assert) for n in ast.walk(tree))
    assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print"
                   for n in ast.walk(tree))
