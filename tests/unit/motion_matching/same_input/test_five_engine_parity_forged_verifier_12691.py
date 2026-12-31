"""Forged-record verifier tests for #12691 five-engine flex-shaft parity.

The report dataclass only checks internal consistency (passed vs. its own
metrics). A record whose metrics were fabricated below the gates would pass
that check, so ``verify_five_engine_parity_report`` recomputes the verdict
from the traces and rejects any record that disagrees.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching.same_input.five_engine_flex_parity_contract import (
    FIVE_PARITY_ENGINES,
    EngineParityMetrics,
    EngineShaftTrace,
    FiveEngineParityReport,
    evaluate_five_engine_parity,
    verify_five_engine_parity_report,
)

pytestmark = pytest.mark.unit


def _valid_config(kappa_eq: float = 1.0e3) -> dict[str, Any]:
    return {
        "shaft_mode": "chain",
        "ei_nm2": 42.0,
        "stiffness_scale": 1.0,
        "damping_nms_per_rad": 0.18,
        "zeta": 0.02,
        "kappa_eq": kappa_eq,
        "coordinate_frame": "z_up_rh",
    }


def _ref_trace() -> EngineShaftTrace:
    t = np.linspace(0.0, 0.25, 64, dtype=np.float64)
    grip = np.column_stack([np.sin(4.0 * t), np.cos(4.0 * t), 1.1 + 0.1 * t])
    defl = 0.085 * np.sin(2.0 * math.pi * 4.3 * t) + 0.01
    speed = 12.0 + 36.0 * (t / 0.25)
    return EngineShaftTrace(
        "mujoco", "chain", grip, defl, speed, np.float64(4.30), None
    )


def _traces(
    ref: EngineShaftTrace, perturb: float = 1.0e-9
) -> dict[str, EngineShaftTrace]:
    out: dict[str, EngineShaftTrace] = {}
    for idx, eng in enumerate(sorted(FIVE_PARITY_ENGINES), start=1):
        out[eng] = EngineShaftTrace(
            eng,
            "chain",
            ref.grip_pos_m.copy(),
            ref.tip_deflection_m * (1.0 + perturb * idx / 5.0),
            ref.head_speed_mps * (1.0 + 0.2 * perturb),
            np.float64(float(ref.f1_hz) * (1.0 + 0.3 * perturb)),
            "R2025b" if eng == "simscape" else None,
        )
    return out


def _zeroed(report: FiveEngineParityReport) -> FiveEngineParityReport:
    forged = {
        eng: EngineParityMetrics(
            np.float64(0.0), np.float64(0.0), np.float64(0.0), np.float64(0.0)
        )
        for eng in report.metrics
    }
    return FiveEngineParityReport(forged, report.kappa, True, report.verified_engines)


def test_verifier_accepts_genuine_report_and_exposes_condition_factor() -> None:
    cfg = _valid_config(kappa_eq=1.0e4)
    ref = _ref_trace()
    traces = _traces(ref, 1.2e-9)
    report = evaluate_five_engine_parity(ref, traces, cfg)
    assert verify_five_engine_parity_report(report, ref, traces, cfg) is True
    expected_phi = 1.0 + 0.05 * math.log10(1.0e4)
    assert math.isclose(float(report.condition_factor), expected_phi, rel_tol=1e-12)


def test_verifier_rejects_zeroed_metrics_forgery() -> None:
    cfg = _valid_config()
    ref = _ref_trace()
    traces = _traces(ref)
    report = _zeroed(evaluate_five_engine_parity(ref, traces, cfg))
    with pytest.raises(ValueError, match=r"forged.*drake"):
        verify_five_engine_parity_report(report, ref, traces, cfg)


def test_verifier_rejects_report_for_traces_that_breach_gates() -> None:
    cfg = _valid_config()
    ref = _ref_trace()
    good = _traces(ref)
    report = evaluate_five_engine_parity(ref, good, cfg)
    bad = dict(good)
    bad["pinocchio"] = EngineShaftTrace(
        **{
            **bad["pinocchio"].__dict__,
            "head_speed_mps": ref.head_speed_mps * (1.0 + 4.0e-8),
        }
    )
    with pytest.raises(ValueError, match="forged"):
        verify_five_engine_parity_report(report, ref, bad, cfg)


@pytest.mark.parametrize(
    ("mutate", "exc", "pat"),
    [
        (lambda r: ("kappa", np.float64(1.0e2)), ValueError, "forged.*kappa"),
        (lambda r: ("passed", np.bool_(True)), TypeError, "bool"),
        (lambda r: ("passed", 1), TypeError, "bool"),
    ],
)
def test_verifier_rejects_forged_kappa_and_nonbool_passed(
    mutate: Any, exc: type, pat: str
) -> None:
    cfg = _valid_config()
    ref = _ref_trace()
    traces = _traces(ref)
    report = evaluate_five_engine_parity(ref, traces, cfg)
    kwargs: dict[str, Any] = {
        "metrics": dict(report.metrics),
        "kappa": report.kappa,
        "passed": report.passed,
        "verified_engines": report.verified_engines,
    }
    field, value = mutate(report)
    kwargs[field] = value
    with pytest.raises(exc, match=pat):
        verify_five_engine_parity_report(
            FiveEngineParityReport(**kwargs),
            ref,
            traces,
            cfg,  # type: ignore[arg-type]
        )


def test_verifier_rejects_wrong_types_and_bad_config() -> None:
    cfg = _valid_config()
    ref = _ref_trace()
    traces = _traces(ref)
    report = evaluate_five_engine_parity(ref, traces, cfg)
    with pytest.raises(TypeError, match="FiveEngineParityReport"):
        verify_five_engine_parity_report(report.__dict__, ref, traces, cfg)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="EngineShaftTrace"):
        verify_five_engine_parity_report(report, "mujoco", traces, cfg)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"N\*m\^2"):
        verify_five_engine_parity_report(report, ref, traces, {**cfg, "ei_nm2": 0.0})
    with pytest.raises(TypeError, match="bool"):
        verify_five_engine_parity_report(report, ref, traces, {**cfg, "ei_nm2": True})
