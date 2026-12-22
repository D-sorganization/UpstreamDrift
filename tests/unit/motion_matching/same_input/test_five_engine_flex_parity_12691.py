"""Failing-first TDD & DbC tests for #12691 five-engine flex-shaft parity."""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching.same_input.five_engine_flex_parity_contract import (
    FIVE_PARITY_ENGINES,
    MAX_CONFIG_DEPTH,
    EngineParityMetrics,
    EngineShaftTrace,
    FiveEngineParityReport,
    evaluate_five_engine_parity,
    validate_shaft_config_mapping,
)

pytestmark = pytest.mark.unit

SRC_FILE = (
    Path(__file__).resolve().parents[4]
    / "src/shared/python/motion_matching/same_input/five_engine_flex_parity_contract.py"
)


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
    ref: EngineShaftTrace, perturb: float = 1.5e-3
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


def _scaled(trace: EngineShaftTrace, alpha: float) -> EngineShaftTrace:
    return EngineShaftTrace(
        trace.engine,
        trace.shaft_mode,
        trace.grip_pos_m * alpha,
        trace.tip_deflection_m * alpha,
        trace.head_speed_mps * alpha,
        np.float64(float(trace.f1_hz) * alpha),
        trace.matlab_release,
    )


def test_five_engine_relative_parity_passes_and_preserves_scale_invariance() -> None:
    cfg = _valid_config(kappa_eq=1.0e4)
    ref = _ref_trace()
    report = evaluate_five_engine_parity(ref, _traces(ref, 1.2e-3), cfg)
    assert report.passed is True
    assert report.verified_engines == (
        "drake",
        "myosuite",
        "opensim",
        "pinocchio",
        "simscape",
    )
    assert math.isclose(float(report.condition_factor), 1.2, rel_tol=1e-12)  # Phi(1e4)
    scaled = evaluate_five_engine_parity(
        _scaled(ref, 7.5),
        {k: _scaled(v, 7.5) for k, v in _traces(ref, 1.2e-3).items()},
        cfg,
    )
    for eng in sorted(FIVE_PARITY_ENGINES):
        assert math.isclose(
            report.metrics[eng].rel_tip_deflection_err,
            scaled.metrics[eng].rel_tip_deflection_err,
            rel_tol=1e-12,
        )


def test_relative_tolerance_violation_and_simscape_release_lock_rejected() -> None:
    cfg = _valid_config(kappa_eq=10.0)  # Phi(10) = 1.05 -> head-speed bound 2.625e-3
    ref = _ref_trace()
    bad = _traces(ref, 1.0e-4)
    bad["pinocchio"] = EngineShaftTrace(
        **{**bad["pinocchio"].__dict__, "head_speed_mps": ref.head_speed_mps * 1.004}
    )
    with pytest.raises(ValueError, match=r"pinocchio.*rel_head_speed"):
        evaluate_five_engine_parity(ref, bad, cfg)
    bad["simscape"] = EngineShaftTrace(
        **{**bad["simscape"].__dict__, "matlab_release": "R2024b"}
    )
    with pytest.raises(ValueError, match="R2025b"):
        evaluate_five_engine_parity(ref, bad, cfg)
    with pytest.raises(ValueError, match="chain"):
        EngineShaftTrace(**{**bad["drake"].__dict__, "shaft_mode": "ballpark_rigid"})


@pytest.mark.parametrize(
    ("key", "bad", "exc", "pat"),
    [
        ("ei_nm2", True, TypeError, "bool"),
        ("ei_nm2", np.bool_(True), TypeError, "bool"),
        ("ei_nm2", "42.0", TypeError, "real"),
        ("damping_nms_per_rad", None, TypeError, "real"),
        ("zeta", [0.02], TypeError, "real"),
        ("ei_nm2", float("nan"), ValueError, "finite"),
        ("ei_nm2", float("inf"), ValueError, "finite"),
        ("damping_nms_per_rad", float("-inf"), ValueError, "finite"),
        ("stiffness_scale", 1e308, ValueError, "range"),
        ("ei_nm2", 0.0, ValueError, r"N\*m\^2"),
        ("ei_nm2", -12.0, ValueError, r"N\*m\^2"),
        ("ei_nm2", 2.0e5, ValueError, r"N\*m\^2"),
        ("damping_nms_per_rad", -0.01, ValueError, r"N\*m\*s/rad"),
        ("damping_nms_per_rad", 500.0, ValueError, r"N\*m\*s/rad"),
        ("zeta", -0.1, ValueError, "dimensionless"),
        ("zeta", 1.5, ValueError, "dimensionless"),
        ("kappa_eq", 0.5, ValueError, "kappa"),
        ("kappa_eq", 1.0e10, ValueError, "kappa"),
    ],
)
def test_rejects_bool_nonfinite_out_of_range_and_wrong_types(
    key: str, bad: object, exc: type, pat: str
) -> None:
    with pytest.raises(exc, match=pat):
        validate_shaft_config_mapping({**_valid_config(), key: bad})


@pytest.mark.parametrize("bad_root", [["not", "a", "mapping"], None, 42, 3.5])
def test_rejects_non_mapping_config_roots(bad_root: object) -> None:
    with pytest.raises(TypeError):
        validate_shaft_config_mapping(bad_root)  # type: ignore[arg-type]


def test_cyclic_and_deeply_nested_configs_prevent_recursion_error() -> None:
    cyclic = _valid_config()
    cyclic["self_cycle"] = cyclic
    with pytest.raises(ValueError, match=r"cyclic|nested"):
        validate_shaft_config_mapping(cyclic)
    deep: dict[str, Any] = _valid_config()
    cursor = deep.setdefault("metadata", {})
    for _ in range(MAX_CONFIG_DEPTH + 24):
        cursor = cursor.setdefault("child", {})
    with pytest.raises(ValueError, match=r"depth|nested"):
        validate_shaft_config_mapping(deep)


def test_forged_parity_report_is_rejected_by_recomputation() -> None:
    ref = _ref_trace()
    report = evaluate_five_engine_parity(ref, _traces(ref, 1.0e-4), _valid_config())
    forged = dict(report.metrics)
    forged["drake"] = EngineParityMetrics(
        np.float64(0.0), np.float64(9.9e-1), np.float64(1.0e-6), np.float64(1.0e-6)
    )
    with pytest.raises(ValueError, match="forged"):
        FiveEngineParityReport(
            forged, report.kappa, report.condition_factor, True, report.verified_engines
        )
    with pytest.raises(TypeError):
        report.metrics["drake"] = report.metrics["pinocchio"]  # type: ignore[index]


def test_evaluate_is_pure_never_mutating_caller_data() -> None:
    cfg = _valid_config()
    ref = _ref_trace()
    before = np.array(ref.grip_pos_m, copy=True)
    evaluate_five_engine_parity(ref, _traces(ref, 1.0e-4), cfg)
    np.testing.assert_array_equal(ref.grip_pos_m, before)
    assert cfg == _valid_config()


def test_ast_hygiene_zero_bare_assert_print_pyqt6_or_bpy() -> None:
    tree = ast.parse(SRC_FILE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        assert not isinstance(node, ast.Assert)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "print"
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
            )
            assert all("PyQt6" not in m and "bpy" not in m for m in mods)
