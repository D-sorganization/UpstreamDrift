"""Failing-first TDD & DbC tests for #12691 five-engine flex-shaft parity."""

from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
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
    report = evaluate_five_engine_parity(ref, _traces(ref, 1.2e-9), cfg)
    assert report.passed is True
    assert report.verified_engines == (
        "drake",
        "myosuite",
        "opensim",
        "pinocchio",
        "simscape",
    )
    scaled = evaluate_five_engine_parity(
        _scaled(ref, 7.5),
        {k: _scaled(v, 7.5) for k, v in _traces(ref, 1.2e-9).items()},
        cfg,
    )
    for eng in sorted(FIVE_PARITY_ENGINES):
        assert math.isclose(
            report.metrics[eng].rel_tip_deflection_err,
            scaled.metrics[eng].rel_tip_deflection_err,
            rel_tol=1e-5,
        )


def test_relative_tolerance_violation_and_simscape_release_lock_rejected() -> None:
    cfg = _valid_config(kappa_eq=10.0)
    ref = _ref_trace()
    bad = _traces(ref)
    bad["pinocchio"] = EngineShaftTrace(
        **{
            **bad["pinocchio"].__dict__,
            "head_speed_mps": ref.head_speed_mps * (1.0 + 4.0e-8),
        }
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
    report = evaluate_five_engine_parity(ref, _traces(ref), _valid_config())
    forged = dict(report.metrics)
    forged["drake"] = EngineParityMetrics(
        np.float64(0.0), np.float64(9.9e-1), np.float64(0.0), np.float64(0.0)
    )
    with pytest.raises(ValueError, match="forged"):
        FiveEngineParityReport(forged, report.kappa, True, report.verified_engines)
    with pytest.raises(TypeError):
        report.metrics["drake"] = report.metrics["pinocchio"]  # type: ignore[index]


@pytest.mark.parametrize(
    ("field", "name", "factor", "kappa_eq"),
    [
        ("grip_pos_m", "rel_grip_err", 1.0 + 1.0e-9, 1.0e3),
        ("grip_pos_m", "rel_grip_err", 1.0 + 5.0e-8, 1.0e8),
        ("tip_deflection_m", "rel_tip_deflection_err", 1.0 + 2.0e-8, 1.0e8),
        ("head_speed_mps", "rel_head_speed_err", 1.0 + 2.0e-8, 1.0e8),
        ("f1_hz", "rel_f1_err", 1.0 + 2.0e-8, 1.0e8),
    ],
)
def test_each_gate_rejects_a_breach_of_the_chain_tolerance(
    field: str, name: str, factor: float, kappa_eq: float
) -> None:
    ref = _ref_trace()
    traces = _traces(ref, 0.0)
    value = getattr(ref, field)
    if field == "grip_pos_m":
        centre = value.mean(axis=0)
        value = centre + (value - centre) * factor
    else:
        value = value * factor
    traces["drake"] = EngineShaftTrace(**{**traces["drake"].__dict__, field: value})
    with pytest.raises(ValueError, match=rf"drake: {name}"):
        evaluate_five_engine_parity(ref, traces, _valid_config(kappa_eq))


@pytest.mark.parametrize("substitute", ["opensim", "mujoco"])
def test_rejects_trace_whose_engine_does_not_match_its_roster_key(
    substitute: str,
) -> None:
    ref = _ref_trace()
    traces = _traces(ref)
    traces["drake"] = ref if substitute == "mujoco" else traces[substitute]
    with pytest.raises(ValueError, match=rf"drake.*{substitute}"):
        evaluate_five_engine_parity(ref, traces, _valid_config())


_HOSTILE_ARRAYS: dict[str, Any] = {
    "complex": lambda a: a.astype(np.complex128) + 1000.0j,
    "bool": lambda a: a > 0.5,
    "str": lambda a: np.array([f"{v:.9f}" for v in a.ravel()], dtype="<U16").reshape(
        a.shape
    ),
    "object": lambda a: a.astype(object),
}


@pytest.mark.parametrize("field", ["grip_pos_m", "tip_deflection_m", "head_speed_mps"])
@pytest.mark.parametrize("kind", sorted(_HOSTILE_ARRAYS))
def test_trace_rejects_non_real_array_dtypes(field: str, kind: str) -> None:
    ref = _ref_trace()
    hostile = _HOSTILE_ARRAYS[kind](getattr(ref, field))
    with pytest.raises(TypeError, match="real SI numbers"):
        EngineShaftTrace(**{**ref.__dict__, field: hostile})


def test_trace_accepts_integral_arrays_as_float64() -> None:
    trace = EngineShaftTrace(
        "mujoco",
        "chain",
        np.ones((8, 3), dtype=np.int64),
        np.ones(8, dtype=np.int64),
        np.ones(8, dtype=np.int64),
        np.int64(4),
        None,
    )
    assert trace.grip_pos_m.dtype == np.float64


def test_reference_must_be_the_mujoco_chain_trace() -> None:
    ref = _ref_trace()
    with pytest.raises(ValueError, match="reference engine must be 'mujoco'"):
        evaluate_five_engine_parity(
            _traces(ref)["drake"], _traces(ref), _valid_config()
        )


def test_engine_roster_must_be_exactly_the_five_engines() -> None:
    ref = _ref_trace()
    missing = _traces(ref)
    del missing["drake"]
    with pytest.raises(ValueError, match="roster must be exactly"):
        evaluate_five_engine_parity(ref, missing, _valid_config())
    extra = {**_traces(ref), "mujoco": ref}
    with pytest.raises(ValueError, match="roster must be exactly"):
        evaluate_five_engine_parity(ref, extra, _valid_config())


def test_zero_reference_norm_is_rejected_before_scoring() -> None:
    ref = _ref_trace()
    frozen_grip = EngineShaftTrace(
        "mujoco",
        "chain",
        np.full_like(ref.grip_pos_m, 0.25),
        ref.tip_deflection_m.copy(),
        ref.head_speed_mps.copy(),
        ref.f1_hz,
        None,
    )
    with pytest.raises(ValueError, match="reference norms"):
        evaluate_five_engine_parity(frozen_grip, _traces(frozen_grip), _valid_config())
    zero_defl = EngineShaftTrace(
        "mujoco",
        "chain",
        ref.grip_pos_m.copy(),
        np.zeros_like(ref.tip_deflection_m),
        ref.head_speed_mps.copy(),
        ref.f1_hz,
        None,
    )
    with pytest.raises(ValueError, match="reference norms"):
        evaluate_five_engine_parity(zero_defl, _traces(zero_defl), _valid_config())


def test_mismatched_sampling_grid_is_rejected() -> None:
    ref = _ref_trace()
    traces = _traces(ref)
    half = ref.grip_pos_m.shape[0] // 2
    traces["drake"] = EngineShaftTrace(
        "drake",
        "chain",
        ref.grip_pos_m[:half].copy(),
        ref.tip_deflection_m[:half].copy(),
        ref.head_speed_mps[:half].copy(),
        ref.f1_hz,
        None,
    )
    with pytest.raises(ValueError, match="sampling grid"):
        evaluate_five_engine_parity(ref, traces, _valid_config())


def test_evaluate_rejects_wrong_argument_types() -> None:
    ref = _ref_trace()
    traces = _traces(ref)
    with pytest.raises(TypeError, match="reference must be an EngineShaftTrace"):
        evaluate_five_engine_parity(object(), traces, _valid_config())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="engines must be a mapping"):
        evaluate_five_engine_parity(ref, list(traces.values()), _valid_config())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="drake trace must be an EngineShaftTrace"):
        evaluate_five_engine_parity(
            ref,
            {**traces, "drake": object()},
            _valid_config(),  # type: ignore[dict-item]
        )


def test_report_rejects_duck_typed_metrics() -> None:
    ref = _ref_trace()
    report = evaluate_five_engine_parity(ref, _traces(ref), _valid_config())
    duck = SimpleNamespace(**dict.fromkeys(vars(report.metrics["drake"]), math.nan))
    with pytest.raises(TypeError, match="EngineParityMetrics"):
        FiveEngineParityReport(
            dict.fromkeys(report.metrics, duck),  # type: ignore[arg-type]
            report.kappa,
            True,
            report.verified_engines,
        )


def test_shared_non_cyclic_reference_is_accepted() -> None:
    shared = [1.0]
    validate_shaft_config_mapping({**_valid_config(), "a": shared, "b": shared})


def test_evaluate_is_pure_never_mutating_caller_data() -> None:
    cfg = _valid_config()
    ref = _ref_trace()
    before = np.array(ref.grip_pos_m, copy=True)
    evaluate_five_engine_parity(ref, _traces(ref), cfg)
    np.testing.assert_array_equal(ref.grip_pos_m, before)
    assert cfg == _valid_config()


def _committed_receipt() -> dict[str, Any]:
    path = (
        Path(__file__).resolve().parents[4]
        / "docs/development/full_body_models/evidence/flex_shaft/r11/r11_chain_receipt.json"
    )
    return json.loads(path.read_text(encoding="utf-8"))


def _reseal(receipt: dict[str, Any]) -> dict[str, Any]:
    body = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    canonical = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")
    return {**receipt, "receipt_sha256": hashlib.sha256(canonical).hexdigest()}


def test_receipt_wrapper_gates_on_both_receipt_and_five_engine_traces() -> None:
    from src.shared.python.motion_matching.club_shaft_receipt import (
        verify_chain_receipt_with_five_engine_parity,
    )

    ref = _ref_trace()
    result = verify_chain_receipt_with_five_engine_parity(
        _committed_receipt(), ref, _traces(ref), _valid_config()
    )
    assert result["pass"] is True
    assert result["receipt"]["pass"] is True
    assert result["five_engine_report"].passed is True
    forged = _committed_receipt()
    forged["impact_window"]["engines"]["drake"][
        "max_deflection_difference_vs_mujoco_m"
    ] = 0.5
    with pytest.raises(ValueError, match="receipt"):
        verify_chain_receipt_with_five_engine_parity(
            _reseal(forged), ref, _traces(ref), _valid_config()
        )
    bad = _traces(ref, 0.0)
    bad["drake"] = EngineShaftTrace(
        **{
            **bad["drake"].__dict__,
            "tip_deflection_m": ref.tip_deflection_m * (1.0 + 2.0e-8),
        }
    )
    with pytest.raises(ValueError, match=r"drake: rel_tip_deflection_err"):
        verify_chain_receipt_with_five_engine_parity(
            _committed_receipt(), ref, bad, _valid_config()
        )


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
