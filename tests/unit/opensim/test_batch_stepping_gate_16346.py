"""Failing-first TDD suite for OpenSim 4.6 batch-stepping provenance gate (Refs #16346)."""

from __future__ import annotations

import ast
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.engines.physics_engines.opensim.batch_stepping_gate import (
    UD_OSIM_ABI_MAJOR,
    AnalysisOutputTableV1,
    AnalysisSchemaError,
    BatchSteppingNumericError,
    FixedStepDriftError,
    PodStepReceiptError,
    PodStepReceiptV1,
    evaluate_batch_stepping_gate,
    validate_fixed_step_schedule,
    validate_pod_step_receipt,
    verify_batch_stepping_receipt_digest,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
PROD_PATH = REPO_ROOT / "src/engines/physics_engines/opensim/batch_stepping_gate.py"


def _ok(cond: bool, msg: str) -> None:
    if not cond:
        pytest.fail(msg)


def _valid_table(t: np.ndarray | None = None) -> AnalysisOutputTableV1:
    ts = np.array([0.0, 0.002, 0.004, 0.006], dtype=np.float64) if t is None else t
    return AnalysisOutputTableV1(
        analysis_name="Kinematics",
        frame_id="z_up_rh",
        units_system="SI",
        time_s=ts,
        column_units={"pelvis_tz": "m", "hip_flexion_r": "rad", "hip_moment_r": "N*m"},
        columns={
            "pelvis_tz": np.array([-0.0, 0.91, 0.92, 0.93], dtype=np.float64),
            "hip_flexion_r": np.array([0.0, 0.1, 0.2, 0.3], dtype=np.float64),
            "hip_moment_r": np.array([10.0, 12.5, 11.0, 9.5], dtype=np.float64),
        },
    )


def _valid_pod(step_count: int = 3) -> PodStepReceiptV1:
    return PodStepReceiptV1(
        abi_major=UD_OSIM_ABI_MAJOR,
        opensim_major=4,
        opensim_minor=6,
        sizeof_real=8,
        integrator_mode="fixed_step",
        step_count=step_count,
        dt_s=0.002,
        status_code=0,
    )


def test_ac01_fixed_step_pass_and_adaptive_drift_fail_closed() -> None:
    """AC-01: Uniform dt_s passes; adaptive jitter > 1e-12 s or dt_s <= 0 fails closed."""
    receipt = evaluate_batch_stepping_gate(
        dt_s=0.002, table=_valid_table(), pod_receipt=_valid_pod()
    )
    _ok(receipt.step_count == 3, "Expected 3 steps")
    _ok(receipt.max_step_jitter_s <= 1e-12, "Expected jitter <= 1e-12 s")

    drifted_t = np.array([0.0, 0.002, 0.004000001, 0.006], dtype=np.float64)
    with pytest.raises(FixedStepDriftError, match="jitter"):
        evaluate_batch_stepping_gate(
            dt_s=0.002, table=_valid_table(drifted_t), pod_receipt=_valid_pod()
        )

    with pytest.raises(FixedStepDriftError):
        evaluate_batch_stepping_gate(
            dt_s=0.0, table=_valid_table(), pod_receipt=_valid_pod()
        )


def test_ac02_analysis_schema_si_units_and_row_parity() -> None:
    """AC-02: Rejects non-SI units (deg/mm), wrong frame, and column length mismatch."""
    bad_units = AnalysisOutputTableV1(
        analysis_name="Kinematics",
        frame_id="z_up_rh",
        units_system="SI",
        time_s=np.array([0.0, 0.002], dtype=np.float64),
        column_units={"hip_flexion_r": "deg"},
        columns={"hip_flexion_r": np.array([0.0, 5.0], dtype=np.float64)},
    )
    with pytest.raises(AnalysisSchemaError, match="SI"):
        evaluate_batch_stepping_gate(
            dt_s=0.002, table=bad_units, pod_receipt=_valid_pod(step_count=1)
        )

    bad_len = AnalysisOutputTableV1(
        analysis_name="Kinematics",
        frame_id="z_up_rh",
        units_system="SI",
        time_s=np.array([0.0, 0.002, 0.004], dtype=np.float64),
        column_units={"pelvis_tz": "m"},
        columns={"pelvis_tz": np.array([0.9, 0.91], dtype=np.float64)},
    )
    with pytest.raises(AnalysisSchemaError, match="length"):
        evaluate_batch_stepping_gate(
            dt_s=0.002, table=bad_len, pod_receipt=_valid_pod(step_count=2)
        )


@pytest.mark.parametrize(
    "bad_dt", [True, np.bool_(True), float("nan"), float("inf"), 1 + 0j]
)
def test_ac03_pre_coercion_numeric_hygiene_and_neg_zero_canon(bad_dt: object) -> None:
    """AC-03: Rejects bool/np.bool_/NaN/Inf/complex pre-coercion; canonicalizes -0.0 -> +0.0."""
    with pytest.raises(BatchSteppingNumericError):
        evaluate_batch_stepping_gate(
            dt_s=bad_dt,  # type: ignore[arg-type]
            table=_valid_table(),
            pod_receipt=_valid_pod(),
        )

    t_pos = _valid_table()
    t_neg = _valid_table(np.array([-0.0, 0.002, 0.004, 0.006], dtype=np.float64))
    r1 = evaluate_batch_stepping_gate(dt_s=0.002, table=t_pos, pod_receipt=_valid_pod())
    r2 = evaluate_batch_stepping_gate(dt_s=0.002, table=t_neg, pod_receipt=_valid_pod())
    _ok(math.copysign(1.0, r2.t_start_s) == 1.0, "-0.0 must canonicalize to +0.0")
    _ok(r1.receipt_sha256 == r2.receipt_sha256, "Canonical -0.0 digests must match")


@pytest.mark.parametrize(
    "bad_pod",
    [
        PodStepReceiptV1(2, 4, 6, 8, "fixed_step", 3, 0.002, 0),
        PodStepReceiptV1(1, 4, 5, 8, "fixed_step", 3, 0.002, 0),
        PodStepReceiptV1(1, 4, 6, 8, "adaptive_rk45", 3, 0.002, 0),
        PodStepReceiptV1(1, 4, 6, 8, "fixed_step", 4, 0.002, 0),
        PodStepReceiptV1(1, 4, 6, 8, "fixed_step", 3, 0.002, 5),
    ],
)
def test_ac04_pod_abi_major_and_step_receipt_validation(
    bad_pod: PodStepReceiptV1,
) -> None:
    """AC-04: Non-ABI-1, non-4.6, adaptive, wrong step_count, or error status fails closed."""
    with pytest.raises(PodStepReceiptError):
        evaluate_batch_stepping_gate(
            dt_s=0.002, table=_valid_table(), pod_receipt=bad_pod
        )


def test_ac05_frozen_dto_and_rfc8259_sha256_verification() -> None:
    """AC-05: Receipt is frozen, 64-hex SHA-256 verifies, and caller arrays are unmutated."""
    tbl = _valid_table()
    ts_orig = tbl.time_s.copy()
    r = evaluate_batch_stepping_gate(dt_s=0.002, table=tbl, pod_receipt=_valid_pod())
    _ok(len(r.receipt_sha256) == 64, "Expected 64-hex SHA-256")
    _ok(verify_batch_stepping_receipt_digest(r) is True, "Digest verification failed")
    np.testing.assert_array_equal(tbl.time_s, ts_orig)
    with pytest.raises(AttributeError):
        r.step_count = 99  # type: ignore[misc]


def test_ac06_ast_no_assert_print_and_zero_opensim_import() -> None:
    """AC-06: Production file has zero ast.Assert/print/opensim imports and runs under python -O."""
    tree = ast.parse(PROD_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        _ok(
            not isinstance(node, ast.Assert), "Bare assert forbidden in production code"
        )
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            _ok(node.func.id != "print", "print() forbidden in production code")
        if isinstance(node, ast.Import):
            _ok(
                all(a.name.split(".")[0] != "opensim" for a in node.names),
                "opensim import forbidden",
            )
        if isinstance(node, ast.ImportFrom) and node.module:
            _ok(
                node.module.split(".")[0] != "opensim",
                "opensim import forbidden",
            )

    proc = subprocess.run(
        [
            sys.executable,
            "-O",
            "-c",
            "import sys; sys.modules['opensim']=None; "
            "import src.engines.physics_engines.opensim.batch_stepping_gate",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    _ok(proc.returncode == 0, f"python -O import failed: {proc.stderr}")


def test_ac03_overflow_int_raises_numeric_error() -> None:
    """AC-03: Huge ints (e.g. 10**400) raise BatchSteppingNumericError, not OverflowError."""
    huge = 10**400
    tbl = _valid_table()
    pod = _valid_pod()

    with pytest.raises(BatchSteppingNumericError):
        evaluate_batch_stepping_gate(dt_s=huge, table=tbl, pod_receipt=pod)

    with pytest.raises(BatchSteppingNumericError):
        evaluate_batch_stepping_gate(
            dt_s=0.002, table=tbl, pod_receipt=pod, jitter_atol_s=huge
        )

    with pytest.raises(BatchSteppingNumericError):
        validate_fixed_step_schedule(tbl.time_s, huge)

    huge_pod = replace(pod, dt_s=huge)
    with pytest.raises(BatchSteppingNumericError):
        validate_pod_step_receipt(huge_pod, expected_step_count=3, expected_dt_s=0.002)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_ac05_tampered_non_finite_receipt_returns_false(bad_value: float) -> None:
    """AC-05: Verifier fails closed with False on non-finite tampered fields."""
    receipt = evaluate_batch_stepping_gate(
        dt_s=0.002, table=_valid_table(), pod_receipt=_valid_pod()
    )
    tampered = replace(receipt, dt_s=bad_value)
    _ok(
        verify_batch_stepping_receipt_digest(tampered) is False,
        f"Expected False for tampered dt_s={bad_value!r}",
    )
