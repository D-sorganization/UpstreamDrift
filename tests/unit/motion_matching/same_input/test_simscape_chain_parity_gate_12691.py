"""Acceptance tests for the Simscape chain parity gate (#12691, slice 848).

The gate is pure Python: a Simscape chain bundle is accepted only with a
parity receipt from MATLAB R2025b, and receipts for the core chain engines
must stay inside the measured R6 tolerances. Nothing here starts MATLAB.
"""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.motion_matching.same_input import (
    enforce_chain_bundle_gate,
)
from src.shared.python.motion_matching.same_input.simscape_chain_parity_gate import (
    CORE_CHAIN_PARITY_ENGINES,
    MAX_F1_REL_DIFF,
    MAX_HEAD_SPEED_DIFF_MPS,
    MAX_TIP_DEFLECTION_DIFF_M,
    REQUIRED_SIMSCAPE_RELEASE,
    EngineChainParityReceipt,
    SimscapeChainBundleRefusedError,
    evaluate_chain_bundle_gate,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[4]
SRC_GATE = (
    ROOT / "src/shared/python/motion_matching/same_input/simscape_chain_parity_gate.py"
)
VALID_SHA = "a" * 64


def _receipt(
    engine: str,
    release: str | None = None,
    tip_m: float = 4.5e-4,
    speed_mps: float = 0.04,
    f1_rel: float = 2.0e-3,
    passed: bool = True,
) -> EngineChainParityReceipt:
    return EngineChainParityReceipt(
        engine=engine,
        shaft_mode="chain",
        matlab_release=release,
        tip_deflection_diff_m=np.float64(tip_m),
        head_speed_diff_mps=np.float64(speed_mps),
        f1_rel_diff=np.float64(f1_rel),
        parity_passed=passed,
        receipt_sha256=VALID_SHA,
    )


def _passing_core_receipts() -> dict[str, EngineChainParityReceipt]:
    return {engine: _receipt(engine) for engine in sorted(CORE_CHAIN_PARITY_ENGINES)}


def test_gate_lives_under_the_src_package() -> None:
    assert SRC_GATE.is_file()
    assert SRC_GATE.is_relative_to(ROOT / "src")


def test_simscape_chain_without_receipt_is_refused() -> None:
    with pytest.raises(SimscapeChainBundleRefusedError, match=r"simscape.*R2025b"):
        evaluate_chain_bundle_gate(
            "simscape",
            "chain",
            receipt=None,
            core_receipts=_passing_core_receipts(),
        )


@pytest.mark.parametrize("bad_release", [None, "", "R2024b", "R2025a"])
def test_simscape_chain_wrong_release_is_refused(bad_release: str | None) -> None:
    with pytest.raises(SimscapeChainBundleRefusedError, match="R2025b"):
        evaluate_chain_bundle_gate(
            "simscape",
            "chain",
            receipt=_receipt("simscape", release=bad_release),
            core_receipts=_passing_core_receipts(),
        )


@pytest.mark.parametrize("engine", sorted(CORE_CHAIN_PARITY_ENGINES))
def test_core_receipt_inside_tolerance_passes(engine: str) -> None:
    decision = evaluate_chain_bundle_gate(
        engine,
        "chain",
        receipt=_receipt(
            engine,
            tip_m=float(MAX_TIP_DEFLECTION_DIFF_M),
            speed_mps=float(MAX_HEAD_SPEED_DIFF_MPS),
            f1_rel=float(MAX_F1_REL_DIFF),
        ),
    )
    assert decision.allowed is True
    assert decision.engine == engine
    assert decision.shaft_mode == "chain"


@pytest.mark.parametrize(
    ("metric", "value", "unit"),
    [
        ("tip_deflection_diff_m", 1.0001e-3, "m"),
        ("head_speed_diff_mps", 0.1001, "m/s"),
        ("f1_rel_diff", 5.001e-3, "dimensionless"),
    ],
)
def test_core_receipt_outside_tolerance_is_refused(
    metric: str, value: float, unit: str
) -> None:
    receipt = replace(_receipt("drake"), **{metric: np.float64(value)})
    with pytest.raises(ValueError, match=unit):
        evaluate_chain_bundle_gate("drake", "chain", receipt=receipt)


def test_simscape_r2025b_requires_all_core_receipts() -> None:
    receipt = _receipt("simscape", release=REQUIRED_SIMSCAPE_RELEASE)
    decision = evaluate_chain_bundle_gate(
        "simscape", "chain", receipt=receipt, core_receipts=_passing_core_receipts()
    )
    assert decision.allowed is True
    assert decision.verified_release == REQUIRED_SIMSCAPE_RELEASE
    partial = _passing_core_receipts()
    partial.pop("pinocchio")
    with pytest.raises(ValueError, match="pinocchio"):
        evaluate_chain_bundle_gate(
            "simscape", "chain", receipt=receipt, core_receipts=partial
        )


@pytest.mark.parametrize("bad_val", [True, None, "0.0001", np.nan, np.inf, -1e-6])
def test_gate_rejects_untrusted_receipt_numbers(bad_val: object) -> None:
    receipt = EngineChainParityReceipt(
        engine="opensim",
        shaft_mode="chain",
        matlab_release=None,
        tip_deflection_diff_m=bad_val,  # type: ignore[arg-type]
        head_speed_diff_mps=np.float64(0.04),
        f1_rel_diff=np.float64(2.0e-3),
        parity_passed=True,
        receipt_sha256=VALID_SHA,
    )
    with pytest.raises((TypeError, ValueError)):
        evaluate_chain_bundle_gate("opensim", "chain", receipt=receipt)


def test_enforce_facade_is_one_hop_from_the_package() -> None:
    decision = enforce_chain_bundle_gate("drake", "chain", receipt=_receipt("drake"))
    assert decision.allowed is True


def test_gate_source_has_no_assert_or_print() -> None:
    tree = ast.parse(SRC_GATE.read_text(encoding="utf-8"))
    assert not any(isinstance(node, ast.Assert) for node in ast.walk(tree))
    assert not any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "print"
        for node in ast.walk(tree)
    )
