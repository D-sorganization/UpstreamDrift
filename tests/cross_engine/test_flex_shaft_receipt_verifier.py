"""R11 (#12691) receipt verifier: verdicts are recomputed, never trusted.

A forged receipt that records small differences (or a claimed pass) while
its raw per-engine values are out of tolerance, negative, non-finite,
boolean, mistyped, or missing a chain engine must not produce a pass.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.motion_matching.club_shaft_chain import (
    CHAIN_ENGINES,
    verify_chain_receipt,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
RECEIPT = (
    ROOT
    / "docs/development/full_body_models/evidence/flex_shaft/r11/r11_chain_receipt.json"
)


@pytest.fixture(scope="module")
def receipt() -> dict[str, Any]:
    return json.loads(RECEIPT.read_text(encoding="utf-8"))


def test_committed_receipt_recomputes_to_pass(receipt: dict[str, Any]) -> None:
    verdict = verify_chain_receipt(receipt)
    assert verdict["pass"] is True
    assert set(verdict["engines"]) == set(CHAIN_ENGINES)
    for name, entry in verdict["engines"].items():
        assert entry["within_tolerance"] is True, name
        assert entry["relative_difference"] >= 0.0


def test_forged_small_recorded_difference_does_not_pass(
    receipt: dict[str, Any],
) -> None:
    forged = copy.deepcopy(receipt)
    forged["verdict"] = "pass"
    forged["impact_window"]["engines"]["drake"][
        "max_deflection_difference_vs_mujoco_m"
    ] = 0.5
    forged["impact_window"]["engines"]["drake"]["claimed_pass"] = True
    verdict = verify_chain_receipt(forged)
    assert verdict["pass"] is False
    assert verdict["engines"]["drake"]["within_tolerance"] is False


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r["impact_window"]["engines"].pop("pinocchio"),
        lambda r: r["impact_window"]["engines"].update(extra={}),
        lambda r: r["impact_window"].update(max_clubhead_deflection_m=0.0),
        lambda r: r["impact_window"].update(max_clubhead_deflection_m=-1.0),
        lambda r: r["impact_window"]["engines"]["opensim"].update(
            max_deflection_difference_vs_mujoco_m=-1e-12
        ),
        lambda r: r["impact_window"]["engines"]["opensim"].update(
            max_deflection_difference_vs_mujoco_m=float("nan")
        ),
        lambda r: r["impact_window"]["engines"]["opensim"].update(
            max_coordinate_error_vs_reference_rad=float("inf")
        ),
        lambda r: r["impact_window"]["engines"]["opensim"].update(
            max_deflection_difference_vs_mujoco_m=True
        ),
        lambda r: r["impact_window"]["engines"]["opensim"].update(
            max_deflection_difference_vs_mujoco_m="0.0"
        ),
        lambda r: r["impact_window"]["engines"]["mujoco"].update(
            max_deflection_difference_vs_mujoco_m=1e-12
        ),
        lambda r: r.update(refusal="drake refused"),
        lambda r: r.update(refusal=123),
        lambda r: r["impact_window"]["engines"]["drake"].pop(
            "max_coordinate_error_vs_reference_rad"
        ),
    ],
    ids=[
        "missing-engine",
        "extra-engine",
        "zero-scale",
        "negative-scale",
        "negative-difference",
        "nan-difference",
        "inf-coordinate-error",
        "bool-difference",
        "string-difference",
        "1776-mujoco-nonzero-self-difference",
        "refusal-claims-chain-engine",
        "refusal-wrong-type",
        "missing-coordinate-error",
    ],
)
def test_invalid_or_forged_receipt_never_passes(
    receipt: dict[str, Any], mutate: Any
) -> None:
    forged = copy.deepcopy(receipt)
    mutate(forged)
    with pytest.raises(ValueError, match="r11_chain_receipt|receipt|refusal"):
        verify_chain_receipt(forged)


def test_out_of_tolerance_is_a_recomputed_fail_not_an_exception(
    receipt: dict[str, Any],
) -> None:
    forged = copy.deepcopy(receipt)
    forged["impact_window"]["engines"]["pinocchio"][
        "max_coordinate_error_vs_reference_rad"
    ] = 1.0
    verdict = verify_chain_receipt(forged)
    assert verdict["pass"] is False


def test_wrong_top_level_type_is_refused() -> None:
    with pytest.raises(ValueError, match="receipt"):
        verify_chain_receipt(["not-a-mapping"])  # type: ignore[arg-type]
