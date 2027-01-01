"""Quantitative parity audit of the planar MuJoCo WSCG port (Issue #16721)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from scripts.research.proximal_distal_energy import wscg_planar_parity as parity

pytestmark = [pytest.mark.unit, pytest.mark.requires_mujoco]
_CASES, _SOURCES = ("base", "ztcf", "delta"), ("reference", "mujoco_planar")


@pytest.fixture(scope="module")
def report() -> dict:
    return parity.compare()


def test_no_matlab_bindings_and_reference_table_contract() -> None:
    tree = ast.parse(Path(parity.__file__).read_text(encoding="utf-8"))
    names = {
        getattr(node, "module", None) or node.names[0].name
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
    }
    assert not [name for name in names if "matlab" in name or "simscape" in name]
    cases = parity.load_reference_cases()
    assert len(tuple(cases["base"])) == 76
    assert tuple(cases["base"]) == tuple(cases["ztcf"]) == tuple(cases["delta"])
    for case in cases.values():
        assert case["time_s"].size == 2801 and case["time_s"][0] == 0.0
        np.testing.assert_allclose(np.diff(case["time_s"]), 1e-4, rtol=1e-9)
        assert all(np.all(np.isfinite(values)) for values in case.values())


def test_bookkeeping_work_and_planarity_contracts(report: dict) -> None:
    comparisons, cases_by_source = report["comparisons"], report["cases"]
    for source in _SOURCES:
        assert comparisons["delta_bookkeeping_max_residual"][source] <= 1e-9
        assert comparisons["work_additivity_max_residual_j"][source] <= 1e-9
        cases = cases_by_source[source]
        assert all(cases[name]["samples"] > 1 for name in _CASES)
        assert all(cases[name]["kinematic_planarity_max_m"] <= 1e-12 for name in _CASES)
        for name in ("base", "ztcf"):
            spread = cases[name]["grip_separation_range_m"]
            assert spread / cases[name]["grip_separation_mean_m"] <= 1e-3
    for name in _CASES:
        reference, port = (cases_by_source[source][name] for source in _SOURCES)
        assert (
            reference["force_planarity_ratio"] <= parity.FORCE_PLANARITY_RATIO_TOLERANCE
        )
        assert port["force_planarity_ratio"] <= parity.PORT_FORCE_PLANARITY_TOLERANCE


def test_separated_hand_mechanism_ratios_and_serialization(report: dict) -> None:
    comparisons, cases = report["comparisons"], report["cases"]
    for hand in ("lead", "trail"):
        share = comparisons[f"ztcf_force_share_{hand}"]
        assert share["reference"] > 0.5 and share["mujoco_planar"] > 0.5
    lead = comparisons["ztcf_force_share_lead"]
    assert abs(lead["reference"] - lead["mujoco_planar"]) <= 0.2
    assert all(
        cases[source][name]["resultant_cancellation_median"] <= 0.5
        for source in _SOURCES
        for name in _CASES
    )
    base_cancel = {
        source: cases[source]["base"]["resultant_cancellation_median"]
        for source in _SOURCES
    }
    assert abs(base_cancel["reference"] - base_cancel["mujoco_planar"]) <= 0.2
    for name in _CASES:
        assert comparisons["lead_peak_force_ratio"][name] == pytest.approx(
            cases["mujoco_planar"][name]["lead_peak_force_n"]
            / cases["reference"][name]["lead_peak_force_n"]
        )
    residual = comparisons["force_additivity_mujoco_planar"]
    assert (
        residual["max_residual_n"] > 0.0
        and 0.1 <= residual["fraction_of_base_peak"] < 1.0
    )
    assert report["schema_version"] == parity.SCHEMA_VERSION
    assert json.loads(json.dumps(report, sort_keys=True)) == report
