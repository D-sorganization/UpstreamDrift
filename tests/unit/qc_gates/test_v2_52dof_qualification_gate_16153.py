"""52-DOF V2 trajectory qualification gate (Refs #16153 slice 3).

Real dictionary bundles only: no mocks. SI units, right-handed Z-up.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import pytest

from src.shared.python.core.physics_constants import GRAVITY_M_S2 as STANDARD_G
from src.tools.qc_gates.trajectory_v2_qualification_gate import (
    GRAVITY_M_S2,
    LABEL_UNQUALIFIED,
    V2QualificationError,
    evaluate_v2_qualification_gate,
    validate_52dof_v2_bundle,
)

pytestmark = pytest.mark.unit


def _bundle() -> dict[str, Any]:
    """A bundle that satisfies every physics precondition of the V2 gate."""
    flex = [[0.0] * 5, [0.004, -0.002, 0.001, 0.0005, -0.0003], [0.0] * 5]
    return {
        "nq": 52,
        "frames": ["pelvis", "thigh_l", "thigh_r", "club_head"],
        "body_visual_backend": "skinned_cc0",
        "fallbacks": [],
        "gravity_m_s2": [0.0, 0.0, -float(STANDARD_G)],
        "shaft_flex_q": flex,
        "native_contact_pair_count": 4,
        "impact": {
            "lead_vertical_force_n": 820.0,
            "trail_vertical_force_n": 310.0,
            "cop_xy_m": [0.05, 0.02],
            "support_hull_xy_m": [[-0.2, -0.15], [0.3, -0.15], [0.3, 0.2], [-0.2, 0.2]],
        },
        "tee_height_m": 0.045,
        "clubface_miss_m": {"heel_toe_m": -0.012, "sole_crown_m": 0.008},
        "ball_visibility_mode": "physical",
    }


def _with(path: str, value: Any) -> dict[str, Any]:
    """Return a fresh valid bundle with the dotted ``path`` replaced by ``value``."""
    bundle = copy.deepcopy(_bundle())
    *parents, leaf = path.split(".")
    node: Any = bundle
    for key in parents:
        node = node[key]
    node[leaf] = value
    return bundle


def test_passing_bundle_passes_physics_gates_but_render_stays_unqualified() -> None:
    validate_52dof_v2_bundle(_bundle())
    report = evaluate_v2_qualification_gate(_bundle())
    assert report.passed is True
    assert report.failures == ()
    # Owner Decision 3A: never mark a render qualified.
    assert report.render_qualified is False
    assert report.label != LABEL_UNQUALIFIED


STRUCTURAL_CASES = [
    ("nq", 47, "nq"),
    ("nq", 53, "nq"),
    ("frames", ["pelvis", "thigh_r"], "thigh_l"),
    ("body_visual_backend", "loft_body", "loft_body"),
    ("fallbacks", ["loft_body"], "loft_body"),
    ("shaft_flex_q", [[0.0] * 5, [0.0] * 5], "rigid shaft"),
]


@pytest.mark.parametrize(("path", "value", "needle"), STRUCTURAL_CASES)
def test_structural_defects_are_rejected_by_both_entry_points(
    path: str, value: Any, needle: str
) -> None:
    bundle = _with(path, value)
    with pytest.raises(V2QualificationError, match=needle):
        validate_52dof_v2_bundle(bundle)
    report = evaluate_v2_qualification_gate(bundle)
    assert report.passed is False
    assert report.label == LABEL_UNQUALIFIED
    assert any(needle in failure for failure in report.failures)


PHYSICS_CASES = [
    ("native_contact_pair_count", 0, "native_contact_pair_count"),
    ("impact.lead_vertical_force_n", 300.0, "lead vertical"),  # trail loaded
    ("impact.lead_vertical_force_n", 310.0, "lead vertical"),  # equal load
    ("impact.cop_xy_m", [0.5, 0.0], "support hull"),  # outside
    ("impact.cop_xy_m", [0.3, 0.0], "support hull"),  # on the hull edge
    ("tee_height_m", 0.1063, "tee_height_m"),  # V1 +106.3 mm precondition
    ("tee_height_m", -0.001, "tee_height_m"),
    ("clubface_miss_m.heel_toe_m", -0.034, "heel/toe"),  # -34 mm toe
    ("clubface_miss_m.heel_toe_m", 0.0251, "heel/toe"),
    ("clubface_miss_m.sole_crown_m", -0.106, "sole/crown"),  # -106 mm high
    ("clubface_miss_m.sole_crown_m", 0.0201, "sole/crown"),
    ("ball_visibility_mode", "hidden", "ball_visibility_mode"),
    ("ball_visibility_mode", "teleport", "ball_visibility_mode"),
    ("ball_visibility_mode", "unknown", "ball_visibility_mode"),
]


@pytest.mark.parametrize(("path", "value", "needle"), PHYSICS_CASES)
def test_physics_defects_fail_closed_with_unqualified_label(
    path: str, value: Any, needle: str
) -> None:
    report = evaluate_v2_qualification_gate(_with(path, value))
    assert report.passed is False
    assert report.label == LABEL_UNQUALIFIED
    assert report.render_qualified is False
    assert any(needle in failure for failure in report.failures)


@pytest.mark.parametrize(
    ("tee", "miss_ht", "miss_sc"),
    [(0.1016, 0.025, 0.020), (0.0, -0.025, -0.020)],
)
def test_bounds_are_inclusive(tee: float, miss_ht: float, miss_sc: float) -> None:
    bundle = _with("tee_height_m", tee)
    bundle["clubface_miss_m"] = {"heel_toe_m": miss_ht, "sole_crown_m": miss_sc}
    assert evaluate_v2_qualification_gate(bundle).passed is True


@pytest.mark.parametrize(
    ("path", "value", "exc"),
    [
        ("nq", 52.0, TypeError),
        ("nq", True, TypeError),
        ("tee_height_m", math.nan, ValueError),
        ("impact.cop_xy_m", [0.0], ValueError),
        ("impact.support_hull_xy_m", [[0.0, 0.0], [1.0, 1.0]], ValueError),
        ("shaft_flex_q", [[0.0, 0.1, 0.0, 0.0]], ValueError),
        ("shaft_flex_q", [[0.0, math.inf, 0.0, 0.0, 0.0]], ValueError),
        ("gravity_m_s2", [0.0, 0.0, float(STANDARD_G)], ValueError),
        ("gravity_m_s2", [0.0, -float(STANDARD_G), 0.0], ValueError),
    ],
)
def test_malformed_bundles_raise_precondition_errors(
    path: str, value: Any, exc: type[Exception]
) -> None:
    with pytest.raises(exc):
        evaluate_v2_qualification_gate(_with(path, value))


def test_missing_key_and_non_mapping_raise() -> None:
    bundle = _bundle()
    del bundle["impact"]
    with pytest.raises(ValueError, match="impact"):
        evaluate_v2_qualification_gate(bundle)
    with pytest.raises(TypeError):
        evaluate_v2_qualification_gate([("nq", 52)])  # type: ignore[arg-type]


def test_gravity_comes_from_the_single_shared_constant() -> None:
    assert (0.0, 0.0, -float(STANDARD_G)) == GRAVITY_M_S2


def test_report_serializes_with_explicit_render_hold() -> None:
    data = evaluate_v2_qualification_gate(_with("nq", 47)).to_dict()
    assert data["label"] == LABEL_UNQUALIFIED
    assert data["render_qualified"] is False
    assert data["checks"]["nq_is_52"] is False
