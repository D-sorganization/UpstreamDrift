"""Tests for whole-body golfer limb proportion audit against human norms (#15299)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.motion_matching.limb_proportion_audit import (
    MeasuredLimbGeometry,
    audit_golfer_proportions,
    load_human_proportion_norms,
    measure_spec_limb_lengths,
)

pytestmark = pytest.mark.unit
_ROOT = Path(__file__).resolve().parents[3]
_V1_SPEC = _ROOT / "docs/development/full_body_models/full_body_spec_v1.json"
_NORMS = _ROOT / "src/config/human_limb_proportion_norms.json"


def _nominal_geom(stature_m: float = 1.71) -> MeasuredLimbGeometry:
    """Build a synthetic 1.71 m golfer matching de Leva (1996) and ANSUR II norms."""
    ua, fa = 0.1618 * stature_m, 0.1545 * stature_m
    th, sh = 0.2425 * stature_m, 0.2529 * stature_m
    shw, tr, hd = 0.2280 * stature_m, 0.3465 * stature_m, 0.1395 * stature_m
    g = (tr, ua, ua, fa, fa, th, th, sh, sh, shw, hd, stature_m, shw + 2 * (ua + fa))
    return MeasuredLimbGeometry(*g)


def _t(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> list[list[float]]:
    """Build a 4x4 pure translation transform matrix."""
    return [[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z], [0, 0, 0, 1]]


def _synthetic_spec(g: MeasuredLimbGeometry) -> dict[str, Any]:
    """Construct a minimal full-body spec document matching ``g`` at q=0."""
    id4 = _t()
    head_s = [{"name": "head", "placement": id4, "com_m": [0, 0, g.head_m / 2]}]
    edges: list[tuple[str, str, float, float, float]] = [
        ("world", "pelvis", 0, 0, 0),
        ("pelvis", "torso", 0, 0, 0.14),
        ("torso", "head", 0, 0, g.trunk_m - 0.14),
    ]
    for s, sg, side in (("l", 1.0, "left"), ("r", -1.0, "right")):
        ua, fa = getattr(g, f"upper_arm_{side}_m"), getattr(g, f"forearm_{side}_m")
        th, sh = getattr(g, f"thigh_{side}_m"), getattr(g, f"shank_{side}_m")
        sy, sz = sg * g.shoulder_spacing_m / 2, g.trunk_m - 0.18
        edges += [
            ("torso", f"upper_arm_{s}", 0, sy, sz),
            (f"upper_arm_{s}", f"forearm_{s}", 0, 0, -ua),
            (f"forearm_{s}", f"hand_{s}", 0, 0, -fa),
            ("pelvis", f"femur_{s}", 0, sg * 0.0889, 0),
            (f"femur_{s}", f"tibia_{s}", 0, 0, -th),
            (f"tibia_{s}", f"talus_{s}", 0, 0, -sh),
        ]
    bodies: list[dict[str, Any]] = [{"name": "world", "solids": []}]
    joints: list[dict[str, Any]] = []
    for p, c, x, y, z in edges:
        bodies.append({"name": c, "solids": head_s if c == "head" else []})
        p2b = _t(x, y, z)
        joints.append(
            {
                "name": c,
                "parent": p,
                "child": c,
                "parent_to_base": p2b,
                "child_to_follower": id4,
                "primitives": [],
            }
        )
    return {
        "schema_version": "full-body-v1",
        "subject": {"stature_m": g.stature_m},
        "bodies": bodies,
        "joints": joints,
    }


def test_load_human_proportion_norms_valid_and_fail_closed(tmp_path: Path) -> None:
    """Default norms load cleanly and invalid schema or band bounds raise ValueError."""
    norms = load_human_proportion_norms()
    assert norms.schema_version == "human-proportion-norms-v1"
    assert norms.bilateral_asymmetry_max_ratio > 0.0
    raw = json.loads(_NORMS.read_text(encoding="utf-8"))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({**raw, "schema_version": "wrong-v0"}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_human_proportion_norms(bad)
    raw["segment_stature_bands"]["trunk_to_stature"]["min_fraction"] = 0.9
    bad.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="ordered"):
        load_human_proportion_norms(bad)


def test_nominal_golfer_passes_with_zero_flags() -> None:
    """Nominal 1.71 m de Leva/ANSUR golfer passes both norm and asymmetry checks."""
    geom = _nominal_geom(1.71)
    spec = _synthetic_spec(geom)
    measured = measure_spec_limb_lengths(spec)
    assert measured.trunk_m == pytest.approx(geom.trunk_m, rel=1e-6)
    assert measured.arm_span_m == pytest.approx(geom.arm_span_m, rel=1e-6)
    report = audit_golfer_proportions(spec)
    assert report.passed and not report.out_of_norm_names and not report.asymmetry_flags
    assert report.to_dict()["passed"] is True


def test_known_15299_distortions_are_flagged_deterministically() -> None:
    """Issue #15299 trunk_scale 1.15, arm_scale 1.10, and hip asymmetry 393 vs 405 mm fail."""
    b = _nominal_geom(1.71)
    ua, fa = b.upper_arm_left_m * 1.10, b.forearm_left_m * 1.10
    sp = b.shoulder_spacing_m + 2 * (ua + fa)
    d = replace(b, trunk_m=b.trunk_m * 1.15, thigh_left_m=0.393, thigh_right_m=0.405)
    d = replace(d, upper_arm_left_m=ua, upper_arm_right_m=ua)
    d = replace(d, forearm_left_m=fa, forearm_right_m=fa, arm_span_m=sp)
    report = audit_golfer_proportions(d)
    assert report.passed is False
    bad = {f"{k}_to_stature" for k in ("trunk", "upper_arm", "forearm", "arm_span")}
    assert bad <= set(report.out_of_norm_names) and "thigh" in report.asymmetry_flags


def test_real_full_body_spec_v1_audit() -> None:
    """Real full_body_spec_v1.json yields deterministic measurements and non-empty report."""
    if not _V1_SPEC.is_file():
        pytest.skip("full_body_spec_v1.json not present in checkout")
    spec = json.loads(_V1_SPEC.read_text(encoding="utf-8"))
    measured = measure_spec_limb_lengths(spec)
    assert measured == measure_spec_limb_lengths(spec)
    assert measured.thigh_left_m == pytest.approx(0.3933, abs=1e-3)
    assert measured.thigh_right_m == pytest.approx(0.4051, abs=1e-3)
    report = audit_golfer_proportions(spec)
    assert len(report.checks) == 8 and len(report.asymmetry_checks) == 4
    assert not report.passed and "thigh" in report.asymmetry_flags
    assert "upper_arm_to_stature" in report.out_of_norm_names
