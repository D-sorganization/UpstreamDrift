"""Scapula-follow and girdle skin-gap/stretch contract tests (#15279, #17351).

Refs #15150. Offline, float64, no mocks: a closed girdle prism stands in for the
skinned_cc0 shoulder band so the evaluator's contract is exercised without
MuJoCo. Every bound is read from the settings JSON. A successful sweep must
include at least one sample strictly above ``min_scapula_disp_m``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.model_appearance import scapula_girdle_follow as sgf

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
SETTINGS_PATH = REPO_ROOT / "assets" / "body_skin_cc0" / "scapula_follow_settings.json"


@pytest.fixture(scope="module")
def settings() -> sgf.ScapulaFollowSettings:
    return sgf.load_scapula_follow_settings(SETTINGS_PATH)


def _closed_girdle_prism(scapula_weight: float = 0.85) -> dict[str, Any]:
    """Closed genus-0 prism skinned to thorax + left scapula."""
    ring = [[0.00, 0.14], [0.06, 0.14], [0.06, 0.20], [0.00, 0.20]]
    verts = np.array([[x, y, z] for z in (1.38, 1.44) for x, y in ring])
    faces = np.array([int(c) for c in "021032456467015054237276126165304347"])
    faces = faces.reshape(-1, 3)
    w_scap = np.full(len(verts), scapula_weight, dtype=np.float64)
    return {
        "bind_vertices_m": verts,
        "faces": faces,
        "girdle_vertex_ids": np.arange(len(verts), dtype=np.int64),
        "seam_pairs": np.array([[0, 4], [1, 5], [2, 6], [3, 7]], dtype=np.int64),
        "weights": {"thorax": 1.0 - w_scap, "left_scapula": w_scap},
        "jnt_range_m": (-0.015, 0.015),
    }


def _mass_baseline() -> dict[str, Any]:
    return {
        "nq": 52,
        "body_mass": np.array([18.14, 1.35, 1.35]),
        "body_inertia": np.array(
            [[0.32, 0.28, 0.19], [0.008, 0.007, 0.006], [0.008, 0.007, 0.006]]
        ),
        "body_ipos": np.zeros((3, 3)),
        "jnt_range": np.array([[-0.18, 0.18], [-0.18, 0.18]]),
        "skin_contype": 0,
        "skin_conaffinity": 0,
        "visual_mesh_mass_integrated": False,
    }


def test_settings_round_trip(settings: sgf.ScapulaFollowSettings) -> None:
    again = sgf.ScapulaFollowSettings.from_dict(settings.to_dict())
    assert again == settings
    assert settings.min_edge_stretch_ratio < 1.0 < settings.max_edge_stretch_ratio
    raw = settings.to_dict()
    raw.pop("physics_atol")
    with pytest.raises(ValueError, match="physics_atol"):
        sgf.ScapulaFollowSettings.from_dict(raw)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("max_seam_gap_m", 0.0),
        ("max_seam_gap_m", True),
        ("min_scapula_follow_ratio", float("nan")),
        ("min_scapula_follow_ratio", 1.5),
        ("max_edge_stretch_ratio", 0.90),
        ("min_edge_stretch_ratio", 1.10),
        ("sweep_alphas", []),
        ("sweep_alphas", [0.0, 1.2]),
        ("scapula_axis", [0.0, 0.0, 0.0]),
        ("expected_nq", 0),
        ("expected_nq", 52.0),
    ],
)
def test_settings_fail_closed(
    settings: sgf.ScapulaFollowSettings, key: str, value: Any
) -> None:
    mutated = dict(settings.to_dict(), **{key: value})
    with pytest.raises((ValueError, TypeError)):
        sgf.ScapulaFollowSettings.from_dict(mutated)


def test_sweep_follows_without_gap_or_excessive_stretch(
    settings: sgf.ScapulaFollowSettings,
) -> None:
    report = sgf.audit_scapula_follow_sweep(_closed_girdle_prism(0.85), settings)
    assert len(report.pose_metrics) == len(settings.sweep_alphas)
    assert report.max_weight_sum_err <= settings.weight_sum_tol
    moved = [
        pm
        for pm in report.pose_metrics
        if pm.scapula_disp_m > settings.min_scapula_disp_m
    ]
    assert moved, "sweep must move the scapula"
    for pm in report.pose_metrics:
        assert pm.boundary_edges == 0
        assert pm.nonmanifold_edges == 0
        assert pm.max_seam_gap_m <= settings.max_seam_gap_m
        assert settings.min_edge_stretch_ratio <= pm.min_edge_stretch_ratio
        assert pm.max_edge_stretch_ratio <= settings.max_edge_stretch_ratio
    for pm in moved:
        assert pm.follow_ratio == pytest.approx(0.85)


@pytest.mark.parametrize(
    "scale",
    [0.5, 1.0],
    ids=["below-floor", "at-floor"],
)
def test_unmeasurable_joint_range_cannot_certify_follow(
    settings: sgf.ScapulaFollowSettings, scale: float
) -> None:
    """Tiny and boundary ranges never exceed the displacement floor."""
    rig = _closed_girdle_prism(0.0)
    limit = settings.min_scapula_disp_m * scale
    rig["jnt_range_m"] = (-limit, limit)
    with pytest.raises(ValueError, match="min_scapula_disp_m"):
        sgf.audit_scapula_follow_sweep(rig, settings)


def test_neutral_only_sweep_cannot_establish_follow(
    settings: sgf.ScapulaFollowSettings,
) -> None:
    """A rest-pose sample in a normal range never tests skin follow."""
    neutral = replace(settings, sweep_alphas=(0.5,))
    with pytest.raises(ValueError, match="min_scapula_disp_m"):
        sgf.audit_scapula_follow_sweep(_closed_girdle_prism(), neutral)


@pytest.mark.parametrize("alphas", [(0.0, 0.5), (0.5, 1.0)])
def test_one_measurable_pose_is_required_and_must_follow(
    settings: sgf.ScapulaFollowSettings, alphas: tuple[float, float]
) -> None:
    """A mixed sweep succeeds only when the qualifying pose follows."""
    sweep = replace(settings, sweep_alphas=alphas)
    report = sgf.audit_scapula_follow_sweep(_closed_girdle_prism(), sweep)
    assert tuple(pm.alpha for pm in report.pose_metrics) == alphas
    moved = [
        pm
        for pm in report.pose_metrics
        if pm.scapula_disp_m > settings.min_scapula_disp_m
    ]
    assert len(moved) == 1
    with pytest.raises(ValueError, match="follow_ratio"):
        sgf.audit_scapula_follow_sweep(_closed_girdle_prism(0.0), sweep)


_UPPER = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.float64)


def _torn(rig: dict[str, Any]) -> None:
    rig["weights"] = {"thorax": 1.0 - _UPPER, "left_scapula": _UPPER}
    rig["jnt_range_m"] = (-0.08, 0.08)


def _negative(rig: dict[str, Any]) -> None:
    rig["weights"] = {"thorax": np.full(8, -0.1), "left_scapula": np.full(8, 1.1)}


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (
            lambda r: r["weights"].update(thorax=np.ones(8), left_scapula=np.zeros(8)),
            "follow_ratio",
        ),
        (_torn, "stretch|seam_gap"),
        (lambda r: r.update(faces=r["faces"][:-1]), "boundary_edges"),
        (
            lambda r: r["weights"].update(thorax=r["weights"]["thorax"] + 0.01),
            "partition of unity",
        ),
        (_negative, "negative"),
        (lambda r: r.update(jnt_range_m=(0.01, -0.01)), "jnt_range_m"),
        (lambda r: r.update(faces=r["faces"] + 10), "faces"),
        (lambda r: r.update(weights={"thorax": np.ones(8)}), "scapula"),
    ],
    ids=["frozen", "torn", "open", "unity", "negative", "range", "faces", "bones"],
)
def test_defective_rig_fails_closed(
    settings: sgf.ScapulaFollowSettings, mutate: Callable[..., Any], match: str
) -> None:
    rig = _closed_girdle_prism(0.85)
    mutate(rig)
    with pytest.raises(ValueError, match=match):
        sgf.audit_scapula_follow_sweep(rig, settings)


@pytest.mark.parametrize("order", [(0, 1, 2), (1, 2, 0), (2, 1, 0)])
def test_two_copies_of_one_triangle_cannot_close_the_surface(
    settings: sgf.ScapulaFollowSettings, order: tuple[int, int, int]
) -> None:
    rig = _closed_girdle_prism()
    face = rig["faces"][0]
    # Every undirected edge occurs twice, but the whole surface is one patch.
    rig["faces"] = np.stack((face, face[list(order)]))
    with pytest.raises(ValueError, match="duplicate triangle"):
        sgf.audit_scapula_follow_sweep(rig, settings)
    bind = rig["bind_vertices_m"]
    with pytest.raises(ValueError, match="duplicate triangle"):
        sgf.evaluate_girdle_surface_at_pose(
            bind,
            bind,
            rig["faces"],
            rig["seam_pairs"],
            rig["girdle_vertex_ids"],
            np.zeros(3),
        )


def test_unsigned_faces_integer_lists_and_empty_seams_preserve_metrics(
    settings: sgf.ScapulaFollowSettings,
) -> None:
    rig = _closed_girdle_prism()
    rig["seam_pairs"] = np.empty((0, 2), dtype=np.int64)
    expected = sgf.audit_scapula_follow_sweep(rig, settings)
    rig["faces"] = rig["faces"].astype(np.uint32)
    rig["girdle_vertex_ids"] = rig["girdle_vertex_ids"].tolist()
    assert sgf.audit_scapula_follow_sweep(rig, settings) == expected


@pytest.mark.parametrize("dtype", [np.float64, np.bool_])
def test_array_indices_must_have_integer_type(
    settings: sgf.ScapulaFollowSettings, dtype: type
) -> None:
    rig = _closed_girdle_prism()
    rig["girdle_vertex_ids"] = rig["girdle_vertex_ids"].astype(dtype)
    with pytest.raises(ValueError, match="girdle_vertex_ids"):
        sgf.audit_scapula_follow_sweep(rig, settings)


@pytest.mark.parametrize("key", ["faces", "seam_pairs", "girdle_vertex_ids"])
@pytest.mark.parametrize("bad_index", [0.5, False, "0"])
def test_sweep_rejects_lossy_vertex_indices(
    settings: sgf.ScapulaFollowSettings, key: str, bad_index: object
) -> None:
    rig = _closed_girdle_prism()
    indices = rig[key].astype(object)
    assert indices.flat[0] == 0
    indices.flat[0] = bad_index
    rig[key] = indices.tolist()
    with pytest.raises(ValueError, match=key):
        sgf.audit_scapula_follow_sweep(rig, settings)


@pytest.mark.parametrize("key", ["faces", "seam_pairs", "girdle_vertex_ids"])
def test_pose_rejects_negative_indices_instead_of_wrapping(key: str) -> None:
    rig = _closed_girdle_prism()
    bind = rig["bind_vertices_m"]
    rig[key].flat[0] = -len(bind)
    with pytest.raises(ValueError, match=key):
        sgf.evaluate_girdle_surface_at_pose(
            bind,
            bind,
            rig["faces"],
            rig["seam_pairs"],
            rig["girdle_vertex_ids"],
            np.zeros(3),
        )


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"body_mass": np.array([18.14, 1.40, 1.35])}, "body_mass"),
        ({"body_ipos": np.full((3, 3), 1e-9)}, "body_ipos"),
        ({"jnt_range": np.array([[-0.2, 0.18], [-0.18, 0.18]])}, "jnt_range"),
        ({"visual_mesh_mass_integrated": True}, "analytic"),
        ({"skin_contype": 1}, "skin_contype"),
        ({"nq": 53}, "nq"),
        ({"body_mass": np.array([18.14, 1.35])}, "body_mass"),
    ],
)
def test_mass_guardrail_rejects_drift(
    settings: sgf.ScapulaFollowSettings, change: dict[str, Any], match: str
) -> None:
    baseline = _mass_baseline()
    sgf.verify_analytic_only_mass_guardrail(baseline, dict(baseline), settings)
    with pytest.raises(ValueError, match=match):
        sgf.verify_analytic_only_mass_guardrail(
            baseline, dict(baseline, **change), settings
        )


@pytest.mark.parametrize(
    "missing_key", ["body_mass", "body_inertia", "body_ipos", "jnt_range"]
)
def test_mass_guardrail_rejects_missing_required_analytic_keys(
    settings: sgf.ScapulaFollowSettings, missing_key: str
) -> None:
    """Omitting any required analytic physics array from baseline must fail closed."""
    baseline = _mass_baseline()
    baseline.pop(missing_key)
    with pytest.raises(ValueError, match=missing_key):
        sgf.verify_analytic_only_mass_guardrail(baseline, dict(baseline), settings)


@pytest.mark.parametrize("opt_key", ["jnt_pos", "jnt_axis"])
def test_mass_guardrail_rejects_asymmetric_optional_joint_keys(
    settings: sgf.ScapulaFollowSettings, opt_key: str
) -> None:
    """Optional joint placement/axis arrays present on only one side cannot skip checks."""
    sample = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match=opt_key):
        sgf.verify_analytic_only_mass_guardrail(
            _mass_baseline(), dict(_mass_baseline(), **{opt_key: sample}), settings
        )
    with pytest.raises(ValueError, match=opt_key):
        sgf.verify_analytic_only_mass_guardrail(
            dict(_mass_baseline(), **{opt_key: sample}), _mass_baseline(), settings
        )


@pytest.mark.parametrize(
    "bad_array",
    [np.array([]), np.array([np.inf, 1.35, 1.35]), np.array([np.nan, 1.35, 1.35])],
    ids=["empty", "inf", "nan"],
)
def test_mass_guardrail_rejects_empty_or_nonfinite_analytic_arrays(
    settings: sgf.ScapulaFollowSettings, bad_array: np.ndarray
) -> None:
    """Empty or non-finite analytic arrays must never certify drift-free physics."""
    baseline = dict(_mass_baseline(), body_mass=bad_array)
    with pytest.raises(ValueError, match="body_mass"):
        sgf.verify_analytic_only_mass_guardrail(
            baseline, dict(baseline, body_mass=bad_array.copy()), settings
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [("skin_contype", False), ("skin_conaffinity", False), ("nq", True)],
)
def test_mass_guardrail_rejects_bool_integer_flags(
    settings: sgf.ScapulaFollowSettings, field: str, value: bool
) -> None:
    """Boolean values must not pass integer collision or DOF equality checks."""
    baseline = _mass_baseline()
    if field == "nq":
        narrow = replace(settings, expected_nq=1)
        with pytest.raises((TypeError, ValueError), match="nq"):
            sgf.verify_analytic_only_mass_guardrail(
                dict(baseline, nq=True), dict(baseline, nq=True), narrow
            )
        return
    with pytest.raises((TypeError, ValueError), match=field):
        sgf.verify_analytic_only_mass_guardrail(
            baseline, dict(baseline, **{field: value}), settings
        )


@pytest.mark.parametrize("bad_val", [np.nan, np.inf])
def test_evaluate_girdle_surface_rejects_nonfinite_inputs(bad_val: float) -> None:
    """Non-finite posed vertices or displacements must raise, never bypass comparisons."""
    rig = _closed_girdle_prism(0.85)
    bind = rig["bind_vertices_m"]
    posed = bind.copy()
    posed[0, 0] = bad_val
    args = (rig["faces"], rig["seam_pairs"], rig["girdle_vertex_ids"])
    with pytest.raises(ValueError, match="finite"):
        sgf.evaluate_girdle_surface_at_pose(
            bind, posed, *args, np.array([0.01, 0.0, 0.0]), alpha=0.75
        )
    with pytest.raises(ValueError, match="finite"):
        sgf.evaluate_girdle_surface_at_pose(
            bind, bind.copy(), *args, np.array([bad_val, 0.0, 0.0]), alpha=0.75
        )


def test_audit_rejects_bool_range_and_axis(
    settings: sgf.ScapulaFollowSettings,
) -> None:
    """Boolean jnt_range_m and boolean scapula_axis must be refused."""
    rig = _closed_girdle_prism(0.85)
    rig["jnt_range_m"] = (False, True)
    with pytest.raises((TypeError, ValueError), match="jnt_range_m"):
        sgf.audit_scapula_follow_sweep(rig, settings)
    raw = settings.to_dict()
    raw["scapula_axis"] = [True, False, False]
    with pytest.raises((TypeError, ValueError), match="scapula_axis"):
        sgf.ScapulaFollowSettings.from_dict(raw)
