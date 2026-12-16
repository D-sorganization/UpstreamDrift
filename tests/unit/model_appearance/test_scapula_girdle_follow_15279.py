"""Scapula-follow and girdle skin-gap/stretch contract tests (#15279).

Refs #15150. Offline, float64, no mocks: a closed girdle prism stands in for the
skinned_cc0 shoulder band so the evaluator's contract is exercised without
MuJoCo. Every bound is read from the settings JSON.
"""

from __future__ import annotations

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
    verts = np.array(
        [
            [0.00, 0.14, 1.38],
            [0.06, 0.14, 1.38],
            [0.06, 0.20, 1.38],
            [0.00, 0.20, 1.38],
            [0.00, 0.14, 1.44],
            [0.06, 0.14, 1.44],
            [0.06, 0.20, 1.44],
            [0.00, 0.20, 1.44],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [1, 2, 6],
            [1, 6, 5],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int64,
    )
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


def test_settings_reject_missing_key(settings: sgf.ScapulaFollowSettings) -> None:
    raw = settings.to_dict()
    raw.pop("physics_atol")
    with pytest.raises(ValueError, match="physics_atol"):
        sgf.ScapulaFollowSettings.from_dict(raw)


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


def test_frozen_girdle_fails_follow(settings: sgf.ScapulaFollowSettings) -> None:
    with pytest.raises(ValueError, match="follow_ratio"):
        sgf.audit_scapula_follow_sweep(_closed_girdle_prism(0.0), settings)


def test_torn_girdle_fails_stretch(settings: sgf.ScapulaFollowSettings) -> None:
    rig = _closed_girdle_prism(0.85)
    upper = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.float64)
    rig["weights"] = {"thorax": 1.0 - upper, "left_scapula": upper}
    rig["jnt_range_m"] = (-0.08, 0.08)
    with pytest.raises(ValueError, match="stretch|seam_gap"):
        sgf.audit_scapula_follow_sweep(rig, settings)


def test_open_girdle_fails_topology(settings: sgf.ScapulaFollowSettings) -> None:
    rig = _closed_girdle_prism(0.85)
    rig["faces"] = rig["faces"][:-1]
    with pytest.raises(ValueError, match="boundary_edges"):
        sgf.audit_scapula_follow_sweep(rig, settings)


def test_weights_violating_partition_of_unity_fail(
    settings: sgf.ScapulaFollowSettings,
) -> None:
    rig = _closed_girdle_prism(0.85)
    rig["weights"]["thorax"] = rig["weights"]["thorax"] + 0.01
    with pytest.raises(ValueError, match="partition of unity"):
        sgf.audit_scapula_follow_sweep(rig, settings)
    rig = _closed_girdle_prism(0.85)
    rig["weights"]["thorax"] = np.full(8, -0.1)
    rig["weights"]["left_scapula"] = np.full(8, 1.1)
    with pytest.raises(ValueError, match="negative"):
        sgf.audit_scapula_follow_sweep(rig, settings)


def test_malformed_rig_rejected(settings: sgf.ScapulaFollowSettings) -> None:
    rig = _closed_girdle_prism(0.85)
    rig["jnt_range_m"] = (0.01, -0.01)
    with pytest.raises(ValueError, match="jnt_range_m"):
        sgf.audit_scapula_follow_sweep(rig, settings)
    rig = _closed_girdle_prism(0.85)
    rig["faces"] = rig["faces"] + 10
    with pytest.raises(ValueError, match="faces"):
        sgf.audit_scapula_follow_sweep(rig, settings)
    rig = _closed_girdle_prism(0.85)
    rig["weights"] = {"thorax": np.ones(8)}
    with pytest.raises(ValueError, match="scapula"):
        sgf.audit_scapula_follow_sweep(rig, settings)


def test_mass_guardrail_accepts_identical_snapshot(
    settings: sgf.ScapulaFollowSettings,
) -> None:
    baseline = _mass_baseline()
    sgf.verify_analytic_only_mass_guardrail(baseline, dict(baseline), settings)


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
    with pytest.raises(ValueError, match=match):
        sgf.verify_analytic_only_mass_guardrail(
            baseline, dict(baseline, **change), settings
        )
