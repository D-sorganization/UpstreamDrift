"""Unit tests for soft-pad flatten and bulge corrective (Issue #15180)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.model_appearance.hand_backends.correctives import (
    SoftPadBulgeConfig,
    SoftPadBulgeMetrics,
    apply_soft_pad_flatten_and_bulge,
    edge_folds,
)

pytestmark = pytest.mark.unit


def _cylindrical_pad(
    *,
    grip_radius_m: float = 0.014,
    penetration_m: float = 0.0025,
    n_theta: int = 11,
    n_z: int = 11,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a synthetic curved pad mesh pressing into a Z-axis grip cylinder."""
    thetas = np.linspace(-0.8, 0.8, n_theta)
    zs = np.linspace(-0.025, 0.025, n_z)
    tt, zz = np.meshgrid(thetas, zs, indexing="ij")
    # Center of the pad dips inside grip_radius_m; edges sit outside.
    norm_r2 = (tt / 0.8) ** 2 + (zz / 0.025) ** 2
    radii = grip_radius_m - penetration_m * np.maximum(0.0, 1.0 - 2.2 * norm_r2)
    radii += 0.003 * np.maximum(0.0, norm_r2 - 0.45)
    xs = radii * np.cos(tt)
    ys = radii * np.sin(tt)
    vertices = np.column_stack([xs.ravel(), ys.ravel(), zz.ravel()])

    faces = []
    for i in range(n_theta - 1):
        for j in range(n_z - 1):
            a = i * n_z + j
            b = (i + 1) * n_z + j
            c = (i + 1) * n_z + j + 1
            d = i * n_z + j + 1
            faces.extend([(a, b, c), (a, c, d)])
    return vertices, np.array(faces, dtype=np.int64)


def test_soft_pad_bulge_config_defaults_and_validation() -> None:
    """Verify default values and non-negative/finite validation on SoftPadBulgeConfig."""
    cfg = SoftPadBulgeConfig()
    assert cfg.squeeze_depth_m == 0.0
    assert cfg.bulge_gain == pytest.approx(0.35)
    assert cfg.smoothing_passes == 2
    assert cfg.radial_spread_sigma_m == pytest.approx(0.012)

    for kwargs in (
        {"squeeze_depth_m": -0.001},
        {"squeeze_depth_m": float("nan")},
        {"squeeze_depth_m": float("inf")},
        {"bulge_gain": -0.1},
        {"bulge_gain": float("nan")},
        {"smoothing_passes": -1},
        {"radial_spread_sigma_m": 0.0},
        {"radial_spread_sigma_m": -0.005},
        {"radial_spread_sigma_m": float("inf")},
    ):
        with pytest.raises(ValueError):
            SoftPadBulgeConfig(**kwargs)


def test_zero_squeeze_depth_returns_exact_copy_unchanged() -> None:
    """Switchable off-mode (squeeze_depth_m == 0.0) leaves vertices untouched."""
    vertices, faces = _cylindrical_pad()
    cfg = SoftPadBulgeConfig(squeeze_depth_m=0.0, bulge_gain=0.5, smoothing_passes=2)
    out, metrics = apply_soft_pad_flatten_and_bulge(
        vertices, faces, grip_radius_m=0.014, config=cfg
    )
    assert isinstance(metrics, SoftPadBulgeMetrics)
    assert out is not vertices
    np.testing.assert_array_equal(out, vertices)
    assert metrics.pressed_vertex_count == 0
    assert metrics.bulged_vertex_count == 0
    assert metrics.max_penetration_m == 0.0
    assert metrics.max_bulge_m == 0.0


def test_pressed_pad_flattens_onto_grip_surface() -> None:
    """Pressed vertices within squeeze_depth_m flatten cleanly onto grip_radius_m."""
    grip_r = 0.014
    vertices, faces = _cylindrical_pad(grip_radius_m=grip_r, penetration_m=0.0025)
    r_before = np.hypot(vertices[:, 0], vertices[:, 1])
    pressed_mask = (r_before < grip_r) & ((grip_r - r_before) <= 0.003)
    assert pressed_mask.any()

    cfg = SoftPadBulgeConfig(squeeze_depth_m=0.003, bulge_gain=0.35, smoothing_passes=2)
    out, metrics = apply_soft_pad_flatten_and_bulge(
        vertices, faces, grip_radius_m=grip_r, config=cfg
    )
    r_after = np.hypot(out[:, 0], out[:, 1])
    np.testing.assert_allclose(r_after[pressed_mask], grip_r, atol=1e-9)
    assert r_after.min() >= grip_r - 1e-12
    assert metrics.pressed_vertex_count == int(pressed_mask.sum())
    assert metrics.max_penetration_m == pytest.approx(
        float((grip_r - r_before[pressed_mask]).max()), abs=1e-9
    )


def test_neighboring_ring_bulges_smoothly_and_far_vertices_stay_unchanged() -> None:
    """Neighboring pad vertices bulge outward smoothly while far vertices stay fixed."""
    grip_r = 0.014
    vertices, faces = _cylindrical_pad(
        grip_radius_m=grip_r, penetration_m=0.0025, n_theta=15, n_z=15
    )
    r_before = np.hypot(vertices[:, 0], vertices[:, 1])
    pressed_mask = r_before < grip_r

    cfg = SoftPadBulgeConfig(
        squeeze_depth_m=0.003,
        bulge_gain=0.45,
        smoothing_passes=1,
        radial_spread_sigma_m=0.0015,
    )
    out, metrics = apply_soft_pad_flatten_and_bulge(
        vertices, faces, grip_radius_m=grip_r, config=cfg
    )
    r_after = np.hypot(out[:, 0], out[:, 1])

    bulged_mask = (~pressed_mask) & (r_after > r_before + 1e-12)
    assert bulged_mask.any()
    assert metrics.bulged_vertex_count == int(bulged_mask.sum())
    assert metrics.max_bulge_m > 0.0

    # Vertices well outside 3 * sigma + smoothing reach should remain untouched.
    dist_to_pressed = np.linalg.norm(
        vertices[:, None, :] - vertices[pressed_mask][None, :, :], axis=2
    ).min(axis=1)
    far_mask = dist_to_pressed > 0.010
    assert far_mask.any()
    np.testing.assert_array_equal(out[far_mask], vertices[far_mask])

    # Smoothing keeps fold angles bounded without sharp creases.
    folds_after, _ = edge_folds(out, faces)
    assert float(folds_after.max()) < 45.0


def test_bulge_scales_with_gain_and_rejects_invalid_grip_radius() -> None:
    """Bulge displacement scales with bulge_gain and invalid grip_radius_m raises."""
    vertices, faces = _cylindrical_pad(grip_radius_m=0.014, penetration_m=0.002)
    low = SoftPadBulgeConfig(squeeze_depth_m=0.003, bulge_gain=0.2, smoothing_passes=1)
    high = SoftPadBulgeConfig(squeeze_depth_m=0.003, bulge_gain=0.8, smoothing_passes=1)

    _, m_low = apply_soft_pad_flatten_and_bulge(
        vertices, faces, grip_radius_m=0.014, config=low
    )
    _, m_high = apply_soft_pad_flatten_and_bulge(
        vertices, faces, grip_radius_m=0.014, config=high
    )
    assert m_high.bulge_displacement_sum_m > m_low.bulge_displacement_sum_m
    assert m_high.displaced_depth_sum_m == pytest.approx(m_low.displaced_depth_sum_m)

    for bad_r in (0.0, -0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            apply_soft_pad_flatten_and_bulge(
                vertices, faces, grip_radius_m=bad_r, config=low
            )
