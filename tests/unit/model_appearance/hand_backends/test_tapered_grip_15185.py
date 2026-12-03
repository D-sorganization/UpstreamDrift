"""Unit tests for tapered grip with butt cap obstacle and mesh (Issue #15185)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.model_appearance.hand_backends.posing import cylinder_distance
from src.shared.python.model_appearance.hand_backends.tapered_grip import (
    TaperedGripProfile,
    build_tapered_grip_mesh,
    tapered_grip_distance,
    tapered_grip_gradient,
    tapered_grip_radius,
)

pytestmark = pytest.mark.unit


def _sample_profile() -> TaperedGripProfile:
    """Return a realistic golf grip profile with a flared butt cap."""
    return TaperedGripProfile(
        butt_radius_m=0.014,
        tip_radius_m=0.010,
        length_m=0.26,
        butt_cap_height_m=0.012,
        butt_cap_flare_m=0.003,
    )


def test_profile_rejects_invalid_dimensions() -> None:
    """Fail closed on non-positive or non-finite grip profile dimensions."""
    base = {
        "butt_radius_m": 0.014,
        "tip_radius_m": 0.010,
        "length_m": 0.26,
        "butt_cap_height_m": 0.012,
        "butt_cap_flare_m": 0.003,
    }
    for key in ("butt_radius_m", "tip_radius_m", "length_m", "butt_cap_height_m"):
        for bad in (0.0, -0.01, float("nan"), float("inf")):
            params = {**base, key: bad}
            with pytest.raises(ValueError):
                TaperedGripProfile(**params)
    for bad in (-0.001, float("nan"), float("inf")):
        params = {**base, "butt_cap_flare_m": bad}
        with pytest.raises(ValueError):
            TaperedGripProfile(**params)


def test_tapered_grip_radius_profile() -> None:
    """Verify linear shaft taper and flared butt cap above z = 0."""
    profile = _sample_profile()
    z = np.array(
        [-profile.length_m, -0.5 * profile.length_m, 0.0, profile.butt_cap_height_m]
    )
    radii = tapered_grip_radius(z, profile)
    expected = np.array(
        [
            profile.tip_radius_m,
            0.5 * (profile.butt_radius_m + profile.tip_radius_m),
            profile.butt_radius_m,
            profile.butt_radius_m + profile.butt_cap_flare_m,
        ]
    )
    np.testing.assert_allclose(radii, expected, atol=1e-12)
    assert float(tapered_grip_radius(0.0, profile)) == pytest.approx(
        profile.butt_radius_m
    )


def test_tapered_grip_distance_and_gradient() -> None:
    """Verify signed distance sign, zero-set, and unit-norm gradient."""
    profile = _sample_profile()
    z_samples = np.array([-0.20, -0.10, 0.0, 0.006, profile.butt_cap_height_m])
    r_samples = tapered_grip_radius(z_samples, profile)
    on_surface = np.column_stack([r_samples, np.zeros_like(z_samples), z_samples])
    inside = np.column_stack(
        [np.zeros_like(z_samples), np.zeros_like(z_samples), z_samples]
    )
    outside = np.column_stack([r_samples + 0.01, np.zeros_like(z_samples), z_samples])

    np.testing.assert_allclose(
        tapered_grip_distance(on_surface, profile), 0.0, atol=1e-12
    )
    assert np.all(tapered_grip_distance(inside, profile) < 0.0)
    assert np.all(tapered_grip_distance(outside, profile) > 0.0)

    grad_surface = tapered_grip_gradient(on_surface, profile)
    grad_axis = tapered_grip_gradient(inside, profile)
    assert grad_surface.shape == on_surface.shape
    np.testing.assert_allclose(np.linalg.norm(grad_surface, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(grad_axis, axis=1), 1.0, atol=1e-12)
    assert np.all(grad_surface[:, 0] > 0.0)

    # Check analytic gradient matches finite difference on the linear shaft.
    probe = np.array([[0.012, 0.005, -0.10]])
    eps = 1e-7
    fd = np.zeros(3)
    for axis in range(3):
        step = np.zeros((1, 3))
        step[0, axis] = eps
        fd[axis] = (
            tapered_grip_distance(probe + step, profile)[0]
            - tapered_grip_distance(probe - step, profile)[0]
        ) / (2.0 * eps)
    np.testing.assert_allclose(tapered_grip_gradient(probe, profile)[0], fd, atol=1e-7)


def test_tapered_grip_matches_constant_cylinder_distance() -> None:
    """When untapered and unflared, distance matches constant-radius cylinder_distance."""
    radius = 0.0125
    flat_profile = TaperedGripProfile(
        butt_radius_m=radius,
        tip_radius_m=radius,
        length_m=0.25,
        butt_cap_height_m=0.01,
        butt_cap_flare_m=0.0,
    )
    pts = np.array(
        [
            [radius, 0.0, -0.20],
            [0.0, 0.0, -0.05],
            [0.0, 2.0 * radius, 0.0],
            [radius + 0.005, -0.003, 0.008],
        ]
    )
    expected = cylinder_distance(radius)(pts)
    np.testing.assert_allclose(
        tapered_grip_distance(pts, flat_profile), expected, atol=1e-12
    )
    np.testing.assert_allclose(
        cylinder_distance(radius, profile=flat_profile)(pts), expected, atol=1e-12
    )


def test_build_tapered_grip_mesh_shares_surface_definition() -> None:
    """Mesh ring vertices lie on the exact tapered grip zero-level set."""
    profile = _sample_profile()
    vertices, faces = build_tapered_grip_mesh(
        profile, radial_segments=24, axial_segments=12
    )
    assert vertices.ndim == 2 and vertices.shape[1] == 3
    assert faces.ndim == 2 and faces.shape[1] == 3
    assert np.isfinite(vertices).all()
    assert faces.min() >= 0 and faces.max() < len(vertices)

    radial_mask = np.hypot(vertices[:, 0], vertices[:, 1]) > 1e-9
    ring_distances = tapered_grip_distance(vertices[radial_mask], profile)
    np.testing.assert_allclose(ring_distances, 0.0, atol=1e-12)

    with pytest.raises(ValueError):
        build_tapered_grip_mesh(profile, radial_segments=2, axial_segments=12)
    with pytest.raises(ValueError):
        build_tapered_grip_mesh(profile, radial_segments=24, axial_segments=1)
