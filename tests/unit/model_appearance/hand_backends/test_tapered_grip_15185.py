"""Unit tests for tapered grip with butt cap obstacle and mesh (Issue #15185)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from src.shared.python.grip_spec.types import GripSpec
from src.shared.python.model_appearance.hand_backends.golf_grip import load_golf_grip
from src.shared.python.model_appearance.hand_backends.posing import (
    cylinder_distance,
    tapered_grip_obstacle,
)
from src.shared.python.model_appearance.hand_backends.qa import (
    load_hand_visual_quality,
)
from src.shared.python.model_appearance.hand_backends.skinned_human import (
    build_hand_visual,
    default_settings,
)
from src.shared.python.model_appearance.hand_backends.tapered_grip import (
    TaperedGripProfile,
    build_tapered_grip_mesh,
    hand_frame_anchor,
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


_RADIUS_M = 0.0109
_BELOW_BUTT_M = 0.06


def _cap_edge_m(profile: TaperedGripProfile) -> float:
    """Distance from the hand origin up the shaft to the butt cap's edge."""
    return _BELOW_BUTT_M - profile.butt_cap_height_m


def _shaft_taper(profile: TaperedGripProfile) -> float:
    """Grip radius change per metre toward the head (negative, as posing)."""
    return (profile.tip_radius_m - profile.butt_radius_m) / profile.length_m


def test_tapered_grip_obstacle_is_todays_cylinder_below_the_butt_cap() -> None:
    """Below the cap edge the anchored profile equals the tapered cylinder."""
    profile = _sample_profile()
    taper = _shaft_taper(profile)
    z = np.linspace(-_cap_edge_m(profile), 0.08, 9)
    rho = _RADIUS_M + taper * z + np.linspace(-0.003, 0.003, 9)
    points = np.column_stack([rho, np.zeros_like(z), z])
    np.testing.assert_allclose(
        tapered_grip_obstacle(profile, _RADIUS_M, _BELOW_BUTT_M)(points),
        cylinder_distance(_RADIUS_M, taper)(points),
        atol=1e-12,
    )


def test_tapered_grip_obstacle_anchors_the_profile_at_the_hand_radius() -> None:
    """The hand's own surface point is on the obstacle's zero set."""
    profile = _sample_profile()
    obstacle = tapered_grip_obstacle(profile, _RADIUS_M, _BELOW_BUTT_M)
    point = np.array([[_RADIUS_M, 0.0, 0.0]])
    assert obstacle(point)[0] == pytest.approx(0.0, abs=1e-12)


def test_tapered_grip_obstacle_flares_the_butt_cap_tighter_than_the_taper() -> None:
    """Just above the cap edge the flared cap is inside the plain taper."""
    profile = _sample_profile()
    taper = _shaft_taper(profile)
    z = -_cap_edge_m(profile) - 0.001
    point = np.array([[_RADIUS_M + taper * z, 0.0, z]])
    capped = tapered_grip_obstacle(profile, _RADIUS_M, _BELOW_BUTT_M)(point)[0]
    plain = cylinder_distance(_RADIUS_M, taper)(point)[0]
    assert capped < plain


@pytest.mark.parametrize("bad", [0.0, -0.01, float("nan"), float("inf")])
def test_tapered_grip_obstacle_rejects_a_bad_radius(bad: float) -> None:
    """Fail closed on a radius that is not positive and finite."""
    with pytest.raises(ValueError):
        tapered_grip_obstacle(_sample_profile(), bad, _BELOW_BUTT_M)


@pytest.mark.parametrize(
    "bad", [-0.001, float("nan"), float("inf"), _sample_profile().length_m + 0.01]
)
def test_tapered_grip_obstacle_rejects_an_off_grip_station(bad: float) -> None:
    """Fail closed on a hand station that is not on the grip."""
    with pytest.raises(ValueError):
        tapered_grip_obstacle(_sample_profile(), _RADIUS_M, bad)


def _station_below_butt(spec: GripSpec, side: str) -> float:
    """Distance from a lone hand's origin to the butt, as the solve frames it."""
    return spec.lead_below_butt_m + (spec.hand_spacing_m if side == "trail" else 0.0)


def _cap_clearance(side: str, settings) -> float:
    """Deepest signed distance of the solved hand's skin to the butt-capped grip."""
    spec = GripSpec.legacy()
    radius = float(load_hand_visual_quality()["grip_radius_m"])
    obstacle = tapered_grip_obstacle(
        load_golf_grip().to_tapered_profile(),
        radius,
        _station_below_butt(spec, side),
    )
    vertices = build_hand_visual(
        spec, side, grip_radius_m=radius, settings=settings
    ).mesh.vertices
    return float(obstacle(vertices).min())


@pytest.mark.parametrize("side", ["lead", "trail"])
def test_the_solved_hand_clears_the_butt_cap(side: str) -> None:
    """Solving on the capped profile leaves no skin inside the butt cap.

    Measured on the lead hand: 1.03 mm inside the cap with the plain taper,
    0.00 mm with the cap on. The trail hand sits farther from the butt and
    never reached the cap.
    """
    tolerance = float(load_hand_visual_quality()["penetration_tolerance_m"])
    capped = dataclasses.replace(
        default_settings(), grip_profile=load_golf_grip().to_tapered_profile()
    )
    assert _cap_clearance(side, capped) >= -tolerance


def test_the_plain_taper_lets_the_lead_hand_into_the_butt_cap() -> None:
    """Red-first evidence: without the cap the hand heel stands inside it."""
    tolerance = float(load_hand_visual_quality()["penetration_tolerance_m"])
    plain = dataclasses.replace(default_settings(), grip_profile=None)
    assert _cap_clearance("lead", plain) < -tolerance


@pytest.mark.parametrize(
    "field",
    [
        "butt_radius_m",
        "tip_radius_m",
        "length_m",
        "butt_cap_height_m",
        "butt_cap_flare_m",
    ],
)
@pytest.mark.parametrize("bad", [True, False, "0.014", None])
def test_profile_rejects_bool_and_wrong_type_dimensions(
    field: str, bad: object
) -> None:
    """DbC: a bool or a wrong type is not a grip dimension (Refs #15185)."""
    base = {
        "butt_radius_m": 0.014,
        "tip_radius_m": 0.010,
        "length_m": 0.26,
        "butt_cap_height_m": 0.012,
        "butt_cap_flare_m": 0.003,
    }
    with pytest.raises(TypeError):
        TaperedGripProfile(**{**base, field: bad})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_distance_and_gradient_reject_non_finite_points(bad: float) -> None:
    """DbC: NaN/inf query points fail closed instead of propagating (#15185)."""
    profile = _sample_profile()
    points = np.array([[bad, 0.0, 0.0], [0.0, 0.0, bad]])
    with pytest.raises(ValueError):
        tapered_grip_distance(points, profile)
    with pytest.raises(ValueError):
        tapered_grip_gradient(points, profile)
    with pytest.raises(ValueError):
        tapered_grip_radius(np.array([bad]), profile)


def test_distance_rejects_bool_points_and_wrong_type_profile() -> None:
    """DbC: bool point arrays and a non-profile argument are refused (#15185)."""
    profile = _sample_profile()
    with pytest.raises((TypeError, ValueError)):
        tapered_grip_distance(np.array([[True, False, True]], dtype=bool), profile)
    with pytest.raises(TypeError):
        tapered_grip_distance(np.array([[0.02, 0.0, 0.0]]), "not-a-profile")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        tapered_grip_distance(
            np.array([[0.02, 0.0, 0.0]]), profile, radius_offset_m=True
        )  # type: ignore[arg-type]


def test_forged_profile_bypassing_post_init_is_refused() -> None:
    """DbC: a profile forged via ``object.__new__`` with NaN fields fails closed."""
    forged = object.__new__(TaperedGripProfile)
    object.__setattr__(forged, "butt_radius_m", float("nan"))
    object.__setattr__(forged, "tip_radius_m", 0.01)
    object.__setattr__(forged, "length_m", 0.26)
    object.__setattr__(forged, "butt_cap_height_m", 0.012)
    object.__setattr__(forged, "butt_cap_flare_m", 0.003)
    with pytest.raises(ValueError):
        tapered_grip_distance(np.array([[0.02, 0.0, 0.0]]), forged)


@pytest.mark.parametrize("bad", [True, "0.06", None])
def test_hand_frame_anchor_rejects_bool_and_wrong_type_station(bad: object) -> None:
    """DbC: the hand station must be a real number on the grip (#15185)."""
    with pytest.raises(TypeError):
        hand_frame_anchor(_sample_profile(), _RADIUS_M, bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [True, 24.5, "24", None])
def test_build_mesh_rejects_non_int_segments(bad: object) -> None:
    """DbC: segment counts must be ints, never bools or floats (#15185)."""
    with pytest.raises(TypeError):
        build_tapered_grip_mesh(_sample_profile(), radial_segments=bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        build_tapered_grip_mesh(_sample_profile(), axial_segments=bad)  # type: ignore[arg-type]
