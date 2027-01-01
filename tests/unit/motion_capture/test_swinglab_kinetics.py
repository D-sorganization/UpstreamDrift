"""Exact synthetic checks for swing planes and club kinetics (#17936)."""

import numpy as np
import pytest

from src.motion_capture import swinglab_kinetics as sk

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
TILT = np.radians(50.0)
#: Orthonormal swing-plane basis: horizontal X, up-slope, normal.
E1, E2 = np.array([1.0, 0, 0]), np.array([0, np.cos(TILT), np.sin(TILT)])
NORMAL = np.cross(E1, E2)


def arc(angles: np.ndarray, radius: float) -> np.ndarray:
    """Points on a circle in the tilted plane; angle zero is the lowest point."""
    return radius * (np.outer(np.sin(angles), E1) - np.outer(np.cos(angles), E2))


def test_execution_zone_recovers_the_normal_and_rms() -> None:
    """Paired ±2 mm offsets keep the normal exact and set the RMS; the loop is ignored."""
    angles = np.repeat(np.linspace(-2.6, 2.6, 105), 2)
    offsets = np.tile([0.002, -0.002], 105)
    club, grip = arc(angles, 1.7) + np.outer(offsets, NORMAL), arc(angles, 0.6)
    club[np.abs(angles) > 1.75, 1] += 0.3  # non-planar outside the zone
    window = sk.shaft_horizontal_window(club, grip, seed=105)
    assert np.allclose(np.abs(angles[list(window)]), np.pi / 2, atol=0.06)
    plane = sk.fit_execution_plane(club, window, 240.0, frame_confirmed=True)
    assert np.allclose(plane.normal, NORMAL, atol=1e-6)
    assert plane.rms_mm == pytest.approx(2.0, abs=1e-6)
    assert plane.inclination_deg == pytest.approx(50.0, abs=1e-6)
    assert plane.direction_deg == pytest.approx(0.0, abs=1e-6)
    assert plane.samples == window[1] - window[0] + 1
    club[window[0] + 3] = np.nan
    gapped = sk.fit_execution_plane(club, window, 240.0, frame_confirmed=False)
    assert (gapped.samples, gapped.direction_deg) == (plane.samples - 1, None)
    club[window[0] : window[0] + plane.samples // 2] = np.nan
    with pytest.raises(ValueError, match="two thirds"):
        sk.fit_execution_plane(club, window, 240.0, frame_confirmed=True)


def test_osculating_plane_is_exact_on_circle_and_helix() -> None:
    """The binormal of r(cos, sin, c·angle) is known in closed form."""
    step, angles = 5e-4, 5e-4 * np.arange(40)
    for pitch in (0.0, 0.3):
        path = np.column_stack([np.cos(angles), np.sin(angles), pitch * angles])
        planes = sk.osculating_planes(path, 1 / step)
        binormal = np.column_stack(
            [pitch * np.sin(angles), -pitch * np.cos(angles), np.ones(40)]
        ) / np.hypot(1, pitch)
        assert np.allclose(planes.normal[2:-2], binormal[2:-2], atol=1e-6)
        assert np.isnan(planes.normal[[0, 1, -2, -1]]).all()
        path[20] = np.nan
        assert np.isnan(sk.osculating_planes(path, 1 / step).normal[18:23]).all()
    line = np.outer(angles, [1.0, 2.0, 3.0])
    assert np.isnan(sk.osculating_planes(line, 1 / step).normal).all()


def test_force_components_are_orthogonal_and_reconstruct_the_force() -> None:
    """F_tan + F_rad + F_norm returns F; radial is positive toward the arc center."""
    rng = np.random.default_rng(17936)
    velocity, accel = rng.normal(size=(2, 200, 3)) * 30
    normal = np.cross(velocity, accel)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    force = rng.normal(size=(200, 3)) * 400
    parts = sk.decompose_force(force, velocity, normal)
    assert np.linalg.norm(sum(parts) - force, axis=1).max() < 1e-6
    for a, b in ((0, 1), (0, 2), (1, 2)):
        assert np.abs(np.einsum("ij,ij->i", parts[a], parts[b])).max() < 1e-6
    radial = sk.decompose_force(accel, velocity, normal)[1]
    assert (np.einsum("ij,ij->i", radial, accel) > 0).all()


@pytest.mark.parametrize("name", sk.CLUB_PRESETS)
def test_wrench_matches_a_rigid_club_turning_about_the_grip(name: str) -> None:
    """Horizontal spin-up about a fixed grip: couple is (I + m·d²)·α plus the weight moment."""
    preset, rate, alpha = sk.CLUB_PRESETS[name], 2000.0, 50.0
    time = np.arange(400) / rate
    angle = 0.5 * alpha * time**2
    out = np.column_stack([np.cos(angle), np.sin(angle), 0 * angle])
    side = np.column_stack([-np.sin(angle), np.cos(angle), 0 * angle])
    grip = np.zeros((400, 3))
    wrench = sk.club_net_wrench(1.05 * out, grip, rate, preset)
    arm, mass, i = 1.05 - preset.com_offset_m, preset.mass_kg, 300
    inertia = np.mean(np.take(preset.principal_moi_kg_m2, [0, 2]))
    expected = mass * arm * (alpha * side[i] - (alpha * time[i]) ** 2 * out[i])
    expected[2] += mass * sk.GRAVITY
    assert np.allclose(wrench.force_n[i], expected, atol=1e-3)
    couple = np.cross(arm * out[i], [0, 0, mass * sk.GRAVITY])
    couple[2] += (inertia + mass * arm**2) * alpha
    assert np.allclose(wrench.couple_nm[i], couple, atol=1e-3)
    assert wrench.source == "Derived (Club Preset)"


def test_contracts_reject_invalid_input() -> None:
    """Bad rates, shapes, windows and inertias fail before any arithmetic."""
    path = arc(np.linspace(-1, 1, 20), 1.0)
    for rate in (0.0, -1.0, np.nan):
        with pytest.raises(ValueError, match="rate"):
            sk.osculating_planes(path, rate)
    with pytest.raises(ValueError, match="shape"):
        sk.club_net_wrench(path, path[:5], 240.0, sk.CLUB_PRESETS["driver"])
    with pytest.raises(ValueError, match="window"):
        sk.fit_execution_plane(path, (5, 25), 240.0, frame_confirmed=True)
    with pytest.raises(ValueError, match="horizontal"):
        sk.shaft_horizontal_window(path, path + [0, 0, 1.0], seed=10)
    with pytest.raises(ValueError, match="inertia"):
        sk.ClubInertialPreset("bad", 0.3, 0.2, (0.1, 0.1, 0.5))
