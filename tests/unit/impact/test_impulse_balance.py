"""Single-impulse resolution and linear/angular impulse-balance audit (#16082 PR-C1)."""

from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.impact import (
    FaceSample,
    ImpactModelParams,
    SweptContact,
    audit_impulse_balance,
    resolve_single_impact,
    sweep_face_ball_contact,
)
from src.shared.python.impact_parameters.ball_impact import (
    BallSpec,
    FaceContact,
    collision_impulse,
)

pytestmark = pytest.mark.unit

BALL = np.array([0.05, 0.0, 0.30])
R = 0.021335


def _contact(normal, face_velocity, centre=None):
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    c = np.asarray(centre if centre is not None else BALL - R * n, dtype=float)
    point = c.copy()
    return SweptContact(
        time_s=1.0,
        sample_interval_s=(1.0 - 1.0 / 120.0, 1.0),
        fraction_in_interval=1.0,
        face_centre_m=c,
        face_normal_m=n,
        face_velocity_mps=np.asarray(face_velocity, dtype=float),
        ball_centre_m=BALL.copy(),
        contact_point_m=point,
        contact_normal_m=n,
        closing_speed_mps=float(np.dot(face_velocity, n)),
    )


def test_normal_impulse_matches_governed_primitive():
    resolved = resolve_single_impact(_contact((1, 0, 0), (40.0, 0.0, 0.0)))
    expected = collision_impulse(
        FaceContact(
            (1, 0, 0), (40.0, 0.0, 0.0), tuple(BALL - R * np.array([1.0, 0, 0])), 0.2
        ),
        time_s=1.0,
        swing_span_s=(0.9, 1.2),
        ball=BallSpec(cor=resolved.params.cor),
    )
    assert resolved.impulse_on_ball_n_s == pytest.approx(
        expected.impulse_on_ball_n_s, abs=1e-9
    )
    assert resolved.ball_velocity_after_mps == pytest.approx(
        expected.impulse_on_ball_n_s / resolved.params.ball_mass_kg, abs=1e-9
    )


def test_lofted_oblique_impulse_produces_backspin():
    n = np.array([0.982, 0.0, 0.191])
    resolved = resolve_single_impact(_contact(n, (40.0, 0.0, 0.0)))
    assert resolved.ball_spin_after_radps[1] < 0.0  # -Y is backspin (+X/+Z frame)
    assert np.linalg.norm(resolved.ball_spin_after_radps) > 1.0


def test_friction_caps_at_sliding_cone():
    params = ImpactModelParams(friction_coefficient=0.02)
    n = np.array([0.906, 0.0, 0.423])  # 25 deg loft, large tangential slip
    resolved = resolve_single_impact(_contact(n, (40.0, 0.0, 0.0)), params=params)
    assert resolved.friction_state == "slide"
    j_t = float(np.linalg.norm(resolved.tangent_impulse_n_s))
    assert j_t == pytest.approx(0.02 * resolved.normal_impulse_n_s, rel=1e-12)


def test_stick_regime_extinguishes_tangential_slip():
    params = ImpactModelParams(friction_coefficient=0.9)
    n = np.array([0.982, 0.0, 0.191])
    contact = _contact(n, (40.0, 0.0, 0.0))
    resolved = resolve_single_impact(contact, params=params)
    assert resolved.friction_state == "stick"
    u = contact.face_velocity_mps - np.dot(
        contact.face_velocity_mps, n / np.linalg.norm(n)
    ) * (n / np.linalg.norm(n))
    u_hat = u / np.linalg.norm(u)
    r_cb = contact.contact_point_m - contact.ball_centre_m
    ball_surface = resolved.ball_velocity_after_mps + np.cross(
        resolved.ball_spin_after_radps, r_cb
    )
    slip_after = float(np.dot(ball_surface - resolved.club_velocity_after_mps, u_hat))
    assert slip_after == pytest.approx(0.0, abs=1e-9)


def test_impulse_balance_ledger_closes():
    n = np.array([0.982, 0.0, 0.191])
    resolved = resolve_single_impact(
        _contact(n, (40.0, 0.0, 0.0)),
        club_angular_velocity_radps=(0.0, 3.0, 0.0),
    )
    ledger = audit_impulse_balance(resolved)
    assert ledger.balanced, ledger.failures
    assert ledger.linear_residual_n_s < 1e-9
    assert ledger.angular_residual_n_m_s < 1e-9
    assert resolved.energy_after_j < resolved.energy_before_j


def test_ledger_detects_tampered_post_state():
    resolved = resolve_single_impact(_contact((1, 0, 0), (40.0, 0.0, 0.0)))
    tampered = replace(
        resolved,
        ball_velocity_after_mps=resolved.ball_velocity_after_mps * 1.001,
    )
    ledger = audit_impulse_balance(tampered)
    assert not ledger.balanced
    assert any("linear" in f for f in ledger.failures)


def test_non_closing_face_is_rejected():
    contact = _contact((1, 0, 0), (40.0, 0.0, 0.0))
    receding = replace(contact, closing_speed_mps=0.0)
    with pytest.raises(ValueError, match="closing"):
        resolve_single_impact(receding)


def test_sweep_plus_impulse_chain_on_head_on_sample():
    DT = 1.0 / 120.0
    before = FaceSample(1.0, (-0.05, 0.0, 0.30), (1.0, 0.0, 0.0), 0.045)
    after = FaceSample(1.0 + DT, (0.03, 0.0, 0.30), (1.0, 0.0, 0.0), 0.045)
    hit = sweep_face_ball_contact(before, after, ball_centre_m=BALL)
    assert hit is not None
    resolved = resolve_single_impact(hit)
    assert resolved.closing_speed_mps == pytest.approx(hit.closing_speed_mps, rel=1e-12)
    # Smash factor > 1 on a full centre strike at 9.6 m/s face speed.
    assert resolved.ball_velocity_after_mps[0] == pytest.approx(14.287, abs=0.01)


def _offset_contact(offset_y_m, speed=40.0):
    """Face moving +X whose centre sits ``offset_y_m`` off the contact point."""
    n = np.array([1.0, 0.0, 0.0])
    point = BALL - R * n
    return replace(
        _contact(n, (speed, 0.0, 0.0)),
        face_centre_m=point - np.array([0.0, offset_y_m, 0.0]),
    )


@pytest.mark.parametrize("offset_m", [0.040, -0.040])
def test_off_centre_strike_does_not_create_energy(offset_m):
    """#16259: toe/heel strikes must not add rotational energy for free."""
    params = ImpactModelParams(friction_coefficient=0.0, cor=0.83)
    resolved = resolve_single_impact(_offset_contact(offset_m), params=params)
    assert resolved.energy_after_j <= resolved.energy_before_j
    ledger = audit_impulse_balance(resolved)
    assert ledger.balanced, ledger.failures
    assert ledger.energy_delta_j <= 0.0


@pytest.mark.parametrize("offset_m", [0.040, -0.040])
def test_off_centre_elastic_frictionless_conserves_energy_exactly(offset_m):
    params = ImpactModelParams(friction_coefficient=0.0, cor=1.0)
    resolved = resolve_single_impact(_offset_contact(offset_m), params=params)
    assert resolved.energy_after_j == pytest.approx(resolved.energy_before_j, rel=1e-9)


@pytest.mark.parametrize("offset_m", [0.040, -0.040])
def test_off_centre_separation_speed_is_cor_times_closing(offset_m):
    """#16515: the reported separation uses the contact point, not the COM."""
    params = ImpactModelParams(friction_coefficient=0.0, cor=0.83)
    resolved = resolve_single_impact(_offset_contact(offset_m), params=params)
    assert resolved.separation_speed_mps == pytest.approx(
        params.cor * resolved.closing_speed_mps, rel=1e-9
    )


@pytest.mark.parametrize("offset_m", [0.040, -0.040])
@pytest.mark.parametrize("mu", [0.0, 0.4, 0.9])
def test_off_centre_lofted_separation_speed_is_cor_times_closing(offset_m, mu):
    n = np.array([0.982, 0.0, 0.191])
    n = n / np.linalg.norm(n)
    point = BALL - R * n
    contact = replace(
        _contact(n, (40.0, 0.0, 0.0)),
        face_centre_m=point - np.array([0.0, offset_m, 0.0]),
    )
    params = ImpactModelParams(friction_coefficient=mu, cor=0.83)
    resolved = resolve_single_impact(contact, params=params)
    assert resolved.separation_speed_mps == pytest.approx(
        params.cor * resolved.closing_speed_mps, rel=1e-9
    )


def test_resolved_impact_rejects_negative_separation_speed():
    resolved = resolve_single_impact(_contact((1, 0, 0), (40.0, 0.0, 0.0)))
    with pytest.raises(ValueError, match="separation_speed_mps"):
        replace(resolved, separation_speed_mps=-1.0)


def test_resolved_impact_rejects_non_positive_closing_speed():
    resolved = resolve_single_impact(_contact((1, 0, 0), (40.0, 0.0, 0.0)))
    with pytest.raises(ValueError, match="closing_speed_mps"):
        replace(resolved, closing_speed_mps=0.0)


@pytest.mark.parametrize("offset_m", [0.040, -0.040])
@pytest.mark.parametrize("mu", [0.1, 0.4, 0.9])
def test_off_centre_lofted_strike_with_friction_does_not_create_energy(offset_m, mu):
    n = np.array([0.982, 0.0, 0.191])
    n = n / np.linalg.norm(n)
    point = BALL - R * n
    contact = replace(
        _contact(n, (40.0, 0.0, 0.0)),
        face_centre_m=point - np.array([0.0, offset_m, 0.0]),
    )
    resolved = resolve_single_impact(
        contact, params=ImpactModelParams(friction_coefficient=mu)
    )
    assert resolved.energy_after_j <= resolved.energy_before_j + 1e-9
    assert audit_impulse_balance(resolved).balanced
