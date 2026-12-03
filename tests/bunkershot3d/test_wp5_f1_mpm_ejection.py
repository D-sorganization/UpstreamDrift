"""WP-5 TDD tests for F1 MPM ejection verification and playback (#15805)."""

from __future__ import annotations

import json
import math
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from bunkershot3d.exceptions import BunkerShot3DValueError
from bunkershot3d.fields import playback_timeline as pt
from bunkershot3d.fields.schema import ParticleKind
from bunkershot3d.geometry import get_preset
from bunkershot3d.sand import PlayingCondition, playing_condition
from bunkershot3d.solvers import mpm
from bunkershot3d.solvers.envelope import GRAVITY_M_S2, EnvelopeStatus
from bunkershot3d.solvers.mpm import ejection_verification as ev
from bunkershot3d.solvers.protocol import FidelityTier, IntrusionState
from src.tools.bunker_shot_gui.bridge import build_head

pytestmark = pytest.mark.unit
_ID = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
_MASS = 0.04593
_B, _F, _P = pt.BallState, pt.TimelineFrame, pt.ShotPhase


def _snap(t: float, x: float = 0.0) -> pt.ParticleSnapshot:
    """Build a synchronized 2-D MPM particle snapshot converted to 3-D."""
    pos = np.array([[x, -0.004], [x + 0.01, 0.002]], dtype=np.float64)
    vel = np.array([[1.5, 0.8], [3.2, 2.6]], dtype=np.float64)
    return ev.particle_snapshot_from_mpm_state(t, pos, vel)


def _frames(
    *, gap_m: float = 0.0, kind: ParticleKind | None = None
) -> tuple[list[pt.TimelineFrame], list[pt.TimelineFrame]]:
    """Build F1 impact and flight frames with optional handoff gap."""
    z0 = pt.BALL_DIAMETER_M / 2.0 - pt.DEFAULT_ADDRESS_BURIAL_DEPTH_M
    sn = [_snap(0.0), _snap(0.004, 0.01), _snap(0.008, 0.02)]
    if kind is not None:
        sn = [
            pt.ParticleSnapshot(s.time_s, s.positions_m, s.velocities_m_s, kind)
            for s in sn
        ]
    pose = pt.ClubheadPose((0.0, 0.0, 0.005), _ID)
    b0 = _B((0.0, 0.0, z0), burial_depth_m=0.005)
    b1 = _B((0.012, 0.0, 0.022), (4.0, 0.0, 4.5), burial_depth_m=0.001)
    b2 = _B((0.030, 0.0, 0.040), (6.0, 0.0, 7.0))
    imp = [
        _F(0, 0.0, _P.ADDRESS, b0, pose, sn[0]),
        _F(1, 0.004, _P.SAND_IMPACT, b1, pose, sn[1]),
        _F(2, 0.008, _P.SAND_EXIT, b2, pose, sn[2]),
    ]
    dt_f = 1e-4
    vz_f = 7.0 - GRAVITY_M_S2 * dt_f
    px_f, pz_f = 0.030 + 6.0 * dt_f + gap_m, 0.040 + 0.5 * (7.0 + vz_f) * dt_f
    flt = _F(0, 0.008 + dt_f, _P.FLIGHT, _B((px_f, 0.0, pz_f), (6.0, 0.0, vz_f)), pose)
    return imp, [flt]


def test_reconcile_f1_ball_momentum_passes_within_two_percent() -> None:
    """Momentum reconciliation closes within 2% and records sand share."""
    dt_s, v0, v1 = 0.008, np.zeros(3), np.array([6.0, 0.0, 7.0])
    grav = np.array([0.0, 0.0, -_MASS * GRAVITY_M_S2 * dt_s])
    other = np.array([0.02, 0.0, 0.01])
    sand = _MASS * (v1 - v0) - grav - other
    rec = ev.reconcile_f1_ball_momentum(_MASS, v0, v1, dt_s, sand * 1.005, other)
    assert isinstance(rec, ev.F1MomentumReconciliation) and rec.passed
    assert rec.failure_reasons == ()
    assert rec.max_rel_error == pytest.approx(ev.DEFAULT_MAX_MOMENTUM_REL_ERROR)
    assert rec.relative_error < 0.02 and rec.sand_impulse_share > 0.90
    assert rec.sand_on_ball_impulse_ns == pytest.approx(tuple(sand * 1.005))
    with pytest.raises(FrozenInstanceError):
        rec.passed = False  # type: ignore[misc]


def test_reconcile_f1_ball_momentum_fails_closed() -> None:
    """Relative error > 2% or zero/unphysical sand impulse fails closed."""
    dt_s, v0, v1 = 0.008, (0.0, 0.0, 0.0), (6.0, 0.0, 7.0)
    with pytest.raises(BunkerShot3DValueError, match="relative"):
        ev.reconcile_f1_ball_momentum(_MASS, v0, v1, dt_s, (0.20, 0.0, 0.25))
    diag = ev.reconcile_f1_ball_momentum(
        _MASS, v0, v1, dt_s, (0.20, 0.0, 0.25), fail_closed=False
    )
    assert not diag.passed and diag.relative_error > 0.02
    direct = (_MASS * 6.0, 0.0, _MASS * 7.0 + _MASS * GRAVITY_M_S2 * dt_s)
    with pytest.raises(BunkerShot3DValueError, match="sand"):
        ev.reconcile_f1_ball_momentum(_MASS, v0, v1, dt_s, (0.0, 0.0, 0.0), direct)
    with pytest.raises(BunkerShot3DValueError, match="sand"):
        ev.reconcile_f1_ball_momentum(
            _MASS, v0, v1, dt_s, (0.01, 0.0, -0.05), (0.26, 0.0, 0.37)
        )


def test_build_f1_particle_playback_timeline_checks_continuity_and_verdict() -> None:
    """Timeline enforces <1 mm handoff, MATERIAL_POINT, and ADR-0032/0033."""
    imp, flt = _frames(gap_m=4e-4)
    tl = ev.build_f1_particle_playback_timeline(
        imp, flt, verdict_status=EnvelopeStatus.BEYOND_VALIDATION
    )
    assert tl.fidelity_tier is FidelityTier.F1
    assert tl.verdict_status is EnvelopeStatus.BEYOND_VALIDATION
    with pytest.raises(BunkerShot3DValueError, match="jump"):
        ev.build_f1_particle_playback_timeline(*_frames(gap_m=1.1e-3))
    with pytest.raises(BunkerShot3DValueError, match="MATERIAL_POINT"):
        ev.build_f1_particle_playback_timeline(
            *_frames(kind=ParticleKind.DISCRETE_GRAIN)
        )
    with pytest.raises(BunkerShot3DValueError, match="BEYOND_VALIDATION"):
        ev.build_f1_particle_playback_timeline(
            imp, flt, verdict_status=EnvelopeStatus.WITHIN
        )


def test_recorder_captures_live_f1_solve_and_serializes_report() -> None:
    """Live simulate_f1_shot snapshots produce deterministic verified report."""
    preset = get_preset("acushnet_example_1")
    sand = playing_condition(PlayingCondition.FIRM)
    head = build_head(preset.geometry, 36, 15)
    elems = head.elements_body.transformed(translation=(0.0, 0.0, 0.008))
    st = IntrusionState(elems, (8.0, 0.0, -3.0), reference_point_m=(0.0, 0.0, 0.008))
    mat = mpm.SandContinuum.from_sand_state(sand)
    w = preset.geometry.sole_width_m
    solver = mpm.PlaneStrainMPMSolver(
        mat, 0.005, w, bed_depth_m=0.03, run_in_lengths=0.5, max_steps=8
    )
    obs = ev.F1ParticleSnapshotRecorder(stride=2)
    cfg = mpm.F1ShotSettings(
        preset.geometry.head_mass_kg, max_time_s=5e-4, free_flight_lead_m=1e-3
    )
    res = mpm.simulate_f1_shot(solver, st, settings=cfg, recorder=obs)
    assert res.run.n_steps > 0 and len(obs.snapshots) >= 2
    z0 = pt.BALL_DIAMETER_M / 2.0 - pt.DEFAULT_ADDRESS_BURIAL_DEPTH_M
    pose = pt.ClubheadPose((0.0, 0.0, 0.008), _ID)
    b0 = _B((0.0, 0.0, z0), burial_depth_m=0.005)
    imp = [
        _F(i, s.time_s, _P.ADDRESS if i == 0 else _P.SAND_IMPACT, b0, pose, s)
        for i, s in enumerate(obs.snapshots)
    ]
    tl = ev.build_f1_particle_playback_timeline(
        imp, verdict_status=res.shot.verdict.status
    )
    dt_s, v1 = 0.008, (5.0, 0.0, 6.0)
    sand_imp = _MASS * np.asarray(v1) - np.array(
        [0.0, 0.0, -_MASS * GRAVITY_M_S2 * dt_s]
    )
    rec = ev.reconcile_f1_ball_momentum(_MASS, (0.0, 0.0, 0.0), v1, dt_s, sand_imp)
    rep_a, rep_b = (
        ev.verify_f1_mpm_ejection(rec, tl),
        ev.verify_f1_mpm_ejection(rec, tl),
    )
    assert isinstance(rep_a, ev.F1EjectionVerificationReport) and rep_a.passed
    assert rep_a.report_digest == rep_b.report_digest
    parsed = json.loads(rep_a.to_json())
    assert (
        parsed["fidelity_tier"] == "F1"
        and parsed["verdict_status"] == "beyond_validation"
    )
    assert math.isclose(parsed["reconciliation"]["sand_impulse_share"], 1.0)
    ref_tl = ev.build_f1_particle_playback_timeline(
        imp, verdict_status=EnvelopeStatus.REFUSED
    )
    ref_rep = ev.verify_f1_mpm_ejection(rec, ref_tl, fail_closed=False)
    assert not ref_rep.passed and ref_rep.verdict_status is EnvelopeStatus.REFUSED
