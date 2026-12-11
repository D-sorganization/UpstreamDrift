"""End-to-end impact-zone playback and ball impact-zone model integration (#15524).

Exercises the full simulation-to-playback pipeline headless:
1. Pinned Tools six-DOF solver (``shared.python.swing_sim.impact_interval``)
   -> ``audit_impact_interval`` (``SEPARATED``)
   -> ``export_impact_run_playback_summary``
   -> ``impact_zone_window`` / ``shot_impact_window``
   -> ``ImpactZoneClock`` / ``ImpactZonePlayback``.
2. Fail-closed behaviour on unseparated (``TIME_LIMIT``), missed
   (``NO_CONTACT``), and inconsistent-flag intervals.
3. Ball impact-zone model invariants (energy residual, ledger closure,
   linear momentum conservation, COR bounds, and off-center spin axis) across
   the playback window.
"""

from __future__ import annotations

import dataclasses
import importlib
import math
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

import src  # noqa: F401 - registers vendor/ud-tools on sys.path
from src.shared.python.physics.impact_interval_audit import (
    IMPACT_INTERVAL_CONTRACT_MODULE,
    ImpactAuditError,
    ImpactAuditTolerances,
    audit_impact_interval,
    recompute_energy_residual,
)
from src.shared.python.physics.impact_interval_handoff import (
    UD_IMPACT_PLAYBACK_SCHEMA,
    export_impact_run_playback_summary,
)
from src.tools.model_explorer.impact_zone_clock import ImpactZoneClock
from src.tools.model_explorer.impact_zone_playback import ImpactZonePlayback
from src.tools.model_explorer.impact_zone_window import (
    build_impact_zone_clock,
    impact_zone_window,
    shot_impact_window,
)

pytestmark = [pytest.mark.integration, pytest.mark.headless_safe]

_CLUB_MASS_KG = 0.2
_STIFFNESS_N_PER_M = 5.0e7
_CLUB_SPEED_MPS = 50.0
_LOFT_RAD = math.radians(10.0)
_TOE_OFFSET_M = np.array([0.0, 0.0, 0.02])


@pytest.fixture(scope="module")
def provider() -> tuple[ModuleType, ModuleType]:
    interval = importlib.import_module(IMPACT_INTERVAL_CONTRACT_MODULE)
    impact = importlib.import_module("shared.python.swing_sim.impact")
    return interval, impact


def _club(interval: ModuleType, *, offset: np.ndarray | None = None) -> object:
    return interval.ClubRigidBody(
        mass_kg=_CLUB_MASS_KG,
        inertia_body_kg_m2=np.diag([4.5e-4, 4.5e-4, 4.5e-4]),
        cg_to_contact_body_m=np.zeros(3) if offset is None else offset,
        cg_to_attachment_body_m=np.array([0.0, 0.90, 0.0]),
        face_normal_body=np.array([1.0, 0.0, 0.0]),
    )


def _initial(
    interval: ModuleType,
    impact: ModuleType,
    *,
    offset: np.ndarray | None = None,
    club_velocity_mps: np.ndarray | None = None,
) -> Any:
    ball = (np.zeros(3) if offset is None else offset) + np.array(
        [impact.GOLF_BALL_RADIUS_M, 0.0, 0.0]
    )
    return interval.ImpactIntervalInitialState(
        club_position_m=np.zeros(3),
        club_orientation=np.eye(3),
        club_velocity_mps=(
            np.array([_CLUB_SPEED_MPS, 0.0, 0.0])
            if club_velocity_mps is None
            else club_velocity_mps
        ),
        club_angular_velocity_rad_s=np.zeros(3),
        ball_position_m=ball,
        ball_velocity_mps=np.zeros(3),
        ball_angular_velocity_rad_s=np.zeros(3),
    )


def _config(
    interval: ModuleType,
    impact: ModuleType,
    *,
    maximum_time_s: float = 2.0e-3,
    friction_coeff: float = 0.0,
) -> object:
    reduced = (
        impact.GOLF_BALL_MASS_KG
        * _CLUB_MASS_KG
        / (impact.GOLF_BALL_MASS_KG + _CLUB_MASS_KG)
    )
    law = interval.KelvinVoigtContactLaw.from_restitution(
        stiffness_n_per_m=_STIFFNESS_N_PER_M,
        restitution=0.83,
        effective_mass_kg=reduced,
    )
    return interval.ImpactIntervalConfig(
        contact_law=law,
        time_step_s=1.0e-7,
        maximum_time_s=maximum_time_s,
        friction_coefficient=friction_coeff,
    )


def test_separated_solve_flows_through_audit_to_monotonic_slow_playback(
    provider: tuple[ModuleType, ModuleType],
) -> None:
    """End-to-end: SEPARATED solve -> audit -> playback summary -> ImpactZonePlayback."""
    interval, impact = provider
    result = interval.solve_impact_interval(
        _initial(interval, impact),
        _club(interval),
        _config(interval, impact),
    )
    verdict = audit_impact_interval(result)
    assert verdict.qualified is True
    assert verdict.termination == "SEPARATED"

    summary = export_impact_run_playback_summary(result, num_playback_frames=40)
    assert summary["format"] == UD_IMPACT_PLAYBACK_SCHEMA
    assert summary["qualified"] is True
    assert summary["frame_count"] == 40
    t_0, t_1 = summary["contact_window_s"]
    assert t_1 > t_0

    # Embed the contact interval inside a full-swing playback timeline.
    swing_time_s = np.linspace(-0.05, 0.05, 1001, dtype=np.float64)
    window = impact_zone_window(summary, swing_time_s, pad_s=0.002)
    assert window is not None
    clock = build_impact_zone_clock(summary, swing_time_s, slow_factor=0.1, pad_s=0.002)
    assert isinstance(clock, ImpactZoneClock)

    playback = ImpactZonePlayback(
        swing_time_s,
        (window.impact_s, window.half_width_s),
        slow_factor=0.1,
        speed=1.0,
    )
    assert playback.available is True
    assert playback.enabled is False

    # Enable slow motion at the onset of the contact window and verify monotonic progression.
    onset_frame = int(np.searchsorted(swing_time_s, t_0))
    playback.start(onset_frame, now_s=10.0)
    assert playback.frame_at(10.0) == onset_frame

    playback.set_enabled(True, now_s=10.0)
    assert playback.enabled is True
    assert playback.frame_at(10.0) == onset_frame

    wall_samples = np.linspace(10.0, 10.0 + 0.02, 21)
    frames = [playback.frame_at(float(w)) for w in wall_samples]
    assert frames == sorted(frames)
    assert frames[-1] > frames[0]

    # Inside the slow zone (0.1x), 0.02s of wall time advances ~0.002s of media time.
    media_elapsed = float(swing_time_s[frames[-1]] - swing_time_s[frames[0]])
    assert media_elapsed == pytest.approx(0.002, abs=2.0e-4)

    # Disabling slow motion mid-play keeps the current frame aligned without jumping.
    current_frame = playback.frame_at(10.02)
    playback.set_enabled(False, now_s=10.02)
    assert playback.enabled is False
    assert playback.frame_at(10.02) == current_frame

    # Shot-card window helper also resolves the contact onset cleanly.
    shot_window = shot_impact_window(True, t_0, swing_time_s)
    assert shot_window is not None
    assert shot_window.impact_s == pytest.approx(t_0)


def test_unseparated_and_inconsistent_intervals_fail_closed_before_playback(
    provider: tuple[ModuleType, ModuleType],
) -> None:
    """Truncated (TIME_LIMIT), missed (NO_CONTACT), and mismatched flags fail closed."""
    interval, impact = provider
    initial = _initial(interval, impact)
    club = _club(interval)
    swing_time_s = np.linspace(-0.05, 0.05, 1001, dtype=np.float64)

    truncated = interval.solve_impact_interval(
        initial, club, _config(interval, impact, maximum_time_s=1.0e-5)
    )
    assert truncated.termination is interval.ImpactTermination.TIME_LIMIT

    miss = interval.solve_impact_interval(
        dataclasses.replace(initial, club_velocity_mps=np.zeros(3)),
        club,
        _config(interval, impact, maximum_time_s=1.0e-5),
    )
    assert miss.termination is interval.ImpactTermination.NO_CONTACT

    # Even if a caller fakes contact_completed=True on a TIME_LIMIT result, audit refuses.
    class _ForgedCompleted:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.contact_completed = True

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    forged = _ForgedCompleted(truncated)
    for bad_result in (truncated, miss, forged):
        verdict = audit_impact_interval(bad_result)
        assert verdict.qualified is False

        summary = export_impact_run_playback_summary(bad_result)
        assert summary["qualified"] is False
        assert summary["contact_window_s"] is None
        assert summary["post_impact_state"] is None

        with pytest.raises(ImpactAuditError):
            export_impact_run_playback_summary(bad_result, strict=True)

        assert impact_zone_window(summary, swing_time_s) is None
        assert build_impact_zone_clock(summary, swing_time_s, slow_factor=0.1) is None

    playback = ImpactZonePlayback(swing_time_s, None, slow_factor=0.1)
    assert playback.available is False
    assert playback.enabled is False
    with pytest.raises(ValueError, match="unavailable"):
        playback.set_enabled(True, now_s=0.0)


def test_ball_impact_zone_model_invariants_hold_across_playback_window(
    provider: tuple[ModuleType, ModuleType],
) -> None:
    """Off-center oblique strike: audit tolerances, COR bounds, and spin axis hold."""
    interval, impact = provider
    face_normal = np.array([math.cos(_LOFT_RAD), math.sin(_LOFT_RAD), 0.0])
    club = interval.ClubRigidBody(
        mass_kg=_CLUB_MASS_KG,
        inertia_body_kg_m2=np.diag([4.5e-4, 4.5e-4, 4.5e-4]),
        cg_to_contact_body_m=_TOE_OFFSET_M,
        cg_to_attachment_body_m=np.array([0.0, 0.90, 0.0]),
        face_normal_body=face_normal,
    )
    initial = interval.ImpactIntervalInitialState(
        club_position_m=np.zeros(3),
        club_orientation=np.eye(3),
        club_velocity_mps=np.array([_CLUB_SPEED_MPS, 0.0, 0.0]),
        club_angular_velocity_rad_s=np.zeros(3),
        ball_position_m=_TOE_OFFSET_M + impact.GOLF_BALL_RADIUS_M * face_normal,
        ball_velocity_mps=np.zeros(3),
        ball_angular_velocity_rad_s=np.zeros(3),
    )
    result = interval.solve_impact_interval(
        initial,
        club,
        _config(interval, impact, friction_coeff=0.4),
    )

    tolerances = ImpactAuditTolerances()
    verdict = audit_impact_interval(result, tolerances=tolerances)
    assert verdict.qualified is True
    assert abs(verdict.energy_residual_j) <= tolerances.energy_residual_j
    assert (
        abs(verdict.energy_residual_j - recompute_energy_residual(result.audit))
        <= tolerances.ledger_closure_j
    )
    assert (
        verdict.linear_momentum_residual_n_s <= tolerances.linear_momentum_residual_n_s
    )

    summary = export_impact_run_playback_summary(result, num_playback_frames=30)
    frames = summary["playback_frames"]
    assert len(frames) == 30

    # Every playback frame must remain finite and monotonic in time.
    times = [f["time_s"] for f in frames]
    assert times == sorted(times)
    for frame in frames:
        assert math.isfinite(frame["normal_force_n"])
        assert frame["normal_force_n"] >= 0.0
        assert math.isfinite(frame["compression_m"])
        assert frame["compression_m"] >= 0.0
        assert all(math.isfinite(v) for v in frame["ball_velocity_mps"])
        assert all(math.isfinite(v) for v in frame["ball_angular_velocity_rad_s"])

    # Effective normal COR along the lofted face normal stays strictly in (0, 1].
    v_rel_in = float(np.dot(frames[0]["club_velocity_mps"], face_normal))
    v_rel_out = float(
        np.dot(
            np.array(frames[-1]["ball_velocity_mps"])
            - np.array(frames[-1]["club_velocity_mps"]),
            face_normal,
        )
    )
    cor = v_rel_out / v_rel_in
    assert 0.0 < cor <= 1.0

    # Loft + friction produces significant spin at separation.
    omega_ball = np.array(frames[-1]["ball_angular_velocity_rad_s"])
    assert np.linalg.norm(omega_ball) > 10.0
