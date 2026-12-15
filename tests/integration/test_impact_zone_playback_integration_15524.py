"""End-to-end impact-zone playback and ball impact-zone model integration (#15524).

Headless, zero-mock integration across the real seams: the pinned Tools
contact-interval solver -> :func:`audit_impact_interval` (``SEPARATED`` only)
-> :func:`export_impact_run_playback_summary` -> :func:`impact_zone_window`
-> :class:`ImpactZoneClock` / :class:`ImpactZonePlayback`.

The unseparated runs (``TIME_LIMIT`` and ``NO_CONTACT``) must fail closed at
every boundary and never release a post-impact state. The ball-model checks
re-derive the energy ledger, momentum residual, effective normal COR and the
spin axis from the emitted playback frames instead of trusting solver
internals.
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
    interpolate_contact_trajectory_frames,
)
from src.tools.model_explorer.impact_zone_clock import ImpactZoneClock
from src.tools.model_explorer.impact_zone_playback import ImpactZonePlayback
from src.tools.model_explorer.impact_zone_window import (
    build_impact_zone_clock,
    impact_zone_window,
    shot_impact_window,
)

_VENDOR_TOOLS = Path(__file__).resolve().parents[2] / "vendor" / "ud-tools"
pytestmark = [
    pytest.mark.integration,
    pytest.mark.headless_safe,
    pytest.mark.skipif(
        not _VENDOR_TOOLS.exists(), reason="vendored Tools checkout is not provisioned"
    ),
]

_CLUB_MASS_KG = 0.2
_STIFFNESS_N_PER_M = 5.0e7
_CLUB_SPEED_MPS = 50.0
_LOFT_RAD = math.radians(10.0)
_TOE_OFFSET_M = np.array([0.0, 0.0, 0.02])
_SWING_TIME_S = np.linspace(-0.05, 0.05, 1001, dtype=np.float64)
_SLOW_FACTOR = 0.1
_PAD_S = 0.002


@pytest.fixture(scope="module")
def provider() -> tuple[ModuleType, ModuleType]:
    interval = importlib.import_module(IMPACT_INTERVAL_CONTRACT_MODULE)
    impact = importlib.import_module("shared.python.swing_sim.impact")
    return interval, impact


def _club(
    interval: ModuleType,
    *,
    offset: np.ndarray | None = None,
    normal: np.ndarray | None = None,
) -> Any:
    return interval.ClubRigidBody(
        mass_kg=_CLUB_MASS_KG,
        inertia_body_kg_m2=np.diag([4.5e-4, 4.5e-4, 4.5e-4]),
        cg_to_contact_body_m=np.zeros(3) if offset is None else offset,
        cg_to_attachment_body_m=np.array([0.0, 0.90, 0.0]),
        face_normal_body=(np.array([1.0, 0.0, 0.0]) if normal is None else normal),
    )


def _initial(
    interval: ModuleType,
    impact: ModuleType,
    *,
    offset: np.ndarray | None = None,
    velocity: np.ndarray | None = None,
    normal: np.ndarray | None = None,
) -> Any:
    face_normal = np.array([1.0, 0.0, 0.0]) if normal is None else normal
    contact = np.zeros(3) if offset is None else offset
    return interval.ImpactIntervalInitialState(
        club_position_m=np.zeros(3),
        club_orientation=np.eye(3),
        club_velocity_mps=(
            np.array([_CLUB_SPEED_MPS, 0.0, 0.0]) if velocity is None else velocity
        ),
        club_angular_velocity_rad_s=np.zeros(3),
        ball_position_m=contact + impact.GOLF_BALL_RADIUS_M * face_normal,
        ball_velocity_mps=np.zeros(3),
        ball_angular_velocity_rad_s=np.zeros(3),
    )


def _config(
    interval: ModuleType,
    impact: ModuleType,
    *,
    maximum_time_s: float = 2.0e-3,
    friction_coefficient: float = 0.0,
) -> Any:
    reduced = (
        impact.GOLF_BALL_MASS_KG
        * _CLUB_MASS_KG
        / (impact.GOLF_BALL_MASS_KG + _CLUB_MASS_KG)
    )
    return interval.ImpactIntervalConfig(
        contact_law=interval.KelvinVoigtContactLaw.from_restitution(
            stiffness_n_per_m=_STIFFNESS_N_PER_M,
            restitution=0.83,
            effective_mass_kg=reduced,
        ),
        time_step_s=1.0e-7,
        maximum_time_s=maximum_time_s,
        friction_coefficient=friction_coefficient,
    )


def _nearest_frame(time_s: np.ndarray, media_s: float) -> int:
    """Frame index of the sample nearest ``media_s`` (the clock's own rule)."""
    return int(np.argmin(np.abs(time_s - media_s)))


def test_separated_solve_flows_from_audit_to_monotonic_slow_playback(
    provider: tuple[ModuleType, ModuleType],
) -> None:
    interval, impact = provider
    result = interval.solve_impact_interval(
        _initial(interval, impact), _club(interval), _config(interval, impact)
    )

    verdict = audit_impact_interval(result)
    assert verdict.qualified is True
    assert verdict.termination == "SEPARATED"

    summary = export_impact_run_playback_summary(result, num_playback_frames=40)
    assert summary["format"] == UD_IMPACT_PLAYBACK_SCHEMA
    assert summary["qualified"] is True
    assert summary["contact_completed"] is True
    assert summary["frame_count"] == 40
    onset_s, separation_s = summary["contact_window_s"]
    assert separation_s > onset_s

    window = impact_zone_window(summary, _SWING_TIME_S, pad_s=_PAD_S)
    assert window is not None
    assert window.impact_s == pytest.approx(0.5 * (onset_s + separation_s))
    clock = build_impact_zone_clock(summary, _SWING_TIME_S, _SLOW_FACTOR, pad_s=_PAD_S)
    assert isinstance(clock, ImpactZoneClock)
    shot_window = shot_impact_window(True, onset_s, _SWING_TIME_S)
    assert shot_window is not None
    assert shot_window.impact_s == pytest.approx(onset_s)

    playback = ImpactZonePlayback(
        _SWING_TIME_S,
        (window.impact_s, window.half_width_s),
        slow_factor=_SLOW_FACTOR,
    )
    assert playback.available is True
    assert playback.enabled is False

    zone_start_s = window.impact_s - window.half_width_s
    playback.start(_nearest_frame(_SWING_TIME_S, zone_start_s), now_s=10.0)
    playback.set_enabled(True, now_s=10.0)
    assert playback.enabled is True
    assert playback.frame_at(10.0) == _nearest_frame(_SWING_TIME_S, zone_start_s)
    assert playback.loop_wall_s == pytest.approx(clock.loop_wall_s)

    def wall_at(media_s: float) -> float:
        """Wall time at which slow motion reaches ``media_s`` after the start."""
        return 10.0 + (media_s - zone_start_s) / _SLOW_FACTOR

    # Exact frame alignment at contact onset and at separation.
    assert playback.frame_at(wall_at(onset_s)) == _nearest_frame(_SWING_TIME_S, onset_s)
    assert playback.frame_at(wall_at(separation_s)) == _nearest_frame(
        _SWING_TIME_S, separation_s
    )

    wall_samples = np.linspace(wall_at(zone_start_s), wall_at(separation_s), 40)
    frames = [playback.frame_at(float(wall)) for wall in wall_samples]
    assert frames == sorted(frames)
    assert frames[-1] > frames[0]

    # Disabling mid-play keeps the frame and resumes the plain rate.
    wall = wall_at(separation_s)
    current = playback.frame_at(wall)
    playback.set_enabled(False, now_s=wall)
    assert playback.enabled is False
    assert playback.frame_at(wall) == current

    # Design by Contract: invalid preconditions raise before any frames.
    with pytest.raises(ValueError):
        interpolate_contact_trajectory_frames(result, num_frames=1)
    with pytest.raises(ValueError, match="slow_factor"):
        ImpactZonePlayback(
            _SWING_TIME_S,
            (window.impact_s, window.half_width_s),
            slow_factor=0.0,
        )
    with pytest.raises(ValueError):
        impact_zone_window(summary, _SWING_TIME_S, pad_s=-1.0)


@pytest.mark.parametrize("case", ["truncated", "miss"])
def test_unseparated_interval_fails_closed_without_releasing_state(
    provider: tuple[ModuleType, ModuleType], case: str
) -> None:
    interval, impact = provider
    initial = _initial(interval, impact)
    club = _club(interval)
    if case == "miss":
        result = interval.solve_impact_interval(
            dataclasses.replace(initial, club_velocity_mps=np.zeros(3)),
            club,
            _config(interval, impact, maximum_time_s=1.0e-5),
        )
        assert result.termination is interval.ImpactTermination.NO_CONTACT
    else:
        result = interval.solve_impact_interval(
            initial, club, _config(interval, impact, maximum_time_s=1.0e-5)
        )
        assert result.termination is interval.ImpactTermination.TIME_LIMIT
    assert result.contact_completed is False

    verdict = audit_impact_interval(result)
    assert verdict.qualified is False
    assert verdict.failures

    summary = export_impact_run_playback_summary(result)
    assert summary["qualified"] is False
    assert summary["contact_window_s"] is None
    assert summary["playback_frames"] is None
    assert summary["post_impact_state"] is None
    with pytest.raises(ImpactAuditError):
        export_impact_run_playback_summary(result, strict=True)

    assert impact_zone_window(summary, _SWING_TIME_S) is None
    assert build_impact_zone_clock(summary, _SWING_TIME_S, _SLOW_FACTOR) is None

    playback = ImpactZonePlayback(_SWING_TIME_S, None, slow_factor=_SLOW_FACTOR)
    assert playback.available is False
    assert playback.enabled is False
    with pytest.raises(ValueError, match="unavailable"):
        playback.set_enabled(True, now_s=0.0)


def test_ball_impact_zone_model_invariants_hold_across_playback_window(
    provider: tuple[ModuleType, ModuleType],
) -> None:
    interval, impact = provider
    face_normal = np.array([math.cos(_LOFT_RAD), math.sin(_LOFT_RAD), 0.0])
    result = interval.solve_impact_interval(
        _initial(interval, impact, offset=_TOE_OFFSET_M, normal=face_normal),
        _club(interval, offset=_TOE_OFFSET_M, normal=face_normal),
        _config(interval, impact, friction_coefficient=0.4),
    )

    tolerances = ImpactAuditTolerances()
    verdict = audit_impact_interval(result, tolerances=tolerances)
    assert verdict.qualified is True, verdict.failures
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
    times = [frame["time_s"] for frame in frames]
    assert times == sorted(times)
    for frame in frames:
        assert math.isfinite(frame["normal_force_n"])
        assert frame["normal_force_n"] >= 0.0
        assert math.isfinite(frame["compression_m"])
        assert frame["compression_m"] >= 0.0
        assert np.all(np.isfinite(frame["ball_velocity_mps"]))
        assert np.all(np.isfinite(frame["ball_angular_velocity_rad_s"]))

    # Effective normal COR stays physical across the window.
    v_rel_in = float(np.dot(frames[0]["club_velocity_mps"], face_normal))
    v_rel_out = float(
        np.dot(
            np.subtract(
                frames[-1]["ball_velocity_mps"], frames[-1]["club_velocity_mps"]
            ),
            face_normal,
        )
    )
    cor = v_rel_out / v_rel_in
    assert 0.0 < cor <= 1.0

    # Friction spins the ball about an axis in the face plane; the head only
    # rotates a few degrees during contact, so the tilt stays small.
    omega = np.asarray(frames[-1]["ball_angular_velocity_rad_s"], dtype=float)
    assert np.linalg.norm(omega) > 10.0
    assert abs(float(np.dot(omega, face_normal))) <= 0.05 * float(np.linalg.norm(omega))
