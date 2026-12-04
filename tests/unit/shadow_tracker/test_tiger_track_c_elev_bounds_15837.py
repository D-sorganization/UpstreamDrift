"""Track C shoulder-elevation bounds: the fitter must be able to reach the arms (#15837).

The live #15837 overlay measures its worst keyframe on the follow-through arms
(62.0 px mean at frame-1501500). The pinned capture's disclosed proxy recipe
puts shoulder elevation at -2.57 (top), -2.57 (early downswing) and -2.60/-2.90
(lead/trail, follow-through), but the shared fitter bounded cols 3/5 to
+/-2.2 -- the fit sat on the bound all through the late phases with a 0.37 rad
tracking error, and the render driver clipped to the same 2.2, so the model
arms were frozen at the same clipped elevation from top through finish.

Evidence that +/-2.2 was a heuristic cap, not a joint limit: the pinned model's
LSInputY/RSInputY hinges are ``limited="false"`` (sized/tiger_woods/model.xml),
and the live option matrix (lane og-tiger-15837-followthrough, 2026-12-02) shows
the keyframe residual plateau begins at 3.2 (QC mean 40.6 -> 35.6,
follow-through 62.0 -> 54.1, unseen late frames 50.4 -> 45.8) while the grip
gate stays at 8.95 mm; at 4.0 the coupled arms drift and grip closure
fails (15.7 mm > 15 mm), so the widened bound must not run past the plateau.
"""

from __future__ import annotations

import importlib
import inspect

import numpy as np
import pytest

from src.shared.python.shadow_tracker import tiger_trajectory_fitter as ttf

pytestmark = [pytest.mark.unit]

_PH = ("address", "top", "downswing", "impact", "finish")
ELEV_COLS = (3, 5)
#: The widened bound this change commits to; the plateau measured on the
#: pinned capture starts here and the grip gate fails well before 4.0.
ELEV_BOUND = 3.2


def _elev_obs(target: float) -> ttf.FitterObservationInput:
    n = len(_PH)
    a = np.zeros((n, 12))
    a[:, 3] = a[:, 5] = target
    a[:, 11] = 0.02
    return ttf.FitterObservationInput(
        "A_only",
        tuple(f"f-{i}" for i in range(n)),
        _PH,
        tuple(tuple(float(v) for v in row) for row in a),
    )


def test_elevation_bounds_reach_the_measured_late_phase_targets() -> None:
    """Cols 3/5 must admit the -2.57/-2.90 elevations the capture measures."""
    for col in ELEV_COLS:
        assert ttf._LB[col] <= -2.9, (
            f"col {col} floor {ttf._LB[col]} still clips the measured "
            "follow-through elevation"
        )
        assert ttf._UB[col] == -ttf._LB[col]


def test_fit_now_tracks_a_minus29_elevation_target() -> None:
    """Behaviour pin: a -2.9 rad coupled elevation is tracked, not bound-pinned."""
    res = ttf.fit_tiger_trajectory(_elev_obs(-2.9))
    q = np.asarray(res.fitted_angles)
    for col in ELEV_COLS:
        assert abs(q[2, col] - (-2.9)) < 0.15, (
            f"col {col} solved to {q[2, col]:.3f}: bound still clipping"
        )
    assert res.grip_gate_passed, "widened elevation broke two-hand grip closure"


def test_widened_bounds_do_not_move_the_grip_or_foot_gates() -> None:
    """The retarget changes reachability, not thresholds: gate values unchanged."""
    cfg = ttf.SlidingWindowFitterConfig()
    assert cfg.reprojection_gate == 0.08
    assert cfg.grip_tol_m == 0.015
    assert cfg.max_trail_heel_lift_m == 0.12
    assert cfg.foot_slip_tol_m == 0.02
    res = ttf.fit_tiger_trajectory(_elev_obs(-2.9), cfg)
    assert res.max_grip_separation_m <= cfg.grip_tol_m


def test_driver_elevation_clip_matches_the_fitter_reachability() -> None:
    """The render must not clip away elevation the fit was widened to produce.

    The pose-driver clip and the fitter bound form one contract: a driver clip
    below the bound silently re-freezes the late-phase arms (the #15837 defect).
    """
    try:
        import cv2  # noqa: F401

        import mujoco  # noqa: E402  # noqa: F401
    except (ImportError, OSError) as exc:
        pytest.skip(f"render deps unavailable: {exc}")
    mod = importlib.import_module("scripts.render_tiger_2000_comparison")
    clips = dict(mod._JOINTS)
    for jn in ("LSInputY", "RSInputY"):
        assert clips[jn] >= ELEV_BOUND, (
            f"driver clips {jn} at {clips[jn]} while the fit reaches {ELEV_BOUND}"
        )
    src = inspect.getsource(mod.build_targets)
    assert "atan2(arm[0] * fs, arm[1])" in src, (
        "the coupled elevation recipe is the measured one; changing it needs "
        "its own evidence, not this bounds retarget"
    )
