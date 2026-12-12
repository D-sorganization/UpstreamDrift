"""Tracker settings plumbing for the computed-torque controller (#15685 K2)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.unit


def test_tracker_gains_defaults_and_build_tracking_controller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TrackerGains preserves pipeline BALANCE default and feeds kkt controller."""
    from src.shared.python.motion_matching import full_body_forward_dynamics as fs
    from src.shared.python.motion_matching.pipeline import dynamics
    from src.shared.python.motion_matching.pipeline.constants import (
        BALANCE,
        OMEGA_RAD_S,
    )

    default_gains = dynamics.TrackerGains.from_mapping(None)
    assert default_gains.omega_rad_s == OMEGA_RAD_S
    assert default_gains.zeta == 1.0
    assert default_gains.balance == BALANCE
    assert default_gains.root_regulation is None

    disabled_balance = dynamics.TrackerGains.from_mapping({"balance": None})
    assert disabled_balance.balance is None

    captured: dict[str, object] = {}

    def fake_freqs(sim, *, upper_body: float, lower_limb: float) -> np.ndarray:
        captured["upper_body"] = upper_body
        captured["lower_limb"] = lower_limb
        return np.array([upper_body, lower_limb])

    def fake_controller(sim, times, q_track, **kwargs: object) -> str:
        captured.update(kwargs)
        return "controller"

    monkeypatch.setattr(fs, "joint_natural_frequencies", fake_freqs)
    monkeypatch.setattr(fs, "tracking_controller", fake_controller)

    custom = dynamics.TrackerGains.from_mapping(
        {
            "upper_body_omega_rad_s": 42.0,
            "lower_limb_omega_rad_s": 18.0,
            "zeta": 0.9,
            "balance": [50.0, 10.0],
            "root_regulation": [80.0, 12.0],
        }
    )
    out = dynamics.build_tracking_controller(
        SimpleNamespace(),
        np.array([0.0, 0.01]),
        np.zeros((2, 9)),
        gains=custom,
    )
    assert out == "controller"
    assert captured["upper_body"] == 42.0
    assert captured["lower_limb"] == 18.0
    assert captured["zeta"] == 0.9
    assert captured["balance"] == (50.0, 10.0)
    assert captured["root_regulation"] == (80.0, 12.0)


def test_generate_tracked_bundle_forwards_tracker_gains_and_keeps_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TrackingOptions threads tracker_gains while keeping reference APIs <= 8 params."""
    import inspect

    from src.shared.python.motion_matching.pipeline import dynamics
    from src.shared.python.motion_matching.same_input import reference
    from src.shared.python.motion_matching.same_input.integrator import Rollout

    for fn in (
        dynamics.build_tracking_controller,
        reference.closed_loop,
        reference.generate_reference_bundle,
        reference.generate_tracked_bundle,
    ):
        assert len(inspect.signature(fn).parameters) <= 8

    captured: dict[str, object] = {}
    rollout = Rollout(
        time_s=np.arange(3) * 0.001,
        q=np.zeros((3, 1)),
        v=np.zeros((3, 1)),
        efforts=np.zeros((2, 1)),
        pose_drift=np.zeros(3),
    )

    def fake_rollout(
        engine: str,
        spec_bytes: bytes,
        track_time_s: np.ndarray,
        q_track: np.ndarray,
        options: reference.TrackingOptions,
    ) -> Rollout:
        captured["engine"] = engine
        captured["options"] = options
        return rollout

    monkeypatch.setattr(reference, "_closed_loop_rollout", fake_rollout)
    gains = {"upper_body_omega_rad_s": 35.0, "lower_limb_omega_rad_s": 15.0}
    bundle = reference.generate_tracked_bundle(
        b'{"coordinate_order": ["joint"]}',
        np.arange(3) * 0.001,
        np.zeros((3, 1)),
        options=reference.TrackingOptions(tracker_gains=gains),
    )
    assert captured["engine"] == "mujoco"
    seen_options = captured["options"]
    assert isinstance(seen_options, reference.TrackingOptions)
    assert seen_options.tracker_gains == gains
    assert bundle.provenance["tracker_gains"] == gains
