"""Least-cancellation hand loads on the strict Pinocchio split (#16057)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

from src.tools.native_viewer_export import ztcf_feed
from src.tools.native_viewer_export.core import BackendUnavailable
from src.tools.native_viewer_export.hand_min_cancellation import (
    least_cancellation_wrench_split,
    min_cancellation_arrows,
)
from src.shared.python.force_overlay.glyphs import ForceGlyphStyle
from src.shared.python.simulation_backends.hand_force_split import (
    HANDS,
    part_states,
)
from src.tools.native_viewer_export.overlay import OverlayOptions, build_overlay_feed

STYLE = ForceGlyphStyle(force_scale_m_per_n=0.001, max_length_m=5.0)
Q = np.array([0.1, 0.2])
V = np.array([0.3, -0.4])
TAU = np.array([1.0, 2.0])


class Planar:
    """A closed-loop provider with two uncoupled unit-mass-ish coordinates."""

    def mass_matrix(self, q):
        return np.diag([2.0, 4.0])

    def bias_forces(self, q, v):
        return np.array([0.1, -0.2])

    def closure_jacobian(self, q):
        return np.eye(2)

    def closure_drift(self, q, v):
        return np.zeros(2)


def _club_load(q, rates, accel, gravity):
    scale = 1.5 if gravity else 1.0
    force = scale * np.array([20.0, -40.0, 8.0])
    force[0] += 0.1 * float(np.asarray(accel, float)[0])
    return force, (
        np.array([1.0, -2.0, 0.5]) if gravity else np.array([0.4, -0.6, 0.2])
    )


def _sp():
    return ztcf_feed.SplitProvider(
        Planar(),
        lambda q: (np.eye(3), np.array([0.0, 0.06, 0.9])),
        _club_load,
        lambda q: np.array([0.02, 0.05, 0.95]),
        None,
        None,
        None,
    )


def test_hand_forces_and_couples_close_every_part_wrench() -> None:
    sp = _sp()
    split = least_cancellation_wrench_split(sp, Q, V, TAU)
    for part, rates, a, _lam, gravity in part_states(sp.provider, Q, V, TAU):
        force, moment = sp.club_load(Q, rates, a, gravity)
        mid = 0.5 * (np.array([0.02, 0.05, 0.95]) + np.array([0.0, 0.06, 0.9]))
        got_f = sum(split.part(h, part).force_n[0] for h in HANDS)
        got_m = sum(
            split.part(h, part).torque_nm[0]
            + np.cross(
                split.part(h, part).point_m[0] - mid, split.part(h, part).force_n[0]
            )
            for h in HANDS
        )
        assert np.allclose(got_f, force, atol=1e-8)
        assert np.allclose(got_m, moment - np.cross(mid, force), atol=1e-8)


def test_least_cancellation_cancels_no_more_than_the_squared_force_member() -> None:
    sp = _sp()
    tight = least_cancellation_wrench_split(sp, Q, V, TAU)
    wide = least_cancellation_wrench_split(sp, Q, V, TAU, objective="min_squared_force")

    def cancel(split):
        total = 0.0
        for part, rates, a, _lam, gravity in part_states(sp.provider, Q, V, TAU):
            hand = sum(
                float(np.linalg.norm(split.part(h, part).force_n[0])) for h in HANDS
            )
            net = float(np.linalg.norm(sp.club_load(Q, rates, a, gravity)[0]))
            total += hand - net
        return total

    assert cancel(tight) <= cancel(wide) + 1e-9


def test_min_cancellation_arrows_use_the_reallocated_split(monkeypatch) -> None:
    monkeypatch.setattr(ztcf_feed, "split_provider", lambda spec, order: _sp())
    swing = _swing(efforts=1.0)
    arrows = min_cancellation_arrows(swing, STYLE)
    glyphs = arrows(0)
    labels = {g.label for g in glyphs}
    assert any("ztcf" in label for label in labels)
    assert any("zvcf" in label or "total" in label for label in labels)


def _swing(efforts: float):
    bundle = SimpleNamespace(
        efforts=np.full((3, 2), efforts),
        spec_bytes=b'{"closure": {"kind": "weld"}}',
        dt_s=0.01,
        coordinate_order=("a", "b"),
        reference_q=np.zeros((3, 2)),
        reference_v=np.zeros((3, 2)),
    )
    return SimpleNamespace(bundle=bundle, q=np.zeros((3, 2)), v=None)


def test_a_kinematic_replay_is_refused() -> None:
    with pytest.raises(ValueError, match="kinetic match"):
        min_cancellation_arrows(_swing(0.0), STYLE)


def test_missing_pinocchio_fails_closed(monkeypatch) -> None:
    def boom(spec, order):
        raise ImportError("no module named 'pinocchio'")

    monkeypatch.setattr(ztcf_feed, "split_provider", boom)
    with pytest.raises(BackendUnavailable, match="pinocchio"):
        min_cancellation_arrows(_swing(1.0), STYLE)


def test_min_cancellation_requires_the_hand_force_flag() -> None:
    opts = OverlayOptions(hand_min_cancellation=True)
    with pytest.raises(ValueError, match="ztcf"):
        build_overlay_feed(_swing(1.0), "mujoco", options=opts)


def test_midhands_view_has_no_per_hand_reallocation(monkeypatch) -> None:
    monkeypatch.setattr(ztcf_feed, "split_provider", lambda spec, order: _sp())
    opts = OverlayOptions(
        ztcf_zvcf_hand_force=True, ztcf_hands="midhands", hand_min_cancellation=True
    )
    with pytest.raises(ValueError, match="midhands"):
        build_overlay_feed(_swing(1.0), "mujoco", options=opts)


EVIDENCE = (
    Path(__file__).resolve().parents[4]
    / "docs/development/full_body_models/evidence/ground_support"
)


@pytest.mark.requires_pinocchio
def test_the_real_driver_spec_allocates_without_fabrication() -> None:
    pin = pytest.importorskip("pinocchio")
    if type(pin).__module__ == "unittest.mock":
        pytest.skip("the unit conftest mocks pinocchio; real bindings required")
    import json

    spec = EVIDENCE / "full_body_spec_hipcal_scaled.json"
    order = tuple(json.loads(spec.read_bytes())["coordinate_order"])
    sp = ztcf_feed.split_provider(spec.read_bytes(), order)
    n = len(order)
    q, v, tau = np.zeros(n), np.zeros(n), np.full(n, 0.5)
    split = least_cancellation_wrench_split(sp, q, v, tau)
    for part, rates, a, _lam, gravity in part_states(sp.provider, q, v, tau):
        force = sum(split.part(h, part).force_n[0] for h in HANDS)
        assert np.allclose(force, sp.club_load(q, rates, a, gravity)[0], atol=1e-6)
