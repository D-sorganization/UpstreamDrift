"""Unit tests for strict Pinocchio ZTCF/ZVCF + min_cancellation 3D feed (#16057)."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.shared.python.force_overlay.contracts import ForceTorqueFrame, WrenchKind
from src.shared.python.force_overlay.glyphs import (
    ArrowGlyph,
    ForceGlyphStyle,
    TorqueArcGlyph,
)
from src.shared.python.hand_load_nullspace.solver import HandLoadProblem, solve
from src.tools.native_viewer_export import cli, overlay
from src.tools.native_viewer_export.nullspace_ztcf_3d_feed import (
    build_nullspace_ztcf_3d_overlay_feed,
    nullspace_ztcf_glyphs,
    require_pinocchio_rnea,
    solve_least_cancellation_hand_loads,
)
from src.tools.native_viewer_export.overlay_feed import OverlayFeed
from src.tools.native_viewer_export.ztcf_feed import SplitProvider

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
STYLE = ForceGlyphStyle(force_scale_m_per_n=0.002, max_length_m=5.0)


def _install_fake_pinocchio(
    monkeypatch: pytest.MonkeyPatch, *, with_rnea: bool
) -> None:
    """Install a synthetic pinocchio module in sys.modules for fail-closed tests."""
    mod = ModuleType("pinocchio")
    if with_rnea:
        mod.rnea = lambda m, d, q, v, a: np.zeros_like(q)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pinocchio", mod)


def _fake_split_provider() -> SplitProvider:
    """Build a deterministic SplitProvider fake implementing the strict protocol."""
    provider = SimpleNamespace(
        mass_matrix=lambda q: np.eye(q.size),
        bias_forces=lambda q, v: np.array([0.0, 10.0, 0.0]),
        closure_jacobian=lambda q: np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        closure_drift=lambda q, v: np.zeros(2),
    )
    return SplitProvider(
        provider=provider,
        frame_at=lambda q: (np.eye(3), np.array([0.0, 0.0, 1.0]) + 0.01 * q[0]),
        club_load=lambda q, v, a, g: (
            (np.array([60.0, 10.0, -40.0]), np.array([4.0, 18.0, 3.0]))
            if g
            else (np.array([120.0, -15.0, 80.0]), np.array([-2.0, 24.0, 5.0]))
        ),
        lead_point=lambda q: np.array([0.0, 0.0, 1.25]) + 0.01 * q[0],
        ground_points=lambda _q: (("left_foot", np.zeros(3)),),
    )


def _fake_swing() -> SimpleNamespace:
    """Build a minimal dynamics swing bundle for OverlayFeed tests."""
    bundle = SimpleNamespace(
        dt_s=0.01,
        efforts=np.array([[10.0, 20.0, 5.0], [15.0, 25.0, 8.0]]),
        reference_v=np.zeros((2, 3)),
        spec_bytes=json.dumps({"closure": {"kind": "weld"}}).encode("utf-8"),
        coordinate_order=("j0", "j1", "j2"),
    )
    return SimpleNamespace(
        bundle=bundle,
        q=np.array([[0.1, 0.2, 0.3], [0.2, 0.3, 0.4]]),
        v=np.array([[1.0, 0.5, 0.2], [1.2, 0.6, 0.3]]),
    )


def test_require_pinocchio_rnea_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse to run when pinocchio is missing or lacks callable rnea."""
    monkeypatch.setitem(sys.modules, "pinocchio", None)
    with pytest.raises((ImportError, RuntimeError), match="pinocchio"):
        require_pinocchio_rnea()
    _install_fake_pinocchio(monkeypatch, with_rnea=False)
    with pytest.raises(RuntimeError, match="rnea"):
        require_pinocchio_rnea()
    with pytest.raises(RuntimeError, match="rnea"):
        build_nullspace_ztcf_3d_overlay_feed(
            _fake_swing(), STYLE, provider=_fake_split_provider()
        )


def test_solve_least_cancellation_conserves_wrench_and_reduces_cancellation() -> None:
    """min_cancellation conserves F_net and never exceeds min_squared_force cancellation."""
    p_l, p_r = (0.0, 0.0, 1.25), (0.0, 0.0, 1.00)
    f_ztcf, m_ztcf = (30.0, 12.0, -25.0), (2.0, 14.0, 1.5)
    f_zvcf, m_zvcf = (90.0, -18.0, 85.0), (-3.0, 22.0, 4.0)
    loads = solve_least_cancellation_hand_loads(
        p_l, p_r, (f_ztcf, m_ztcf), (f_zvcf, m_zvcf)
    )
    f_tot = tuple(a + b for a, b in zip(f_ztcf, f_zvcf, strict=True))
    for sol, f_exp in (
        (loads.ztcf, f_ztcf),
        (loads.zvcf, f_zvcf),
        (loads.total, f_tot),
    ):
        assert sol.objective == "min_cancellation"
        assert sol.f_l_n is not None and sol.f_r_n is not None
        np.testing.assert_allclose(np.add(sol.f_l_n, sol.f_r_n), f_exp, atol=1e-8)
    sq_sol = solve(
        HandLoadProblem(p_l, p_r, f_zvcf, m_zvcf, objective="min_squared_force")
    )
    assert loads.zvcf.opposing_force_cancellation is not None
    assert sq_sol.opposing_force_cancellation is not None
    assert (
        loads.zvcf.opposing_force_cancellation
        <= sq_sol.opposing_force_cancellation + 1e-8
    )


def test_build_nullspace_ztcf_3d_overlay_feed_produces_3d_glyphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OverlayFeed emits tip-to-tail ArrowGlyphs and TorqueArcGlyphs for 3D MuJoCo."""
    _install_fake_pinocchio(monkeypatch, with_rnea=True)
    feed = build_nullspace_ztcf_3d_overlay_feed(
        _fake_swing(), STYLE, provider=_fake_split_provider()
    )
    assert isinstance(feed, OverlayFeed)
    gs = feed.glyphs_at(0)
    assert gs.arrows and all(
        isinstance(a, ArrowGlyph) and a.kind == WrenchKind.GRIP for a in gs.arrows
    )
    labels = {a.label for a in gs.arrows}
    assert any("Lead" in lbl and "ztcf:drift" in lbl for lbl in labels)
    assert any("Trail" in lbl and "zvcf:control" in lbl for lbl in labels)
    assert gs.torque_arcs and all(isinstance(t, TorqueArcGlyph) for t in gs.torque_arcs)
    assert "min_cancellation" in feed.legend_for(gs)


def test_build_overlay_feed_refuses_kinematic_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero-effort kinematic bundles must be refused even when Pinocchio is present."""
    _install_fake_pinocchio(monkeypatch, with_rnea=True)
    swing = _fake_swing()
    swing.bundle.efforts = np.zeros_like(swing.bundle.efforts)
    with pytest.raises(ValueError, match="kinetic match"):
        build_nullspace_ztcf_3d_overlay_feed(
            swing, STYLE, provider=_fake_split_provider()
        )


def test_nullspace_ztcf_glyphs_gain_scales_arrows_and_fails_closed() -> None:
    """gain=2.0 scales arrow lengths 2x while max_length_m still fails closed."""
    loads = solve_least_cancellation_hand_loads(
        (0.0, 0.0, 1.25),
        (0.0, 0.0, 1.00),
        ((30.0, 12.0, -25.0), (2.0, 14.0, 1.5)),
        ((90.0, -18.0, 85.0), (-3.0, 22.0, 4.0)),
    )

    def _arrows(g: float) -> list[ArrowGlyph]:
        return [
            a
            for a in nullspace_ztcf_glyphs(loads, STYLE, gain=g, show_torque_arcs=False)
            if isinstance(a, ArrowGlyph)
        ]

    g1, g2 = _arrows(1.0), _arrows(2.0)
    assert len(g1) == len(g2) > 0
    for a1, a2 in zip(g1, g2, strict=True):
        l1 = float(np.linalg.norm(np.subtract(a1.tip_m, a1.tail_m)))
        l2 = float(np.linalg.norm(np.subtract(a2.tip_m, a2.tail_m)))
        assert l2 == pytest.approx(2.0 * l1, rel=1e-6)
    with pytest.raises(ValueError, match="max_length_m"):
        nullspace_ztcf_glyphs(
            loads, replace(STYLE, max_length_m=0.05), gain=2.0, show_torque_arcs=False
        )


def test_overlay_and_cli_wire_nullspace_ztcf(monkeypatch: pytest.MonkeyPatch) -> None:
    """--nullspace-ztcf parses in cli.py and routes through overlay._with_ztcf_zvcf."""
    _install_fake_pinocchio(monkeypatch, with_rnea=True)
    monkeypatch.setattr(
        "src.tools.native_viewer_export.nullspace_ztcf_3d_feed.split_provider",
        lambda *_a: _fake_split_provider(),
    )
    args = cli.build_parser().parse_args(
        ["--bundle", "b.npz", "--out", "out", "--swing", "s", "--nullspace-ztcf"]
    )
    assert args.nullspace_ztcf is True
    base = OverlayFeed(
        frame_at=lambda i: ForceTorqueFrame(float(i) * 0.01, "mujoco", ()), style=STYLE
    )
    swing: Any = _fake_swing()
    routed = overlay._with_ztcf_zvcf(
        base, swing, STYLE, overlay.OverlayOptions(nullspace_ztcf=True)
    )
    assert "min_cancellation" in routed.extra_legend
    gs = routed.glyphs_at(0)
    assert gs.arrows and gs.torque_arcs
