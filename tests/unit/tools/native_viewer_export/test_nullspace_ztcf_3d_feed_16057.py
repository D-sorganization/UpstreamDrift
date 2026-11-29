"""Unit tests for strict Pinocchio ZTCF/ZVCF + min_cancellation 3D feed (#16057)."""

from __future__ import annotations

import builtins
import json
import sys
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
from src.tools.native_viewer_export.nullspace_ztcf_3d_feed import (
    build_nullspace_ztcf_3d_overlay_feed,
    require_pinocchio_rnea,
    solve_least_cancellation_hand_loads,
)
from src.tools.native_viewer_export.overlay_feed import OverlayFeed
from src.tools.native_viewer_export.ztcf_feed import SplitProvider

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
STYLE = ForceGlyphStyle(
    force_scale_m_per_n=0.002,
    torque_scale_m_per_nm=0.005,
    max_length_m=5.0,
    max_torque_length_m=2.0,
    magnitude_floor_n=1.0,
    magnitude_floor_nm=0.5,
)


def _install_fake_pinocchio(
    monkeypatch: pytest.MonkeyPatch, *, with_rnea: bool
) -> None:
    """Install a synthetic pinocchio module in sys.modules for fail-closed tests."""
    mod = ModuleType("pinocchio")
    if with_rnea:
        mod.rnea = lambda model, data, q, v, a: np.zeros_like(q)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pinocchio", mod)


def _fake_split_provider() -> SplitProvider:
    """Build a deterministic SplitProvider fake implementing the strict protocol."""
    provider = SimpleNamespace(
        mass_matrix=lambda q: np.eye(q.size),
        bias_forces=lambda q, v: np.array([0.0, 10.0, 0.0]),
        closure_jacobian=lambda q: np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        closure_drift=lambda q, v: np.zeros(2),
    )

    def _club_load(
        q: np.ndarray, v: np.ndarray, a: np.ndarray, gravity: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        if gravity:
            return np.array([60.0, 10.0, -40.0]), np.array([4.0, 18.0, 3.0])
        return np.array([120.0, -15.0, 80.0]), np.array([-2.0, 24.0, 5.0])

    return SplitProvider(
        provider=provider,
        frame_at=lambda q: (np.eye(3), np.array([0.0, 0.0, 1.0]) + 0.01 * q[0]),
        club_load=_club_load,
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


def test_require_pinocchio_rnea_fails_closed_when_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Refuse to run when pinocchio cannot be imported."""
    monkeypatch.delitem(sys.modules, "pinocchio", raising=False)
    real_import = builtins.__import__

    def _block_pinocchio(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "pinocchio":
            raise ImportError("No module named 'pinocchio'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_pinocchio)
    with pytest.raises((ImportError, RuntimeError), match="pinocchio"):
        require_pinocchio_rnea()


def test_require_pinocchio_rnea_fails_closed_without_rnea(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Refuse to run when pinocchio module lacks callable rnea."""
    _install_fake_pinocchio(monkeypatch, with_rnea=False)
    with pytest.raises(RuntimeError, match="rnea"):
        require_pinocchio_rnea()


def test_build_overlay_feed_fails_closed_without_pinocchio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """build_nullspace_ztcf_3d_overlay_feed must refuse without Pinocchio rnea."""
    _install_fake_pinocchio(monkeypatch, with_rnea=False)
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
    assert loads.ztcf.objective == "min_cancellation"
    assert loads.zvcf.objective == "min_cancellation"
    assert loads.total.objective == "min_cancellation"
    assert loads.ztcf.f_l_n is not None and loads.ztcf.f_r_n is not None
    assert loads.zvcf.f_l_n is not None and loads.zvcf.f_r_n is not None
    assert loads.total.f_l_n is not None and loads.total.f_r_n is not None

    np.testing.assert_allclose(
        np.add(loads.ztcf.f_l_n, loads.ztcf.f_r_n), f_ztcf, atol=1e-8
    )
    np.testing.assert_allclose(
        np.add(loads.zvcf.f_l_n, loads.zvcf.f_r_n), f_zvcf, atol=1e-8
    )
    f_tot = tuple(a + b for a, b in zip(f_ztcf, f_zvcf, strict=True))
    np.testing.assert_allclose(
        np.add(loads.total.f_l_n, loads.total.f_r_n), f_tot, atol=1e-8
    )

    sq_sol = solve(
        HandLoadProblem(
            p_l=p_l,
            p_r=p_r,
            force_n=f_zvcf,
            moment_nm=m_zvcf,
            objective="min_squared_force",
            load_kind="zvcf",
        )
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
        _fake_swing(),
        STYLE,
        base_frame_at=lambda i: ForceTorqueFrame(float(i) * 0.01, "mujoco", ()),
        provider=_fake_split_provider(),
    )
    assert isinstance(feed, OverlayFeed)
    glyph_set = feed.glyphs_at(0)

    assert len(glyph_set.arrows) > 0
    assert all(
        isinstance(a, ArrowGlyph) and a.kind == WrenchKind.GRIP
        for a in glyph_set.arrows
    )
    labels = {a.label for a in glyph_set.arrows}
    assert any("Lead" in lbl and "ztcf:drift" in lbl for lbl in labels)
    assert any("Trail" in lbl and "zvcf:control" in lbl for lbl in labels)
    assert len(glyph_set.torque_arcs) > 0
    assert all(isinstance(t, TorqueArcGlyph) for t in glyph_set.torque_arcs)
    assert "min_cancellation" in feed.legend_for(glyph_set)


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
