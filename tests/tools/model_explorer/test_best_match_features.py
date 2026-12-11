"""Qt-free best-match model features of the live Results Playback (#16382)."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.shared.python.physics.flexible_shaft import (
    compute_EI_profile,
    create_standard_shaft,
)
from src.tools.model_explorer import best_match_features as bmf

pytestmark = pytest.mark.unit


def test_settings_reject_non_physical_values() -> None:
    with pytest.raises(ValueError, match="max_deflection_ratio"):
        bmf.FeatureSettings(max_deflection_ratio=0.0)
    with pytest.raises(ValueError, match="smooth_s"):
        bmf.FeatureSettings(smooth_s=float("nan"))


def test_shaft_profile_is_the_cantilever_tip_load() -> None:
    """Zero at the clamped butt, growing to P L^3 / (3 EI) at the tip."""
    length, load = 1.1, 40.0
    profile = bmf.shaft_deflection_profile(length, load, stations=11)
    assert profile[0] == 0.0 and np.all(np.diff(profile) > 0.0)
    ei = float(np.mean(compute_EI_profile(create_standard_shaft(length=length))))
    assert profile[-1] == pytest.approx(load * length**3 / (3.0 * ei))
    with pytest.raises(ValueError, match="load"):
        bmf.shaft_deflection_profile(length, float("nan"))


def test_head_load_is_perpendicular_inertial_reaction() -> None:
    """A head accelerating sideways loads the tip opposite the acceleration."""
    t = np.linspace(0.0, 0.2, 201)
    head = np.zeros((t.size, 3))
    head[:, 0] = 0.5 * 50.0 * t**2  # 50 m/s^2 along +x
    axis = np.tile([0.0, 0.0, 1.0], (t.size, 1))  # the shaft is vertical
    loads = bmf.head_tip_loads(head, axis, t, head_mass_kg=0.2, smooth_s=0.0)
    assert loads[100, 0] == pytest.approx(-0.2 * 50.0, rel=1e-6)
    assert abs(loads[100, 2]) < 1e-9, "the axial (gravity) part is not bending"
    with pytest.raises(ValueError, match="head"):
        bmf.head_tip_loads(head[:, :2], axis, t, head_mass_kg=0.2)


def test_shaft_deflection_is_capped_at_the_linear_beam_range() -> None:
    """A load spike past small-deflection theory is capped and reported."""
    t = np.linspace(0.0, 0.04, 5)
    butt, tip = np.zeros((5, 3)), np.tile([0.0, 0.0, 1.0], (5, 1))
    head = tip.copy()
    head[2, 0] = 0.05  # one-frame jump: a huge sideways acceleration
    pose = SimpleNamespace(spec={"club": {"head_mass_kg": 0.2}}, time_s=t)
    settings = bmf.FeatureSettings(smooth_s=0.0, max_deflection_ratio=0.1)
    overlay = bmf.FlexibleShaftOverlay(
        bmf.ShaftTrack(butt, tip, head, 0), pose, settings
    )
    assert overlay.clamped[2] and "capped" in overlay.readout(2)
    assert overlay.tip_deflection_m.max() == pytest.approx(0.1)
    line = overlay.centreline(2)
    assert line.shape == (settings.shaft_stations, 3) and np.allclose(line[0], 0.0)


def test_shaft_track_puts_the_tip_at_the_head() -> None:
    eye = np.tile(np.eye(3), (2, 1, 1))
    shaft = SimpleNamespace(
        geom_id=7, pos_m=np.zeros((2, 3)), mat=eye, aabb=np.array([0, 0, 0, 0.01, 0.01, 0.5])
    )  # fmt: skip
    head = SimpleNamespace(pos_m=np.tile([0.0, 0.0, -0.55], (2, 1)))
    track = bmf.shaft_track({"v_vmesh_7_shaft": shaft, "v_vmesh_7_head": head})
    assert track is not None and track.shaft_geom_id == 7
    assert np.allclose(track.tip_m[0], [0, 0, -0.5]) and np.allclose(
        track.butt_m[0], [0, 0, 0.5]
    )
    assert bmf.shaft_track({"v_vmesh_7_shaft": shaft}) is None


@dataclass(frozen=True)
class _Glyphs:
    """The ``GlyphSet`` fields the filter touches."""

    arrows: tuple[Any, ...]
    torque_arcs: tuple[Any, ...] = ("arc",)
    ellipsoids: tuple[Any, ...] = ()
    wires: tuple[Any, ...] = ()
    panels: tuple[Any, ...] = ()


def test_grf_glyphs_keep_only_ground_contacts() -> None:
    arrow = SimpleNamespace
    glyphs = _Glyphs(
        arrows=(
            arrow(label="contact:grf_left", tail_m=(0.0, -0.2, 0.0)),
            arrow(label="contact:grf_net", tail_m=(0.1, 0.05, 0.0)),
            arrow(label="gravity:com", tail_m=(0.0, 0.0, 1.0)),
        )
    )
    kept = bmf.ground_contact_glyphs(glyphs)
    assert [a.label for a in kept.arrows] == ["contact:grf_left", "contact:grf_net"]
    assert kept.torque_arcs == ()
    assert bmf.net_cop(kept) == (0.1, 0.05, 0.0)
    assert bmf.net_cop(_Glyphs(arrows=())) is None


def test_advanced_graphics_switches_the_render_flags() -> None:
    mujoco = pytest.importorskip("mujoco")
    scene = mujoco.MjvScene(mujoco.MjModel.from_xml_string("<mujoco/>"), 10)
    for on in (False, True):
        bmf.apply_graphics(scene, on)
        flags = [scene.flags[getattr(mujoco.mjtRndFlag, n)] for n in bmf.GRAPHICS_FLAGS]
        assert all(bool(f) == on for f in flags)


def test_impact_text_reads_the_exporters_verdict() -> None:
    hit = SimpleNamespace(contact=True, impact_time_s=0.81, club_speed_mph=104.2, ball_speed_mph=151.0)  # fmt: skip
    assert all(s in bmf.impact_text(hit) for s in ("contact at 0.810 s", "104", "151"))
    miss = SimpleNamespace(**{**vars(hit), "contact": False})
    text = bmf.impact_text(miss)
    assert "closest approach at 0.810 s" in text and "ball" not in text
    none = SimpleNamespace(**{**vars(miss), "impact_time_s": None})
    assert bmf.impact_text(none) == "Impact: no contact in this run"


def test_head_loads_reject_non_increasing_time_and_zero_axis() -> None:
    t = np.linspace(0.0, 0.2, 21)
    head = np.zeros((t.size, 3))
    axis = np.tile([0.0, 0.0, 1.0], (t.size, 1))
    bad_t = t.copy()
    bad_t[5] = bad_t[4]
    with pytest.raises(ValueError, match="strictly increasing"):
        bmf.head_tip_loads(head, axis, bad_t, head_mass_kg=0.2)
    zero_axis = axis.copy()
    zero_axis[3] = 0.0
    with pytest.raises(ValueError, match="non-zero"):
        bmf.head_tip_loads(head, zero_axis, t, head_mass_kg=0.2)


def _overlay(build: Any) -> bmf.GroundReactionOverlay:
    overlay = bmf.GroundReactionOverlay(SimpleNamespace(), bmf.FeatureSettings())
    overlay._build = build  # type: ignore[method-assign]
    return overlay


def test_grf_build_failure_is_reported_not_raised() -> None:
    def boom() -> Any:
        raise RuntimeError("no contacts")

    overlay = _overlay(boom)
    overlay.request().exception(timeout=10)
    assert overlay.glyphs(0) is None
    assert "RuntimeError: no contacts" in (overlay.failure or "")
    assert "unavailable" in overlay.readout(0)
    overlay.close()


def test_grf_overlay_request_after_close_does_not_raise() -> None:
    overlay = _overlay(lambda: None)
    overlay.close()
    future = overlay.request()
    assert future.cancelled()
    assert overlay.glyphs(0) is None
    assert "unavailable" in overlay.readout(0)
