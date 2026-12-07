"""Tests for real-bundle GRF/force/torque arrow flicker elimination (#16054)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.shared.python.body_part_viz.axial_loads import AxialLoadFrame
from src.shared.python.force_overlay import contracts as fc
from src.shared.python.force_overlay import glyphs as fg
from src.shared.python.motion_matching.same_input import InputBundle
from src.tools.native_viewer_export import overlay_feed as of
from src.tools.native_viewer_export import overlay_interpolation as oi
from src.tools.native_viewer_export.core import (
    ClipPlan,
    ExportSettings,
    SwingInput,
    _resampled,
)
from src.tools.native_viewer_export.overlay import build_overlay_feed

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]
BUNDLE_PATH = (
    REPO_ROOT
    / "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)


def _interior_short_runs(
    flags: list[bool], min_len: int
) -> list[tuple[bool, int, int, int]]:
    """Return interior runs of ``flags`` whose length is strictly less than ``min_len``."""
    if not flags:
        return []
    runs: list[tuple[bool, int, int, int]] = []
    cur, start = flags[0], 0
    for i in range(1, len(flags)):
        if flags[i] != cur:
            runs.append((cur, start, i - 1, i - start))
            cur, start = flags[i], i
    runs.append((cur, start, len(flags) - 1, len(flags) - start))
    n = len(flags)
    return [r for r in runs if r[1] > 0 and r[2] < n - 1 and r[3] < min_len]


def _consecutive_dir_flips(dirs: list[np.ndarray | None]) -> list[int]:
    """Return frame indices where adjacent present frames reverse direction (dot < 0)."""
    flips: list[int] = []
    for i in range(1, len(dirs)):
        d0, d1 = dirs[i - 1], dirs[i]
        if d0 is not None and d1 is not None and float(np.dot(d0, d1)) < 0.0:
            flips.append(i)
    return flips


def _dir_flip_chatter(dirs: list[np.ndarray | None], min_dwell: int) -> list[int]:
    """Return flip indices that reverse back within ``min_dwell`` frames (chatter)."""
    flips = _consecutive_dir_flips(dirs)
    return [
        b for a, b in zip(flips[:-1], flips[1:], strict=True) if (b - a) < min_dwell
    ]


def test_real_bundle_arrows_and_arcs_have_no_rapid_presence_flicker() -> None:
    """Real driver_v2_bundle.npz frames must not flicker on/off in < min_dwell_frames."""
    pytest.importorskip("mujoco")
    if not BUNDLE_PATH.exists():
        pytest.skip(f"Missing real bundle fixture: {BUNDLE_PATH}")

    bundle = InputBundle.load(BUNDLE_PATH)
    swing = SwingInput(
        bundle,
        bundle.reference_q,
        "driver_v2",
        "driver",
        bundle.reference_engine,
        v=bundle.reference_v,
    )
    feed, _ = build_overlay_feed(
        swing, "mujoco", axial=True, grip=True, palm_thumb=True
    )
    settings = ExportSettings(fps=60, speeds=(0.25,))
    plan = ClipPlan(speed=0.25, suffix="025x", window=None)
    resampled, shown_feed = _resampled(swing, feed, settings, plan)
    assert shown_feed is not None

    n = len(resampled.sample_times_s)
    frames_gs = [shown_feed.glyphs_at(i) for i in range(n)]
    min_dwell = (
        shown_feed.flicker_config or oi.FlickerSuppressionConfig()
    ).min_dwell_frames

    arrow_labels = sorted({a.label for gs in frames_gs for a in gs.arrows})
    arc_labels = sorted({arc.label for gs in frames_gs for arc in gs.torque_arcs})
    assert arrow_labels, "Expected arrows on real bundle"
    assert arc_labels, "Expected torque arcs on real bundle"

    bad_arrows: dict[str, list[tuple[bool, int, int, int]]] = {}
    bad_chatter: dict[str, list[int]] = {}
    bad_grf_flips: dict[str, list[int]] = {}
    for lbl in arrow_labels:
        pres: list[bool] = []
        dirs: list[np.ndarray | None] = []
        for gs in frames_gs:
            match = next((a for a in gs.arrows if a.label == lbl), None)
            if match is None:
                pres.append(False)
                dirs.append(None)
            else:
                pres.append(True)
                vec = np.asarray(match.tip_m, float) - np.asarray(match.tail_m, float)
                norm = float(np.linalg.norm(vec))
                dirs.append(vec / norm if norm > 1e-12 else None)
        if short := _interior_short_runs(pres, min_dwell):
            bad_arrows[lbl] = short
        if chatter := _dir_flip_chatter(dirs, min_dwell):
            bad_chatter[lbl] = chatter
        if lbl.startswith(("contact:grf_", "gravity:")):
            if flips := _consecutive_dir_flips(dirs):
                bad_grf_flips[lbl] = flips

    bad_arcs: dict[str, list[tuple[bool, int, int, int]]] = {}
    for lbl in arc_labels:
        pres = [any(arc.label == lbl for arc in gs.torque_arcs) for gs in frames_gs]
        if short := _interior_short_runs(pres, min_dwell):
            bad_arcs[lbl] = short

    assert not bad_arrows, f"Rapid arrow presence flicker on real bundle: {bad_arrows}"
    assert not bad_arcs, f"Rapid torque-arc presence flicker on real bundle: {bad_arcs}"
    assert not bad_chatter, (
        f"Arrow direction-flip chatter on real bundle: {bad_chatter}"
    )
    assert not bad_grf_flips, (
        f"GRF/gravity arrow direction flips on real bundle: {bad_grf_flips}"
    )


def test_extra_arrows_and_torque_arcs_are_smoothed_and_hysteresis_stabilized() -> None:
    """Extra arrows/arcs in OverlayFeed.following must be smoothed and dwell-stabilized."""
    st = np.arange(0.0, 0.80, 0.02)
    tt = np.arange(0.02, 0.76, 0.25 / 60.0)
    near = [int(np.argmin(np.abs(st - t))) for t in tt]
    sw = SimpleNamespace(source_times_s=st.tolist(), sample_times_s=tt.tolist())
    style = replace(
        of.default_glyph_style(), magnitude_floor_n=20.0, magnitude_floor_nm=8.0
    )

    osc = (st >= 0.12) & (st <= 0.28)
    fz = 12.0 + 60.0 * (st / 0.78)
    fz[osc] = 20.0 + np.where(np.arange(osc.sum()) % 2 == 0, 3.0, -3.0)
    tz = 4.0 + 12.0 * (st / 0.78)
    tz[osc] = 8.0 + np.where(np.arange(osc.sum()) % 2 == 0, 1.5, -1.5)

    def _frame_at(idx: int) -> fc.ForceTorqueFrame:
        t = float(st[idx])
        return fc.ForceTorqueFrame(
            t, "mujoco", (), AxialLoadFrame(t, {"trunk": 400.0}, "ax")
        )

    def _extra_at(idx: int) -> tuple[fg.ArrowGlyph | fg.TorqueArcGlyph, ...]:
        f_mag = float(fz[idx])
        t_mag = float(tz[idx])
        length = f_mag * style.force_scale_m_per_n
        arrow = fg.ArrowGlyph(
            label="extra:grf_split",
            kind=fc.WrenchKind.CONTACT,
            tail_m=(0.0, 0.0, 0.0),
            tip_m=(0.0, 0.0, length),
            head_base_m=(0.0, 0.0, 0.8 * length),
            shaft_radius_m=style.shaft_radius_m,
            head_radius_m=style.shaft_radius_m * 2.0,
            rgba=(0.2, 0.8, 0.2, 1.0),
            magnitude=f_mag,
            units="N",
            clamped=False,
        )
        arc = fg.TorqueArcGlyph(
            label="extra:shaft_torque",
            kind=fc.WrenchKind.JOINT_ACTUATOR,
            center_m=(0.0, 0.0, 0.8),
            axis_unit=(0.0, 0.0, 1.0),
            radius_m=0.1,
            polyline_m=((0.1, 0.0, 0.8), (0.0, 0.1, 0.8), (-0.1, 0.0, 0.8)),
            head_tip_m=(-0.1, 0.0, 0.8),
            head_base_m=(-0.08, 0.02, 0.8),
            rgba=(0.9, 0.4, 0.1, 1.0),
            magnitude=t_mag,
            units="N*m",
            clamped=False,
        )
        return (arrow, arc)

    base = of.OverlayFeed(_frame_at, style=style, extra_arrows=_extra_at)
    sm = base.following(sw, near.__getitem__, smooth=True)
    n = len(tt)
    gs_list = [sm.glyphs_at(i) for i in range(n)]

    arrow_pres = [
        any(a.label == "extra:grf_split" for a in gs.arrows) for gs in gs_list
    ]
    arc_pres = [
        any(a.label == "extra:shaft_torque" for a in gs.torque_arcs) for gs in gs_list
    ]
    assert not _interior_short_runs(arrow_pres, 3), (
        f"Extra arrow flickered: {arrow_pres}"
    )
    assert not _interior_short_runs(arc_pres, 3), f"Extra arc flickered: {arc_pres}"

    # Verify late-half smooth interpolation (no 4-frame nearest-neighbor stalls)
    late_mags = [
        next(a.magnitude for a in gs.arrows if a.label == "extra:grf_split")
        for gs in gs_list[int(0.6 * n) :]
        if any(a.label == "extra:grf_split" for a in gs.arrows)
    ]
    stalls = sum(
        1
        for a, b in zip(late_mags[:-1], late_mags[1:], strict=True)
        if abs(a - b) < 1e-12
    )
    assert stalls == 0, f"Extra arrow still stalling in slow-motion: stalls={stalls}"


def _paired_magnitude_steps(
    frames_gs: list[fg.GlyphSet], label: str
) -> list[tuple[int, float]]:
    """``(frame, |Δmagnitude|)`` where ``label`` is drawn on both frames."""
    mags: list[float | None] = []
    for gs in frames_gs:
        match = next((a for a in gs.arrows if a.label == label), None)
        mags.append(None if match is None else float(match.magnitude))
    return [
        (i, abs(b - a))
        for i, (a, b) in enumerate(zip(mags[:-1], mags[1:], strict=True), start=1)
        if a is not None and b is not None
    ]


def _torque_direction_chatter(
    frames_gs: list[fg.GlyphSet], label: str, min_dwell: int
) -> list[int]:
    """Flip indices of ``label`` that reverse again inside ``min_dwell`` frames."""
    dirs: list[np.ndarray | None] = []
    for gs in frames_gs:
        match = next((arc for arc in gs.torque_arcs if arc.label == label), None)
        if match is None or float(match.magnitude) <= 0.0:
            dirs.append(None)
            continue
        dirs.append(np.asarray(match.axis_unit, dtype=float))
    return _dir_flip_chatter(dirs, min_dwell)


def test_default_export_driver_v2_arrows_do_not_strobe() -> None:
    """Default 60 fps export of driver_v2 must not strobe GRF length or torque.

    ``native_viewer_export`` draws these arrows with segment shading off.
    A 20 Hz cutoff still passes the bundle's ~8 Hz ground-reaction oscillation,
    so the net GRF arrow changes by hundreds of newtons in one frame and
    actuator torque arrows reverse and reverse back. A step larger than a
    quarter of body weight in one frame, or a torque reversal that reverses
    again inside ``min_dwell_frames``, is that strobe.
    """
    pytest.importorskip("mujoco")
    if not BUNDLE_PATH.exists():
        pytest.fail(f"Missing real bundle fixture: {BUNDLE_PATH}")

    bundle = InputBundle.load(BUNDLE_PATH)
    swing = SwingInput(
        bundle,
        bundle.reference_q,
        "driver_v2",
        "driver",
        bundle.reference_engine,
        v=bundle.reference_v,
    )
    feed, _ = build_overlay_feed(swing, "mujoco")
    settings = ExportSettings(fps=60, speeds=(1.0,))
    plan = ClipPlan(speed=1.0, suffix="1x", window=None)
    resampled, shown_feed = _resampled(swing, feed, settings, plan)
    assert shown_feed is not None
    weight_n = shown_feed.style.reference_force_n
    assert weight_n is not None and weight_n > 0.0
    # One quarter of body weight per 1/60 s still reads as a strike, not a strobe.
    limit_n = 0.25 * float(weight_n)
    frames_gs = [shown_feed.glyphs_at(i) for i in range(len(resampled.sample_times_s))]
    min_dwell = (
        shown_feed.flicker_config or oi.FlickerSuppressionConfig()
    ).min_dwell_frames

    grf_labels = sorted(
        lbl
        for lbl in {a.label for gs in frames_gs for a in gs.arrows}
        if lbl.startswith("contact:grf_")
    )
    assert grf_labels, "Expected GRF arrows on the default driver_v2 export"
    bad_steps: dict[str, tuple[int, float]] = {}
    for lbl in grf_labels:
        steps = _paired_magnitude_steps(frames_gs, lbl)
        assert steps, f"{lbl} was never drawn on two consecutive frames"
        worst = max(steps, key=lambda item: item[1])
        if worst[1] > limit_n:
            bad_steps[lbl] = worst
    assert not bad_steps, (
        f"GRF arrow magnitude strobes above {limit_n:.1f} N/frame: {bad_steps}"
    )

    arc_labels = sorted({arc.label for gs in frames_gs for arc in gs.torque_arcs})
    assert arc_labels, "Expected torque arcs on the default driver_v2 export"
    bad_chatter = {
        lbl: hits
        for lbl in arc_labels
        if (hits := _torque_direction_chatter(frames_gs, lbl, min_dwell))
    }
    assert not bad_chatter, (
        f"Torque arrow direction chatter within {min_dwell} frames: {bad_chatter}"
    )


def test_apply_hysteresis_ramp_updates_state_for_absent_glyphs() -> None:
    """Absent glyphs must update HysteresisState so they do not freeze active=True."""
    cfg = oi.FlickerSuppressionConfig(engage_n=22.0, release_n=16.0, min_dwell_frames=3)
    style = replace(of.default_glyph_style(), magnitude_floor_n=20.0)
    states: dict[str, oi.HysteresisState] = {}

    def _gs_with(mag: float | None) -> fg.GlyphSet:
        if mag is None:
            return fg.GlyphSet(0.0, (), (), ())
        arrow = fg.ArrowGlyph(
            label="contact:grf_left",
            kind=fc.WrenchKind.CONTACT,
            tail_m=(0.0, 0.0, 0.0),
            tip_m=(0.0, 0.0, 0.2),
            head_base_m=(0.0, 0.0, 0.16),
            shaft_radius_m=0.015,
            head_radius_m=0.03,
            rgba=(0.0, 1.0, 0.0, 1.0),
            magnitude=mag,
            units="N",
            clamped=False,
        )
        return fg.GlyphSet(0.0, (arrow,), (), ())

    # Engage and dwell for 3 frames
    for _ in range(3):
        oi.apply_hysteresis_ramp(_gs_with(30.0), cfg, style, states)
    assert states["f:contact:grf_left"].active is True

    # Glyph disappears (wrench absent) -> state must transition to active=False
    oi.apply_hysteresis_ramp(_gs_with(None), cfg, style, states)
    assert states["f:contact:grf_left"].active is False
