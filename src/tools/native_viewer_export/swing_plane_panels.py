"""FSP quad, ISP discs and MacKenzie arrows in the native 3D MuJoCo scene (#16057).

No new physics lives here: Kwon's FSP comes from
``biomechanics.swing_planes_quiver.fit_kwon_fsp_plane``, the instantaneous
planes from ``spatial_algebra.reference_frames.compute_isp_sequence`` and the
force decomposition from ``biomechanics.isp_force_metrics.decompose_mackenzie_force``.
The clubhead path is the same face-centre forward kinematics the impact
detector uses, and the point velocities are MuJoCo's exact body point
Jacobians applied to ``(q, v)`` — never finite differences. A frame whose
plane is degenerate contributes no glyph, and the MacKenzie force is the
provider's own grip resultant: an unavailable frame draws nothing, it is
never estimated.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from src.shared.python.biomechanics.isp_force_metrics import decompose_mackenzie_force
from src.shared.python.biomechanics.swing_planes_quiver import (
    SwingPlaneResult,
    fit_kwon_fsp_plane,
)
from src.shared.python.force_overlay.contracts import WrenchKind
from src.shared.python.force_overlay.glyphs import (
    ArrowGlyph,
    EllipsoidGlyph,
    ForceGlyphStyle,
    PanelGlyph,
)
from src.shared.python.spatial_algebra.reference_frames import (
    InstantaneousSwingPlaneState,
    compute_isp_sequence,
)
from src.shared.python.visualization.fsp_renderer import FspRenderConfig

__all__ = ["fsp_panel", "isp_discs", "mackenzie_arrows", "swing_plane_glyphs"]

#: the scene renderer's default panel thickness; the quad reads as a plane
DISC_THICKNESS_M = 0.003
DISC_RADIUS_M = 0.16
DISC_RGB = (0.95, 0.60, 0.12)
_ZERO_N = 1e-9
#: the shared (shaft, tangent, normal) arrow colours of the MacKenzie triad
AXIS_RGB: dict[str, tuple[float, float, float]] = {
    "shaft": (0.9, 0.2, 0.2),
    "tangent": (0.2, 0.8, 0.3),
    "normal": (0.2, 0.5, 0.9),
    "net": (1.0, 0.8, 0.2),
}
_Vec3 = tuple[float, float, float]


def _t3(v: Any) -> _Vec3:
    a = np.asarray(v, dtype=float)
    return (float(a[0]), float(a[1]), float(a[2]))


def _rows(m: Any) -> tuple[tuple[float, float, float], ...]:
    return tuple((float(r[0]), float(r[1]), float(r[2])) for r in np.asarray(m, float))


def _rgb255(rgba: Any) -> tuple[int, int, int]:
    r, g, b = (round(255 * float(c)) for c in tuple(rgba)[:3])
    return (r, g, b)


def fsp_panel(
    clubhead_positions_m: Any,
    *,
    mean_deviation_m: float | None = None,
    config: FspRenderConfig | None = None,
    fit: SwingPlaneResult | None = None,
) -> PanelGlyph:
    """The Kwon FSP quad fitted to the clubhead path (``ValueError`` if degenerate).

    Half side = the largest distance of the arc to the fit's centroid; the
    default colour rule takes the mean signed deviation of the later half of
    the arc (a centroid fit always averages zero over the whole arc). ``fit``
    is the caller's plane fit when both the panel and its metrics are wanted.
    """
    pts = np.asarray(clubhead_positions_m, dtype=float)
    fit = fit_kwon_fsp_plane(pts) if fit is None else fit
    look = config or FspRenderConfig()
    centre = np.asarray(fit.origin_m, dtype=float)
    dev = (pts - centre) @ np.asarray(fit.normal, dtype=float)
    if mean_deviation_m is None:
        mean_deviation_m = float(np.mean(dev[len(dev) // 2 :]))
    if abs(mean_deviation_m) <= look.on_plane_threshold:
        rgb = look.on_plane_color
    else:
        rgb = look.steep_color if mean_deviation_m > 0.0 else look.shallow_color
    radius = float(np.max(np.linalg.norm(pts - centre, axis=1)))
    axes = np.column_stack(
        [np.asarray(fit.in_plane_x), np.asarray(fit.in_plane_y), np.asarray(fit.normal)]
    )
    return PanelGlyph(
        _t3(centre),
        _rows(axes),
        (radius, radius),
        (float(rgb[0]), float(rgb[1]), float(rgb[2]), float(look.alpha)),
        "plane:kwon_fsp",
    )


def isp_discs(
    states: Sequence[InstantaneousSwingPlaneState],
    *,
    radius_m: float = DISC_RADIUS_M,
    thickness_m: float = DISC_THICKNESS_M,
    trail: int = 4,
    stride: int = 4,
    alpha: float = 0.45,
    fade: float = 0.5,
) -> list[tuple[EllipsoidGlyph, ...]]:
    """Flat ISP discs with a fading history per state; nothing on degenerate states.

    The current state's disc is opaque ``alpha``; earlier valid states at
    ``stride`` steps back fade by ``fade`` per step, showing how the
    instantaneous plane evolved through the swing (#16057).
    """

    def disc(state: InstantaneousSwingPlaneState, a: float) -> EllipsoidGlyph:
        axes = np.column_stack(
            [state.shaft_axis_s, state.sweep_tangent_t, state.normal_n]
        )
        return EllipsoidGlyph(
            _t3(state.hub_position_m),
            _rows(axes),
            (radius_m, radius_m, thickness_m / 2.0),
            (*DISC_RGB, a),
            "plane:isp",
        )

    out: list[tuple[EllipsoidGlyph, ...]] = []
    for i, st in enumerate(states):
        if not st.valid:
            out.append(())
            continue
        glyphs = [disc(st, alpha)]
        for rank, j in enumerate(
            range(i - stride, i - stride * (trail + 1), -stride), start=1
        ):
            if j < 0:
                break
            if states[j].valid:
                glyphs.append(disc(states[j], alpha * fade**rank))
        out.append(tuple(glyphs))
    return out


def mackenzie_arrows(
    hub_m: Any,
    shaft_s: Any,
    tangent_t: Any,
    normal_n: Any,
    net_force_n: Any,
    style: ForceGlyphStyle,
    *,
    gain: float = 1.0,
) -> tuple[ArrowGlyph, ...]:
    """The net hand-on-club force at the clubhead and its (s, t, n) components.

    Lengths are ``style.force_scale_for(EXTERNAL) * gain`` metres per newton
    with the style's ceiling as the only clamp, so the three component arrows
    still sum to the net arrow when nothing is clamped. A zero component or an
    invalid decomposition draws no arrow (``ValueError`` for a non-unit triad).
    """
    dec = decompose_mackenzie_force(net_force_n, shaft_s, tangent_t, normal_n)
    if not dec.valid:
        return ()
    tail = np.asarray(hub_m, dtype=float)
    scale = style.force_scale_for(WrenchKind.EXTERNAL) * float(gain)
    vectors = (
        ("net", np.asarray(net_force_n, dtype=float)),
        ("shaft", dec.f_shaft_n * np.asarray(shaft_s, dtype=float)),
        ("tangent", dec.f_tangent_n * np.asarray(tangent_t, dtype=float)),
        ("normal", dec.f_normal_n * np.asarray(normal_n, dtype=float)),
    )
    out: list[ArrowGlyph] = []
    for key, vec in vectors:
        mag = float(np.linalg.norm(vec))
        if mag <= _ZERO_N:
            continue
        step = min(scale, style.max_length_m / mag)
        tip = tail + vec * step
        length = float(np.linalg.norm(tip - tail))
        out.append(
            ArrowGlyph(
                label=f"plane:mackenzie_{key}",
                kind=WrenchKind.EXTERNAL,
                tail_m=_t3(tail),
                tip_m=_t3(tip),
                head_base_m=_t3(
                    tip
                    - (tip - tail)
                    / max(length, 1e-12)
                    * (style.head_length_ratio * length)
                ),
                shaft_radius_m=style.shaft_radius_m,
                head_radius_m=style.shaft_radius_m * style.head_radius_ratio,
                rgba=(*AXIS_RGB[key], 1.0),
                magnitude=mag,
                units="N",
                clamped=scale * mag > style.max_length_m,
            )
        )
    return tuple(out)


def swing_plane_glyphs(
    swing: Any,
    source: Any,
    style: ForceGlyphStyle,
    *,
    net_at: Callable[[int], Any] | None = None,
) -> tuple[
    Callable[[int], tuple[Any, ...]], str, tuple[tuple[str, tuple[int, int, int]], ...]
]:
    """``(glyphs_at_source_state, legend, colour_key)`` of the planes of ``swing``.

    ``source`` is a ``MujocoOverlaySource`` of the bundle specification; the
    clubhead and grip paths and their exact FK velocities drive the FSP fit,
    the ISP sequence and the MacKenzie arrows. ``net_at(k)`` gives state
    ``k``'s net hand-on-club force (``None`` when unavailable, which draws no
    force arrows). Raises ``ValueError`` when the specification has no club
    face target.
    """
    from src.shared.python.motion_matching.club_face_target import (
        FACE_FRAME,
        face_centre_in_frame,
        face_centre_path,
    )
    from src.tools.native_viewer_export.ztcf_feed import _states

    spec = json.loads(swing.bundle.spec_bytes)
    centre_local = face_centre_in_frame(spec)
    names = tuple(swing.bundle.coordinate_order)
    q, v, _tau = _states(swing)
    n = int(q.shape[0])
    head = np.zeros((n, 3))
    head_v = np.zeros((n, 3))
    hub = np.zeros((n, 3))
    hub_v = np.zeros((n, 3))
    for k in range(n):
        coords = dict(zip(names, map(float, q[k]), strict=True))
        rates = dict(zip(names, map(float, v[k]), strict=True))
        pose = source.frame_poses(coords)[FACE_FRAME]
        hp = face_centre_path(pose[None, :3, :3], pose[None, :3, 3], centre_local)[0]
        head[k] = hp
        head_v[k] = source.site_point_velocity_m_s(FACE_FRAME, hp, coords, rates)
        hub[k], hub_v[k] = source.grip_site_state(coords, rates)
    fit = fit_kwon_fsp_plane(head)
    panel = fsp_panel(head, fit=fit)
    states = compute_isp_sequence(hub, head, hub_v, head_v)
    discs = isp_discs(states)

    def at(index: int) -> tuple[Any, ...]:
        k = min(max(int(index), 0), n - 1)
        st = states[k]
        arrows: tuple[ArrowGlyph, ...] = ()
        if net_at is not None and st.valid:
            force = net_at(k)
            if force is not None:
                arrows = mackenzie_arrows(
                    st.head_position_m,
                    st.shaft_axis_s,
                    st.sweep_tangent_t,
                    st.normal_n,
                    force,
                    style,
                )
        return (panel, *discs[k], *arrows)

    legend = (
        f"swing planes: Kwon FSP {fit.slope_deg:.1f} deg "
        f"(RMSE {1000.0 * fit.plane_rmse_m:.0f} mm), ISP disc with fading "
        "history, MacKenzie net-force arrows (MuJoCo FK, no window fit)"
    )
    key = (
        (f"FSP quad {fit.slope_deg:.0f} deg", _rgb255(panel.rgba)),
        ("ISP disc", _rgb255((*DISC_RGB, 1.0))),
        *(
            (f"MacKenzie {name} force", _rgb255((*rgb, 1.0)))
            for name, rgb in AXIS_RGB.items()
        ),
    )
    return at, legend, key
