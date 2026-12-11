"""Overlay feed and framing for native exports (needs MuJoCo for the source).

One MuJoCo evaluation of the specification export gives every engine's viewer
the same joint-torque, ground-reaction and weight glyphs (see
``force_overlay.bundle_provider``); velocities come from the bundle reference.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.force_overlay.bundle_provider import BundleOverlayProvider
from src.shared.python.force_overlay.glyphs import EllipsoidGlyph
from src.tools.native_viewer_export.camera_framing import default_lookat_height_m
from src.tools.native_viewer_export.ellipsoid_panel import KIND_FIELDS, PanelRow
from src.tools.native_viewer_export.ellipsoid_visibility import (
    VisibilitySettings,
    fade_outer,
    group_scales,
    load_visibility_settings,
)
from src.tools.native_viewer_export.kinematic_replay import NOTE, vector_visibility
from src.tools.native_viewer_export import shaft_loads
from src.tools.native_viewer_export.core import (
    BackendUnavailable,
    OverlayFeed,
    SwingInput,
    default_glyph_style,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OverlayOptions:
    """Configurable display toggles and ellipsoid options for build_overlay_feed."""

    show_force: bool = True
    show_torque: bool = True
    palm_thumb: bool = False
    hand_mobility: bool | str = False
    hand_mobility_mode: str = "constrained"
    interface_ellipsoids: Sequence[str] = ()
    ellipsoid_scale: str = "auto"
    mobility_points: str = "hands"
    max_mobility_points: int = 8
    mobility_condition_cutoff: float | None = None
    #: ellipsoid colour encodes the point (default) or the kind (#15150)
    ellipsoid_color_by: str = "point"
    #: ellipsoid scale grouping, nested alpha and floor; ``None``: packaged file
    visibility: VisibilitySettings | None = None
    #: blank axial loads around ball impact (skin_load_settings.json default)
    axial_impact_blackout: bool = True
    #: the user passed a vector flag, so a kinematic replay still draws vectors
    forces_requested: bool = False
    #: tip-to-tail ZTCF drift + ZVCF control hand-on-club force (#15685)
    ztcf_zvcf_hand_force: bool = False
    #: strict Pinocchio ZTCF/ZVCF + min_cancellation nullspace hand loads (#16057)
    nullspace_ztcf: bool = False
    #: length gain for the tip-to-tail hand-force arrows only (#15685)
    ztcf_arrow_gain: float = 1.0
    #: which view of the split, force or torque, and which hands (#15150 Z3b)
    ztcf_view: str = "tip_to_tail"
    ztcf_quantity: str = "force"
    ztcf_hands: str = "both"
    #: segment shading: recorded loads, or the ZTCF/ZVCF split part (Z4b)
    shading_part: str = "recorded"
    #: forces drawn: ``recorded``, or one ZTCF/ZVCF case's ground and kinds (Z4c)
    force_part: str = "recorded"
    #: force arrow look in ``arrow_style_settings.json`` (default: its default)
    arrow_style: str | None = None
    shaft_loads: str | None = None  # bending, shear or None: off (#15150 Z9c)
    shaft_loads_part: str = "total"  # or one ZTCF/ZVCF part
    #: the FSP quad, ISP disc/ribbon and MacKenzie arrows in the 3D scene (#16057)
    swing_plane_3d: bool = False
    #: which part of the strict Pinocchio split feeds the null-space solve (#16057)
    hand_nullspace: str = "off"
    #: which null-space member the render shows
    hand_nullspace_objective: str = "min_cancellation"
    #: FSP quad + ISP discs + MacKenzie arrows in the 3D scene (#16057)
    swing_plane_panels: bool = False
    #: least-cancellation member of the hand-force null space (#16057)
    hand_min_cancellation: bool = False


def check_plane_options(opts: OverlayOptions) -> None:
    """Reject unsupported #16057 flag combinations before any engine import.

    Raises:
        ValueError: ``hand_min_cancellation`` without the ZTCF/ZVCF hand
            arrows it reallocates, or with the ``midhands`` collapse.
    """
    if not opts.hand_min_cancellation:
        return
    if not opts.ztcf_zvcf_hand_force:
        raise ValueError(
            "the least-cancellation member reallocates the ZTCF/ZVCF hand "
            "arrows: pass --ztcf-zvcf-hand-force with --hand-min-cancellation"
        )
    if opts.ztcf_hands == "midhands":
        raise ValueError(
            "--ztcf-zvcf-hands midhands collapses both hands into one point; "
            "the least-cancellation member reallocates between the hands"
        )


def _grip_source(swing: SwingInput, engine: str, mujoco_source: Any) -> tuple[Any, str]:
    """Grip extraction for ``engine``: its own adapter where one exists.

    Drake uses its own KKT multiplier (``FullBodyDrakeModel``); every other
    viewer shows the MuJoCo plant evaluated at that engine's replayed pose
    (documented limitation: only MuJoCo and Drake extract a grip natively).
    """
    if engine == "drake":
        try:
            from src.engines.physics_engines.drake.python.full_body_model import (
                FullBodyDrakeModel,
            )

            return FullBodyDrakeModel(json.loads(swing.bundle.spec_bytes)), "drake:kkt"
        except ImportError:
            logger.warning("drake grip extraction unavailable; using the MuJoCo plant")
    return mujoco_source, "mujoco:kkt"


def _impact_or_none(swing: SwingInput) -> float | None:
    """Detected impact time, or None (logged) when the swing has no valid impact."""
    try:
        return detect_impact_time_s(swing)
    except (ValueError, BackendUnavailable) as exc:
        logger.warning("no ball impact for the axial blackout: %s", exc)
        return None


def palm_thumb_patch_for_spec(spec_bytes: bytes) -> tuple[Any, float]:
    """(``ThumbPatch``, spec static friction) of a full-body specification.

    The club comes from the spec (``assembly_from_spec``), the hands from the
    default grip pose and the sides from ``subject_handedness(spec)``.
    Raises ``ValueError`` if the spec has no club or no static friction.
    """
    from src.shared.python.core.handedness import subject_handedness
    from src.shared.python.model_appearance.club_assembly import assembly_from_spec
    from src.shared.python.model_appearance.grip_contact_patch import (
        thumb_palm_patch,
    )
    from src.shared.python.model_appearance.grip_hands import (
        grip_hand_frame,
        grip_radius_at,
    )
    from src.shared.python.model_appearance.grip_pose import (
        DEFAULT_GRIP_POSE,
        Hand,
    )

    spec = json.loads(spec_bytes)
    club = assembly_from_spec(spec)
    if club is None:
        raise ValueError("the specification has no club for the palm-thumb patch")
    friction = spec.get("contact", {}).get("parameters", {}).get("static_friction")
    if friction is None:
        raise ValueError("the specification has no contact static_friction")
    pose = DEFAULT_GRIP_POSE
    patch = thumb_palm_patch(
        grip_hand_frame(club, Hand.LEAD, pose),
        grip_radius_m=grip_radius_at(club, pose.distance_below_butt_m(Hand.LEAD)),
        pose=pose,
        handedness=subject_handedness(spec),
    )
    return patch, float(friction)


def _extract_physical_radii(hm: Any, kind: str) -> tuple[np.ndarray, tuple[float, ...]]:
    """Return (axes, radii) for a given ellipsoid kind."""
    if kind == "mobility":
        axes = hm.mobility_axes
        r = np.sqrt(np.maximum(hm.mobility_eigenvalues, 0.0))
    elif kind == "effective-mass":
        axes = hm.mobility_axes
        r = 1.0 / np.sqrt(np.maximum(hm.mobility_eigenvalues, 1e-9))
    elif kind == "force-capacity" and hm.force_capacity is not None:
        axes = hm.force_capacity.axes
        r = hm.force_capacity.radii
    elif kind == "acceleration-capacity" and hm.acceleration_capacity is not None:
        axes = hm.acceleration_capacity.axes
        r = hm.acceleration_capacity.radii
    else:
        axes = hm.mobility_axes
        r = np.sqrt(np.maximum(hm.mobility_eigenvalues, 0.0))
    return axes, tuple(map(float, r))


def _lookup_point_mobility(m: dict[str, Any], pt: Any) -> Any:
    return m.get(pt.name) or (
        m.get("lead" if "lead" in pt.name else "trail") if pt.group == "hands" else None
    )


def _build_hand_hud_lines_fn(
    get_hm: Callable[[int], dict[str, Any]],
    resolved_pts: Sequence[Any],
    active_ellipsoids: Sequence[str],
    scales: dict[str, Any],
    mobility_condition_cutoff: float | None = None,
) -> Callable[[int], tuple[str, ...]]:
    from src.shared.python.force_overlay.ellipsoid_display import format_hud_capability

    is_hands = len(resolved_pts) == 2 and {p.group for p in resolved_pts} == {"hands"}

    def hand_hud_lines_fn(index: int) -> tuple[str, ...]:
        hm_map, lines = get_hm(index), []
        for kind in active_ellipsoids:
            scale, parts = scales[kind], []
            for pt in resolved_pts:
                hm = _lookup_point_mobility(hm_map, pt)
                if hm is not None and (
                    mobility_condition_cutoff is None
                    or hm.condition <= mobility_condition_cutoff
                ):
                    _, r = _extract_physical_radii(hm, kind)
                    lbl = (
                        ("lead" if "lead" in pt.name else "trail")
                        if is_hands
                        else pt.name
                    )
                    parts.append(
                        format_hud_capability(lbl, kind, r, scale.unit, hm.condition)
                    )
            lines.append(" | ".join(parts))
        return tuple(lines)

    return hand_hud_lines_fn


RGBA = tuple[float, float, float, float]


@dataclass(frozen=True)
class MobilitySelection:
    """Which mobility points the ellipsoid feed samples, how many, and how its
    glyphs are sized and shaded (``visibility``: ``None`` = packaged file; #15150)."""

    points: str = "hands"
    max_points: int = 8
    condition_cutoff: float | None = None
    visibility: VisibilitySettings | None = None


def _ellipsoid_color_picker(
    color_by: str,
) -> Callable[[Any, str, RGBA], RGBA]:
    """Colour rule of an export ellipsoid: by ``"point"`` or by ``"kind"`` (#15150).

    Raises ``ValueError`` for any other ``color_by``. The returned function
    maps ``(point, kind, fallback_rgba)`` to the glyph RGBA.
    """
    from src.shared.python.force_overlay.palette import (
        ellipsoid_kind_rgba,
        require_ellipsoid_color_mode,
    )

    if require_ellipsoid_color_mode(color_by) == "kind":
        return lambda _point, kind, _fallback: ellipsoid_kind_rgba(kind)
    return lambda point, _kind, fallback: (
        point.color if point.color is not None else fallback
    )


def _semi_axes_series(
    samples: Iterable[Any], points: Sequence[Any], kind: str
) -> list[list[float]]:
    """Physical semi-axes of ``kind`` at ``points`` over the sampled states."""
    series: list[list[float]] = []
    for sample in samples:
        for pt in points:
            hm = _lookup_point_mobility(sample, pt)
            if hm is not None:
                series.append(list(_extract_physical_radii(hm, kind)[1]))
    return series


def _ellipsoid_feed_factory(
    swing: SwingInput, engine: str, opts: OverlayOptions, active: Sequence[str]
) -> Callable[[SwingInput], tuple[Any, Any, Any]]:
    """Feed builder for any re-sampling of ``swing``, on ``swing``'s scale."""

    def ellipsoids_for(shown: SwingInput) -> tuple[Any, Any, Any]:
        return _build_hand_ellipsoid_feed(
            shown,
            active,
            opts.hand_mobility_mode,
            opts.ellipsoid_scale,
            engine=engine,
            selection=MobilitySelection(
                opts.mobility_points,
                opts.max_mobility_points,
                opts.mobility_condition_cutoff,
                opts.visibility,
            ),
            ellipsoid_color_by=opts.ellipsoid_color_by,
            scale_from=swing,
        )

    return ellipsoids_for


def _build_hand_ellipsoid_feed(
    swing: SwingInput,
    active_ellipsoids: Sequence[str],
    hand_mobility_mode: str,
    ellipsoid_scale: str,
    engine: str = "mujoco",
    selection: MobilitySelection = MobilitySelection(),
    ellipsoid_color_by: str = "point",
    scale_from: SwingInput | None = None,
) -> tuple[
    Callable[[int], tuple[EllipsoidGlyph, ...]],
    Callable[[int], tuple[str, ...]],
    Callable[[int], tuple[PanelRow, ...]],
]:
    """Build ellipsoid glyph emitter, HUD capability formatter and panel rows.

    Index ``k`` of either is evaluated at the pose ``swing.q[k]``. The display
    scale of each kind (and point, per ``selection.visibility``) comes from the
    states of ``scale_from`` (default
    ``swing``), so the clips re-sampled from one source share it (#15150).
    """
    scale_swing = swing if scale_from is None else scale_from
    pick_color = _ellipsoid_color_picker(ellipsoid_color_by)
    mobility_condition_cutoff = selection.condition_cutoff
    from src.shared.python.spatial_algebra.segment_intersection import (
        resolve_intersection_points,
    )

    spec_dict = json.loads(swing.bundle.spec_bytes)
    resolved_pts = resolve_intersection_points(
        spec_dict, selection.points, max_points=selection.max_points
    )

    _hm_cache: dict[tuple[bool, int], Any] = {}

    def _get_hm(idx: int, of: SwingInput = swing) -> dict[str, Any]:
        key = (of is swing, idx)
        if key not in _hm_cache:
            if hasattr(of, "segment_mobility_at"):
                _hm_cache[key] = of.segment_mobility_at(
                    idx, points=resolved_pts, mode=hand_mobility_mode, engine=engine
                )
            else:
                _hm_cache[key] = of.hand_mobility_at(
                    idx, mode=hand_mobility_mode, engine=engine
                )
        return _hm_cache[key]

    vis = selection.visibility or load_visibility_settings()
    stride = max(1, scale_swing.n_states // 20)
    sampled = [_get_hm(i, scale_swing) for i in range(0, scale_swing.n_states, stride)]
    scales = {
        kind: group_scales(
            {pt.name: _semi_axes_series(sampled, [pt], kind) for pt in resolved_pts},
            kind,
            ellipsoid_scale,
            vis,
        )
        for kind in active_ellipsoids
    }
    hand_ellipsoids_fn = _build_glyph_fn(
        _get_hm,
        resolved_pts,
        active_ellipsoids,
        scales,
        (pick_color, vis),
        mobility_condition_cutoff,
    )
    hud_fn = _build_hand_hud_lines_fn(
        _get_hm,
        resolved_pts,
        active_ellipsoids,
        {kind: next(iter(by_pt.values()), None) for kind, by_pt in scales.items()},
        mobility_condition_cutoff,
    )
    return (
        hand_ellipsoids_fn,
        hud_fn,
        _build_panel_rows_fn(_get_hm, resolved_pts, mobility_condition_cutoff),
    )


def _build_glyph_fn(
    get_hm: Callable[[int], dict[str, Any]],
    points: Sequence[Any],
    kinds: Sequence[str],
    scales: dict[str, dict[str, Any]],
    style: tuple[Callable[[Any, str, RGBA], RGBA], VisibilitySettings],
    condition_cutoff: float | None = None,
) -> Callable[[int], tuple[EllipsoidGlyph, ...]]:
    """Glyph emitter of the display ``scales`` (kind, point name), styled by
    ``style`` = (colour rule, visibility settings): flooring, nested alpha."""
    pick_color, vis = style
    builders = {
        (kind, name): vis.builder(scale)
        for kind, by_point in scales.items()
        for name, scale in by_point.items()
    }

    def glyphs_at(index: int) -> tuple[EllipsoidGlyph, ...]:
        hm_map, out = get_hm(index), []
        for kind in kinds:
            for pt in points:
                hm = _lookup_point_mobility(hm_map, pt)
                if hm is None or (
                    condition_cutoff is not None and hm.condition > condition_cutoff
                ):
                    continue
                axes, radii = _extract_physical_radii(hm, kind)
                disp = builders[(kind, pt.name)].build_glyph(
                    hm.centre,
                    axes,
                    radii,
                    "trail" if "trail" in pt.name else "lead",
                    label=f"{pt.name} {kind}",
                )
                rgba = pick_color(pt, kind, disp.rgba)
                out.append(
                    EllipsoidGlyph(disp.centre, disp.axes, disp.radii, rgba, disp.label)
                )
        return fade_outer(out, vis.outer_alpha)

    return glyphs_at


def _build_panel_rows_fn(
    get_hm: Callable[[int], dict[str, Any]],
    points: Sequence[Any],
    condition_cutoff: float | None,
) -> Callable[[int], tuple[PanelRow, ...]]:
    """Side-panel rows per frame: largest radii and condition of each point."""

    def rows_fn(index: int) -> tuple[PanelRow, ...]:
        hm_map, rows = get_hm(index), []
        for pt in points:
            hm = _lookup_point_mobility(hm_map, pt)
            if hm is None or (condition_cutoff and hm.condition > condition_cutoff):
                continue
            mobility, mass = (
                max(_extract_physical_radii(hm, k)[1]) for k in KIND_FIELDS
            )
            rows.append(PanelRow(pt.name, mobility, mass, float(hm.condition)))
        return tuple(rows)

    return rows_fn


def _resolve_active_ellipsoids(
    hand_mobility: bool | str,
    interface_ellipsoids: Sequence[str],
) -> list[str]:
    """Resolve active ellipsoid kinds from CLI and config flags."""
    active: list[str] = list(interface_ellipsoids)
    if hand_mobility:
        if hand_mobility in ("velocity", "mobility", True):
            if "mobility" not in active:
                active.append("mobility")
        elif hand_mobility == "force":
            if "effective-mass" not in active:
                active.append("effective-mass")
        elif hand_mobility == "both":
            if "mobility" not in active:
                active.append("mobility")
            if "effective-mass" not in active:
                active.append("effective-mass")
    return active


def _apply_palm_thumb(
    provider: BundleOverlayProvider, source: Any, spec_bytes: bytes
) -> None:
    """Configure allocated palm-thumb contact overlay on the provider."""
    spec = json.loads(spec_bytes)
    friction = spec.get("contact", {}).get("parameters", {}).get("static_friction")
    if friction is None:
        raise ValueError("the specification has no contact static_friction")
    try:
        from src.shared.python.motion_matching.execution.grip_rotation import (
            grip_spec_of,
        )

        grip_spec = grip_spec_of(spec)
    except (ValueError, KeyError):
        from src.shared.python.motion_matching.grip_contract import GripSpec

        grip_spec = GripSpec()
    from src.shared.python.grip_contact.contact_topology import contact_topology

    topo = contact_topology(grip_spec)
    provider.with_allocated_contacts(source, topo, static_friction=float(friction))


def _apply_axial_loads(
    provider: BundleOverlayProvider,
    source: Any,
    swing: SwingInput,
    opts: OverlayOptions,
    impact_time_s: float | None,
) -> None:
    """Segment axial loads on ``provider`` plus the ball-impact blackout window.

    The impact time defaults to the shared detector's when not given; frames
    within one bundle step of it withhold the loads because the impact impulse
    is not modelled (#13179), unless ``opts.axial_impact_blackout`` is off, so
    the loads there come from the motion alone (#15150).
    """
    provider.with_axial_loads(source)
    impact = None
    if opts.axial_impact_blackout:
        impact = _impact_or_none(swing) if impact_time_s is None else impact_time_s
    if impact is not None:
        provider.with_axial_impact_window(impact, float(swing.bundle.dt_s))


def build_overlay_feed(
    swing: SwingInput,
    engine: str,
    *,
    grip: bool = False,
    axial: bool = False,
    impact_time_s: float | None = None,
    palm_thumb: bool = False,
    options: OverlayOptions | None = None,
) -> tuple[OverlayFeed, tuple[float, float, float]]:
    """Overlay feed for ``swing`` plus the framing look-at point.

    With ``grip`` the feed also carries the per-hand/net/couple grip wrenches
    and the grip midpoint (camera focus for tracking views). With ``axial`` each
    frame also carries the segment axial loads (tension positive) from inverse
    dynamics at the provider's own kinematics (``q`` of ``swing``, bundle
    reference velocity, accelerations by finite difference of that velocity), so
    the torque arcs and the shading come from one evaluation. The grip weld
    closure wrench is solved from the bundle efforts and injected; around ball
    impact (``impact_time_s``, default the shared detector's; frames within one
    bundle step) the loads are unavailable, as the impact impulse is not
    modelled (#13179), unless ``options.axial_impact_blackout`` is off: the
    loads there then come from the motion alone (#15150). Options in ``options`` (or ``palm_thumb``) configure
    vector kinds (``show_force``, ``show_torque``), palm-thumb normal force
    (HRG-H1, #13189), and hand mobility/force interface ellipsoids (HCM-3, #14004).

    Raises ``BackendUnavailable`` when MuJoCo is not installed.
    """
    opts = options or OverlayOptions()
    check_plane_options(opts)
    try:
        from src.engines.physics_engines.mujoco.python.overlay_source import (
            MujocoOverlaySource,
        )
    except ImportError as exc:
        raise BackendUnavailable(
            f"mujoco is not available for overlays: {exc}"
        ) from exc
    visibility = vector_visibility(swing.bundle, opts)
    effective_palm_thumb = palm_thumb or opts.palm_thumb
    want_grip = bool(grip) or opts.swing_plane_panels

    source = MujocoOverlaySource(swing.bundle.spec_bytes)
    grip_source, grip_name = (
        _grip_source(swing, engine, source) if want_grip else (None, None)
    )
    provider = BundleOverlayProvider(
        swing.bundle,
        source,
        source,
        engine=engine,
        q=swing.q,
        v=swing.v if swing.weight_shifted else None,  # rates of the edited q
    )
    if grip_source is not None:
        provider.with_grip(grip_source, grip_name)
    if axial:
        _apply_axial_loads(provider, source, swing, opts, impact_time_s)
    if effective_palm_thumb:
        _apply_palm_thumb(provider, source, swing.bundle.spec_bytes)
    names = swing.bundle.coordinate_order
    com = source.center_of_mass_m(dict(zip(names, map(float, swing.q[0]), strict=True)))
    lookat = (float(com[0]), float(com[1]), default_lookat_height_m())
    style = default_glyph_style(
        body_mass_kg=float(source.total_mass_kg), arrow_style=opts.arrow_style
    )

    active_ellipsoids = _resolve_active_ellipsoids(
        opts.hand_mobility, opts.interface_ellipsoids
    )
    hand_ellipsoids_fn = hand_hud_lines_fn = ellipsoids_for = panel_rows_fn = None
    if active_ellipsoids:
        ellipsoids_for = _ellipsoid_feed_factory(swing, engine, opts, active_ellipsoids)
        hand_ellipsoids_fn, hand_hud_lines_fn, panel_rows_fn = ellipsoids_for(swing)

    splits = _part_splits(swing, axial, opts)
    frame_at, shading_note = part_shading(provider.frame_at, swing, axial, opts, splits)
    feed = OverlayFeed(
        frame_at,
        style,
        grip_analyses=provider.grip_analyses if want_grip else None,
        show_force=visibility.show_force,
        show_torque=visibility.show_torque,
        forces_note=NOTE if visibility.hidden else "",
        shading_note=shading_note,
        show_palm_thumb=effective_palm_thumb,
        hand_ellipsoids=hand_ellipsoids_fn,
        hand_hud_lines=hand_hud_lines_fn,
        hand_panel_rows=panel_rows_fn,
        ellipsoids_for=ellipsoids_for,
    )
    feed = _apply_optional_overlay_layers(
        feed, swing, style, opts, source, provider, splits
    )
    return feed, lookat


def _apply_optional_overlay_layers(
    feed: OverlayFeed,
    swing: SwingInput,
    style: Any,
    opts: OverlayOptions,
    source: Any,
    provider: Any,
    splits: Any,
) -> OverlayFeed:
    """Attach the optional ZTCF, null-space, plane, and shaft layers."""
    if opts.ztcf_zvcf_hand_force or opts.nullspace_ztcf:
        feed = _with_ztcf_zvcf(feed, swing, style, opts)
    if opts.hand_nullspace != "off":
        feed = _with_hand_nullspace(feed, swing, style, opts)
    if opts.swing_plane_3d:
        feed = _with_swing_plane(feed, swing, style)
    if splits is not None and opts.force_part != "recorded":
        feed = with_force_part(feed, splits, style, opts.force_part)
    feed = shaft_loads.feed_with_options(feed, swing, opts)
    if opts.swing_plane_panels:
        feed = _with_swing_planes(feed, swing, source, provider, style)
    return feed


def _with_swing_planes(
    feed: OverlayFeed, swing: SwingInput, source: Any, provider: Any, style: Any
) -> OverlayFeed:
    """``feed`` with the FSP quad, ISP discs and MacKenzie arrows (#16057).

    The MacKenzie force is the grip resultant of the same MuJoCo plant the
    overlay solves; a frame without one draws no force arrows.
    """
    from src.tools.native_viewer_export import swing_plane_panels

    glyphs_at, legend, key = swing_plane_panels.swing_plane_glyphs(
        swing,
        source,
        style,
        net_at=(
            None
            if provider.grip_analyses is None
            else lambda k: provider.grip_analyses([k])[0].net_force_n
        ),
    )
    return replace(
        feed,
        plane_glyphs=glyphs_at,
        extra_legend=f"{feed.extra_legend}; {legend}" if feed.extra_legend else legend,
        colour_key=(*feed.colour_key, *key),
    )


def _part_splits(swing: SwingInput, axial: bool, opts: OverlayOptions) -> Any:
    """One cached ZTCF/ZVCF split per state, shared by the shading and the
    force part; ``None`` when neither asks for a part."""
    if opts.force_part == "recorded" and not (
        axial and opts.shading_part != "recorded"
    ):
        return None
    from src.tools.native_viewer_export.ztcf_axial import swing_part_splits

    return swing_part_splits(swing)


def with_force_part(
    feed: OverlayFeed, splits: Callable[[int], Any], style: Any, part: str
) -> OverlayFeed:
    """``feed`` with ``part``'s force kinds, ground arrow and key row (Z4c)."""
    from src.tools.native_viewer_export.ztcf_ground import (
        case_force_key,
        ground_arrows,
        load_ground_settings,
        with_part_wrenches,
    )

    look = load_ground_settings()
    arrows = ground_arrows(lambda i: splits(i).ground, part, style, look)
    hands = feed.extra_arrows
    return replace(
        feed,
        frame_at=with_part_wrenches(feed.frame_at, part),
        extra_arrows=(arrows if hands is None else (lambda i: (*hands(i), *arrows(i)))),
        colour_key=(*feed.colour_key, case_force_key(part, look)),
    )


def part_shading(
    frame_at: Callable[[int], Any],
    swing: SwingInput | None,
    axial: bool,
    opts: OverlayOptions,
    splits: Callable[[int], Any] | None = None,
) -> tuple[Callable[[int], Any], str]:
    """``frame_at`` shaded by ``opts.shading_part`` and its HUD note (Z4b).

    Without axial loads, or for ``recorded``, ``frame_at`` and no note.
    ``splits`` (by state) is reused when given, else built from ``swing``.

    Raises:
        ValueError: an unknown shading part, or a kinematic replay ``swing``.
    """
    from src.tools.native_viewer_export.ztcf_axial import (
        SHADING_NOTES,
        swing_part_splits,
        with_part_shading,
    )

    with_part_shading(frame_at, lambda _i: {}, opts.shading_part)  # checks it
    if not axial or opts.shading_part == "recorded":
        return frame_at, ""
    split_at = splits or swing_part_splits(swing)
    shaded = with_part_shading(frame_at, lambda i: split_at(i).axial, opts.shading_part)
    return shaded, SHADING_NOTES[opts.shading_part]


def _with_ztcf_zvcf(
    feed: OverlayFeed, swing: SwingInput, style: Any, opts: OverlayOptions
) -> OverlayFeed:
    """``feed`` with the ZTCF/ZVCF hand arrows, their legend and colour key."""
    if opts.nullspace_ztcf:
        from src.tools.native_viewer_export.nullspace_ztcf_3d_feed import (
            build_nullspace_ztcf_3d_overlay_feed,
        )

        ns_feed = build_nullspace_ztcf_3d_overlay_feed(
            swing,
            style,
            base_frame_at=feed.frame_at,
            view=opts.ztcf_view,
            gain=opts.ztcf_arrow_gain,
        )
        return replace(
            feed,
            extra_arrows=ns_feed.extra_arrows,
            extra_legend=ns_feed.extra_legend,
            colour_key=ns_feed.colour_key,
        )
    from src.tools.native_viewer_export.ztcf_feed import (
        gained_style,
        hands_colour_key,
        hands_of,
        legend_for,
        ztcf_zvcf_arrows,
    )

    gain, view, quantity = opts.ztcf_arrow_gain, opts.ztcf_view, opts.ztcf_quantity
    hands = hands_of(opts.ztcf_hands)
    if not hands:
        return _with_midhands(feed, swing, style, view, gain)
    if opts.ztcf_hands == "compare":
        return _with_compare(feed, swing, style, view, quantity, gain, hands)
    if opts.hand_min_cancellation:
        from src.tools.native_viewer_export import hand_min_cancellation

        arrows = hand_min_cancellation.min_cancellation_arrows(
            swing, gained_style(style, gain), None, view, quantity, hands, gain
        )
        legend = legend_for(
            gain, view, quantity, hands, hand_min_cancellation.MIN_CANCEL_NOTE
        )
    else:
        arrows = ztcf_zvcf_arrows(
            swing, gained_style(style, gain), None, view, quantity, hands, gain
        )
        legend = legend_for(gain, view, quantity, hands)
    return replace(
        feed,
        extra_arrows=arrows,
        extra_legend=legend,
        colour_key=hands_colour_key(view, hands),
    )


def _scaled_styles(style: Any, gain: float) -> tuple[Any, Any]:
    """Hand style and midhands style for one arrow ``gain``.

    Preconditions: ``gain`` is finite and positive (``ValueError`` from
    :func:`ztcf_feed.gained_style`). Postcondition: the hand style carries
    the grip kind-scale gain once, and the midhands style carries that plus
    a single torque-scale gain. Hand torque arrows already multiply the
    torque scale by the grip kind scale, so they must not take the
    torque-scale replacement.
    """
    from src.tools.native_viewer_export import ztcf_feed

    hand = ztcf_feed.gained_style(style, gain)
    couple = replace(hand, torque_scale_m_per_nm=style.torque_scale_m_per_nm * gain)
    return hand, couple


def _midhands_case_look(style: Any, case: str, gain: float) -> tuple[Any, Any, Any]:
    """Settings, the hand style, and the midhands style for one case.

    The midhands feed and the comparison feed both draw that single case, so
    the refusal and the two gain styles live here once (#15720).
    """
    from src.tools.native_viewer_export.midhands import (
        MIDHANDS_CASES,
        load_midhands_settings,
    )

    if case not in MIDHANDS_CASES:
        raise ValueError(
            f"the midhands equivalent draws one case of {MIDHANDS_CASES}; "
            f"--ztcf-zvcf-view {case!r} is not one"
        )
    look = load_midhands_settings()
    hand, couple = _scaled_styles(style, gain)
    return look, hand, couple


def _with_midhands(
    feed: OverlayFeed, swing: SwingInput, style: Any, case: str, gain: float
) -> OverlayFeed:
    """``feed`` with both hands' one force + couple at their midpoint, one
    case per render (#15720); ``gain`` lengthens the couple too."""
    from src.tools.native_viewer_export import ztcf_feed
    from src.tools.native_viewer_export.midhands import midhands_glyphs, midhands_key

    look, _, couple = _midhands_case_look(style, case, gain)
    glyphs = ztcf_feed.split_glyphs(
        swing, lambda split: midhands_glyphs(split, case, couple, look)
    )
    return replace(
        feed,
        extra_arrows=glyphs,
        extra_legend=look.legend(case, gain),
        colour_key=midhands_key(case, look),
    )


def _with_compare(
    feed: OverlayFeed,
    swing: SwingInput,
    style: Any,
    case: str,
    quantity: str,
    gain: float,
    hands: Sequence[str],
) -> OverlayFeed:
    """``feed`` with the per-hand arrows beside the midhands equivalent of
    one ``case`` (#15720 comparison mode); key row for each, as in the two
    single modes; ``gain`` lengthens the hand arrows and the couple alike."""
    from src.tools.native_viewer_export import ztcf_feed
    from src.tools.native_viewer_export.midhands import compare_glyphs, compare_key

    look, hand, couple = _midhands_case_look(style, case, gain)
    glyphs = ztcf_feed.split_glyphs(
        swing,
        lambda split: compare_glyphs(
            split, case, couple, look, quantity, gain, hand_style=hand
        ),
    )
    legend = (
        f"{look.compare_text}: "
        f"{ztcf_feed.legend_for(gain, case, quantity, hands)}; {look.legend(case, gain)}"
    )
    return replace(
        feed,
        extra_arrows=glyphs,
        extra_legend=legend,
        colour_key=compare_key(case, look, quantity),
    )


SWING_PLANE_LEGEND = (
    "3D swing planes: Kwon FSP quad, per-state ISP disc and ribbon, MacKenzie "
    "net force (club mass x its centre-of-mass acceleration)"
)


def _joined(first: Any, second: Any) -> Any:
    """Both per-state generators, either one absent (#16057)."""
    if first is None:
        return second
    if second is None:
        return first
    return lambda index: (*first(index), *second(index))


def _joined_text(first: str, second: str) -> str:
    """Both legend rows, separated only when both say something."""
    return f"{first} | {second}" if first and second else (first or second)


def _rgb(rgba: Sequence[float]) -> tuple[int, int, int]:
    """The colour of a key row from a glyph ``rgba`` tuple."""
    return (round(255 * rgba[0]), round(255 * rgba[1]), round(255 * rgba[2]))


def _with_hand_nullspace(
    feed: OverlayFeed, swing: SwingInput, style: Any, opts: OverlayOptions
) -> OverlayFeed:
    """``feed`` with the least-cancellation hand force and couple glyphs (#16057).

    The split comes from the strict Pinocchio club load; nothing is drawn when
    the engine is missing, and the key names the hands in their ZTCF colours.
    """
    from src.tools.native_viewer_export.hand_nullspace_feed import (
        NULLSPACE_LEGEND,
        least_cancellation_arrows,
    )
    from src.tools.native_viewer_export.ztcf_feed import HANDS, hands_colour_key

    arrows = least_cancellation_arrows(
        swing, style, opts.hand_nullspace, opts.hand_nullspace_objective
    )
    return replace(
        feed,
        extra_arrows=_joined(feed.extra_arrows, arrows),
        extra_legend=_joined_text(
            feed.extra_legend,
            f"{NULLSPACE_LEGEND}; part {opts.hand_nullspace}, "
            f"member {opts.hand_nullspace_objective}",
        ),
        colour_key=(*feed.colour_key, *hands_colour_key("total", HANDS)),
    )


def _with_swing_plane(feed: OverlayFeed, swing: SwingInput, style: Any) -> OverlayFeed:
    """``feed`` with the FSP quad, ISP disc/ribbon and net-force arrows in 3D."""
    from src.shared.python.force_overlay.swing_plane_glyphs import SwingPlaneLook
    from src.tools.native_viewer_export.swing_plane_feed import swing_plane_overlay

    look = SwingPlaneLook()
    return replace(
        feed,
        plane_overlay=swing_plane_overlay(swing, style, look),
        extra_legend=_joined_text(feed.extra_legend, SWING_PLANE_LEGEND),
        colour_key=(
            *feed.colour_key,
            ("FSP quad", _rgb(look.fsp_rgba)),
            ("ISP disc/ribbon", _rgb(look.isp_rgba)),
        ),
    )


def face_centre_trajectory(
    swing: SwingInput,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Source times ``(n,)`` and face-centre world path ``(n, 3)`` of ``swing``.

    The face centre (#12682) is the ``Clubhead`` frame placed by MuJoCo forward
    kinematics at every state of ``swing.q``, carrying the club's face centre.

    Raises ``BackendUnavailable`` without MuJoCo and ``ValueError`` when the
    specification has no club on the ``Clubhead`` frame.
    """
    try:
        from src.engines.physics_engines.mujoco.python.overlay_source import (
            MujocoOverlaySource,
        )
    except ImportError as exc:
        raise BackendUnavailable(f"mujoco is not available: {exc}") from exc
    from src.shared.python.motion_matching.club_face_target import (
        FACE_FRAME,
        face_centre_in_frame,
        face_centre_path,
    )

    centre = face_centre_in_frame(json.loads(swing.bundle.spec_bytes))
    source = MujocoOverlaySource(swing.bundle.spec_bytes)
    names = swing.bundle.coordinate_order
    poses = np.array(
        [
            source.frame_poses(dict(zip(names, map(float, row), strict=True)))[
                FACE_FRAME
            ]
            for row in swing.q
        ],
        dtype=float,
    ).reshape(-1, 4, 4)
    head = face_centre_path(poses[:, :3, :3], poses[:, :3, 3], centre)
    return np.asarray(swing.source_times_s, dtype=float), head


def detect_impact_time_s(swing: SwingInput) -> float:
    """Impact time of ``swing`` from the shared checked rule (one detector).

    Impact is ``model_appearance.club_face.ball_passage`` (OSV-10) of the
    :func:`face_centre_trajectory`: the sub-sample instant the face centre
    comes closest to its address position, with height and ball-radius checks.

    Raises ``BackendUnavailable`` without MuJoCo and ``ValueError`` when the
    specification has no club on the ``Clubhead`` frame or no frame is a
    valid impact.
    """
    from src.shared.python.model_appearance.club_face import ball_passage

    times, head = face_centre_trajectory(swing)
    t_impact, _, _ = ball_passage(times, head)
    return t_impact
