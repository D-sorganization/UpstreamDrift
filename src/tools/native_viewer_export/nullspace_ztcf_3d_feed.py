"""Strict Pinocchio ZTCF/ZVCF + least-cancellation 3D feed for MuJoCo (#16057).

Wires ``hand_load_nullspace.solver`` (``objective="min_cancellation"``) and
strict Pinocchio ZTCF/ZVCF decompositions into ``OverlayFeed`` 3D glyphs.
Fails closed (``ImportError`` / ``RuntimeError``) when real ``pinocchio``
with callable ``rnea`` is unavailable.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, TypeAlias

import numpy as np

from src.shared.python.force_overlay.contracts import (
    ForceTorqueFrame,
    OverlayWrench,
    WrenchKind,
)
from src.shared.python.force_overlay.glyphs import (
    ArrowGlyph,
    ForceGlyphStyle,
    TorqueArcGlyph,
    build_glyphs,
)
from src.shared.python.force_overlay.tip_to_tail import part_arrows
from src.shared.python.hand_load_nullspace.solver import (
    HandLoadProblem,
    HandLoadSolution,
    solve,
)
from src.shared.python.simulation_backends.hand_force_split import part_states
from src.tools.native_viewer_export.overlay_feed import OverlayFeed, default_glyph_style
from src.tools.native_viewer_export.ztcf_feed import (
    SplitProvider,
    _states,
    hand_styles,
    hands_colour_key,
    split_provider,
)

__all__ = [
    "LEGEND",
    "NullspaceZtcfHandLoads",
    "build_nullspace_ztcf_3d_overlay_feed",
    "nullspace_ztcf_glyphs",
    "require_pinocchio_rnea",
    "solve_least_cancellation_hand_loads",
]

Vec3Like: TypeAlias = Sequence[float] | np.ndarray
WrenchLike: TypeAlias = tuple[Vec3Like, Vec3Like] | Vec3Like
LEGEND = (
    "Lead & trail hand loads: strict Pinocchio ZTCF + ZVCF "
    "with min_cancellation nullspace allocation"
)


@dataclass(frozen=True)
class NullspaceZtcfHandLoads:
    """Least-cancellation two-hand allocation of ZTCF, ZVCF, and total wrenches."""

    p_l: tuple[float, float, float]
    p_r: tuple[float, float, float]
    ztcf: HandLoadSolution
    zvcf: HandLoadSolution
    total: HandLoadSolution


def require_pinocchio_rnea() -> Any:
    """Verify real ``pinocchio`` with callable ``rnea`` is importable."""
    pin = importlib.import_module("pinocchio")
    if not callable(getattr(pin, "rnea", None)):
        raise RuntimeError(
            "Real pinocchio with callable 'rnea' is required for strict "
            "ZTCF/ZVCF; cannot substitute approximations."
        )
    return pin


def _vec3_tuple(value: Vec3Like) -> tuple[float, float, float]:
    """Convert a 3-element sequence or array into a finite float 3-tuple."""
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,) or not bool(np.isfinite(arr).all()):
        raise ValueError(f"Expected finite 3-vector, got shape {arr.shape}")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _unpack_wrench(
    wrench: WrenchLike,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Normalize ``(force_n, moment_nm)`` or 6-vector into two 3-tuples."""
    if len(wrench) == 2 and not isinstance(wrench[0], (int, float, np.number)):
        force, moment = wrench
        return _vec3_tuple(force), _vec3_tuple(moment)  # type: ignore[arg-type]
    arr = np.asarray(wrench, dtype=np.float64)
    if arr.shape != (6,):
        raise ValueError(f"Wrench must be (force_3, moment_3) or (6,), got {arr.shape}")
    return _vec3_tuple(arr[:3]), _vec3_tuple(arr[3:6])


def _solve_part(
    p_l: tuple[float, float, float],
    p_r: tuple[float, float, float],
    force_n: tuple[float, float, float],
    moment_nm: tuple[float, float, float],
    load_kind: str,
    reference_point_m: tuple[float, float, float] | None,
    couple_policy: str,
    couple_bound_nm: float | None,
) -> HandLoadSolution:
    """Solve one load part with ``objective='min_cancellation'``."""
    solution = solve(
        HandLoadProblem(
            p_l=p_l,
            p_r=p_r,
            force_n=force_n,
            moment_nm=moment_nm,
            reference_point_m=reference_point_m,
            couple_policy=couple_policy,
            couple_bound_nm=couple_bound_nm,
            objective="min_cancellation",
            load_kind=load_kind,
        )
    )
    if not solution.feasible:
        raise ValueError(f"Infeasible {load_kind} min_cancellation: {solution.reason}")
    return solution


def solve_least_cancellation_hand_loads(
    p_l: Vec3Like,
    p_r: Vec3Like,
    ztcf_wrench: WrenchLike,
    zvcf_wrench: WrenchLike,
    *,
    reference_point_m: Vec3Like | None = None,
    couple_policy: str = "axial_only",
    couple_bound_nm: float | None = None,
) -> NullspaceZtcfHandLoads:
    """Allocate ZTCF, ZVCF, and total club wrenches using ``min_cancellation``."""
    left, right = _vec3_tuple(p_l), _vec3_tuple(p_r)
    ref = None if reference_point_m is None else _vec3_tuple(reference_point_m)
    f_ztcf, m_ztcf = _unpack_wrench(ztcf_wrench)
    f_zvcf, m_zvcf = _unpack_wrench(zvcf_wrench)
    f_tot = (f_ztcf[0] + f_zvcf[0], f_ztcf[1] + f_zvcf[1], f_ztcf[2] + f_zvcf[2])
    m_tot = (m_ztcf[0] + m_zvcf[0], m_ztcf[1] + m_zvcf[1], m_ztcf[2] + m_zvcf[2])
    return NullspaceZtcfHandLoads(
        p_l=left,
        p_r=right,
        ztcf=_solve_part(
            left, right, f_ztcf, m_ztcf, "ztcf", ref, couple_policy, couple_bound_nm
        ),
        zvcf=_solve_part(
            left, right, f_zvcf, m_zvcf, "zvcf", ref, couple_policy, couple_bound_nm
        ),
        total=_solve_part(
            left, right, f_tot, m_tot, "total", ref, couple_policy, couple_bound_nm
        ),
    )


def _torque_arcs(
    loads: NullspaceZtcfHandLoads, style: ForceGlyphStyle
) -> tuple[TorqueArcGlyph, ...]:
    """Build 3D torque arc glyphs for lead and trail hand couples."""
    specs = (
        ("grip:lead_ztcf", "lead_hand", loads.p_l, loads.ztcf.m_l_nm),
        ("grip:lead_zvcf", "lead_hand", loads.p_l, loads.zvcf.m_l_nm),
        ("grip:trail_ztcf", "trail_hand", loads.p_r, loads.ztcf.m_r_nm),
        ("grip:trail_zvcf", "trail_hand", loads.p_r, loads.zvcf.m_r_nm),
    )
    wrenches = tuple(
        OverlayWrench(
            WrenchKind.GRIP, label, body, pt, torque_nm=trq, source="nullspace_ztcf"
        )
        for label, body, pt, trq in specs
        if trq is not None
    )
    if not wrenches:
        return ()
    return build_glyphs(
        ForceTorqueFrame(0.0, "nullspace_ztcf", wrenches), style
    ).torque_arcs


def nullspace_ztcf_glyphs(
    loads: NullspaceZtcfHandLoads,
    style: ForceGlyphStyle,
    *,
    view: str = "tip_to_tail",
    gain: float = 1.0,
    show_torque_arcs: bool = True,
) -> tuple[ArrowGlyph | TorqueArcGlyph, ...]:
    """Convert :class:`NullspaceZtcfHandLoads` into 3D ``ArrowGlyph`` & ``TorqueArcGlyph``."""
    reach = replace(style, max_length_m=style.max_length_m * float(gain))
    looks = hand_styles()
    out: list[ArrowGlyph | TorqueArcGlyph] = []
    for hand_key, prefix, point, f_drift, f_ctrl in (
        ("lead", "Lead", loads.p_l, loads.ztcf.f_l_n, loads.zvcf.f_l_n),
        ("trail", "Trail", loads.p_r, loads.ztcf.f_r_n, loads.zvcf.f_r_n),
    ):
        if f_drift is not None and f_ctrl is not None:
            out.extend(
                part_arrows(
                    point,
                    f_drift,
                    f_ctrl,
                    reach,
                    view,
                    "force",
                    looks[hand_key],
                    prefix,
                )
            )
    if show_torque_arcs:
        out.extend(_torque_arcs(loads, style))
    return tuple(out)


def build_nullspace_ztcf_3d_overlay_feed(
    swing: Any,
    style: ForceGlyphStyle | None = None,
    *,
    base_frame_at: Callable[[int], ForceTorqueFrame] | None = None,
    view: str = "tip_to_tail",
    gain: float = 1.0,
    couple_policy: str = "axial_only",
    provider: SplitProvider | None = None,
) -> OverlayFeed:
    """Build an :class:`OverlayFeed` with strict Pinocchio ZTCF/ZVCF + min_cancellation."""
    require_pinocchio_rnea()
    bundle = swing.bundle
    if not np.any(np.asarray(bundle.efforts)):
        raise ValueError(
            "Strict ZTCF/ZVCF requires a dynamics bundle with efforts; "
            "kinematic replay is refused (run the kinetic match first)."
        )
    q, v, tau = _states(swing)
    if provider is None:
        if "closure" not in json.loads(bundle.spec_bytes):
            raise ValueError("The specification declares no hand-club closure.")
        provider = split_provider(bundle.spec_bytes, tuple(bundle.coordinate_order))

    glyph_style = style or default_glyph_style()
    cache: dict[int, tuple[ArrowGlyph | TorqueArcGlyph, ...]] = {}

    def extra_arrows(index: int) -> tuple[ArrowGlyph | TorqueArcGlyph, ...]:
        k = min(max(int(index), 0), q.shape[0] - 1)
        if k not in cache:
            parts = {
                p: provider.club_load(q[k], rates, a, grav)
                for p, rates, a, _lam, grav in part_states(
                    provider.provider, q[k], v[k], tau[k]
                )
            }
            _, p_r = provider.frame_at(q[k])
            loads = solve_least_cancellation_hand_loads(
                provider.lead_point(q[k]),
                p_r,
                parts["ztcf"],
                parts["zvcf"],
                reference_point_m=(0.0, 0.0, 0.0),
                couple_policy=couple_policy,
            )
            cache[k] = nullspace_ztcf_glyphs(loads, glyph_style, view=view, gain=gain)
        return cache[k]

    frame_fn = base_frame_at or (
        lambda i: ForceTorqueFrame(float(i) * float(bundle.dt_s), "pinocchio", ())
    )
    return OverlayFeed(
        frame_at=frame_fn,
        style=glyph_style,
        extra_arrows=extra_arrows,
        extra_legend=LEGEND,
        colour_key=hands_colour_key(view, ("lead", "trail")),
    )
