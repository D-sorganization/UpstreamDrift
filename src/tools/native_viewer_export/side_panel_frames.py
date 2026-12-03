"""Grip-hub reference frames feeding the side-panel charts (#16082 Phase 2).

Wires Lane B's frame engine (:mod:`src.shared.python.biomechanics.frames`,
#16090) into the side-panel compositor (#16092) of the MuJoCo export. The 3D
render is untouched: the panel is a column beside it, and every value it draws
is a component this module copies out of the engine's
:class:`~src.shared.python.biomechanics.frames.ReferenceFrameDTO`.

Sources, on the swing's own source samples. The engine needs ``dt <= 1/60 s``,
so its grid is a uniform source stride no coarser than that (a source slower
than 60 fps is reported unavailable, never resampled); the chart rows are then
thinned to the panel's sample cap.

* club kinematics from MuJoCo forward kinematics of the spec club
  (:class:`~src.tools.native_viewer_export.club_pose.ClubPoseModel`): grip-hub
  origin ``O_h`` at the hands' midpoint, face centre, face normal, and the shaft
  axis from the hub to the face centre; clubhead velocity and acceleration are
  central differences of the face centre on the full source grid;
* the net grip wrench of the overlay feed (``grip_analyses``): net force and
  couple about the grip midpoint, moved exactly to ``O_h`` by the engine.

Honest gaps, never zeros: a sample whose grip solve is unavailable has its
force and torque components reported as ``None`` (the engine needs finite
input, so it computes those rows from a zero placeholder that is never shown);
MacKenzie-Nesbit components are NaN wherever the engine's ``isp_valid`` is
false, which the compositor draws as a gap.

Catalog axes map to the engine's report order: ``in`` / ``out`` / ``about`` to
``in_path_tangent`` / ``in_plane_inward`` / ``out_of_plane`` (the torque along
the binormal is the "about" component, spec ``sec:isp``), and ``shaft`` /
``toe_heel`` / ``face`` to ``shaft_axis`` / ``toe_heel`` / ``face_normal``.

Published convention (the reference requires callers to state it, see
``docs/research/grip_hub_reference_frames``): hub ``O_h`` =
``ClubPoseModel.grip_midpoint_world``; shaft = hub to face centre; normal =
``face_world().normal``. The engine builds ``e2 = e3 x e1`` =
``unit(face_normal x shaft)``, while ``club_pose`` defines ``grip = toe x
normal`` toward the crown and refuses ``shaft`` as that line, so
``shaft . grip < 0`` for every club and ``e2 = unit(shaft . grip * toe -
shaft . toe * grip)`` leans heel-ward: ``toe_heel > 0`` is heel-ward and
``toe_heel < 0`` is toeward (``e2 . toe`` is -0.794 on the anthropomorphic
driver, -0.824 on its iron 7). ``face_world().toe`` is returned by the model and
deliberately unused here, because the plotted triple is the engine's: making
``+e2`` toeward would either rename the ``face`` column or reverse
``shaft_axis``, which the panel draws by default. The two ``toe_heel`` tests in
``test_side_panel_frames_16082.py`` bind this paragraph to the drawn series.
"""

from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.biomechanics.frames import (
    CLUB_FRAME,
    ISP_FRAME,
    ClubKinematics,
    ClubWrench,
    ReferenceFrameDTO,
    compute_reference_frames,
    meets_frame_rate,
)
from src.tools.native_viewer_export.inset_strip import MAX_SAMPLES, _source_indices
from src.tools.native_viewer_export.side_panel_compositor import (
    SidePanelCompositor,
    SidePanelConfig,
)

__all__ = [
    "AXIS_COLUMNS",
    "MAX_SAMPLES",
    "engine_rows",
    "club_kinematics",
    "draw_all",
    "frame_records",
    "side_panel_config",
    "grip_wrench",
    "manifest_record",
    "side_panel_dto",
    "with_panel",
]

#: catalog frame key -> (engine frame id, catalog axes in engine column order)
AXIS_COLUMNS = MappingProxyType(
    {
        "isp": (ISP_FRAME, ("in", "out", "about")),
        "club": (CLUB_FRAME, ("shaft", "toe_heel", "face")),
    }
)
#: catalog quantity -> engine quantity
_QUANTITY = MappingProxyType(
    {"force": "force_n", "torque": "torque_nm", "velocity": "velocity_m_s"}
)
_WRENCH_QUANTITIES = frozenset({"force", "torque"})
NO_GRIP = "side panel unavailable: the grip overlay is not enabled"
SLOW_SOURCE = "side panel unavailable: source samples are slower than 60 fps"
SHORT_SOURCE = "side panel unavailable: the clip has fewer than 3 source samples"


def side_panel_config(text: str | None) -> SidePanelConfig | None:
    """The ``--side-panel`` value as a config: ``None`` off, ``default`` or ids."""
    if text is None:
        return None
    ids = tuple(part.strip() for part in text.split(",") if part.strip())
    if not ids:
        raise ValueError("--side-panel needs 'default' or at least one series id")
    return SidePanelConfig() if ids == ("default",) else SidePanelConfig(series=ids)


def frame_records(
    dto: ReferenceFrameDTO, wrench_valid: NDArray[np.bool_] | None = None
) -> list[dict[str, Any]]:
    """One side-panel record per DTO sample, components keyed by catalog id.

    ``wrench_valid`` marks samples whose grip wrench was measured; force and
    torque components of the other samples are ``None`` (not reported).
    """
    n = int(dto.times_s.size)
    valid = np.ones(n, bool) if wrench_valid is None else np.asarray(wrench_valid)
    if valid.shape != (n,):
        raise ValueError(f"wrench_valid must have shape ({n},), got {valid.shape}")
    columns: dict[str, NDArray[np.float64]] = {}
    for key, (frame, axes) in AXIS_COLUMNS.items():
        for quantity, engine_quantity in _QUANTITY.items():
            values = dto.series(frame, engine_quantity)
            for col, axis in enumerate(axes):
                columns[f"{quantity}_{key}_{axis}"] = values[:, col]
    records = []
    for i in range(n):
        components = {
            sid: (
                None
                if not valid[i] and sid.split("_", 1)[0] in _WRENCH_QUANTITIES
                else float(vals[i])
            )
            for sid, vals in columns.items()
        }
        records.append(
            {
                "time_s": float(dto.times_s[i]),
                "isp_valid": bool(dto.isp_valid[i]),
                "components": components,
            }
        )
    return records


def club_kinematics(model: Any, swing: Any, rows: NDArray[np.int64]) -> ClubKinematics:
    """World club kinematics of ``swing`` at source ``rows`` (FK of ``model``)."""
    names = swing.bundle.coordinate_order
    times = np.asarray(swing.source_times_s, dtype=float)
    hub, head, normal = [], [], []
    for q in swing.q:
        coords = dict(zip(names, map(float, q), strict=True))
        face = model.face_world(coords)
        hub.append(model.grip_midpoint_world(coords))
        head.append(face.centre_m)
        normal.append(face.normal)
    hub_m, head_m = np.asarray(hub, float), np.asarray(head, float)
    vel = np.gradient(head_m, times, axis=0)
    acc = np.gradient(vel, times, axis=0)
    return ClubKinematics(
        times_s=times[rows],
        grip_hub_m=hub_m[rows],
        clubhead_m=head_m[rows],
        clubhead_velocity_m_s=vel[rows],
        clubhead_acceleration_m_s2=acc[rows],
        shaft_axis=(head_m - hub_m)[rows],
        face_normal=np.asarray(normal, float)[rows],
    )


def grip_wrench(
    analyses: list[Any], hub_m: NDArray[np.float64]
) -> tuple[ClubWrench, NDArray[np.bool_]]:
    """Net grip wrench at the grip midpoint, and which samples were measured.

    Unmeasured samples carry a zero placeholder at ``O_h`` so the engine gets
    finite input; :func:`frame_records` reports them as ``None``.
    """
    n = len(analyses)
    force, torque, point = np.zeros((n, 3)), np.zeros((n, 3)), np.array(hub_m)
    valid = np.zeros(n, bool)
    for i, a in enumerate(analyses):
        parts = (a.net_force_n, a.couple_at_midpoint_nm, a.midpoint_m)
        if any(p is None for p in parts):
            continue
        force[i], torque[i], point[i] = (np.asarray(p, float) for p in parts)
        valid[i] = bool(np.all(np.isfinite(np.r_[force[i], torque[i], point[i]])))
        if not valid[i]:
            force[i], torque[i], point[i] = 0.0, 0.0, hub_m[i]
    return ClubWrench(force_n=force, torque_nm=torque, point_m=point), valid


def _fsp_mask(kin: ClubKinematics, impact_s: float | None) -> NDArray[np.bool_]:
    """Downswing samples (top of backswing to impact) for the global FSP."""
    from src.shared.python.model_appearance.club_face import top_of_backswing_index

    times = np.asarray(kin.times_s, float)
    try:
        top = top_of_backswing_index(times, np.asarray(kin.clubhead_m, float))
    except ValueError:
        top = 0
    end = times[-1] if impact_s is None else impact_s
    before = times <= end
    mask = (np.arange(times.size) >= top) & before
    if mask.sum() >= 3:
        return mask
    return before if before.sum() >= 3 else np.ones(times.size, bool)


def engine_rows(times_s: NDArray[np.float64]) -> NDArray[np.int64] | None:
    """Uniform-stride source rows meeting the engine rate, near the chart cap.

    The stride is the coarsest that reaches ``MAX_SAMPLES`` rows without a
    gap above ``MAX_DT_S``; ``None`` when even every source row is too sparse.
    """
    n = times_s.size
    for stride in range(max(1, -(-(n - 1) // (MAX_SAMPLES - 1))), 0, -1):
        rows = np.unique(np.r_[np.arange(0, n, stride), n - 1])
        if meets_frame_rate(times_s[rows]):
            return rows
    return None


def side_panel_dto(
    swing: Any, feed: Any, impact_s: float | None, model: Any = None
) -> list[dict[str, Any]] | str:
    """Side-panel records for ``swing``, or the reason they are unavailable."""
    analyses_of = getattr(feed, "grip_analyses", None)
    if analyses_of is None:
        return NO_GRIP
    if model is None:
        from src.tools.native_viewer_export.club_pose import ClubPoseModel

        model = ClubPoseModel(swing.bundle.spec_bytes)
    times = np.asarray(swing.source_times_s, dtype=float)
    if times.size < 3:  # the frame engine needs 3 samples for a derivative
        return SHORT_SOURCE
    rows = engine_rows(times)
    if rows is None:
        return SLOW_SOURCE
    kin = club_kinematics(model, swing, rows)
    wrench, valid = grip_wrench(
        analyses_of([int(i) for i in rows]), np.asarray(kin.grip_hub_m)
    )
    dto = compute_reference_frames(kin, wrench, fsp_mask=_fsp_mask(kin, impact_s))
    records = frame_records(dto, valid)
    return [records[i] for i in _source_indices(len(records))]


def with_panel(overlays: Any, swing: Any, settings: Any, feed: Any) -> Any:
    """``overlays`` carrying the side panel when ``settings.side_panel`` is set.

    The panel slot holds a :class:`SidePanelCompositor`, or the reason string
    when no records can be built (drawn as nothing, recorded in the manifest).
    """
    config = settings.side_panel
    if config is None:
        return overlays
    if not isinstance(config, SidePanelConfig):
        raise TypeError("side_panel must be a SidePanelConfig or None")
    from src.tools.native_viewer_export.core import ClipOverlays, impact_time_s

    impact = impact_time_s(swing, settings)
    dto = side_panel_dto(swing, feed, impact) if feed is not None else NO_GRIP
    panel: SidePanelCompositor | str = (
        dto
        if isinstance(dto, str)
        else SidePanelCompositor(dto, config, impact_time_s=impact)
    )
    return replace(overlays or ClipOverlays(), side_panel=panel)


def draw_all(overlays: Any, t_s: float, outputs: dict[str, Any]) -> dict[str, Any]:
    """``outputs`` widened by the side panel at swing time ``t_s`` (if any)."""
    panel = None if overlays is None else overlays.side_panel
    if not isinstance(panel, SidePanelCompositor):
        return outputs
    return {name: panel.compose(frame, t_s) for name, frame in outputs.items()}


def manifest_record(overlays: Any) -> dict[str, Any] | str | None:
    """The panel's manifest record, its unavailable reason, or None when off."""
    panel = None if overlays is None else overlays.side_panel
    return panel.record() if isinstance(panel, SidePanelCompositor) else panel
