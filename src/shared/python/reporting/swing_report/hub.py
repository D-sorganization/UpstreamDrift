"""Opt-in capture analysis, separate from engine output policy (#17829)."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.biomechanics.frames import (
    CLUB_FRAME,
    ISP_FRAME,
    LOAD_WINDOW_SAMPLES,
    ClubKinematics,
    ClubWrench,
    compute_reference_frames,
)

from .manifest import SwingReportManifest, _check_json

Array = NDArray[np.float64]


def _crossing(times: Array, plots: list[Array], normals: Array) -> dict[str, Any]:
    """First sign change about a locally continuous ISP normal, including exact zero."""
    release = plots[1][:, 2]
    left = None
    for i, value in enumerate(release):
        if not np.isfinite(value):
            left = None
            continue
        if i and not (normals[i] @ normals[i - 1] > 0):
            left = None
        if value == 0:
            continue
        if left is not None and np.sign(value) != np.sign(release[left]):
            if i == left + 1:
                fraction = release[left] / (release[left] - value)
                row = left
            else:
                row, fraction = left + 1, 0.0

            def at(x: Array, row: int = row, fraction: float = fraction) -> Any:
                return (x[row] + fraction * (x[row + 1] - x[row])).tolist()

            return {"reversal": at(times), "values": [at(p) for p in plots]}
        left = i
    return {"reversal": None, "values": None}


def _array(samples: dict, key: str) -> Array:
    data = np.asarray(samples.get(key))
    if data.dtype.kind not in "iuf":
        raise ValueError(f"Expected numeric {key}")
    return data.astype(float)


def hub_report(
    manifest: SwingReportManifest, samples: dict, *, smooth_loads: bool = False
) -> dict[str, Any]:
    """Return JSON-ready world geometry and dual-frame series over Top to Impact."""
    _check_json(samples)
    if not isinstance(samples, dict) or samples.get("frame") != "world_Zup":
        raise ValueError("Expected world_Zup grip samples")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            return _project(manifest, samples, smooth_loads=smooth_loads)
        except (FloatingPointError, np.linalg.LinAlgError) as exc:
            raise ValueError("Unresolved grip geometry or load") from exc


def _project(
    manifest: SwingReportManifest, samples: dict, *, smooth_loads: bool = False
) -> dict[str, Any]:
    times = _array(samples, "times_s")
    dt = manifest.clock["dt_ms"]
    start, stop = (manifest.events[e]["elapsed_ms"] for e in ("Top", "Impact"))
    ms = times * 1000
    if (
        ms.ndim != 1
        or ms.size < 3
        or ms[0] < 0
        or ms[0] > start + 1e-8
        or ms[-1] < stop - 1e-8
        or np.max(np.diff(ms)) > dt + 1e-8
    ):
        raise ValueError("Samples must span Top to Impact at manifest cadence")
    mask = (ms >= start - 1e-8) & (ms <= stop + 1e-8)
    if smooth_loads and np.count_nonzero(ms < start - 1e-8) < LOAD_WINDOW_SAMPLES // 2:
        raise ValueError("Need seven samples before Top for the centered fit")
    body = _array(samples, "segments_m")
    shape = body.shape
    if len(shape) != 4 or shape[0] != ms.size or shape[2:] != (2, 3) or not shape[1]:
        raise ValueError("Expected player segments_m (frames, links, 2, 3)")
    fields = (
        "grip_hub_m",
        "clubhead_m",
        "clubhead_velocity_m_s",
        "clubhead_acceleration_m_s2",
        "face_normal",
        "force_n",
        "torque_nm",
        "point_m",
    )
    if set(samples) != {"frame", "times_s", "segments_m", *fields}:
        raise ValueError("Expected only the documented SI grip channels")
    vectors = [_array(samples, key) for key in fields]
    if any(v.shape != (times.size, 3) for v in vectors):
        raise ValueError("Expected one XYZ triple per sample")
    hub, head, vel, acc, face, force, torque, point = vectors
    dto = compute_reference_frames(
        ClubKinematics(times, hub, head, vel, acc, head - hub, face),
        ClubWrench(force, torque, point),
        fsp_mask=mask,
        smooth_impact_s=stop / 1000 if smooth_loads else None,
    )
    force = dto.origin_force_world_n
    normals = dto.isp_normal_world[mask]
    plots = [
        dto.series(frame, quantity)[mask]
        for frame in (ISP_FRAME, CLUB_FRAME)
        for quantity in ("force_n", "torque_nm")
    ]
    relative = ms[mask] - stop
    loads = np.column_stack(
        [np.linalg.norm(v[mask], axis=1) for v in (force, dto.origin_torque_world_nm)]
    )
    radius = max(
        np.linalg.norm((head - hub)[mask], axis=-1).max(),
        np.linalg.norm(body[mask] - hub[mask, None, None, :], axis=-1).max(),
    )
    return {
        **({"smooth_loads": True} if smooth_loads else {}),
        "lateral": "Toe" if manifest.handedness == "left" else "Heel",
        "radius": float(radius),
        "loads": loads.tolist(),
        "ms": relative.tolist(),
        "dt": dt,
        "hub": hub[mask].tolist(),
        "head": head[mask].tolist(),
        "body": body[mask].tolist(),
        "force": force[mask].tolist(),
        "couple": dto.origin_torque_world_nm[mask].tolist(),
        "plots": [
            [
                row.tolist() if valid else None
                for row, valid in zip(p, dto.isp_valid[mask], strict=True)
            ]
            if j < 2
            else p.tolist()
            for j, p in enumerate(plots)
        ],
        **_crossing(relative, plots, normals),
    }
