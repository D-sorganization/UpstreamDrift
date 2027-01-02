"""Canonical-state → C3D exporter (CC-16).

**OUTPUT-ONLY** — this module is a terminal export for downstream
biomechanical tools (e.g. Visual3D, OpenSim, Mokka).  C3D must never
be used as a lossy intermediate format inside the pipeline.

Architecture invariant: ``canonical_c3d_exporter`` must not be imported
by simulation-pipeline internals (``trace_io``, ``protocol``,
``pose_interchange``, etc.).  This constraint is asserted by the
architecture test in
``tests/unit/motion_capture/test_canonical_c3d_exporter.py``.

Typical usage::

    from src.motion_capture.canonical_c3d_exporter import export_markers_to_c3d

    # markers from Trace.markers or from FK on canonical sites
    export_markers_to_c3d(
        markers=trace.markers,   # shape (T, n_markers, 3) [m]
        marker_names=site_names,
        sample_rate=200.0,
        output_path="results/swing_export.c3d",
    )
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from typing_extensions import Unpack  # noqa: UP035 - py3.10 (#18565)

from src.shared.python.data_io.native_dll_guard import import_ezc3d
from src.shared.python.motion_pipeline.coordinate_frame import (
    CANONICAL_ZUP_FRAME,
    CoordinateFrameSpec,
    CoordinateFrameConflictError,
    CoordinateFrameValidationError,
    validate_frame_metadata,
    normalize_signed_axis,
)

__all__ = ["C3DExportOptions", "export_markers_to_c3d"]

logger = logging.getLogger(__name__)


class C3DExportOptions(TypedDict, total=False):
    """Optional keyword arguments for :func:`export_markers_to_c3d`."""

    up_axis: str
    source_frame: CoordinateFrameSpec | None
    export_frame: CoordinateFrameSpec | None
    triad_parameters: dict[str, list[str] | list[float]] | None


_ALLOWED_EXPORT_OPTIONS = frozenset(C3DExportOptions.__annotations__)


def _require_float32_range(coords: np.ndarray) -> None:
    """C3D stores float32 coordinates, so refuse values it cannot hold."""
    if np.isinf(coords).any():
        raise ValueError("C3D coordinates must be finite or missing (NaN)")
    with np.errstate(over="ignore", invalid="ignore"):
        narrowed: np.ndarray = coords.astype(np.float32)
    if not np.isfinite(narrowed)[np.isfinite(coords)].all():
        raise ValueError(
            "C3D stores float32 coordinates; a marker value overflows float32"
        )


def _validate_c3d_export_preconditions(
    markers: np.ndarray,
    marker_names: list[str],
    sample_rate: float,
    up_axis: str,
    units: str,
    output_path: str | Path,
    source_frame: CoordinateFrameSpec | None = None,
    export_frame: CoordinateFrameSpec | None = None,
) -> Path:
    """Validate all DbC preconditions before C3D export."""
    if not isinstance(markers, np.ndarray):
        raise TypeError(
            f"markers must be a numpy.ndarray, got {type(markers).__name__!r}"
        )
    if markers.ndim != 3 or markers.shape[2] != 3:
        raise ValueError(
            f"markers must have shape (T, n_markers, 3), got {markers.shape!r}"
        )
    n_frames, n_markers, _ = markers.shape
    if n_frames < 1:
        raise ValueError(
            f"markers must contain at least one frame (T >= 1), got T={n_frames}"
        )
    if n_markers < 1:
        raise ValueError(
            f"markers must contain at least one marker (n_markers >= 1), "
            f"got n_markers={n_markers}"
        )
    _require_float32_range(markers)
    if len(marker_names) != n_markers:
        raise ValueError(
            f"len(marker_names)={len(marker_names)!r} does not match "
            f"markers.shape[1]={n_markers!r}"
        )
    if not isinstance(sample_rate, (int, float)) or sample_rate <= 0.0:
        raise ValueError(f"sample_rate must be a positive number, got {sample_rate!r}")
    if source_frame is not None and not isinstance(source_frame, CoordinateFrameSpec):
        raise CoordinateFrameValidationError(
            f"source_frame must be a CoordinateFrameSpec, got {type(source_frame).__name__!r}"
        )
    if export_frame is not None and not isinstance(export_frame, CoordinateFrameSpec):
        raise CoordinateFrameValidationError(
            f"export_frame must be a CoordinateFrameSpec, got {type(export_frame).__name__!r}"
        )
    if up_axis not in ("y", "z"):
        raise CoordinateFrameValidationError(f"Invalid up_axis {up_axis!r}")
    if not isinstance(units, str) or units.lower() not in ("m", "mm"):
        raise CoordinateFrameValidationError(f"Invalid units {units!r}")

    dest = Path(output_path)
    if not dest.parent.exists():
        raise FileNotFoundError(f"Output directory does not exist: {dest.parent}")
    return dest


def _axis_short_label(axis: str) -> str:
    return axis.removeprefix("+")


def _populate_c3d_data(
    c: Any,
    coords: np.ndarray,
    is_nan: np.ndarray,
    marker_names: list[str],
    sample_rate: float,
    norm_units: str,
    src_label: str,
    dst_frame: CoordinateFrameSpec,
) -> None:
    """Populate parameters, truthful screen axes, point arrays, and residuals."""
    n_frames, n_markers, _ = coords.shape
    screen_params = dst_frame.c3d_screen_parameters(norm_units)
    c["parameters"]["POINT"]["RATE"]["value"] = [float(sample_rate)]
    c["parameters"]["POINT"]["LABELS"]["value"] = list(marker_names)
    c["parameters"]["POINT"]["UNITS"]["value"] = screen_params["UNITS"]
    c.add_parameter("POINT", "X_SCREEN", screen_params["X_SCREEN"])
    c.add_parameter("POINT", "Y_SCREEN", screen_params["Y_SCREEN"])

    # Register parameters through ezc3d so new groups carry the metadata
    # required by the native writer, including the group description.
    out_up_label = _axis_short_label(dst_frame.up_axis)
    c.add_parameter(
        "POINT",
        "DESCRIPTIONS",
        [f"up_axis={out_up_label} (source={src_label})" for _ in marker_names],
    )
    c.add_parameter("AXIS_CONVENTION", "UP_AXIS", [out_up_label])

    # Point data with homogeneous 4th row
    data_xyz = np.transpose(coords, (2, 1, 0))  # (3, n_markers, T)
    homogeneous = np.ones((1, n_markers, n_frames), dtype=np.float64)
    c["data"]["points"] = np.concatenate([data_xyz, homogeneous], axis=0)

    # Residuals: valid = 0.0, NaN/missing = -1.0
    residuals = np.where(is_nan.T[np.newaxis, :, :], -1.0, 0.0).astype(np.float64)
    if "meta_points" not in c["data"]:
        c["data"]["meta_points"] = {}
    c["data"]["meta_points"]["residuals"] = residuals


def export_markers_to_c3d(
    markers: np.ndarray,
    marker_names: list[str],
    sample_rate: float,
    output_path: str | Path,
    *,
    units: str = "m",
    **options: Unpack[C3DExportOptions],
) -> Path:
    """Export marker position data to a C3D file with truthful axis metadata."""
    unknown = set(options) - _ALLOWED_EXPORT_OPTIONS
    if unknown:
        bad = sorted(unknown)[0]
        raise TypeError(
            f"export_markers_to_c3d() got an unexpected keyword argument {bad!r}"
        )
    source_frame = options.get("source_frame")
    export_frame = options.get("export_frame")
    triad_parameters = options.get("triad_parameters")
    validate_frame_metadata(triad_parameters)
    up_axis = options.get("up_axis", "z")
    if not isinstance(up_axis, str):
        raise CoordinateFrameValidationError("Invalid up_axis")
    up_axis = up_axis.strip().lower().removeprefix("+")
    dest = _validate_c3d_export_preconditions(
        markers,
        marker_names,
        sample_rate,
        up_axis,
        units,
        output_path,
        source_frame=source_frame,
        export_frame=export_frame,
    )
    norm_units = units.lower()

    if source_frame is not None:
        if "up_axis" in options and source_frame.up_axis != "+" + up_axis.upper():
            raise CoordinateFrameConflictError("up_axis conflicts with source_frame")
        src_spec = source_frame
        src_label = _axis_short_label(source_frame.up_axis)
    else:
        norm_up_axis = up_axis.lower()
        src_spec = CoordinateFrameSpec(
            up_axis="+Y" if norm_up_axis == "y" else "+Z",
            target_axis="+X",
        )
        src_label = up_axis.upper()
    dst_spec = export_frame if export_frame is not None else CANONICAL_ZUP_FRAME

    screens = dst_spec.c3d_screen_parameters()
    for key, values in (triad_parameters or {}).items():
        axis = key.upper().removeprefix("POINT:")
        if axis in ("X_SCREEN", "Y_SCREEN"):
            match values:
                case [str(token)]:
                    if normalize_signed_axis(token) != screens[axis][0]:
                        raise CoordinateFrameConflictError(
                            f"{key} conflicts with export_frame"
                        )
                case _:
                    raise CoordinateFrameValidationError(f"Invalid {key}")
    try:
        ezc3d = import_ezc3d()
    except ModuleNotFoundError as exc:
        raise ImportError(
            "ezc3d is required for C3D export. "
            "Install it with: pip install 'upstream-drift[c3d]' "
            "(or: pip install 'ezc3d>=1.5.0')"
        ) from exc

    is_nan = np.isnan(markers).any(axis=-1)
    coords = src_spec.transform_points(
        np.where(is_nan[..., None], 0, markers), target=dst_spec
    )
    if norm_units == "mm":
        coords = coords * 1000.0
    _require_float32_range(coords)

    c = ezc3d.c3d()
    _populate_c3d_data(
        c, coords, is_nan, marker_names, sample_rate, norm_units, src_label, dst_spec
    )

    for key, values in (triad_parameters or {}).items():
        c.add_parameter("UD_TRIAD", key, values)
    c.write(str(dest))
    logger.info(
        "Exported %d-frame C3D (%d markers) → %s",
        markers.shape[0],
        markers.shape[1],
        dest,
    )
    return dest.resolve()
