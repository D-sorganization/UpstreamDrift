"""C3D marker-trajectory adapter.

Primary parser is the Rust ``upstream_mocap_io`` wheel (see
``rust_core/upstream-mocap-io/``); if that wheel is not available we fall
back to ``ezc3d`` (an optional Python dependency). If neither is installed
the adapter still imports cleanly but reports ``supports() == False``.

Issue #5213 — native C3D / BVH / TRC adapters via Rust.
"""

from __future__ import annotations

import importlib.util
import math
import logging
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from src.shared.python.data_io.native_dll_guard import import_ezc3d
from src.shared.python.motion_pipeline.contracts import (
    Calibration,
    CoordinateFrameValidationError,
    Marker,
    MarkerFrame,
    MarkerTrajectory,
    resolve_coordinate_frame,
)
from src.shared.python.motion_pipeline.sources.base import (
    AdapterContractError,
    MocapSourceAdapter,
    SourceMetadata,
)
from src.shared.python.motion_pipeline.sources._marker_coordinates import (
    has_nan_coordinate,
)
from src.shared.python.motion_pipeline.sources._unit_contracts import (
    normalize_spatial_units,
    require_rust_prescaled_units_are_trusted,
    resolve_fps,
)
from src.shared.python.motion_pipeline.sources.registry import register_adapter

logger = logging.getLogger(__name__)

try:  # pragma: no cover - native wheel may not be installed in dev clones
    import upstream_mocap_io as _rust_io  # type: ignore[import-not-found]

    _HAS_RUST = True
except ImportError:  # pragma: no cover
    _rust_io = None  # type: ignore[assignment]
    _HAS_RUST = False

# ezc3d is probed, never imported, at module load (#12883): importing it here
# would claim ``ezc3d.dll`` at launcher startup and break the native OpenSim SDK.
# ``find_spec`` only locates the package; ``_load_ezc3d`` imports it on first read.
_HAS_EZC3D = importlib.util.find_spec("ezc3d") is not None


_ezc3d: Any = None  # populated on first use (tests may inject a double)


def _load_ezc3d() -> Any:
    """Import ``ezc3d`` on first use; a DLL clash raises ``NativeDllConflictError``."""
    global _ezc3d
    if _ezc3d is None:
        _ezc3d = import_ezc3d()
    return _ezc3d


_HAS_C3D_BACKEND = _HAS_RUST or _HAS_EZC3D


def _validated_labels(raw: Iterable[object]) -> list[str]:
    labels = [str(label).strip() for label in raw]
    if (
        not labels
        or any(not label for label in labels)
        or len(set(labels)) != len(labels)
    ):
        raise AdapterContractError("C3D labels must be non-empty and unique")
    return labels


def _normalize_rust_events(raw_events: object) -> list[dict[str, object]]:
    """Return JSON-serializable C3D events from the Rust parser payload."""
    if not isinstance(raw_events, Iterable):
        return []
    events: list[dict[str, object]] = []
    for raw_event in raw_events:
        if not isinstance(raw_event, Mapping):
            continue
        label = str(raw_event.get("label", "")).strip()
        if not label:
            continue
        time_s = float(raw_event.get("time_s", 0.0))
        if not math.isfinite(time_s):
            continue
        events.append(
            {
                "label": label,
                "context": str(raw_event.get("context", "")).strip(),
                "time_s": time_s,
            }
        )
    return events


def _normalize_rust_analog(raw_analog: object) -> dict[str, object] | None:
    """Return JSON-serializable analog metadata from the Rust parser payload."""
    if not isinstance(raw_analog, Mapping):
        return None
    return {
        "labels": [str(label).strip() for label in raw_analog.get("labels", [])],
        "units": [str(unit).strip() for unit in raw_analog.get("units", [])],
        "n_frames": int(raw_analog.get("n_frames", 0)),
        "samples_per_frame": int(raw_analog.get("samples_per_frame", 0)),
        "n_channels": int(raw_analog.get("n_channels", 0)),
        "rate": float(raw_analog.get("rate", 0.0)),
    }


def _normalize_rust_force_platforms(
    raw_platforms: object,
) -> list[dict[str, object]]:
    """Return JSON-serializable force-platform metadata from Rust payloads."""
    if not isinstance(raw_platforms, Iterable):
        return []
    platforms: list[dict[str, object]] = []
    for raw_platform in raw_platforms:
        if not isinstance(raw_platform, Mapping):
            continue
        platforms.append(
            {
                "type": int(raw_platform.get("type", 0)),
                "channels": [
                    int(channel) for channel in raw_platform.get("channels", [])
                ],
                "corners": [
                    [float(coord) for coord in corner]
                    for corner in raw_platform.get("corners", [])
                ],
                "origin": [
                    float(coord) for coord in raw_platform.get("origin", [0, 0, 0])
                ],
            }
        )
    return platforms


def _build_ezc3d_frames(
    points: Any,
    residuals: Any,
    labels: list[str],
    fps: float,
    scale: float,
) -> list[MarkerFrame]:
    """Build MarkerFrame sequence from ezc3d XYZ1 points and optional residuals."""
    n_frames = int(points.shape[2])
    n_labelled_markers = len(labels)
    # Bypass pydantic validation on the inner Marker objects via
    # model_construct: coordinates are already known-finite (checked
    # per-frame below via has_nan_coordinate) and residual/occluded use
    # their model defaults, so validation would be redundant. Slicing a
    # whole frame at once (instead of scalar-indexing the strided
    # (4, M, N) array per marker) avoids ~3x redundant strided reads per
    # marker. This mirrors the ≥10x-faster pattern documented on the
    # Rust ingestion path (`_load_via_rust` below).
    marker_ctor = Marker.model_construct
    frames: list[MarkerFrame] = []
    for fi in range(n_frames):
        xs = points[0, :n_labelled_markers, fi] * scale
        ys = points[1, :n_labelled_markers, fi] * scale
        zs = points[2, :n_labelled_markers, fi] * scale
        markers: dict[str, Marker] = {}
        for mi, name in enumerate(labels):
            x = float(xs[mi])
            y = float(ys[mi])
            z = float(zs[mi])
            # ezc3d points are XYZ1 homogeneous coordinates. Residuals
            # live in meta_points, not in the fourth coordinate row.
            residual = float(residuals[0, mi, fi]) if residuals is not None else 0.0
            if (
                has_nan_coordinate(x, y, z)
                or residual < 0
                or not math.isfinite(residual)
            ):
                continue
            markers[name] = marker_ctor(
                name=name, x=x, y=y, z=z, residual=None, occluded=False
            )
        frames.append(MarkerFrame(timestamp=fi / fps, markers=markers, frame_index=fi))
    return frames


def _optional_screen_value(raw: object) -> str | None:
    """Normalize an optional C3D X_SCREEN / Y_SCREEN scalar string."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise CoordinateFrameValidationError("Invalid screen parameter")
    text = raw.strip()
    return text or None


def _resolve_c3d_frame_metadata(
    pts_tn3: Any,
    labels: list[str],
    *,
    x_screen: str | None,
    y_screen: str | None,
    path: Path,
    screen_declared_readable: bool = True,
) -> dict[str, Any]:
    """Resolve coordinate frame metadata identically across C3D backends."""
    frame_spec = resolve_coordinate_frame(
        pts_tn3,
        labels,
        x_screen=x_screen if screen_declared_readable else None,
        y_screen=y_screen if screen_declared_readable else None,
    )
    if frame_spec.screen_mismatch:
        logger.warning(
            "C3D %s declares Y_SCREEN=%s but anatomy indicates %s; "
            "using anatomy-inferred coordinate frame.",
            path,
            frame_spec.declared_y_screen,
            frame_spec.up_axis,
        )
    frame = frame_spec.to_dict()
    if not screen_declared_readable:
        logger.warning("Rust C3D wheel lacks screen keys; rebuild with #17951 support")
        frame.update(
            screen_mismatch=None,
            screen_params_supported=False,
            screen_params_unread=True,
        )
    return {
        "coordinate_frame": frame,
        "screen_mismatch": (
            frame_spec.screen_mismatch if screen_declared_readable else None
        ),
    }


class C3DAdapter(MocapSourceAdapter):
    """C3D file adapter using ezc3d."""

    format_name = "c3d"
    file_extensions = (".c3d",)

    @classmethod
    def supports(cls, path: Path) -> bool:
        """Return True when a C3D backend is available and path is an existing .c3d file."""
        if not _HAS_C3D_BACKEND:
            return False
        p = Path(path)
        return p.suffix.lower() in cls.file_extensions and p.exists()

    def metadata(self, path: Path) -> SourceMetadata:  # pragma: no cover
        """Read lightweight C3D header metadata without building marker frames."""
        if _HAS_RUST:
            try:
                r = _rust_io.parse_c3d(str(path))
            except (OSError, ValueError) as e:
                raise AdapterContractError(
                    f"Failed to read C3D metadata from {path}: {e}"
                ) from e
            units = str(r["units"]).strip().lower() or "mm"
            unit_contract = normalize_spatial_units(
                units,
                format_name="C3D",
                path=Path(path),
            )
            return SourceMetadata(
                format_name=self.format_name,
                fps=resolve_fps(
                    r["fps"],
                    format_name="C3D",
                    path=Path(path),
                    logger=logger,
                    allow_default=True,
                ),
                frame_count=int(r["n_frames"]),
                unit_system=unit_contract.metadata_unit_system,
                marker_set_name=None,
            )
        if not _HAS_EZC3D:
            raise RuntimeError(
                "No C3D backend available (install ezc3d, or build "
                "upstream_mocap_io locally: see CONTRIBUTING.md)"
            )
        try:
            c = _load_ezc3d().c3d(str(path))
        except OSError as e:
            raise AdapterContractError(
                f"Failed to read C3D metadata from {path}: {e}"
            ) from e
        params = c["parameters"]
        point = c["data"]["points"]
        fps = resolve_fps(
            params["POINT"]["RATE"]["value"][0],
            format_name="C3D",
            path=Path(path),
            logger=logger,
            allow_default=True,
        )
        frame_count = int(point.shape[2])
        units = (
            str(params["POINT"]["UNITS"]["value"][0]).strip().lower()
            if params["POINT"]["UNITS"]["value"]
            else "mm"
        )
        unit_contract = normalize_spatial_units(
            units,
            format_name="C3D",
            path=Path(path),
        )
        return SourceMetadata(
            format_name=self.format_name,
            fps=fps,
            frame_count=frame_count,
            unit_system=unit_contract.metadata_unit_system,
            marker_set_name=None,
        )

    def load(  # pragma: no cover
        self,
        path: Path,
        calibration: Calibration | None = None,
    ) -> MarkerTrajectory:
        """Load marker trajectories from a C3D file via the Rust or ezc3d backend."""
        if not _HAS_C3D_BACKEND:
            raise RuntimeError(
                "No C3D backend available (install ezc3d, or build "
                "upstream_mocap_io locally: see CONTRIBUTING.md)"
            )
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"C3D file not found: {p}")
        if _HAS_RUST:
            try:
                return self._load_via_rust(p, calibration)
            except AdapterContractError:
                if not _HAS_EZC3D:
                    raise
        return self._load_via_ezc3d(p, calibration)

    def load_with_declarations(self, path: Path) -> MarkerTrajectory:
        """Load points, ``POINT:UNITS`` and screen axes from the same parser.

        Always uses ``ezc3d``: installed native wheels may report empty units or
        no screen axes, so their payload cannot prove what the file declares.

        Raises:
            RuntimeError: If ``ezc3d`` is not installed.
        """
        if not _HAS_EZC3D:
            raise RuntimeError("Reading C3D unit and axis declarations needs ezc3d")
        return self._load_via_ezc3d(Path(path), None)

    def _load_via_rust(  # pragma: no cover
        self,
        p: Path,
        calibration: Calibration | None,
    ) -> MarkerTrajectory:
        try:
            r = _rust_io.parse_c3d(str(p))
        except (OSError, ValueError) as e:
            raise AdapterContractError(f"Failed to load C3D file {p}: {e}") from e
        labels = _validated_labels(r["labels"])
        positions = r["positions"]  # (n_frames, n_markers * 3) float32, meters
        n_frames = int(r["n_frames"])
        units = (str(r["units"]).strip().lower()) or "mm"
        require_rust_prescaled_units_are_trusted(
            units,
            format_name="C3D",
            path=p,
        )
        fps = resolve_fps(
            r["fps"],
            format_name="C3D",
            path=p,
            logger=logger,
            allow_default=False,
        )
        events = _normalize_rust_events(r.get("events", []))
        analog = _normalize_rust_analog(r.get("analog"))
        force_platforms = _normalize_rust_force_platforms(r.get("force_platforms", []))
        # Bypass pydantic validation on the inner Marker / MarkerFrame
        # objects via model_construct: the Rust pass already guaranteed
        # finiteness + occlusion handling. The outer MarkerTrajectory is
        # still validated by the regular constructor below. This is what
        # buys us the ≥10× speedup vs the pure-Python adapter loop.
        marker_ctor = Marker.model_construct
        frame_ctor = MarkerFrame.model_construct
        frames: list[MarkerFrame] = []
        for fi in range(n_frames):
            markers: dict[str, Marker] = {}
            row = positions[fi]
            for mi, name in enumerate(labels):
                base = mi * 3
                x = float(row[base])
                y = float(row[base + 1])
                z = float(row[base + 2])
                if has_nan_coordinate(x, y, z):
                    continue
                markers[name] = marker_ctor(
                    name=name, x=x, y=y, z=z, residual=None, occluded=False
                )
            frames.append(
                frame_ctor(timestamp=fi / fps, markers=markers, frame_index=fi)
            )
        if not frames:
            raise ValueError(f"C3D {p} produced no frames")
        n_markers = len(labels)
        pts_tn3 = np.asarray(positions, dtype=np.float64)[:, : n_markers * 3].reshape(
            n_frames, n_markers, 3
        )
        if ("x_screen" in r) != ("y_screen" in r):
            raise CoordinateFrameValidationError("Partial screen schema")
        screen_declared_readable = "x_screen" in r
        frame_meta = _resolve_c3d_frame_metadata(
            pts_tn3,
            labels,
            x_screen=_optional_screen_value(r.get("x_screen")),
            y_screen=_optional_screen_value(r.get("y_screen")),
            path=p,
            screen_declared_readable=screen_declared_readable,
        )
        return MarkerTrajectory(
            id=f"c3d-{p.stem}",
            frames=frames,
            calibration=calibration,
            metadata={
                "source_file": str(p),
                "fps": fps,
                "units": units,
                "source_labels": labels,
                # The native payload does not distinguish absent units from its
                # fallback. Consumers requiring proof must confirm units explicitly.
                "units_declared": False,
                "events": events,
                "analog": analog,
                "force_platforms": force_platforms,
                **frame_meta,
            },
        )

    def load_tagged(self, path: Path) -> MarkerTrajectory:
        """Read custom parameter groups through ezc3d, even with Rust installed."""
        if not _HAS_EZC3D:
            raise RuntimeError("Tagged C3D import requires ezc3d")
        return self._load_via_ezc3d(Path(path), None)

    def _load_via_ezc3d(  # pragma: no cover
        self,
        p: Path,
        calibration: Calibration | None,
    ) -> MarkerTrajectory:
        try:
            c = _load_ezc3d().c3d(str(p))
        except OSError as e:
            raise AdapterContractError(f"Failed to load C3D file {p}: {e}") from e
        params = c["parameters"]
        points = c["data"]["points"]  # shape (4, N_markers, N_frames)
        residuals = c["data"].get("meta_points", {}).get("residuals")
        if residuals is not None and residuals.shape != (
            1,
            points.shape[1],
            points.shape[2],
        ):
            raise AdapterContractError(
                "C3D residual dimensions must match marker samples"
            )
        labels_raw = params["POINT"]["LABELS"]["value"]
        labels = _validated_labels(labels_raw)
        fps = resolve_fps(
            params["POINT"]["RATE"]["value"][0],
            format_name="C3D",
            path=p,
            logger=logger,
            allow_default=False,
        )
        units = (
            str(params["POINT"]["UNITS"]["value"][0]).strip().lower()
            if params["POINT"]["UNITS"]["value"]
            else "mm"
        )
        scale = normalize_spatial_units(
            units,
            format_name="C3D",
            path=p,
        ).scale_to_meters
        n_labelled_markers = min(len(labels), points.shape[1])
        labels = labels[:n_labelled_markers]
        frames = _build_ezc3d_frames(points, residuals, labels, fps, scale)
        if not frames:
            raise ValueError(f"C3D {p} produced no frames")
        point_params = params["POINT"]
        x_screen_vals = point_params.get("X_SCREEN", {}).get("value") or []
        y_screen_vals = point_params.get("Y_SCREEN", {}).get("value") or []
        pts_tn3 = points[:3, :n_labelled_markers, :].transpose(2, 1, 0) * scale
        frame_meta = _resolve_c3d_frame_metadata(
            pts_tn3,
            labels,
            x_screen=_optional_screen_value(x_screen_vals[0])
            if x_screen_vals
            else None,
            y_screen=_optional_screen_value(y_screen_vals[0])
            if y_screen_vals
            else None,
            path=p,
            screen_declared_readable=True,
        )
        return MarkerTrajectory(
            id=f"c3d-{p.stem}",
            frames=frames,
            calibration=calibration,
            metadata={
                "source_file": str(p),
                "fps": fps,
                "units": units,
                "source_labels": labels,
                **(
                    {
                        "ud_triad": {
                            key: list(param["value"])
                            for key, param in params["UD_TRIAD"].items()
                            if key != "__METADATA__" and "value" in param
                        }
                    }
                    if "UD_TRIAD" in params
                    else {}
                ),
                "units_declared": bool(point_params["UNITS"]["value"]),
                **frame_meta,
            },
        )


if _HAS_C3D_BACKEND:  # pragma: no cover
    register_adapter(C3DAdapter)
