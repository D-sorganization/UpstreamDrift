"""Mocap source loading helper."""

from __future__ import annotations

from pathlib import Path

from ..contracts import CanonicalObservations, MarkerFrame, MarkerTrajectory
from .base import LoadedPayload
from .opencap_markers import OPENCAP_MARKER_SET_NAME
from .registry import load_any, registered_adapters


def _pipeline_payload(path: Path, data: LoadedPayload) -> LoadedPayload:
    """Project standalone OpenCap files for IK, preserving complete sessions."""
    if (
        not isinstance(data, CanonicalObservations)
        or data.marker_set_name != OPENCAP_MARKER_SET_NAME
        or not path.is_file()
    ):
        return data
    return MarkerTrajectory(
        id=data.id,
        calibration=data.calibration,
        frames=[
            MarkerFrame(
                timestamp=f.timestamp, frame_index=f.frame_index, markers=f.markers
            )
            for f in data.frames
        ],
        metadata={
            **data.metadata,
            "marker_set_name": data.marker_set_name,
            "source_provenance": data.source_provenance,
        },
    )


def load_source(path: Path, format_hint: str | None = None) -> LoadedPayload:
    """Load a motion capture source file, optionally guided by a format hint."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Source path does not exist: {path}")

    # If format_hint is specified and not auto/passthrough, find matching
    # adapter. A non-auto hint that matches no adapter is a contract
    # violation: reject it rather than silently auto-detecting (issue #6930).
    if format_hint and format_hint.lower() not in ("auto", "passthrough"):
        for cls in registered_adapters():
            if cls.format_name.lower() == format_hint.lower():
                adapter = cls()
                return _pipeline_payload(path, adapter.load_checked(path))
        known = sorted(cls.format_name for cls in registered_adapters())
        raise ValueError(
            f"Unknown source format {format_hint!r}; "
            f"no registered adapter matches. Known formats: {known}"
        )

    return _pipeline_payload(path, load_any(path))
