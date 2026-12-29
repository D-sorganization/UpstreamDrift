"""Model-independent site positions for MuJoCo consumers, in the CIR frame."""

import math
from numbers import Real
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from ..contracts import MarkerTrajectory
from .base import MocapSinkAdapter, SinkWriteResult


def _finite(value: object) -> bool:
    """Reject flags and non-numeric mutations before NumPy can coerce them."""
    return (
        isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    )


def _validate_samples(traj: MarkerTrajectory) -> None:
    """Verify site identity and strictly ordered sampling for preview and write."""
    previous = -1.0
    has_sites = False
    for frame in traj.frames:
        t = frame.timestamp
        if not _finite(t) or t < 0 or t <= previous:
            raise ValueError(
                "Site timestamps must be finite, nonnegative and strictly increasing"
            )
        previous = t
        for name, marker in frame.markers.items():
            if (
                not isinstance(name, str)
                or not name.strip()
                or not name.isprintable()
                or marker.name != name
            ):
                raise ValueError("Each site needs a nonblank label matching its marker")
            if not isinstance(marker.occluded, bool):
                raise ValueError("Invalid site visibility flag")
            if not marker.occluded and not all(
                _finite(v) for v in (marker.x, marker.y, marker.z)
            ):
                raise ValueError("Visible site coordinates must be finite numbers")
            has_sites = True
    if not has_sites:
        raise ValueError("At least one site is required")


class MuJoCoSiteSinkAdapter(MocapSinkAdapter):
    """Save time-indexed world positions without importing the simulation engine."""

    format_name: ClassVar[str] = "mujoco_sites"
    file_extensions: ClassVar[tuple[str, ...]] = (".npz",)

    def resolve_channel(
        self, payload: Any, allow_lossy: bool
    ) -> tuple[MarkerTrajectory, list[str]]:
        """Apply the common marker loss policy before validating samples."""
        traj, dropped = super().resolve_channel(payload, allow_lossy)
        _validate_samples(traj)
        return traj, dropped

    def _serialize(
        self, traj: MarkerTrajectory, dst: Path, dropped: list[str]
    ) -> SinkWriteResult:
        """Keep gaps explicit and avoid object arrays so readers can disable pickle."""
        sites = sorted({name for frame in traj.frames for name in frame.markers})
        columns = {name: j for j, name in enumerate(sites)}
        positions = np.full((traj.num_frames, len(sites), 3), np.nan)
        for row, frame in enumerate(traj.frames):
            for name, marker in frame.markers.items():
                if not marker.occluded:
                    positions[row, columns[name]] = marker.x, marker.y, marker.z
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("wb") as stream:
            np.savez_compressed(
                stream,
                schema="mujoco-sites-v1",
                sites=np.asarray(sites),
                timestamps=np.asarray(
                    [f.timestamp for f in traj.frames], dtype=np.float64
                ),
                positions_m=positions,
                visible=np.isfinite(positions[:, :, 0]),
                position_units="m",
                time_units="s",
            )
        return SinkWriteResult(
            dst, self.format_name, traj.num_frames, bool(dropped), tuple(dropped)
        )
