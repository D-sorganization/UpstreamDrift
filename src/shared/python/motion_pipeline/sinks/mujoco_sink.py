"""Model-independent site positions for MuJoCo consumers, in the CIR frame."""

import math
import os
from numbers import Real
from pathlib import Path
from tempfile import mkstemp
from typing import Any, ClassVar

import numpy as np

from ..contracts import MarkerTrajectory
from .base import MocapSinkAdapter, SinkWriteResult


def _float64(value: object, field: str) -> float:
    """Return ``value`` as a finite float64, refusing overflow or underflow."""
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{field} must be a real number, not {type(value).__name__}")
    try:
        converted = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{field} is outside the float64 range") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{field} must be finite")
    if converted == 0.0 and value != 0:
        raise ValueError(f"{field} underflows float64 to zero")
    return converted


def _validate_samples(traj: MarkerTrajectory) -> None:
    """Verify units, site identity and ordered sampling for preview and write."""
    calibration = traj.calibration
    if calibration is not None and calibration.unit_system != "meters":
        raise ValueError(
            "MuJoCo site positions are metres; convert the capture from "
            f"{calibration.unit_system!r} to metres before exporting"
        )
    previous = -1.0
    has_sites = False
    for frame in traj.frames:
        t = _float64(frame.timestamp, "Site timestamp")
        if t < 0 or t <= previous:
            raise ValueError(
                "Site timestamps must be nonnegative and strictly increasing in float64"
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
            if not marker.occluded:
                for coordinate in (marker.x, marker.y, marker.z):
                    _float64(coordinate, f"Site {name!r} coordinate")
            has_sites = True
    if not has_sites:
        raise ValueError("At least one site is required")


def _write_archive(dst: Path, **payload: Any) -> None:
    """Publish the archive atomically without following a symlink destination."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        raise ValueError(f"Refusing to write {dst} through a symlink")
    descriptor, name = mkstemp(dir=dst.parent, prefix=f".{dst.name}.", suffix=".tmp")
    pending = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            np.savez_compressed(stream, **payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(pending, dst)
    finally:
        pending.unlink(missing_ok=True)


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
                    positions[row, columns[name]] = (
                        float(marker.x),
                        float(marker.y),
                        float(marker.z),
                    )
        calibration = traj.calibration
        _write_archive(
            dst,
            schema="mujoco-sites-v1",
            sites=np.asarray(sites),
            timestamps=np.asarray(
                [float(f.timestamp) for f in traj.frames], dtype=np.float64
            ),
            positions_m=positions,
            visible=np.isfinite(positions).all(axis=2),
            position_units="m",
            time_units="s",
            world_up_axis="+Y" if calibration is None else calibration.world_up_axis,
        )
        return SinkWriteResult(
            dst, self.format_name, traj.num_frames, bool(dropped), tuple(dropped)
        )
