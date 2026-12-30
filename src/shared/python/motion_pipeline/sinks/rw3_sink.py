"""Export complete local-to-world segment poses through the checked AMM codec."""

from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from ..contracts import MarkerTrajectory
from ..sources import RW3Adapter, RW3Trajectory
from .base import ConversionPlan, MocapSinkAdapter, SinkWriteResult
from .base import UnsupportedSinkFormatError
from .trc_sink import _infer_fps


def _stream(channel: MarkerTrajectory) -> RW3Trajectory:
    """Reject gaps, unmeasured axes and timing that RW3 cannot represent."""
    data = channel.model_dump()
    names = set(channel.marker_names)
    if not names or not channel.rotations:
        raise UnsupportedSinkFormatError(
            "RW3 requires complete segment rotations. Supply tagged pose triads or reconstruct with a cluster template first."
        )
    rate = getattr(channel, "rate_hz", channel.metadata.get("fps"))
    if rate is None and channel.num_frames > 1:
        rate = _infer_fps(channel)
    if (
        isinstance(rate, bool)
        or not isinstance(rate, (float, int))
        or not 0 < rate < np.inf
    ):
        raise ValueError("RW3 requires a positive finite sample rate")
    for i, (frame, poses) in enumerate(
        zip(data["frames"], channel.rotations, strict=True)
    ):
        markers = frame["markers"]
        if (
            names != markers.keys()
            or names != poses.keys()
            or any(m["occluded"] for m in markers.values())
        ):
            raise ValueError("RW3 requires complete segment poses")
        if not np.isclose(frame["timestamp"], i / rate, atol=1e-10, rtol=0):
            raise ValueError("RW3 requires uniform timing from zero")
        frame.update(timestamp=i / rate, frame_index=i)
        for marker in markers.values():
            marker["residual"] = None
    data.update(
        rate_hz=rate,
        declared_samples=channel.num_frames,
        sensor_frames=dict.fromkeys(names) | (channel.sensor_frames or {}),
    )
    return RW3Trajectory.model_validate(data, strict=True)


class RW3SinkAdapter(MocapSinkAdapter):
    """Write sectioned UTF-8 RW3 with explicit absent sensor mounts."""

    format_name: ClassVar[str] = "rw3"
    file_extensions: ClassVar[tuple[str, ...]] = (".rw3",)
    preserves_pose = True

    def plan(
        self, payload: Any, source_path: Path | None, allow_lossy: bool
    ) -> tuple[RW3Trajectory, ConversionPlan]:
        """Validate representability before opening the output."""
        channel, plan = super().plan(payload, source_path, allow_lossy)
        if channel.metadata.get("fidelity") == "encoded" and plan.fidelity == "exact":
            plan = replace(plan, fidelity="encoded")
        return _stream(channel), plan

    def _serialize(
        self, traj: RW3Trajectory, dst: Path, dropped: list[str]
    ) -> SinkWriteResult:
        """Reuse the source codec's validated in-memory round trip."""
        dst.parent.mkdir(parents=True, exist_ok=True)
        RW3Adapter().export(traj, dst)
        return SinkWriteResult(
            dst, self.format_name, traj.num_frames, bool(dropped), tuple(dropped)
        )
