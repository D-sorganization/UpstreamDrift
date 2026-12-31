"""Time-indexed segment kinetic-energy series (#15389)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contracts import (
    SegmentKineticEnergyFrame,
    SegmentKineticEnergyPeak,
    SegmentKineticEnergyProvider,
    _finite_scalar,
)

__all__ = ["SegmentKineticEnergySeries"]


@dataclass(frozen=True)
class SegmentKineticEnergySeries:
    """Per-frame segment KE samples over a swing trajectory."""

    times_s: tuple[float, ...]
    engine: str
    frames: tuple[SegmentKineticEnergyFrame, ...]

    def __post_init__(self) -> None:
        if len(self.times_s) != len(self.frames):
            raise ValueError("times_s and frames must have the same length")
        for time_s, frame in zip(self.times_s, self.frames, strict=True):
            if frame.engine != self.engine:
                raise ValueError("engine must match every frame")
            if _finite_scalar(time_s, "times_s") != frame.time_s:
                raise ValueError("times_s must match every frame time")

    @classmethod
    def from_trajectory(
        cls,
        provider: SegmentKineticEnergyProvider,
        times: np.ndarray,
        qpos_traj: np.ndarray,
        qvel_traj: np.ndarray,
    ) -> SegmentKineticEnergySeries:
        if len(times) == 0:
            raise ValueError("times must be non-empty")
        n = len(times)
        if not (len(qpos_traj) == len(qvel_traj) == n):
            raise ValueError("trajectory arrays must align with times")
        times_s = tuple(_finite_scalar(t, "times") for t in times)
        frames = tuple(
            provider.frame_at(qpos_traj[i], qvel_traj[i], time_s=t)
            for i, t in enumerate(times_s)
        )
        return cls(
            times_s=times_s,
            engine=provider.ENGINE,
            frames=frames,
        )

    def peak_totals(self) -> tuple[SegmentKineticEnergyPeak, ...]:
        peaks: dict[str, SegmentKineticEnergyPeak] = {}
        for frame in self.frames:
            for seg in frame.segments:
                prev = peaks.get(seg.body)
                if prev is None or seg.total_j > prev.peak_total_j:
                    peaks[seg.body] = SegmentKineticEnergyPeak(
                        body=seg.body,
                        peak_total_j=float(seg.total_j),
                        peak_time_s=float(frame.time_s),
                    )
        return tuple(peaks[k] for k in sorted(peaks))
