"""OpenSim TRC v4 marker sink adapter (#17412)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, ClassVar

from src.shared.python.motion_pipeline.contracts import MarkerTrajectory

from .base import LossyConversionError, MocapSinkAdapter, SinkWriteResult


def _infer_fps(traj: MarkerTrajectory) -> float:
    """Infer positive sample rate (Hz) from frame timestamps."""
    if len(traj.frames) >= 2:
        dt = traj.frames[-1].timestamp - traj.frames[0].timestamp
        if dt > 0.0 and math.isfinite(dt):
            return (len(traj.frames) - 1) / dt
    raw_fps = traj.metadata.get("fps") if isinstance(traj.metadata, dict) else None
    if isinstance(raw_fps, (int, float)) and not isinstance(raw_fps, bool):
        fps = float(raw_fps)
        if fps > 0.0 and math.isfinite(fps):
            return fps
    if len(traj.frames) == 1:
        return 100.0
    raise ValueError("Cannot infer positive FPS from MarkerTrajectory timestamps")


class TRCSinkAdapter(MocapSinkAdapter):
    """Write a :class:`MarkerTrajectory` as an OpenSim TRC v4 file (units: meters)."""

    format_name: ClassVar[str] = "trc"
    file_extensions: ClassVar[tuple[str, ...]] = (".trc",)

    def write(
        self,
        payload: Any,
        dst: Path,
        *,
        allow_lossy: bool = False,
    ) -> SinkWriteResult:
        """Write *payload* as a TRC v4 file, failing closed on lossy drops."""
        dropped: list[str] = []
        if isinstance(payload, MarkerTrajectory):
            traj = payload
        elif callable(getattr(payload, "to_marker_trajectory", None)):
            if not allow_lossy:
                raise LossyConversionError(
                    "Projecting payload to TRC drops orientation/non-marker channels; "
                    "pass allow_lossy=True to opt in"
                )
            projected = payload.to_marker_trajectory()
            if not isinstance(projected, MarkerTrajectory):
                raise TypeError(
                    f"to_marker_trajectory() must return MarkerTrajectory, got {type(projected).__name__}"
                )
            traj = projected
            dropped.append("projected_to_markers")
        else:
            raise LossyConversionError(
                f"TRCSinkAdapter cannot losslessly serialize {type(payload).__name__}"
            )

        if traj.calibration is not None:
            if not allow_lossy:
                raise LossyConversionError(
                    "TRC cannot store camera/sensor calibration; pass allow_lossy=True"
                )
            dropped.append("calibration")

        if not traj.frames:
            raise ValueError("MarkerTrajectory must contain at least one frame")

        marker_names: list[str] = sorted(
            {name for frame in traj.frames for name in frame.markers}
        )
        if not marker_names:
            raise ValueError("MarkerTrajectory must contain at least one marker")

        fps = _infer_fps(traj)
        num_frames = len(traj.frames)
        num_markers = len(marker_names)

        lines: list[str] = [
            f"PathFileType\t4\t(X/Y/Z)\t{dst.name}",
            "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames",
            f"{fps:.6f}\t{fps:.6f}\t{num_frames}\t{num_markers}\tm\t{fps:.6f}\t1\t{num_frames}",
            "Frame#\tTime\t" + "\t\t\t".join(marker_names),
            "\t\t" + "\t".join(f"X{i}\tY{i}\tZ{i}" for i in range(1, num_markers + 1)),
        ]

        for idx, frame in enumerate(traj.frames, start=1):
            frame_no = frame.frame_index if frame.frame_index is not None else idx
            cells: list[str] = [str(frame_no), f"{frame.timestamp:.6f}"]
            for name in marker_names:
                m = frame.markers.get(name)
                if m is None or m.occluded:
                    cells.extend(("NaN", "NaN", "NaN"))
                    continue
                if not (
                    math.isfinite(m.x) and math.isfinite(m.y) and math.isfinite(m.z)
                ):
                    raise ValueError(
                        f"Non-finite coordinate for marker {name!r} at frame {frame_no}"
                    )
                cells.extend((f"{m.x:.6f}", f"{m.y:.6f}", f"{m.z:.6f}"))
            lines.append("\t".join(cells))

        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return SinkWriteResult(
            path=dst,
            format_name=self.format_name,
            frame_count=num_frames,
            lossy=bool(dropped),
            dropped_fields=tuple(dropped),
        )
