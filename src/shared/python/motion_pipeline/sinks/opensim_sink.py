"""OpenSim STO / MOT joint-trajectory sink adapter (#17412)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, ClassVar

from src.shared.python.motion_pipeline.contracts import (
    JointTrajectory,
    MotionTrajectory,
)

from .base import LossyConversionError, MocapSinkAdapter, SinkWriteResult


def _extract_joint_trajectory(payload: Any) -> tuple[JointTrajectory, list[str]]:
    """Extract a ``JointTrajectory`` and list any fields dropped by STO/MOT."""
    dropped: list[str] = []
    if isinstance(payload, MotionTrajectory):
        traj = payload.trajectory
        if payload.marker_reference is not None:
            dropped.append("marker_reference")
    elif isinstance(payload, JointTrajectory):
        traj = payload
    elif callable(getattr(payload, "to_joint_trajectory", None)):
        projected = payload.to_joint_trajectory()
        if not isinstance(projected, JointTrajectory):
            raise TypeError(
                "to_joint_trajectory() must return JointTrajectory, "
                f"got {type(projected).__name__}"
            )
        traj = projected
        dropped.append("projected_to_joints")
    else:
        raise TypeError(
            "OpenSimSTOMOTSinkAdapter requires MotionTrajectory, JointTrajectory, "
            f"or a payload with to_joint_trajectory(), got {type(payload).__name__}"
        )

    if any(frame.qdot is not None for frame in traj.frames):
        dropped.append("qdot")
    if any(frame.qddot is not None for frame in traj.frames):
        dropped.append("qddot")
    return traj, dropped


def _column_names(traj: JointTrajectory) -> list[str]:
    """Validate and return ordered whitespace-free joint column names."""
    if not traj.frames:
        raise ValueError("Cannot write an empty JointTrajectory to STO/MOT")
    joints = traj.skeleton.joints
    if not joints:
        raise ValueError("SkeletonRig has no joints for STO/MOT column headers")
    names: list[str] = []
    for joint in joints.values():
        if len(joint.axes) <= 1:
            names.append(joint.name)
        else:
            names.extend(f"{joint.name}_{axis}" for axis in joint.axes)
    for name in names:
        if not name or any(ch.isspace() for ch in name):
            raise ValueError(
                f"Joint name {name!r} must be non-empty and contain no whitespace"
            )
    width = len(names)
    for idx, frame in enumerate(traj.frames):
        if len(frame.q) != width:
            raise ValueError(
                f"Frame {idx} has {len(frame.q)} joint columns, expected {width}"
            )
        if not math.isfinite(frame.timestamp):
            raise ValueError(f"Frame {idx} has non-finite timestamp {frame.timestamp}")
        for col_idx, val in enumerate(frame.q):
            if not math.isfinite(val):
                raise ValueError(
                    f"Frame {idx} column {names[col_idx]!r} has non-finite value {val}"
                )
    return names


def _format_sto_mot(title: str, names: list[str], traj: JointTrajectory) -> str:
    """Format an OpenSim v1 STO/MOT table in exact binary64 ``repr`` radians."""
    lines = [
        title,
        "version=1",
        f"nRows={len(traj.frames)}",
        f"nColumns={len(names) + 1}",
        "inDegrees=no",
        "endheader",
        "\t".join(["time", *names]),
    ]
    for frame in traj.frames:
        row = [repr(float(frame.timestamp))]
        row.extend(repr(float(val)) for val in frame.q)
        lines.append("\t".join(row))
    return "\n".join(lines) + "\n"


class OpenSimSTOMOTSinkAdapter(MocapSinkAdapter):
    """Write a ``JointTrajectory`` or ``MotionTrajectory`` to OpenSim ``.sto``/``.mot``."""

    format_name: ClassVar[str] = "opensim_sto_mot"
    file_extensions: ClassVar[tuple[str, ...]] = (".sto", ".mot")

    def write(
        self,
        payload: Any,
        dst: Path,
        *,
        allow_lossy: bool = False,
    ) -> SinkWriteResult:
        """Write *payload* as OpenSim STO/MOT (radians, ``inDegrees=no``)."""
        traj, dropped = _extract_joint_trajectory(payload)
        if dropped and not allow_lossy:
            raise LossyConversionError(
                f"Writing to STO/MOT drops fields {tuple(dropped)}; "
                "pass allow_lossy=True to opt in"
            )
        names = _column_names(traj)
        content = _format_sto_mot(dst.stem, names, traj)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")
        return SinkWriteResult(
            path=dst,
            format_name=self.format_name,
            frame_count=len(traj.frames),
            lossy=bool(dropped),
            dropped_fields=tuple(dropped),
        )
