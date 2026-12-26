"""OpenSim STO / MOT joint-trajectory sink adapter (#17412)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, ClassVar

from src.shared.python.motion_pipeline.contracts import (
    JointTrajectory,
    MotionTrajectory,
    SkeletonRig,
)

from .base import LossyConversionError, MocapSinkAdapter, SinkWriteResult


_MOTION_CARRIED_FIELDS = frozenset({"skeleton", "trajectory"})
_JOINT_CARRIED_FIELDS = frozenset({"skeleton", "frames"})


def _lost_model_fields(
    model: MotionTrajectory | JointTrajectory,
    carried: frozenset[str],
    *,
    prefix: str = "",
) -> list[str]:
    """Return the declared fields of *model* that an STO/MOT reload cannot restore.

    Derived from the model's own field declarations so a field added later
    cannot be silently exempted. An absent field, or an empty container, holds
    no information and is therefore not reported as dropped.
    """
    lost: list[str] = []
    for name in type(model).model_fields:
        if name in carried:
            continue
        value = getattr(model, name)
        if value is None or (isinstance(value, (dict, list)) and not value):
            continue
        lost.append(f"{prefix}{name}")
    return lost


def _survives_reload(skeleton: SkeletonRig) -> bool:
    """Return whether the STO/MOT reader rebuilds the same joints.

    The table holds only column names, so the reader makes one X-axis joint per
    column, chained in order, names the *first column* as root and derives each
    joint's children from that same order, with no offsets, limits or labels.
    """
    if (skeleton.up_axis, skeleton.scale) != ("+Y", 1.0):
        return False
    names = list(skeleton.joints)
    if skeleton.root_joint != names[0]:
        return False
    for idx, (name, joint) in enumerate(skeleton.joints.items()):
        parent = names[idx - 1] if idx else None
        children = [names[idx + 1]] if idx + 1 < len(names) else []
        kept = (joint.name, joint.parent, joint.axes, joint.children) == (
            name,
            parent,
            ["X"],
            children,
        )
        extras = joint.limits or joint.semantic_label or any(joint.tpose_offset)
        if not kept or extras:
            return False
    return True


def _extract_joint_trajectory(payload: Any) -> tuple[JointTrajectory, list[str]]:
    """Extract a ``JointTrajectory`` and list any fields dropped by STO/MOT."""
    dropped: list[str] = []
    if isinstance(payload, MotionTrajectory):
        traj = payload.trajectory
        dropped.extend(_lost_model_fields(payload, _MOTION_CARRIED_FIELDS))
        dropped.extend(
            _lost_model_fields(traj, _JOINT_CARRIED_FIELDS, prefix="trajectory_")
        )
    elif isinstance(payload, JointTrajectory):
        traj = payload
        dropped.extend(_lost_model_fields(traj, _JOINT_CARRIED_FIELDS))
    elif callable(getattr(payload, "to_joint_trajectory", None)):
        projected = payload.to_joint_trajectory()
        if not isinstance(projected, JointTrajectory):
            raise TypeError(
                "to_joint_trajectory() must return JointTrajectory, "
                f"got {type(projected).__name__}"
            )
        traj = projected
        dropped.append("projected_to_joints")
        dropped.extend(_lost_model_fields(traj, _JOINT_CARRIED_FIELDS))
    else:
        raise TypeError(
            "OpenSimSTOMOTSinkAdapter requires MotionTrajectory, JointTrajectory, "
            f"or a payload with to_joint_trajectory(), got {type(payload).__name__}"
        )

    rig = payload.skeleton if isinstance(payload, MotionTrajectory) else traj.skeleton
    if rig != traj.skeleton or not _survives_reload(rig):
        dropped.append("skeleton")
    if any(frame.frame_index not in (None, i) for i, frame in enumerate(traj.frames)):
        dropped.append("frame_index")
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
    columns = ["time", *names]
    repeated = sorted({name for name in columns if columns.count(name) > 1})
    if repeated:
        raise ValueError(f"STO/MOT column names must be unique, repeated: {repeated}")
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
        return self._write_text_result(
            dst,
            content,
            frame_count=len(traj.frames),
            dropped_fields=tuple(dropped),
        )
