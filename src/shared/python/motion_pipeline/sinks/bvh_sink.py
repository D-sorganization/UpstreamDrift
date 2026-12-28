"""BioVision Hierarchy (BVH) joint-trajectory sink adapter (#17412)."""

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


def _extract_joint_trajectory(payload: Any) -> tuple[JointTrajectory, list[str]]:
    """Extract a ``JointTrajectory`` and record fields dropped by BVH."""
    dropped: list[str] = []
    if isinstance(payload, MotionTrajectory):
        traj = payload.trajectory
        for name in ("marker_reference", "subject", "sport", "club"):
            if getattr(payload, name) is not None:
                dropped.append(name)
    elif isinstance(payload, JointTrajectory):
        traj = payload
    elif callable(projector := getattr(payload, "to_joint_trajectory", None)):
        traj = projector()
        if not isinstance(traj, JointTrajectory):
            raise TypeError(
                f"Expected JointTrajectory from projection, got {type(traj).__name__}"
            )
        dropped.append("projected_to_joints")
    else:
        raise TypeError(
            "BVHSinkAdapter requires MotionTrajectory, JointTrajectory, "
            f"or a payload with to_joint_trajectory(), got {type(payload).__name__}"
        )

    skeleton = traj.skeleton
    if isinstance(payload, MotionTrajectory) and payload.skeleton != skeleton:
        dropped.append("skeleton")
    if any(joint.semantic_label for joint in skeleton.joints.values()):
        dropped.append("semantic_label")
    if any(frame.frame_index not in (None, i) for i, frame in enumerate(traj.frames)):
        dropped.append("frame_index")
    if any(joint.limits for joint in skeleton.joints.values()):
        dropped.append("limits")
    if (skeleton.up_axis, skeleton.scale) != ("+Y", 1.0):
        dropped.append("up_axis_or_scale")
    if not _is_uniform_from_zero(traj):
        dropped.append("timestamps")
    if any(frame.qdot is not None for frame in traj.frames):
        dropped.append("qdot")
    if any(frame.qddot is not None for frame in traj.frames):
        dropped.append("qddot")
    for key in ("root_translation", "joint_translations"):
        if traj.metadata.get(key):
            dropped.append(key)
    return traj, dropped


def _check_joints(traj: JointTrajectory) -> None:
    """Refuse joints that BVH can't express."""
    skeleton = traj.skeleton
    names = [joint.name for joint in skeleton.joints.values()]
    for name in names:
        if any(ch.isspace() for ch in name):
            raise ValueError(f"BVH joint name {name!r} must contain no whitespace")
    if len(set(names)) != len(names):
        raise ValueError("BVH joint names must be unique")
    moved = traj.metadata.get("translational_coordinates")
    if moved:
        raise ValueError(f"BVH rotation channels can't hold translations: {moved}")


def _channels(skeleton: SkeletonRig) -> dict[str, list[tuple[str, int, float]]]:
    """Map each joint to its (BVH channel, index in ``q``, sign) triples.

    ``q`` follows the order of ``skeleton.joints``, not that of the hierarchy.
    """
    channels: dict[str, list[tuple[str, int, float]]] = {}
    index = 0
    for name, joint in skeleton.joints.items():
        channels[name] = []
        for axis in joint.axes:
            sign = -1.0 if axis.startswith("-") else 1.0
            channels[name].append((f"{axis[-1]}rotation", index, sign))
            index += 1
    return channels


def _render_hierarchy(skeleton: SkeletonRig) -> tuple[str, list[tuple[int, float]]]:
    """Render ``HIERARCHY``; also return the (``q`` index, sign) of each channel."""
    joints_by_name = skeleton.joints
    channels = _channels(skeleton)
    children: dict[str | None, list[str]] = {}
    for name, joint in joints_by_name.items():
        if name != skeleton.root_joint:
            children.setdefault(joint.parent, []).append(name)
    lines = ["HIERARCHY"]
    columns: list[tuple[int, float]] = []
    written: list[str] = []

    def _emit(name: str, depth: int) -> None:
        written.append(name)
        joint = joints_by_name[name]
        pad = "  " * depth
        lines.append(f"{pad}{'JOINT' if depth else 'ROOT'} {joint.name}")
        lines.append(f"{pad}{{")
        offset = " ".join(repr(float(value)) for value in joint.tpose_offset)
        lines.append(f"{pad}  OFFSET {offset}")
        ch_names = " ".join(channel for channel, _, _ in channels[name])
        lines.append(f"{pad}  CHANNELS {len(channels[name])} {ch_names}")
        columns.extend((index, sign) for _, index, sign in channels[name])
        for child in children.get(name, []):
            _emit(child, depth + 1)
        if name not in children:
            lines.append(f"{pad}  End Site")
            lines.append(f"{pad}  {{")
            lines.append(f"{pad}    OFFSET 0.0 0.0 0.0")
            lines.append(f"{pad}  }}")
        lines.append(f"{pad}}}")

    _emit(skeleton.root_joint, 0)
    loose = sorted(set(joints_by_name) - set(written))
    if loose:
        raise ValueError(f"Joints not connected to the root: {loose}")
    return "\n".join(lines), columns


def _infer_frame_time(traj: JointTrajectory) -> float:
    """Infer positive frame duration (seconds) from trajectory timestamps."""
    if len(traj.frames) >= 2:
        dt = (traj.frames[-1].timestamp - traj.frames[0].timestamp) / (
            len(traj.frames) - 1
        )
        if dt > 0.0 and math.isfinite(dt):
            return dt
    return 1.0 / 30.0


def _is_uniform_from_zero(traj: JointTrajectory) -> bool:
    """Return whether ``Frame Time`` alone gives back every timestamp (to 1 us)."""
    step = _infer_frame_time(traj)
    return all(
        math.isclose(frame.timestamp, index * step, rel_tol=0.0, abs_tol=1e-6)
        for index, frame in enumerate(traj.frames)
    )


def _validate_frames(traj: JointTrajectory, expected_dofs: int) -> None:
    """Ensure every frame has matching DOF width and finite values."""
    if not traj.frames:
        raise ValueError("Cannot write an empty JointTrajectory to BVH")
    for idx, frame in enumerate(traj.frames):
        if len(frame.q) != expected_dofs:
            raise ValueError(
                f"Frame {idx} has {len(frame.q)} DOFs, expected {expected_dofs}"
            )
        if not math.isfinite(frame.timestamp):
            raise ValueError(f"Frame {idx} has non-finite timestamp {frame.timestamp}")
        for dof_idx, val in enumerate(frame.q):
            if not math.isfinite(val):
                raise ValueError(
                    f"Frame {idx} DOF {dof_idx} has non-finite value {val}"
                )


class BVHSinkAdapter(MocapSinkAdapter):
    """Write a ``JointTrajectory`` or ``MotionTrajectory`` as BVH (degrees)."""

    format_name: ClassVar[str] = "bvh"
    file_extensions: ClassVar[tuple[str, ...]] = (".bvh",)

    def write(
        self,
        payload: Any,
        dst: Path,
        *,
        allow_lossy: bool = False,
    ) -> SinkWriteResult:
        """Write *payload* as a canonical BVH file."""
        traj, dropped = _extract_joint_trajectory(payload)
        if dropped and not allow_lossy:
            raise LossyConversionError(
                f"Writing to BVH drops fields {tuple(dropped)}; "
                "pass allow_lossy=True to opt in"
            )
        _check_joints(traj)
        hierarchy, columns = _render_hierarchy(traj.skeleton)
        _validate_frames(traj, len(columns))

        frame_time = _infer_frame_time(traj)
        lines = [
            hierarchy,
            "MOTION",
            f"Frames: {len(traj.frames)}",
            f"Frame Time: {repr(float(frame_time))}",
        ]
        for frame in traj.frames:
            deg_vals = [repr(math.degrees(sign * frame.q[i])) for i, sign in columns]
            lines.append(" ".join(deg_vals))

        return self._write_text_result(
            dst,
            "\n".join(lines) + "\n",
            frame_count=len(traj.frames),
            dropped_fields=tuple(dropped),
        )
