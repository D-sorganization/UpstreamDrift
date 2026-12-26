"""BioVision Hierarchy (BVH) joint-trajectory sink adapter (#17412)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, ClassVar

from src.shared.python.motion_pipeline.contracts import (
    JointDef,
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
            "BVHSinkAdapter requires MotionTrajectory, JointTrajectory, "
            f"or a payload with to_joint_trajectory(), got {type(payload).__name__}"
        )

    if any(frame.qdot is not None for frame in traj.frames):
        dropped.append("qdot")
    if any(frame.qddot is not None for frame in traj.frames):
        dropped.append("qddot")
    return traj, dropped


def _ordered_joints(skeleton: SkeletonRig) -> list[JointDef]:
    """Return joints in DFS preorder starting from ``skeleton.root_joint``."""
    if not skeleton.joints:
        raise ValueError("SkeletonRig has no joints for BVH HIERARCHY")
    if skeleton.root_joint not in skeleton.joints:
        raise ValueError(
            f"root_joint {skeleton.root_joint!r} not present in skeleton.joints"
        )
    visited: list[JointDef] = []
    seen: set[str] = set()

    def _visit(name: str) -> None:
        if name in seen:
            return
        seen.add(name)
        joint = skeleton.joints[name]
        if not joint.name or any(ch.isspace() for ch in joint.name):
            raise ValueError(
                f"BVH joint name {joint.name!r} must be non-empty with no whitespace"
            )
        visited.append(joint)
        for child in joint.children:
            if child in skeleton.joints:
                _visit(child)

    _visit(skeleton.root_joint)
    for name in skeleton.joints:
        if name not in seen:
            _visit(name)
    return visited


def _render_hierarchy(skeleton: SkeletonRig) -> str:
    """Render a canonical BVH ``HIERARCHY`` section."""
    joints_by_name = skeleton.joints
    lines = ["HIERARCHY"]
    seen: set[str] = set()

    def _emit(name: str, depth: int, is_root: bool) -> None:
        if name in seen:
            return
        seen.add(name)
        joint = joints_by_name[name]
        pad = "  " * depth
        keyword = "ROOT" if is_root else "JOINT"
        lines.append(f"{pad}{keyword} {joint.name}")
        lines.append(f"{pad}{{")
        ox, oy, oz = joint.tpose_offset
        lines.append(
            f"{pad}  OFFSET {repr(float(ox))} {repr(float(oy))} {repr(float(oz))}"
        )
        ch_names = " ".join(f"{ax}rotation" for ax in joint.axes)
        lines.append(f"{pad}  CHANNELS {len(joint.axes)} {ch_names}")
        children = [c for c in joint.children if c in joints_by_name and c not in seen]
        if children:
            for child in children:
                _emit(child, depth + 1, False)
        else:
            lines.append(f"{pad}  End Site")
            lines.append(f"{pad}  {{")
            lines.append(f"{pad}    OFFSET 0.0 0.0 0.0")
            lines.append(f"{pad}  }}")
        lines.append(f"{pad}}}")

    _emit(skeleton.root_joint, 0, True)
    return "\n".join(lines)


def _infer_frame_time(traj: JointTrajectory) -> float:
    """Infer positive frame duration (seconds) from trajectory timestamps."""
    if len(traj.frames) >= 2:
        dt = (traj.frames[-1].timestamp - traj.frames[0].timestamp) / (
            len(traj.frames) - 1
        )
        if dt > 0.0 and math.isfinite(dt):
            return dt
    return 1.0 / 30.0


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
        ordered = _ordered_joints(traj.skeleton)
        expected_dofs = sum(len(j.axes) for j in ordered)
        _validate_frames(traj, expected_dofs)

        frame_time = _infer_frame_time(traj)
        lines = [
            _render_hierarchy(traj.skeleton),
            "MOTION",
            f"Frames: {len(traj.frames)}",
            f"Frame Time: {repr(float(frame_time))}",
        ]
        for frame in traj.frames:
            deg_vals = [repr(math.degrees(float(v))) for v in frame.q]
            lines.append(" ".join(deg_vals))

        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return SinkWriteResult(
            path=dst,
            format_name=self.format_name,
            frame_count=len(traj.frames),
            lossy=bool(dropped),
            dropped_fields=tuple(dropped),
        )
