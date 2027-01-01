"""Renderer adapters. Only the solver can supply a sampled head pose."""

from scipy.spatial.transform import Rotation

from src.shared.python.club_data.head_pose import SampledHeadPose


def mujoco_pose(pose: SampledHeadPose) -> tuple[list[float], list[float]]:
    """Return world position and scalar-first quaternion for a MuJoCo mocap body."""
    # The pose array is read-only; SciPy 1.13 needs a writable buffer.
    x, y, z, w = Rotation.from_matrix(pose.rotation.copy()).as_quat()
    return pose.origin_m.tolist(), [float(w), float(x), float(y), float(z)]


def blender_matrix(pose: SampledHeadPose) -> list[list[float]]:
    """Return Blender matrix_world rows for the native, metre-scale mesh."""
    rows = [
        [*row, float(t)]
        for row, t in zip(pose.rotation.tolist(), pose.origin_m, strict=True)
    ]
    return [*rows, [0.0, 0.0, 0.0, 1.0]]
