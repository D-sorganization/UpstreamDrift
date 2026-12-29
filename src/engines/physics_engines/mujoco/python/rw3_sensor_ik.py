"""Calibrated twelve-sensor MuJoCo IK objective (#17844). See docs/motion_pipeline/rw3_ik.md."""

from collections.abc import Mapping
from dataclasses import dataclass

import mujoco as mj
import numpy as np
from numpy.typing import NDArray

from src.shared.python.biomechanics.conventions import real_array
from src.shared.python.biomechanics.joint_conventions import orientations_to_matrix
from src.shared.python.estimation.dime_manifold import so3_right_jacobian_inverse
from src.shared.python.motion_matching.club_only.club_frame_residual import (
    ClubFrameResidualSettings,
    club_frame_residual,
)
from src.shared.python.motion_pipeline.sources.rw3_adapter import RW3Trajectory

Array = NDArray[np.float64]
# Public synthetic profile in src/motion_capture/rw3_viewer/core.mjs.
_SENSORS = tuple(
    sorted(
        "Club Head UprBody Pelvis RUprArm RHand LUprArm LHand RShin RFoot LShin LFoot".split()
    )
)
_COUNT = len(_SENSORS)


@dataclass(frozen=True)
class SensorFit:
    """Rows in sensor name order. Jacobian columns are MuJoCo tangent DOFs."""

    names: tuple[str, ...]
    positions_m: Array
    rotations: Array
    twist: Array
    residual: Array
    jacobian: Array

    def reproject(self, sensor: str, local_m: Array) -> Array:
        """Predict a sensor-fixed diagnostic landmark in world metres."""
        i = self.names.index(sensor)
        point = self.positions_m[i] + self.rotations[i] @ _array(local_m, (3,))
        return _array(point, (3,))


def _array(raw: object, shape: tuple[int, ...]) -> Array:
    if not isinstance(raw, np.ndarray) and any(
        isinstance(x, (bool, np.bool_)) for x in np.asarray(raw, dtype=object).flat
    ):
        raise ValueError("Boolean sensor input")
    values = np.asarray(real_array(raw, "sensor inputs"), dtype=float)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"Expected finite values with shape {shape}")
    return values


def _observed(
    s: RW3Trajectory, index: int, names: tuple[str, ...]
) -> tuple[Array, Array]:
    if (
        type(index) is not int
        or not 0 <= index < len(s.frames)
        or len(s.frames) != len(s.rotations)
        or set(s.rotations[index]) != set(names)
    ):
        raise ValueError("Expected matching RW3 sample with twelve rotations")
    markers = s.frames[index].markers
    xyz = []
    for name in names:
        marker = markers.get(name)
        if marker is None or marker.name != name or marker.occluded:
            raise ValueError(f"Missing or occluded sensor {name}")
        xyz.append((marker.x, marker.y, marker.z))
    raw = _array([s.rotations[index][n] for n in names], (_COUNT, 3, 3))
    return orientations_to_matrix(raw, "matrix"), _array(xyz, (_COUNT, 3))


def _robust_rows(
    twist: Array, tangent: Array, cov: Array, weights: Array, distance: Array
) -> tuple[Array, Array]:
    """Differentiate the exact square-root Huber residual, including its scale."""
    white = np.linalg.solve(
        np.linalg.cholesky(cov), np.concatenate((twist[:, :, None], tangent), axis=2)
    )
    z, j = white[:, :, 0], white[:, :, 1:]
    a = np.sqrt(weights * (2 - weights))
    u = z / np.where(distance > 0, distance, 1)[:, None]
    radial = u[:, :, None] * u[:, None, :]
    jac = a[:, None, None] * j + (weights / a - a)[:, None, None] * (radial @ j)
    return (a[:, None] * z).ravel(), jac.reshape(-1, tangent.shape[-1])


class RW3SensorIK:
    """Bind measured sites to a model at an explicitly paired static pose."""

    def __init__(
        self,
        model: mj.MjModel,
        body_by_sensor: Mapping[str, str],
        q_calibration: Array,
        static: RW3Trajectory,
        index: int,
    ) -> None:
        if set(body_by_sensor) != set(_SENSORS) or not all(
            isinstance(n, str) and n.strip() for n in body_by_sensor.values()
        ):
            raise ValueError("Expected twelve named sensor-to-body bindings")
        self._model = model
        self._names = _SENSORS
        self._ids = [
            mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, body_by_sensor[n])
            for n in self._names
        ]
        if min(self._ids) <= 0 or not model.nv:
            raise ValueError("Expected known non-world bodies and movable model")
        r, p = _observed(static, index, self._names)
        data = self._kinematics(q_calibration)
        inverse = data.xmat[self._ids].reshape(-1, 3, 3).transpose(0, 2, 1)
        self._rotation = inverse @ r
        self._offset = _array(
            np.einsum("nij,nj->ni", inverse, p - data.xpos[self._ids]), (_COUNT, 3)
        )

    def _kinematics(self, q: Array) -> mj.MjData:
        model = self._model
        data = mj.MjData(model)
        values = _array(q, (model.nq,))
        data.qpos[:] = values
        mj.mj_normalizeQuat(model, data.qpos)
        if not np.allclose(values, data.qpos, rtol=0, atol=1e-12):
            raise ValueError("Expected unit quaternions")
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        return data

    def linearize(
        self,
        q: Array,
        stream: RW3Trajectory,
        index: int,
        covariance: Mapping[str, Array],
        *,
        huber_delta: float = 1.0,
    ) -> SensorFit:
        """Linearize whitened [metres, radians] errors. At pi use the selected branch only."""
        if set(covariance) != set(self._names):
            raise ValueError("Expected one covariance block per sensor")
        cov = np.stack([_array(covariance[n], (6, 6)) for n in self._names])
        observed, xyz = _observed(stream, index, self._names)
        data = self._kinematics(q)
        body = data.xmat[self._ids].reshape(-1, 3, 3)
        rotation = body @ self._rotation
        pos = data.xpos[self._ids] + np.einsum("nij,nj->ni", body, self._offset)
        cfg = ClubFrameResidualSettings(huber_delta=huber_delta)
        with np.errstate(invalid="raise", over="raise", divide="raise"):
            fit = club_frame_residual(observed, xyz, rotation, pos, cov, cfg)
            jac = np.empty((_COUNT, 6, self._model.nv))
            for i, bid in enumerate(self._ids):
                jp, jr = jac[i, :3], jac[i, 3:]
                mj.mj_jac(self._model, data, jp, jr, pos[i], bid)
                jp[:] = observed[i].T @ jp
                jr[:] = (
                    so3_right_jacobian_inverse(fit.twist_error[i, 3:])
                    @ rotation[i].T
                    @ jr
                )
            rows, derivative = _robust_rows(
                fit.twist_error, jac, cov, fit.weights, fit.mahalanobis
            )
        if not (np.isfinite(rows).all() and np.isfinite(derivative).all()):
            raise ValueError("Nonfinite sensor linearization")
        return SensorFit(self._names, pos, rotation, fit.twist_error, rows, derivative)
