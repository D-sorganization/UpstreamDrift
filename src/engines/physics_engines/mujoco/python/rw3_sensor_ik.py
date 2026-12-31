"""Calibrated twelve-sensor MuJoCo IK objective (#17844). See docs/motion_pipeline/rw3_ik.md."""

from collections.abc import Mapping
from dataclasses import dataclass

import mujoco as mj
import numpy as np
from numpy.typing import NDArray

from src.shared.python.biomechanics.conventions import finite_scalar, real_array
from src.shared.python.biomechanics.joint_conventions import orientations_to_matrix
from src.shared.python.estimation.dime_manifold import so3_right_jacobian_inverse
from src.shared.python.motion_matching.club_only.club_frame_residual import (
    ClubFrameResidual,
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
    numeric = real_array(raw, "sensor inputs")
    if any(isinstance(x, (bool, np.bool_)) for x in np.asarray(raw, dtype=object).flat):
        raise ValueError("Boolean sensor input")
    values = np.asarray(numeric, dtype=float)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"Expected finite values with shape {shape}")
    return values


def _observed(s: RW3Trajectory, index: int) -> tuple[Array, Array]:
    if (
        type(index) is not int
        or not 0 <= index < len(s.frames)
        or len(s.frames) != len(s.rotations)
        or set(s.rotations[index]) != set(_SENSORS)
    ):
        raise ValueError("Expected matching RW3 sample with twelve rotations")
    markers = s.frames[index].markers
    xyz = []
    for name in _SENSORS:
        marker = markers.get(name)
        if marker is None or marker.name != name or marker.occluded:
            raise ValueError(f"Missing or occluded sensor {name}")
        xyz.append((marker.x, marker.y, marker.z))
    raw = _array([s.rotations[index][n] for n in _SENSORS], (_COUNT, 3, 3))
    return orientations_to_matrix(raw, "matrix"), _array(xyz, (_COUNT, 3))


def _robust_rows(
    fit: ClubFrameResidual, tangent: Array, delta: float
) -> tuple[Array, Array]:
    """Differentiate the square-root Huber scale without dividing by a vanishing weight."""
    rhs = np.concatenate((fit.twist_error[:, :, None], tangent), axis=2)
    if fit.cholesky is None:
        raise ValueError("Expected factored covariance")
    white = np.linalg.solve(fit.cholesky, rhs)
    z, j = white[:, :, 0], white[:, :, 1:]
    w, d = fit.weights, fit.mahalanobis
    a = np.sqrt(2 - w) * np.sqrt(delta) / np.sqrt(np.maximum(d, delta))
    u = z / np.where(d > 0, d, 1)[:, None]
    radial = (u[:, :, None] * u[:, None, :]) @ j
    jac = a[:, None, None] * (j - ((1 - w) / (2 - w))[:, None, None] * radial)
    return (a[:, None] * z).ravel(), jac.reshape(-1, tangent.shape[-1])


def _bindings(mapping: object) -> None:
    if not isinstance(mapping, Mapping) or set(mapping) != set(_SENSORS):
        raise ValueError("Expected a mapping for all twelve sensors")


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
        _bindings(body_by_sensor)
        if not all(isinstance(n, str) and n.strip() for n in body_by_sensor.values()):
            raise ValueError("Expected twelve named sensor-to-body bindings")
        self._model = model
        self._ids = [
            mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, body_by_sensor[n])
            for n in _SENSORS
        ]
        if min(self._ids) <= 0 or not model.nv:
            raise ValueError("Expected known non-world bodies and movable model")
        r, p = _observed(static, index)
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
        _bindings(covariance)
        delta = finite_scalar(huber_delta, "huber_delta")
        cfg = ClubFrameResidualSettings(huber_delta=delta)
        cov = np.stack([_array(covariance[n], (6, 6)) for n in _SENSORS])
        observed, xyz = _observed(stream, index)
        data = self._kinematics(q)
        body = data.xmat[self._ids].reshape(-1, 3, 3)
        rotation = body @ self._rotation
        pos = data.xpos[self._ids] + np.einsum("nij,nj->ni", body, self._offset)
        with np.errstate(invalid="raise", over="raise", divide="raise", under="ignore"):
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
            rows, derivative = _robust_rows(fit, jac, delta)
        if not (np.isfinite(rows).all() and np.isfinite(derivative).all()):
            raise ValueError("Nonfinite sensor linearization")
        return SensorFit(_SENSORS, pos, rotation, fit.twist_error, rows, derivative)
