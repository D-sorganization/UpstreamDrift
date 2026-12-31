"""Shared CIR rotation and calibration types. Local axes occupy columns."""

from typing import Annotated

import numpy as np
from pydantic import AfterValidator, BaseModel, BeforeValidator, Field, StrictFloat


def reject_boolean(value: object) -> object:
    """Exclude Python and NumPy flags before converting pose coordinates."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("Boolean pose coordinate")
    return value


def check_confidence(value: object) -> float:
    """Reject boolean and out-of-range scores before coercion and after mutation."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError("confidence must be numeric")
    if not value >= 0:
        raise ValueError("confidence must be greater than or equal to 0")
    if not value <= 1:
        raise ValueError("confidence must be less than or equal to 1")
    return float(value)


def check_rotation(v: list[list[float]]) -> list[list[float]]:
    """Require a finite orthonormal right-handed basis."""
    if len(v) != 3 or any(len(row) != 3 for row in v):
        raise ValueError("Rotation must be 3x3 matrix")
    matrix = np.asarray(v, dtype=np.float64)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Rotation must be finite (no NaN/Inf)")
    if not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6):
        raise ValueError("Rotation must be orthonormal (R.T @ R == I)")
    if not np.isclose(np.linalg.det(matrix), 1.0, atol=1e-6):
        raise ValueError("Rotation must be a proper rotation (det == +1)")
    return v


PoseScalar = Annotated[
    StrictFloat, BeforeValidator(reject_boolean), Field(allow_inf_nan=False)
]
Matrix = list[list[PoseScalar]]
RotationMatrix = Annotated[Matrix, AfterValidator(check_rotation)]


class SensorFrame(BaseModel, extra="forbid"):
    """Sensor basis in file order and translation in metres."""

    rotation: RotationMatrix
    position_m: tuple[PoseScalar, PoseScalar, PoseScalar]


def _neutral(value: Matrix) -> Matrix:
    """Require a homogeneous transform with a proper rotation."""
    if np.shape(value) != (4, 4) or value[3] != [0, 0, 0, 1]:
        raise ValueError("Expected a homogeneous 4x4 neutral frame")
    check_rotation([row[:3] for row in value[:3]])
    return value


NeutralFrame = Annotated[Matrix, AfterValidator(_neutral)]


TRIAD_LENGTH_M = 0.1


def triad_parameters(labels: list[str]) -> dict[str, list[str] | list[float]]:
    """Shared C3D UD_TRIAD v1 fields for export and validation."""
    return {
        "SCHEMA": ["ud-triad-v1"],
        "LABELS": labels,
        "LENGTH": [TRIAD_LENGTH_M],
        "UNITS": ["m"],
        "HANDEDNESS": ["right"],
        "AXES": ["local X,Y columns / Z up"],
        "FIDELITY": ["encoded"],
    }
