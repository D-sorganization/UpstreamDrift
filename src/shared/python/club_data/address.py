"""Synthetic address fixtures, with the shaft tip as the mounting datum."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from src.shared.python.core.physical_inertia import validate_physical_inertia
from src.shared.python.spatial_algebra.inertia import mcI, transform_spatial_inertia

Vector = tuple[float, float, float]
Matrix = tuple[Vector, Vector, Vector]


def _vector(a: np.ndarray) -> Vector:
    return float(a[0]), float(a[1]), float(a[2])


def _matrix(a: np.ndarray) -> Matrix:
    return _vector(a[0]), _vector(a[1]), _vector(a[2])


@dataclass(frozen=True, slots=True)
class MountedHead:
    """Terminal rigid load, expressed in shaft axes relative to the seated tip."""

    mass_kg: float
    tip_to_cg_m: Vector
    inertia_cg_kg_m2: Matrix

    def __post_init__(self) -> None:
        if (
            isinstance(self.mass_kg, (bool, np.bool_))
            or not math.isfinite(self.mass_kg)
            or self.mass_kg <= 0
        ):
            raise ValueError("Expected a finite positive head mass")
        if len(self.tip_to_cg_m) != 3 or not all(map(math.isfinite, self.tip_to_cg_m)):
            raise ValueError("Expected a finite tip to CG offset")
        validate_physical_inertia(np.asarray(self.inertia_cg_kg_m2))

    @property
    def spatial_inertia(self) -> np.ndarray:
        """Map tip twist [angular, linear] to momentum about that tip."""
        return mcI(
            self.mass_kg,
            np.asarray(self.tip_to_cg_m),
            np.asarray(self.inertia_cg_kg_m2),
        )


@dataclass(frozen=True, slots=True)
class Address:
    """Immutable mount, fixture and measured angles. Matrix tuples are rows."""

    shaft_to_head: Matrix
    tip_m: Vector
    head_to_world: Matrix
    origin_world_m: Vector
    face_frame: Matrix
    loft_deg: float
    lie_deg: float
    face_angle_deg: float

    @property
    def shaft_world(self) -> np.ndarray:
        """Inward unit bore in the address frame."""
        return np.asarray(self.head_to_world) @ np.asarray(self.shaft_to_head)[:, 1]

    def mount_head(self, mass_kg: float, cg_m: Vector, inertia: Matrix) -> MountedHead:
        """Rotate the CG tensor and verify the tip momentum map for all twists."""
        basis = np.asarray(self.shaft_to_head)
        offset = np.subtract(cg_m, self.tip_m)
        tensor = validate_physical_inertia(np.asarray(inertia))
        transformed = basis.T @ tensor @ basis
        head = MountedHead(
            mass_kg,
            _vector(basis.T @ offset),
            _matrix(0.5 * (transformed + transformed.T)),
        )
        native = mcI(mass_kg, offset, tensor)
        expected = transform_spatial_inertia(native, np.kron(np.eye(2), basis))
        if not np.allclose(head.spatial_inertia, expected, rtol=1e-12, atol=1e-15):
            raise ValueError("Shaft mount failed momentum conservation")
        return head

    def world_point(self, point_m: Vector) -> np.ndarray:
        """Transform a finite native head point to the address frame, in m."""
        point = np.asarray(point_m, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("Expected a finite native point")
        return np.asarray(self.head_to_world) @ point + self.origin_world_m


def _fixture(
    convention: str, bore: np.ndarray, clock: np.ndarray, normal: np.ndarray
) -> np.ndarray:
    if convention == "soled":
        if math.hypot(*bore[:2]) < 1e-10:
            raise ValueError("Vertical shaft cannot prescribe a soled azimuth")
        return Rotation.from_euler("z", math.atan2(bore[0], bore[1])).as_matrix()
    if convention != "square_face":
        raise ValueError("Unknown address convention")
    # Level the shaft clocking mark while keeping the heel line horizontal.
    pitch = math.atan2(clock[2], clock[0])
    level = Rotation.from_euler("y", pitch).as_matrix()
    nx, ny, _ = level @ normal
    if math.hypot(nx, ny) < 1e-10:
        raise ValueError("Vertical face cannot define a square azimuth")
    return Rotation.from_euler("z", -math.atan2(ny, nx)).as_matrix() @ level


def solve_address(
    *,
    convention: str,
    axis: Vector,
    origin_m: Vector,
    depth_m: float,
    sole_z_m: float,
    face_frame: np.ndarray,
) -> Address:
    """Clock shaft X toward head X and measure the face and shaft after fixturing."""
    bore = np.asarray(axis, dtype=float)
    if (
        bore.shape != (3,)
        or not math.isclose(math.hypot(*bore), 1.0)
        or abs(bore[0]) >= 1 - 1e-10
        or not math.isfinite(depth_m)
        or depth_m <= 0
        or not math.isfinite(sole_z_m)
        or face_frame.shape != (3, 3)
        or not np.allclose(face_frame.T @ face_frame, np.eye(3), atol=1e-10, rtol=0)
        or np.linalg.det(face_frame) < 0
    ):
        raise ValueError("Expected a proper face, clockable unit bore and valid seat")
    tip = np.asarray(origin_m) + depth_m * bore
    if tip.shape != (3,) or not np.isfinite(tip).all():
        raise ValueError("Expected a finite seated shaft tip")
    bore = bore / np.linalg.norm(bore)
    up = np.cross([1.0, 0.0, 0.0], bore)
    up /= np.linalg.norm(up)
    clock = np.cross(bore, up)
    mount = np.column_stack((clock, bore, up))
    r = _fixture(convention, bore, clock, face_frame[:, 0])
    x, y, z = r @ face_frame[:, 0]
    sx, sy, sz = r @ bore
    return Address(
        shaft_to_head=_matrix(mount),
        tip_m=_vector(tip),
        head_to_world=_matrix(r),
        origin_world_m=(0, 0, -sole_z_m * r[2, 2]),
        face_frame=_matrix(face_frame),
        loft_deg=math.degrees(math.atan2(z, math.hypot(x, y))),
        face_angle_deg=math.degrees(math.atan2(y, x)),
        lie_deg=math.degrees(math.atan2(abs(sz), math.hypot(sx, sy))),
    )
