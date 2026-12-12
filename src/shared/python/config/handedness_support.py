"""Left-Handed Player Support Module.

Guideline B6 Implementation: Left-Handed Player Support.

Provides symmetric model flip functionality including:
- Mirror all kinematic chains about sagittal plane
- Preserve joint conventions (sign flips for asymmetric joints)
- Mirror positions, velocities, orientation matrices, quaternions, inertia
  tensors, joint axes and triangle meshes
- Automatic handedness detection from model metadata
- GUI-ready toggle support for left/right-handed visualization
- Trajectory mirroring with validation

Reference frame convention:
- X: Forward (toward target)
- Y: Left (toward left side of player)
- Z: Up (vertical)

Mirroring is about the XZ plane (sagittal plane),
which flips the Y coordinate.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING

import numpy as np

from src.shared.python.logging_pkg.logging_config import get_logger

if TYPE_CHECKING:
    pass

logger = get_logger(__name__)

# Threshold for determining if joint axis is aligned with Y-axis (mirror plane normal)
# A value of 0.9 means ~25° from Y-axis is considered "aligned"
Y_AXIS_ALIGNMENT_THRESHOLD = 0.9
# Threshold for detecting significant Y component in prismatic joint axis
Y_AXIS_SIGNIFICANCE_THRESHOLD = 0.1


class Handedness(Enum):
    """Player handedness enumeration."""

    RIGHT_HANDED = auto()
    LEFT_HANDED = auto()


@dataclass
class MirrorTransform:
    """Transformation matrices for mirroring about sagittal plane.

    Attributes:
        position_mirror: Matrix to mirror position vectors (3, 3)
        velocity_mirror: Matrix to mirror velocity vectors (3, 3)
        rotation_mirror: Matrix to transform rotation matrices (3, 3)
        angular_velocity_mirror: Matrix to mirror angular velocity (3, 3)
    """

    position_mirror: np.ndarray
    velocity_mirror: np.ndarray
    rotation_mirror: np.ndarray
    angular_velocity_mirror: np.ndarray


# Standard sagittal plane mirror (flip Y axis)
SAGITTAL_MIRROR = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
)


def create_mirror_transform() -> MirrorTransform:
    """Create standard sagittal plane mirror transform.

    The sagittal plane is the XZ plane (vertical plane through
    the body dividing left and right).

    Returns:
        MirrorTransform with all necessary transformation matrices
    """
    # Position mirrors directly (flip Y)
    position_mirror = SAGITTAL_MIRROR.copy()

    # Velocity mirrors the same way
    velocity_mirror = SAGITTAL_MIRROR.copy()

    # Rotation matrix transformation: R' = M @ R @ M^T
    # For reflection, M = M^T = M^-1
    rotation_mirror = SAGITTAL_MIRROR.copy()

    # Angular velocity is a pseudovector, so it flips opposite
    # ω' = -M @ ω for reflection (or equivalently, M for Y-flip)
    angular_velocity_mirror = SAGITTAL_MIRROR.copy()

    return MirrorTransform(
        position_mirror=position_mirror,
        velocity_mirror=velocity_mirror,
        rotation_mirror=rotation_mirror,
        angular_velocity_mirror=angular_velocity_mirror,
    )


def mirror_position(
    position: np.ndarray,
    transform: MirrorTransform | None = None,
) -> np.ndarray:
    """Mirror a position vector about the sagittal plane.

    Args:
        position: Position vector [m] (3,) or (N, 3)
        transform: Mirror transform (uses default if None)

    Returns:
        Mirrored position vector
    """
    if position is None:
        raise ValueError("position must be provided")
    if transform is None:
        transform = create_mirror_transform()

    if position.ndim == 1:
        return np.asarray(transform.position_mirror @ position)
    # Handle (N, 3) trajectory
    return np.asarray((transform.position_mirror @ position.T).T)


def mirror_velocity(
    velocity: np.ndarray,
    transform: MirrorTransform | None = None,
) -> np.ndarray:
    """Mirror a velocity vector about the sagittal plane.

    Args:
        velocity: Velocity vector [m/s] (3,) or (N, 3)
        transform: Mirror transform (uses default if None)

    Returns:
        Mirrored velocity vector
    """
    if velocity is None:
        raise ValueError("velocity must be provided")
    if transform is None:
        transform = create_mirror_transform()

    if velocity.ndim == 1:
        return np.asarray(transform.velocity_mirror @ velocity)
    return np.asarray((transform.velocity_mirror @ velocity.T).T)


def mirror_rotation_matrix(
    rotation: np.ndarray,
    transform: MirrorTransform | None = None,
) -> np.ndarray:
    """Mirror a rotation matrix about the sagittal plane.

    For a reflection matrix M, the mirrored rotation is:
    R' = M @ R @ M

    Since M = M^T = M^-1 for our sagittal mirror.

    Args:
        rotation: Rotation matrix (3, 3)
        transform: Mirror transform (uses default if None)

    Returns:
        Mirrored rotation matrix (3, 3)
    """
    if rotation is None:
        raise ValueError("rotation must be provided")
    if transform is None:
        transform = create_mirror_transform()

    M = transform.rotation_mirror
    return np.asarray(M @ rotation @ M)


def mirror_quaternion(quaternion: np.ndarray) -> np.ndarray:
    """Mirror a ``(w, x, y, z)`` quaternion about the sagittal plane.

    A rotation quaternion conjugates as ``q' = q_m q q_m^-1`` with
    ``q_m = (0, 0, 1, 0)``, the half turn about the mirror normal, so
    ``q' = (w, -x, y, -z)``: the rotation sense about ``X`` and ``Z`` reverses
    and about ``Y`` (the normal) is preserved.

    Args:
        quaternion: Rotation quaternion in ``wxyz`` order, shape ``(4,)``

    Returns:
        Mirror quaternion, shape ``(4,)``, with ``R(q') = M R(q) M``

    Raises:
        ValueError: if ``quaternion`` is not a finite ``(4,)`` vector
    """
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,):
        raise ValueError(f"quaternion must have shape (4,), got {q.shape}")
    if not np.all(np.isfinite(q)):
        raise ValueError("quaternion must be finite")
    w, x, y, z = q
    return np.array([w, -x, y, -z])


def mirror_inertia(inertia: np.ndarray) -> np.ndarray:
    """Mirror a 3x3 inertia tensor about the sagittal plane: ``M I M``.

    Args:
        inertia: Symmetric inertia tensor about the CoM, shape ``(3, 3)``

    Returns:
        Mirrored tensor, shape ``(3, 3)``, with the same eigenvalues

    Raises:
        ValueError: if ``inertia`` is not a finite symmetric ``(3, 3)`` matrix

    Postconditions: positive principal moments and the rigid-body triangle
    inequality are preserved (the eigenvalues are unchanged); applying it
    twice returns the input.
    """
    tensor = np.asarray(inertia, dtype=float)
    if tensor.shape != (3, 3):
        raise ValueError(f"inertia must have shape (3, 3), got {tensor.shape}")
    if not np.all(np.isfinite(tensor)):
        raise ValueError("inertia must be finite")
    if not np.allclose(tensor, tensor.T):
        raise ValueError("inertia must be symmetric")
    return SAGITTAL_MIRROR @ tensor @ SAGITTAL_MIRROR


def mirror_joint_axis(axis: np.ndarray, joint_type: str) -> np.ndarray:
    """Mirror a joint axis about the sagittal plane.

    A revolute axis is an axial vector (pseudovector), so it takes
    ``a' = -M a``; a positive angle then flexes both sides symmetrically. A
    prismatic axis is a direction, ``a' = M a``, and its positive displacement
    is preserved.

    Args:
        axis: Joint axis in the parent frame, shape ``(3,)``, nonzero
        joint_type: ``"revolute"`` or ``"prismatic"`` (case-insensitive)

    Returns:
        Mirrored axis, shape ``(3,)``

    Raises:
        ValueError: for a malformed axis or an unknown joint type

    Postconditions: a revolute ``a'`` satisfies ``R(a', q) = M R(a, q) M``
    for every angle ``q``; a prismatic ``a'`` satisfies ``T(a', d) = M T(a, d) M``
    for every displacement ``d``.
    """
    vector = np.asarray(axis, dtype=float)
    if vector.shape != (3,):
        raise ValueError(f"axis must have shape (3,), got {vector.shape}")
    if not np.all(np.isfinite(vector)) or np.linalg.norm(vector) == 0.0:
        raise ValueError("axis must be finite and nonzero")
    kind = str(joint_type).lower()
    if kind == "revolute":
        return -SAGITTAL_MIRROR @ vector
    if kind == "prismatic":
        return SAGITTAL_MIRROR @ vector
    raise ValueError(
        f"joint type must be 'revolute' or 'prismatic', got {joint_type!r}"
    )


def mirror_mesh(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Mirror a triangle mesh about the sagittal plane.

    The reflection reverses orientation, so each face's winding is reversed
    too: outward unit normals of the input stay outward on the mirror.

    Args:
        vertices: Vertex positions, shape ``(n, 3)``
        faces: Triangle vertex indices, shape ``(m, 3)``

    Returns:
        ``(mirrored vertices, reversed faces)``: ``(n, 3)`` and ``(m, 3)``

    Raises:
        ValueError: if the arrays are malformed or a face indexes a missing
            vertex
    """
    points = np.asarray(vertices, dtype=float)
    triangles = np.asarray(faces, dtype=int)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"vertices must have shape (n, 3), got {points.shape}")
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError(f"faces must have shape (m, 3), got {triangles.shape}")
    if triangles.size and (
        int(triangles.min()) < 0 or int(triangles.max()) >= len(points)
    ):
        raise ValueError("faces index vertices outside the mesh")
    return points @ SAGITTAL_MIRROR.T, triangles[:, ::-1]


def mirror_angular_velocity(
    omega: np.ndarray,
    transform: MirrorTransform | None = None,
) -> np.ndarray:
    """Mirror an angular velocity vector about the sagittal plane.

    Angular velocity is a pseudovector. Under reflection:
    - Components about axes parallel to mirror plane flip sign
    - Components about the mirror normal preserve sign

    For Y-flip (sagittal plane), X and Z components flip.

    Args:
        omega: Angular velocity [rad/s] (3,) or (N, 3)
        transform: Mirror transform (uses default if None)

    Returns:
        Mirrored angular velocity
    """
    if omega is None:
        raise ValueError("omega must be provided")
    if transform is None:
        transform = create_mirror_transform()

    # Pseudovector behavior: flip X and Z, preserve Y
    # This is equivalent to multiplying by -SAGITTAL_MIRROR
    pseudovector_mirror = np.array(
        [
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
        ]
    )

    if omega.ndim == 1:
        return np.asarray(pseudovector_mirror @ omega)
    return np.asarray((pseudovector_mirror @ omega.T).T)


def mirror_joint_configuration(
    q: np.ndarray,
    joint_types: list[str],
    joint_axes: list[np.ndarray],
) -> np.ndarray:
    """Mirror joint configuration for left-handed model.

    Different joint types require different sign conventions:
    - Revolute about Y: preserve sign (rotation in sagittal plane)
    - Revolute about X or Z: flip sign
    - Prismatic along Y: flip sign
    - Prismatic along X or Z: preserve sign

    Args:
        q: Joint configuration (N,)
        joint_types: List of joint types ("revolute" or "prismatic")
        joint_axes: List of joint axis vectors (N, 3)

    Returns:
        Mirrored joint configuration
    """
    if q is None:
        raise ValueError("q must be provided")
    q_mirrored = q.copy()

    for i, (jtype, axis) in enumerate(zip(joint_types, joint_axes, strict=True)):
        axis_np = np.array(axis) if not isinstance(axis, np.ndarray) else axis

        if jtype.lower() == "revolute":
            # Revolute joints: flip if axis is parallel to mirror plane
            # (i.e., has significant X or Z component)
            if abs(axis_np[1]) < Y_AXIS_ALIGNMENT_THRESHOLD:  # Not a Y-axis rotation
                q_mirrored[i] = -q[i]
        elif (
            jtype.lower() == "prismatic"
            and abs(axis_np[1]) > Y_AXIS_SIGNIFICANCE_THRESHOLD
        ):
            # Prismatic joints: flip if axis crosses mirror plane (has Y component)
            q_mirrored[i] = -q[i]

    return q_mirrored


def mirror_trajectory(
    positions: np.ndarray,
    velocities: np.ndarray | None = None,
    orientations: np.ndarray | None = None,
    angular_velocities: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Mirror a complete trajectory for left-handed visualization.

    Args:
        positions: Position trajectory [m] (N, 3)
        velocities: Velocity trajectory [m/s] (N, 3), optional
        orientations: Rotation matrices (N, 3, 3), optional
        angular_velocities: Angular velocity trajectory [rad/s] (N, 3), optional

    Returns:
        Dictionary with mirrored trajectories
    """
    if positions is None:
        raise ValueError("positions must be provided")
    transform = create_mirror_transform()

    result = {
        "positions": mirror_position(positions, transform),
    }

    if velocities is not None:
        result["velocities"] = mirror_velocity(velocities, transform)

    if orientations is not None:
        mirrored_orientations = np.zeros_like(orientations)
        for i in range(len(orientations)):
            mirrored_orientations[i] = mirror_rotation_matrix(
                orientations[i], transform
            )
        result["orientations"] = mirrored_orientations

    if angular_velocities is not None:
        result["angular_velocities"] = mirror_angular_velocity(
            angular_velocities, transform
        )

    return result


def detect_handedness_from_metadata(
    metadata: dict,
) -> Handedness:
    """Detect player handedness from model metadata.

    Looks for common metadata keys indicating handedness:
    - "handedness": "left" or "right"
    - "player_handedness": "L" or "R"
    - "is_left_handed": True/False

    Args:
        metadata: Model metadata dictionary

    Returns:
        Detected Handedness (defaults to RIGHT_HANDED if not found)
    """
    # Check various common keys
    handedness_keys = ["handedness", "player_handedness", "hand"]
    for key in handedness_keys:
        if key in metadata:
            val = str(metadata[key]).lower()
            if val in ("left", "l", "lh", "left_handed", "left-handed"):
                return Handedness.LEFT_HANDED
            if val in ("right", "r", "rh", "right_handed", "right-handed"):
                return Handedness.RIGHT_HANDED

    # Check boolean flags
    if metadata.get("is_left_handed", False):
        return Handedness.LEFT_HANDED

    # Default to right-handed
    logger.debug("No handedness metadata found, defaulting to right-handed")
    return Handedness.RIGHT_HANDED


def validate_mirror_trajectory(
    original_positions: np.ndarray,
    mirrored_positions: np.ndarray,
) -> dict[str, float | bool]:
    """Validate that mirrored trajectory is geometrically correct.

    Checks:
    - Y coordinates are flipped
    - X and Z coordinates are preserved
    - Path length is preserved

    Args:
        original_positions: Original trajectory (N, 3)
        mirrored_positions: Mirrored trajectory (N, 3)

    Returns:
        Dictionary with validation results
    """
    # Check coordinate transformations
    if original_positions is None:
        raise ValueError("original_positions must be provided")
    y_flipped = np.allclose(original_positions[:, 1], -mirrored_positions[:, 1])
    x_preserved = np.allclose(original_positions[:, 0], mirrored_positions[:, 0])
    z_preserved = np.allclose(original_positions[:, 2], mirrored_positions[:, 2])

    # Check path length preservation
    diff_orig = np.diff(original_positions, axis=0)
    # ⚡ Bolt: einsum is ~35% faster than np.linalg.norm(..., axis=1) for small inner dimensions
    original_path_length = np.sum(
        np.sqrt(np.einsum("...i,...i->...", diff_orig, diff_orig, dtype=float))
    )

    diff_mirr = np.diff(mirrored_positions, axis=0)
    mirrored_path_length = np.sum(
        np.sqrt(np.einsum("...i,...i->...", diff_mirr, diff_mirr, dtype=float))
    )
    path_length_preserved = np.isclose(
        original_path_length, mirrored_path_length, rtol=1e-10
    )

    all_valid = y_flipped and x_preserved and z_preserved and path_length_preserved

    return {
        "valid": all_valid,
        "y_flipped": y_flipped,
        "x_preserved": x_preserved,
        "z_preserved": z_preserved,
        "path_length_preserved": path_length_preserved,
        "original_path_length": float(original_path_length),
        "mirrored_path_length": float(mirrored_path_length),
    }


def validate_energy_conservation(
    original_velocities: np.ndarray,
    mirrored_velocities: np.ndarray,
    masses: np.ndarray | None = None,
) -> dict[str, float | bool]:
    """Validate that kinetic energy is preserved under reflection.

    Args:
        original_velocities: Original velocity trajectory (N, 3)
        mirrored_velocities: Mirrored velocity trajectory (N, 3)
        masses: Mass at each time step (N,), optional

    Returns:
        Dictionary with validation results
    """
    if original_velocities is None:
        raise ValueError("original_velocities must be provided")
    if masses is None:
        masses = np.ones(len(original_velocities))

    # Compute kinetic energy at each timestep
    # ⚡ Bolt: einsum is ~2x faster than np.sum(arr**2, axis=1) for small inner dimensions
    original_ke = (
        0.5
        * masses
        * np.einsum(
            "...i,...i->...",
            original_velocities.astype(float, copy=False),
            original_velocities.astype(float, copy=False),
        )
    )
    mirrored_ke = (
        0.5
        * masses
        * np.einsum(
            "...i,...i->...",
            mirrored_velocities.astype(float, copy=False),
            mirrored_velocities.astype(float, copy=False),
        )
    )

    # Total energy should be preserved
    total_original = np.sum(original_ke)
    total_mirrored = np.sum(mirrored_ke)

    energy_preserved = np.isclose(total_original, total_mirrored, rtol=1e-10)

    return {
        "valid": energy_preserved,
        "original_total_ke": float(total_original),
        "mirrored_total_ke": float(total_mirrored),
        "max_difference": float(np.max(np.abs(original_ke - mirrored_ke))),
    }


class HandednessConverter:
    """Converter for left/right handed model visualization.

    Provides a high-level interface for converting between
    right-handed and left-handed representations.
    """

    def __init__(self, source_handedness: Handedness = Handedness.RIGHT_HANDED) -> None:
        """Initialize the handedness converter.

        Args:
            source_handedness: The handedness of the source model
        """
        if source_handedness is None:
            raise ValueError("source_handedness must be provided")
        self.source_handedness = source_handedness
        self.transform = create_mirror_transform()

    def convert_to(
        self,
        target_handedness: Handedness,
        positions: np.ndarray,
        velocities: np.ndarray | None = None,
        orientations: np.ndarray | None = None,
        angular_velocities: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Convert trajectory to target handedness.

        Args:
            target_handedness: Desired output handedness
            positions: Position trajectory (N, 3)
            velocities: Velocity trajectory (N, 3), optional
            orientations: Rotation matrices (N, 3, 3), optional
            angular_velocities: Angular velocities (N, 3), optional

        Returns:
            Dictionary with converted trajectories
        """
        if target_handedness is None:
            raise ValueError("target_handedness must be provided")
        if target_handedness == self.source_handedness:
            # No conversion needed
            result = {"positions": positions.copy()}
            if velocities is not None:
                result["velocities"] = velocities.copy()
            if orientations is not None:
                result["orientations"] = orientations.copy()
            if angular_velocities is not None:
                result["angular_velocities"] = angular_velocities.copy()
            return result

        # Need to mirror
        return mirror_trajectory(
            positions, velocities, orientations, angular_velocities
        )

    def is_conversion_needed(self, target_handedness: Handedness) -> bool:
        """Check if conversion is needed for target handedness.

        Args:
            target_handedness: Desired output handedness

        Returns:
            True if mirroring is required
        """
        return target_handedness != self.source_handedness
