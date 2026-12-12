"""Tests for Left-Handed Player Support.

Guideline B6 implementation tests.
"""

from __future__ import annotations

import numpy as np
import pytest
from src.shared.python.config.handedness_support import (
    SAGITTAL_MIRROR,
    Handedness,
    HandednessConverter,
    detect_handedness_from_metadata,
    mirror_angular_velocity,
    mirror_inertia,
    mirror_joint_axis,
    mirror_joint_configuration,
    mirror_mesh,
    mirror_position,
    mirror_quaternion,
    mirror_rotation_matrix,
    mirror_trajectory,
    mirror_velocity,
    validate_energy_conservation,
    validate_mirror_trajectory,
)


def _quat_to_matrix(wxyz: np.ndarray) -> np.ndarray:
    """Rotation matrix of a ``(w, x, y, z)`` quaternion."""
    w, x, y, z = np.asarray(wxyz, dtype=float) / np.linalg.norm(wxyz)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation of ``angle`` about the unit ``axis``."""
    a = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    cross = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


class TestMirrorQuaternion:
    """The quaternion mirror is the reflection's rotation conjugation."""

    @pytest.mark.parametrize(
        "wxyz",
        ([1.0, 0.0, 0.0, 0.0], [0.5, -0.5, 0.5, -0.5], [0.36, 0.48, -0.8, 0.0]),
    )
    def test_conjugates_the_rotation(self, wxyz: list[float]) -> None:
        q = np.array(wxyz)
        expected = SAGITTAL_MIRROR @ _quat_to_matrix(q) @ SAGITTAL_MIRROR
        np.testing.assert_allclose(
            _quat_to_matrix(mirror_quaternion(q)), expected, atol=1e-15
        )
        assert np.linalg.det(_quat_to_matrix(mirror_quaternion(q))) == pytest.approx(
            1.0, abs=1e-15
        )

    def test_is_an_involution(self) -> None:
        q = np.array([0.5, -0.5, 0.5, -0.5])
        np.testing.assert_array_equal(mirror_quaternion(mirror_quaternion(q)), q)

    def test_rejects_a_non_quaternion(self) -> None:
        with pytest.raises(ValueError, match="quaternion"):
            mirror_quaternion(np.zeros(3))


class TestMirrorInertia:
    """The inertia conjugation keeps the physical bounds."""

    INERTIA = np.array([[2.0, 0.3, 0.1], [0.3, 3.0, 0.2], [0.1, 0.2, 4.0]])

    def test_eigenvalues_and_bounds_are_preserved(self) -> None:
        mirrored = mirror_inertia(self.INERTIA)
        np.testing.assert_allclose(mirrored, mirrored.T, atol=0.0)
        np.testing.assert_allclose(
            np.sort(np.linalg.eigvalsh(mirrored)),
            np.sort(np.linalg.eigvalsh(self.INERTIA)),
            atol=1e-15,
        )
        largest, middle, smallest = np.sort(np.linalg.eigvalsh(mirrored))[::-1]
        assert smallest > 0.0
        assert largest <= middle + smallest + 1e-15

    def test_is_an_involution(self) -> None:
        np.testing.assert_allclose(
            mirror_inertia(mirror_inertia(self.INERTIA)), self.INERTIA, atol=1e-15
        )

    def test_rejects_an_asymmetric_tensor(self) -> None:
        with pytest.raises(ValueError, match="symmetric"):
            mirror_inertia(
                np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
            )


class TestMirrorJointAxis:
    """Axial vectors are pseudovectors; polar ones are plain vectors."""

    AXIS = np.array([0.3, -0.4, 0.8660254037844386])
    ANGLE = 0.37

    def test_revolute_axis_flips_after_reflection(self) -> None:
        mirrored = mirror_joint_axis(self.AXIS, "revolute")
        np.testing.assert_allclose(mirrored, -SAGITTAL_MIRROR @ self.AXIS)
        np.testing.assert_allclose(
            _rotation(mirrored, self.ANGLE),
            SAGITTAL_MIRROR @ _rotation(self.AXIS, self.ANGLE) @ SAGITTAL_MIRROR,
            atol=1e-15,
        )

    def test_prismatic_axis_keeps_the_reflection(self) -> None:
        mirrored = mirror_joint_axis(self.AXIS, "prismatic")
        np.testing.assert_allclose(mirrored, SAGITTAL_MIRROR @ self.AXIS)
        displacement = self.AXIS * 0.02
        np.testing.assert_allclose(
            mirrored * 0.02, SAGITTAL_MIRROR @ displacement, atol=1e-15
        )

    def test_rejects_an_unknown_joint_type(self) -> None:
        with pytest.raises(ValueError, match="joint type"):
            mirror_joint_axis(self.AXIS, "ball")


class TestMirrorMesh:
    """Reflected vertices plus reversed winding keep the normals outward."""

    VERTICES = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )

    @staticmethod
    def _outward(vertices: np.ndarray) -> np.ndarray:
        """Faces of the tetrahedron wound outward from its centroid."""
        centre = vertices.mean(axis=0)
        faces = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
        for face in faces:
            a, b, c = vertices[face]
            if np.cross(b - a, c - a) @ (centre - a) > 0.0:
                face[[1, 2]] = face[[2, 1]]
        return faces

    def test_reflects_vertices_and_reverses_winding(self) -> None:
        faces = self._outward(self.VERTICES)
        vertices, mirrored = mirror_mesh(self.VERTICES, faces)
        np.testing.assert_allclose(vertices, self.VERTICES @ SAGITTAL_MIRROR.T)
        np.testing.assert_array_equal(mirrored, faces[:, ::-1])

    def test_outward_normals_stay_outward(self) -> None:
        faces = self._outward(self.VERTICES)
        vertices, mirrored = mirror_mesh(self.VERTICES, faces)
        centre = vertices.mean(axis=0)
        for face in mirrored:
            a, b, c = vertices[face]
            assert np.cross(b - a, c - a) @ (centre - a) < 0.0

    def test_is_an_involution(self) -> None:
        faces = self._outward(self.VERTICES)
        once, once_faces = mirror_mesh(self.VERTICES, faces)
        twice, twice_faces = mirror_mesh(once, once_faces)
        np.testing.assert_allclose(twice, self.VERTICES, atol=1e-15)
        np.testing.assert_array_equal(twice_faces, faces)

    def test_rejects_mismatched_faces(self) -> None:
        with pytest.raises(ValueError, match="faces"):
            mirror_mesh(self.VERTICES, np.array([[0, 1, 9]]))


class TestMirrorPosition:
    """Tests for position mirroring."""

    def test_y_coordinate_flips(self) -> None:
        """Y coordinate should flip under sagittal mirror."""
        pos = np.array([1.0, 2.0, 3.0])
        mirrored = mirror_position(pos)

        assert mirrored[0] == pytest.approx(1.0)
        assert mirrored[1] == pytest.approx(-2.0)
        assert mirrored[2] == pytest.approx(3.0)

    def test_origin_unchanged(self) -> None:
        """Origin should be unchanged under mirroring."""
        origin = np.array([0.0, 0.0, 0.0])
        mirrored = mirror_position(origin)

        np.testing.assert_allclose(mirrored, origin)

    def test_trajectory_mirroring(self) -> None:
        """Trajectory (N, 3) should mirror correctly."""
        trajectory = np.array(
            [
                [1.0, 1.0, 0.0],
                [2.0, 2.0, 0.0],
                [3.0, 3.0, 0.0],
            ]
        )

        mirrored = mirror_position(trajectory)

        assert mirrored.shape == trajectory.shape
        np.testing.assert_allclose(mirrored[:, 0], trajectory[:, 0])
        np.testing.assert_allclose(mirrored[:, 1], -trajectory[:, 1])
        np.testing.assert_allclose(mirrored[:, 2], trajectory[:, 2])


class TestMirrorVelocity:
    """Tests for velocity mirroring."""

    def test_y_velocity_flips(self) -> None:
        """Y velocity component should flip."""
        vel = np.array([10.0, 5.0, 3.0])
        mirrored = mirror_velocity(vel)

        assert mirrored[0] == pytest.approx(10.0)
        assert mirrored[1] == pytest.approx(-5.0)
        assert mirrored[2] == pytest.approx(3.0)


class TestMirrorRotation:
    """Tests for rotation matrix mirroring."""

    def test_identity_rotates_to_reflected_identity(self) -> None:
        """Identity rotation should produce flipped identity."""
        R = np.eye(3)
        R_mirrored = mirror_rotation_matrix(R)

        # M @ I @ M = M @ M = I (since M is involutory for our mirror)
        expected = SAGITTAL_MIRROR @ np.eye(3) @ SAGITTAL_MIRROR
        np.testing.assert_allclose(R_mirrored, expected, atol=1e-10)

    def test_mirrored_rotation_is_orthogonal(self) -> None:
        """Mirrored rotation should remain orthogonal."""
        # Create a rotation about Z axis
        angle = np.pi / 4
        R = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0],
                [np.sin(angle), np.cos(angle), 0],
                [0, 0, 1],
            ]
        )

        R_mirrored = mirror_rotation_matrix(R)

        # Check orthogonality
        np.testing.assert_allclose(R_mirrored @ R_mirrored.T, np.eye(3), atol=1e-10)


class TestMirrorAngularVelocity:
    """Tests for angular velocity mirroring."""

    def test_pseudovector_behavior(self) -> None:
        """Angular velocity should behave as pseudovector under reflection."""
        omega = np.array([1.0, 2.0, 3.0])
        mirrored = mirror_angular_velocity(omega)

        # X and Z flip, Y preserves
        assert mirrored[0] == pytest.approx(-1.0)
        assert mirrored[1] == pytest.approx(2.0)
        assert mirrored[2] == pytest.approx(-3.0)


class TestMirrorJointConfiguration:
    """Tests for joint configuration mirroring."""

    def test_y_axis_revolute_preserves(self) -> None:
        """Revolute about Y should preserve sign."""
        q = np.array([0.5])
        joint_types = ["revolute"]
        joint_axes = [np.array([0.0, 1.0, 0.0])]

        q_mirrored = mirror_joint_configuration(q, joint_types, joint_axes)

        assert q_mirrored[0] == pytest.approx(0.5)

    def test_z_axis_revolute_flips(self) -> None:
        """Revolute about Z should flip sign."""
        q = np.array([0.5])
        joint_types = ["revolute"]
        joint_axes = [np.array([0.0, 0.0, 1.0])]

        q_mirrored = mirror_joint_configuration(q, joint_types, joint_axes)

        assert q_mirrored[0] == pytest.approx(-0.5)


class TestMirrorTrajectory:
    """Tests for complete trajectory mirroring."""

    def test_complete_trajectory_mirror(self) -> None:
        """Complete trajectory should mirror all components."""
        positions = np.array([[1.0, 1.0, 0.0], [2.0, 2.0, 0.0]])
        velocities = np.array([[10.0, 5.0, 0.0], [10.0, 5.0, 0.0]])
        orientations = np.array([np.eye(3), np.eye(3)])
        angular_velocities = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])

        result = mirror_trajectory(
            positions, velocities, orientations, angular_velocities
        )

        assert "positions" in result
        assert "velocities" in result
        assert "orientations" in result
        assert "angular_velocities" in result

        # Check Y flip for positions
        np.testing.assert_allclose(result["positions"][:, 1], -positions[:, 1])


class TestHandednessDetection:
    """Tests for handedness detection from metadata."""

    def test_detects_left_handed(self) -> None:
        """Should detect left-handed from metadata."""
        metadata = {"handedness": "left"}
        result = detect_handedness_from_metadata(metadata)
        assert result == Handedness.LEFT_HANDED

    def test_detects_right_handed(self) -> None:
        """Should detect right-handed from metadata."""
        metadata = {"handedness": "right"}
        result = detect_handedness_from_metadata(metadata)
        assert result == Handedness.RIGHT_HANDED

    def test_defaults_to_right(self) -> None:
        """Should default to right-handed when no metadata."""
        metadata: dict[str, object] = {}
        result = detect_handedness_from_metadata(metadata)
        assert result == Handedness.RIGHT_HANDED

    def test_detects_from_boolean_flag(self) -> None:
        """Should detect from is_left_handed flag."""
        metadata = {"is_left_handed": True}
        result = detect_handedness_from_metadata(metadata)
        assert result == Handedness.LEFT_HANDED


class TestValidation:
    """Tests for trajectory and energy validation."""

    def test_valid_mirror_trajectory(self) -> None:
        """Properly mirrored trajectory should validate."""
        original = np.array([[1.0, 1.0, 0.0], [2.0, 2.0, 0.0], [3.0, 3.0, 0.0]])
        mirrored = mirror_position(original)

        result = validate_mirror_trajectory(original, mirrored)

        assert result["valid"]
        assert result["y_flipped"]
        assert result["x_preserved"]
        assert result["z_preserved"]
        assert result["path_length_preserved"]

    def test_energy_conservation(self) -> None:
        """Kinetic energy should be preserved under mirroring."""
        original_v = np.array([[10.0, 5.0, 3.0], [10.0, 5.0, 3.0]])
        mirrored_v = mirror_velocity(original_v)

        result = validate_energy_conservation(original_v, mirrored_v)

        assert result["valid"]
        assert result["original_total_ke"] == pytest.approx(result["mirrored_total_ke"])


class TestHandednessConverter:
    """Tests for HandednessConverter class."""

    def test_no_conversion_same_handedness(self) -> None:
        """No conversion when source and target match."""
        converter = HandednessConverter(Handedness.RIGHT_HANDED)
        positions = np.array([[1.0, 2.0, 3.0]])

        result = converter.convert_to(Handedness.RIGHT_HANDED, positions)

        np.testing.assert_allclose(result["positions"], positions)

    def test_conversion_different_handedness(self) -> None:
        """Should convert when handedness differs."""
        converter = HandednessConverter(Handedness.RIGHT_HANDED)
        positions = np.array([[1.0, 2.0, 3.0]])

        result = converter.convert_to(Handedness.LEFT_HANDED, positions)

        # Y should be flipped
        assert result["positions"][0, 1] == pytest.approx(-2.0)

    def test_is_conversion_needed(self) -> None:
        """Should correctly detect when conversion is needed."""
        converter = HandednessConverter(Handedness.RIGHT_HANDED)

        assert not converter.is_conversion_needed(Handedness.RIGHT_HANDED)
        assert converter.is_conversion_needed(Handedness.LEFT_HANDED)
