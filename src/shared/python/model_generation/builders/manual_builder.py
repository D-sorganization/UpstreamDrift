# mypy: ignore-errors
"""
Manual URDF builder for segment-by-segment construction.

This builder allows adding links and joints one at a time,
with validation at each step.
"""

from __future__ import annotations

import logging
import math
from enum import Enum
from typing import Any

from src.shared.python.model_generation.builders.base_builder import (
    BaseURDFBuilder,
    BuildResult,
)
from src.shared.python.model_generation.core.constants import DEFAULT_INERTIA_KG_M2
from src.shared.python.model_generation.core.types import (
    Geometry,
    Inertia,
    Joint,
    JointLimits,
    JointType,
    Link,
    Material,
    Origin,
)
from src.shared.python.model_generation.core.validation import Validator

logger = logging.getLogger(__name__)


class Handedness(Enum):
    """Handedness for model mirroring."""

    LEFT = "left"
    RIGHT = "right"


def _rpy_to_matrix(rpy: tuple[float, float, float]) -> list[list[float]]:
    """Return Rz(yaw) @ Ry(pitch) @ Rx(roll) for URDF fixed-axis rpy."""
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def _matrix_to_rpy(m: list[list[float]]) -> tuple[float, float, float]:
    """Extract URDF fixed-axis (roll, pitch, yaw) from a rotation matrix."""
    sy = math.hypot(m[0][0], m[1][0])
    if sy > 1e-12:
        pitch = math.atan2(-m[2][0], sy)
        roll = math.atan2(m[2][1], m[2][2])
        yaw = math.atan2(m[1][0], m[0][0])
    elif m[2][0] < 0:  # pitch = +pi/2 (gimbal): fold yaw into roll
        pitch = math.pi / 2
        roll = math.atan2(m[0][1], m[1][1])
        yaw = 0.0
    else:  # pitch = -pi/2 (gimbal)
        pitch = -math.pi / 2
        roll = math.atan2(-m[0][1], m[1][1])
        yaw = 0.0
    return (roll, pitch, yaw)


def mirror_rpy(
    rpy: tuple[float, float, float], axis_idx: int
) -> tuple[float, float, float]:
    """Reflect an orientation through the plane normal to ``axis_idx``.

    Mirroring is a right-handed reflection ``M = diag(-1 at axis_idx)``,
    so the mirrored rotation is ``M R M^-1`` (e.g. mirroring about x maps
    a yaw of +pi/2 to -pi/2). The result is returned as URDF rpy.
    """
    sign = [-1.0 if i == axis_idx else 1.0 for i in range(3)]
    rot = _rpy_to_matrix(rpy)
    reflected = [[sign[i] * rot[i][j] * sign[j] for j in range(3)] for i in range(3)]
    return _matrix_to_rpy(reflected)


def mirror_vector(
    vec: tuple[float, ...], axis_idx: int, *, axial: bool = False
) -> tuple[float, ...]:
    """Reflect a vector through the plane normal to ``axis_idx``.

    Polar vectors (positions, prismatic axes) map to ``M v``; axial
    vectors (revolute axes, angular velocity) map to ``det(M) M v = -M v``
    because a reflection reverses orientation.
    """
    result = [-v if i == axis_idx else v for i, v in enumerate(vec)]
    if axial:
        result = [-v for v in result]
    return tuple(result)


def mirror_inertia(inertia: Inertia, axis_idx: int) -> Inertia:
    """Reflect an inertia through the plane normal to ``axis_idx``.

    The centre of mass is a polar vector (``M v``) and the tensor
    transforms as ``M I M``: diagonal terms are unchanged and a product
    of inertia flips sign exactly when precisely one of its axes is the
    mirror axis.
    """
    new_com = list(inertia.center_of_mass)
    new_com[axis_idx] = -new_com[axis_idx]
    return Inertia(
        ixx=inertia.ixx,
        iyy=inertia.iyy,
        izz=inertia.izz,
        ixy=-inertia.ixy if axis_idx != 2 else inertia.ixy,
        ixz=-inertia.ixz if axis_idx != 1 else inertia.ixz,
        iyz=-inertia.iyz if axis_idx != 0 else inertia.iyz,
        mass=inertia.mass,
        center_of_mass=tuple(new_com),  # type: ignore[arg-type]
    )


class ManualBuilder(BaseURDFBuilder):
    """
    Manual URDF builder with segment-by-segment construction.

    Provides a fluent API for building URDF models step by step,
    with validation at each addition.

    Example:
        builder = ManualBuilder("my_robot")
        builder.add_link(Link(name="base", inertia=Inertia.from_box(10, 1, 1, 0.5)))
        builder.add_link(Link(name="arm", inertia=Inertia.from_cylinder(2, 0.05, 0.5)))
        builder.add_joint(Joint(
            name="base_to_arm",
            joint_type=JointType.REVOLUTE,
            parent="base",
            child="arm",
            axis=(1, 0, 0),
        ))
        result = builder.build()
    """

    def __init__(
        self,
        robot_name: str = "robot",
        handedness: Handedness = Handedness.RIGHT,
        validate_on_add: bool = True,
    ) -> None:
        """
        Initialize manual builder.

        Args:
            robot_name: Name for the robot element
            handedness: Default handedness for the model
            validate_on_add: If True, validate each addition immediately
        """
        if robot_name is None:
            raise ValueError("robot_name must be provided")
        super().__init__(robot_name)
        self._links: list[Link] = self._links
        self._joints: list[Joint] = self._joints
        self._handedness = handedness
        self._validate_on_add = validate_on_add

    @property
    def handedness(self) -> Handedness:
        """Get current handedness."""
        return self._handedness

    @handedness.setter
    def handedness(self, value: Handedness) -> None:
        """Set handedness."""
        self._handedness = value

    def add_link(self, link: Link) -> ManualBuilder:
        """
        Add a link to the model.

        Args:
            link: Link to add

        Returns:
            Self for method chaining

        Raises:
            ValueError: If validation fails and validate_on_add is True
        """
        if self._validate_on_add:
            result = Validator.validate_link(link)
            if not result.is_valid:
                errors = "; ".join(result.get_error_messages())
                raise ValueError(f"Link validation failed: {errors}")
            for warning in result.warnings:
                logger.warning(str(warning))

        # Check for duplicate name
        if link.name in self.get_link_names():
            raise ValueError(f"Link '{link.name}' already exists")

        self._links.append(link)
        return self

    def add_joint(self, joint: Joint) -> ManualBuilder:
        """
        Add a joint to the model.

        Args:
            joint: Joint to add

        Returns:
            Self for method chaining

        Raises:
            ValueError: If validation fails and validate_on_add is True
        """
        link_names = set(self.get_link_names())

        if self._validate_on_add:
            result = Validator.validate_joint(joint, link_names)
            if not result.is_valid:
                errors = "; ".join(result.get_error_messages())
                raise ValueError(f"Joint validation failed: {errors}")
            for warning in result.warnings:
                logger.warning(str(warning))

        # Check for duplicate name
        if joint.name in self.get_joint_names():
            raise ValueError(f"Joint '{joint.name}' already exists")

        self._joints.append(joint)
        return self

    def add_segment(self, segment_data: dict[str, Any]) -> ManualBuilder:
        """
        Add a segment (link + joint) from dictionary data.

        This method provides compatibility with the legacy URDFBuilder API.

        Args:
            segment_data: Dictionary with link and joint properties

        Returns:
            Self for method chaining
        """
        if segment_data is None:
            raise ValueError("segment_data must be provided")
        link = self._link_from_dict(segment_data)
        self.add_link(link)

        # Add joint if parent is specified. The segment is atomic: if the
        # joint half is rejected, roll back the link just added so a
        # corrected retry does not hit a duplicate-name error.
        if segment_data.get("parent"):
            try:
                joint = self._joint_from_dict(segment_data)
                self.add_joint(joint)
            except Exception:
                self._links = [
                    existing for existing in self._links if existing is not link
                ]
                raise

        return self

    def remove_link(self, name: str, cascade: bool = True) -> ManualBuilder:
        """
        Remove a link from the model.

        Args:
            name: Name of link to remove
            cascade: If True, also remove child links and joints

        Returns:
            Self for method chaining
        """
        # Find the link
        link_to_remove = None
        for link in self._links:
            if link.name == name:
                link_to_remove = link
                break

        if link_to_remove is None:
            raise ValueError(f"Link '{name}' not found")

        if cascade:
            # Find all descendants
            descendants = self._get_descendants(name)
            names_to_remove = {name} | descendants

            # Remove links
            self._links = [
                link for link in self._links if link.name not in names_to_remove
            ]

            # Remove joints
            self._joints = [
                j
                for j in self._joints
                if j.parent not in names_to_remove and j.child not in names_to_remove
            ]
        else:
            # Just remove this link and joints connecting to it
            self._links = [link for link in self._links if link.name != name]
            self._joints = [
                j for j in self._joints if j.parent != name and j.child != name
            ]

        return self

    def remove_joint(self, name: str) -> ManualBuilder:
        """
        Remove a joint from the model.

        Args:
            name: Name of joint to remove

        Returns:
            Self for method chaining
        """
        if name is None:
            raise ValueError("name must be provided")
        self._joints = [j for j in self._joints if j.name != name]
        return self

    def modify_link(self, name: str, **kwargs: Any) -> ManualBuilder:
        """
        Modify an existing link.

        Args:
            name: Name of link to modify
            **kwargs: Properties to update

        Returns:
            Self for method chaining
        """
        for i, link in enumerate(self._links):
            if link.name == name:
                # Create new link with updated properties
                link_dict = link.to_dict()
                link_dict.update(kwargs)
                self._links[i] = Link.from_dict(link_dict)
                return self

        raise ValueError(f"Link '{name}' not found")

    def modify_joint(self, name: str, **kwargs: Any) -> ManualBuilder:
        """
        Modify an existing joint.

        Args:
            name: Name of joint to modify
            **kwargs: Properties to update

        Returns:
            Self for method chaining
        """
        for i, joint in enumerate(self._joints):
            if joint.name == name:
                joint_dict = joint.to_dict()
                joint_dict.update(kwargs)
                self._joints[i] = Joint.from_dict(joint_dict)
                return self

        raise ValueError(f"Joint '{name}' not found")

    def mirror(self, axis: str = "y") -> ManualBuilder:
        """
        Mirror the model about an axis.

        Mirroring is a right-handed reflection ``M`` (``-1`` on the mirror
        axis): positions and prismatic axes transform as polar vectors
        ``M v``, orientations as ``M R M^-1``, revolute/continuous axes as
        axial vectors ``-M a``, and inertia tensors as ``M I M``. Mirroring
        twice restores the original model.

        Args:
            axis: Axis to mirror about ('x', 'y', or 'z')

        Returns:
            Self for method chaining
        """
        if axis is None:
            raise ValueError("axis must be provided")
        axis_idx = {"x": 0, "y": 1, "z": 2}[axis.lower()]

        # Mirror link origins and geometry
        for link in self._links:
            # Mirror visual origin
            link.visual_origin = Origin(
                xyz=mirror_vector(link.visual_origin.xyz, axis_idx),
                rpy=mirror_rpy(link.visual_origin.rpy, axis_idx),
            )

            # Mirror collision origin
            link.collision_origin = Origin(
                xyz=mirror_vector(link.collision_origin.xyz, axis_idx),
                rpy=mirror_rpy(link.collision_origin.rpy, axis_idx),
            )

            # Mirror COM and inertia tensor
            link.inertia = mirror_inertia(link.inertia, axis_idx)

        # Mirror joint origins and axes. Revolute/continuous axes are
        # axial vectors; prismatic axes are polar vectors.
        for joint in self._joints:
            joint.origin = Origin(
                xyz=mirror_vector(joint.origin.xyz, axis_idx),
                rpy=mirror_rpy(joint.origin.rpy, axis_idx),
            )
            joint.axis = mirror_vector(
                joint.axis,
                axis_idx,
                axial=joint.joint_type in (JointType.REVOLUTE, JointType.CONTINUOUS),
            )

        # Toggle handedness
        self._handedness = (
            Handedness.LEFT
            if self._handedness == Handedness.RIGHT
            else Handedness.RIGHT
        )

        return self

    def get_mirrored(self, axis: str = "y") -> ManualBuilder:
        """
        Get a mirrored copy of the model.

        Args:
            axis: Axis to mirror about

        Returns:
            New ManualBuilder with mirrored model
        """
        # Create copy
        if axis is None:
            raise ValueError("axis must be provided")
        new_builder = ManualBuilder(
            robot_name=self._robot_name,
            handedness=self._handedness,
            validate_on_add=False,
        )

        # Copy links and joints
        new_builder._links.extend(
            [Link.from_dict(link.to_dict()) for link in self._links]
        )
        new_builder._joints.extend(
            [Joint.from_dict(joint.to_dict()) for joint in self._joints]
        )
        new_builder._materials = self._materials.copy()

        # Mirror the copy
        new_builder.mirror(axis)

        return new_builder

    def clear(self) -> None:
        """Clear all links and joints."""
        self._links.clear()
        self._joints.clear()
        self._materials.clear()

    def build(self, **kwargs: Any) -> BuildResult:
        """
        Build the URDF model.

        Returns:
            BuildResult with generated URDF
        """
        # Validate complete model
        validation = self.validate()

        if not validation.is_valid:
            return BuildResult(
                success=False,
                validation=validation,
                error_message="; ".join(validation.get_error_messages()),
                links=self._links.copy(),
                joints=self._joints.copy(),
            )

        # Generate URDF
        urdf_xml = self.to_urdf(pretty_print=kwargs.get("pretty_print", True))

        return BuildResult(
            success=True,
            urdf_xml=urdf_xml,
            links=self._links.copy(),
            joints=self._joints.copy(),
            validation=validation,
            metadata={
                "handedness": self._handedness.value,
                "robot_name": self._robot_name,
            },
        )

    def _get_descendants(self, link_name: str) -> set[str]:
        """Get all descendant link names."""
        if link_name is None:
            raise ValueError("link_name must be provided")
        descendants: set[str] = set()
        queue = [link_name]

        while queue:
            current = queue.pop(0)
            for joint in self._joints:
                if joint.parent == current and joint.child not in descendants:
                    descendants.add(joint.child)
                    queue.append(joint.child)

        return descendants

    def _link_from_dict(self, data: dict[str, Any]) -> Link:
        """Create Link from dictionary data."""
        if data is None:
            raise ValueError("data must be provided")
        name = data["name"]

        # Handle inertia
        physics = data.get("physics", {})
        inertia_data = physics.get("inertia", {})
        mass = physics.get("mass", 1.0)

        inertia = Inertia(
            ixx=inertia_data.get("ixx", DEFAULT_INERTIA_KG_M2),
            iyy=inertia_data.get("iyy", DEFAULT_INERTIA_KG_M2),
            izz=inertia_data.get("izz", DEFAULT_INERTIA_KG_M2),
            ixy=inertia_data.get("ixy", 0.0),
            ixz=inertia_data.get("ixz", 0.0),
            iyz=inertia_data.get("iyz", 0.0),
            mass=mass,
        )

        # Handle geometry
        geom_data = data.get("geometry", {})
        visual_geom = self._geometry_from_dict(geom_data) if geom_data else None

        # Handle origin
        origin_data = geom_data.get("position", {}) if geom_data else {}
        orientation_data = geom_data.get("orientation", {}) if geom_data else {}
        import math

        origin = Origin(
            xyz=(
                origin_data.get("x", 0.0),
                origin_data.get("y", 0.0),
                origin_data.get("z", 0.0),
            ),
            rpy=(
                math.radians(orientation_data.get("roll", 0.0)),
                math.radians(orientation_data.get("pitch", 0.0)),
                math.radians(orientation_data.get("yaw", 0.0)),
            ),
        )

        # Handle material
        mat_data = physics.get("material", {})
        material = None
        if mat_data:
            color_data = mat_data.get("color", {})
            material = Material(
                name=mat_data.get("name", f"{name}_material"),
                color=(
                    color_data.get("r", 0.8),
                    color_data.get("g", 0.8),
                    color_data.get("b", 0.8),
                    color_data.get("a", 1.0),
                ),
            )

        return Link(
            name=name,
            inertia=inertia,
            visual_geometry=visual_geom,
            visual_origin=origin,
            visual_material=material,
            collision_geometry=visual_geom,  # Use same for collision
            collision_origin=origin,
        )

    def _joint_from_dict(self, data: dict[str, Any]) -> Joint:
        """Create Joint from dictionary data."""
        if data is None:
            raise ValueError("data must be provided")
        name = f"{data['parent']}_to_{data['name']}"
        joint_data = data.get("joint", {})
        geom_data = data.get("geometry", {})

        # Get origin from geometry
        pos = geom_data.get("position", {})
        orient = geom_data.get("orientation", {})
        import math

        origin = Origin(
            xyz=(pos.get("x", 0.0), pos.get("y", 0.0), pos.get("z", 0.0)),
            rpy=(
                math.radians(orient.get("roll", 0.0)),
                math.radians(orient.get("pitch", 0.0)),
                math.radians(orient.get("yaw", 0.0)),
            ),
        )

        # Get joint type
        joint_type_str = joint_data.get("type", "fixed").lower()
        joint_type = JointType(joint_type_str)

        # Get axis
        axis_data = joint_data.get("axis", {"x": 0, "y": 0, "z": 1})
        axis = (axis_data.get("x", 0), axis_data.get("y", 0), axis_data.get("z", 1))

        # Get limits. Input limits are degrees for angular joints but
        # metres for prismatic joints; only angular limits are converted.
        limits_data = joint_data.get("limits", {})
        limits = None
        if limits_data:
            for key in ("lower", "upper", "effort", "velocity"):
                if key in limits_data:
                    value = limits_data[key]
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(value)
                    ):
                        raise ValueError(
                            f"joint limits {key!r} must be a finite number, "
                            f"got {value!r}"
                        )
            if joint_type is JointType.PRISMATIC:
                lower = limits_data.get("lower", -0.1)
                upper = limits_data.get("upper", 0.1)
            else:
                lower = math.radians(limits_data.get("lower", -180))
                upper = math.radians(limits_data.get("upper", 180))
            if lower > upper:
                raise ValueError(
                    f"joint limits must satisfy lower <= upper, got "
                    f"lower={lower!r}, upper={upper!r}"
                )
            limits = JointLimits(
                lower=lower,
                upper=upper,
                effort=limits_data.get("effort", 1000),
                velocity=limits_data.get("velocity", 10),
            )

        return Joint(
            name=name,
            joint_type=joint_type,
            parent=data["parent"],
            child=data["name"],
            origin=origin,
            axis=axis,
            limits=limits,
        )

    def _geometry_from_dict(self, data: dict[str, Any]) -> Geometry:
        """Create Geometry from dictionary data."""
        if data is None:
            raise ValueError("data must be provided")
        shape = data.get("shape", "box").lower()
        dims = data.get("dimensions", {})

        from src.shared.python.model_generation.core.types import GeometryType

        if shape == "box":
            return Geometry(
                geometry_type=GeometryType.BOX,
                dimensions=(
                    dims.get("width", 0.1),
                    dims.get("height", 0.1),
                    dims.get("length", 0.1),
                ),
            )
        if shape == "cylinder":
            return Geometry(
                geometry_type=GeometryType.CYLINDER,
                dimensions=(dims.get("radius", 0.05), dims.get("length", 0.1)),
            )
        if shape == "sphere":
            return Geometry(
                geometry_type=GeometryType.SPHERE,
                dimensions=(dims.get("radius", 0.05),),
            )
        if shape == "capsule":
            return Geometry(
                geometry_type=GeometryType.CAPSULE,
                dimensions=(dims.get("radius", 0.05), dims.get("length", 0.1)),
            )
        # Default box
        return Geometry(
            geometry_type=GeometryType.BOX,
            dimensions=(0.1, 0.1, 0.1),
        )
