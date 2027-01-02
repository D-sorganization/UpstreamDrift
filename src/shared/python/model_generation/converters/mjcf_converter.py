# mypy: ignore-errors
# TRACKED_TASK: see #2310 — architecture debt extraction schedule

"""
MJCF (MuJoCo) format converter.

This module provides bidirectional conversion between URDF and MJCF formats.
"""

from __future__ import annotations
from src.shared.python.core.physics_constants import GRAVITY_M_S2

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import defusedxml.ElementTree as DefusedET
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    # Type-only: never imported at runtime, and the single parse in this
    # module (DefusedET.fromstring) is already defused. Matches the
    # suppression on urdf_parser.py and anthropometrics/engine_adapters.
    import xml.etree.ElementTree as ET  # nosemgrep: python.lang.security.use-defused-xml.use-defused-xml
from src.shared.python.model_generation.converters.urdf_parser import (
    ParsedModel,
    URDFParser,
)
from src.shared.python.model_generation.core.types import (
    Geometry,
    GeometryType,
    Inertia,
    Joint,
    JointType,
    Link,
    Origin,
)

logger = logging.getLogger(__name__)


# Joint type mappings
URDF_TO_MJCF_JOINT = {
    JointType.FIXED: None,  # No joint in MuJoCo
    JointType.REVOLUTE: "hinge",
    JointType.CONTINUOUS: "hinge",
    JointType.PRISMATIC: "slide",
    JointType.FLOATING: "free",
    JointType.PLANAR: "slide",  # Approximation
}

MJCF_TO_URDF_JOINT = {
    "hinge": JointType.REVOLUTE,
    "slide": JointType.PRISMATIC,
    "free": JointType.FLOATING,
    "ball": JointType.GIMBAL,  # Approximation
}


@dataclass
class MJCFConfig:
    """Configuration for MJCF conversion."""

    # Compiler settings
    angle_unit: str = "radian"
    coordinate: str = "local"
    inertiafromgeom: bool = False

    # Option settings
    gravity: tuple[float, float, float] = (0.0, 0.0, -float(GRAVITY_M_S2))
    timestep: float = 0.002

    # Visual settings
    include_visuals: bool = True
    include_collisions: bool = True

    # Asset handling
    mesh_dir: str = "meshes"
    texture_dir: str = "textures"

    # Default properties
    default_friction: tuple[float, float, float] = (1.0, 0.005, 0.0001)
    default_damping: float = 0.5


_WORLD_LINK = "world"
_SUPPORTED_MJCF_COMPILER_ANGLES = frozenset({"degree", "radian"})
# MuJoCo MJCF default when `<compiler angle="…"/>` is omitted (XMLreference).
_MJCF_DEFAULT_COMPILER_ANGLE = "degree"
# MuJoCo welds child bodies without a ``<joint>``; encode URDF fixed-joint names in
# the body ``name`` only when the body carries no non-free joints (see roundtrip
# tests — literal ``*__fixed__*`` body names that already have hinges are kept).
_MJCF_FIXED_JOINT_MARKER = "__fixed__"


def _mjcf_body_name_for_fixed_joint(link_name: str, joint_name: str) -> str:
    """MJCF body ``name`` that round-trips a URDF ``fixed`` joint label."""
    return f"{link_name}{_MJCF_FIXED_JOINT_MARKER}{joint_name}"


def _decode_mjcf_fixed_joint_body_name(
    body_name: str,
    *,
    has_dof_joint: bool,
) -> tuple[str, str | None]:
    """Return URDF link name and optional fixed-joint name decoded from MJCF body."""
    if has_dof_joint or _MJCF_FIXED_JOINT_MARKER not in body_name:
        return body_name, None
    link_name, _, joint_name = body_name.partition(_MJCF_FIXED_JOINT_MARKER)
    if not link_name or not joint_name:
        return body_name, None
    return link_name, joint_name


def _mjcf_compiler_angle_unit(root: Any) -> str:
    """Return the model-wide MJCF angle unit for ``euler`` attributes and hinge ranges."""
    compiler = root.find("compiler")
    if compiler is None:
        return _MJCF_DEFAULT_COMPILER_ANGLE
    angle = compiler.get("angle", _MJCF_DEFAULT_COMPILER_ANGLE)
    if angle not in _SUPPORTED_MJCF_COMPILER_ANGLES:
        msg = (
            f'Unsupported MJCF <compiler angle="{angle}">; '
            'expected "degree" or "radian"'
        )
        raise ValueError(msg)
    return angle


def _mjcf_angles_to_radians(
    values: list[float],
    angle_unit: str,
) -> list[float]:
    if angle_unit == "degree":
        return [math.radians(v) for v in values]
    return values


def _is_zero_rpy(rpy: tuple[float, float, float]) -> bool:
    return all(abs(value) < 1e-12 for value in rpy)


def _rpy_to_mjcf_quat_attr(rpy: tuple[float, float, float]) -> str:
    """MJCF ``quat`` attribute (w x y z) from URDF fixed-axis roll-pitch-yaw."""
    if _is_zero_rpy(rpy):
        return ""
    x, y, z, w = Rotation.from_euler("xyz", rpy).as_quat()
    return f' quat="{w:.6g} {x:.6g} {y:.6g} {z:.6g}"'


def _mjcf_inertial_lines(link: Link, indent: str) -> list[str]:
    """Return MJCF ``<inertial>`` lines for a link, or an empty list when mass is zero."""
    if link.inertia.mass <= 0:
        return []
    com = link.inertia.center_of_mass
    com_str = f"{com[0]:.6g} {com[1]:.6g} {com[2]:.6g}"
    if link.inertia.is_diagonal():
        inertia_str = (
            f"{link.inertia.ixx:.6g} {link.inertia.iyy:.6g} {link.inertia.izz:.6g}"
        )
        tag = "diaginertia"
    else:
        inertia_str = (
            f"{link.inertia.ixx:.6g} {link.inertia.iyy:.6g} "
            f"{link.inertia.izz:.6g} {link.inertia.ixy:.6g} "
            f"{link.inertia.ixz:.6g} {link.inertia.iyz:.6g}"
        )
        tag = "fullinertia"
    return [
        f'{indent}<inertial mass="{link.inertia.mass:.6g}" '
        f'pos="{com_str}" {tag}="{inertia_str}"/>'
    ]


def _mjcf_dof_joint_line(joint: Joint, indent: str) -> str:
    """Return one MJCF ``<joint>`` element for a non-fixed URDF joint."""
    mjcf_type = URDF_TO_MJCF_JOINT.get(joint.joint_type, "hinge")
    axis = joint.axis
    axis_str = f"{axis[0]:.6g} {axis[1]:.6g} {axis[2]:.6g}"
    joint_line = (
        f'{indent}<joint name="{joint.name}" type="{mjcf_type}" axis="{axis_str}"'
    )
    if joint.limits:
        joint_line += f' range="{joint.limits.lower:.6g} {joint.limits.upper:.6g}"'
    if joint.dynamics:
        joint_line += f' damping="{joint.dynamics.damping:.6g}"'
    return f"{joint_line}/>"


def _origin_from_mjcf_element(
    elem: Any,
    angle_unit: str = _MJCF_DEFAULT_COMPILER_ANGLE,
) -> Origin:
    """Decode MJCF ``pos`` with optional ``quat`` or ``euler`` into an Origin."""
    pos_str = elem.get("pos", "0 0 0")
    xyz = tuple(float(value) for value in pos_str.split())
    rpy = (0.0, 0.0, 0.0)
    quat_str = elem.get("quat")
    if quat_str:
        w, x, y, z = (float(value) for value in quat_str.split())
        rpy = tuple(Rotation.from_quat([x, y, z, w]).as_euler("xyz"))
    else:
        euler_str = elem.get("euler")
        if euler_str:
            angles = [float(value) for value in euler_str.split()]
            angles = _mjcf_angles_to_radians(angles, angle_unit)
            rpy = tuple(Rotation.from_euler("xyz", angles).as_euler("xyz"))
    return Origin(xyz=xyz, rpy=rpy)


def _virtual_link(name: str) -> Link:
    """Massless link joining the hinges of a multi-joint MJCF body."""
    return Link(name=name, inertia=Inertia(ixx=1e-9, iyy=1e-9, izz=1e-9, mass=1e-9))


class MJCFConverter:
    """
    Convert between URDF and MJCF formats.

    MJCF (MuJoCo XML) is a hierarchical format where bodies are nested.
    URDF uses a flat structure with explicit parent-child relationships.
    """

    def __init__(self, config: MJCFConfig | None = None) -> None:
        """
        Initialize converter.

        Args:
            config: Conversion configuration
        """
        self.config = config or MJCFConfig()
        self._urdf_parser = URDFParser()

    def urdf_to_mjcf(
        self,
        source: str | Path | ParsedModel,
        output_path: Path | None = None,
    ) -> str:
        """
        Convert URDF to MJCF format.

        Args:
            source: URDF file path, XML string, or ParsedModel
            output_path: Optional path to save output

        Returns:
            MJCF XML string
        """
        # Parse URDF if needed
        if source is None:
            raise ValueError("source must be provided")
        if isinstance(source, ParsedModel):
            model = source
        else:
            model = self._urdf_parser.parse(source)

        # Build MJCF structure
        mjcf_xml = self._build_mjcf(model)

        if output_path:
            Path(output_path).write_text(mjcf_xml)

        return mjcf_xml

    def mjcf_to_urdf(
        self,
        source: str | Path,
        output_path: Path | None = None,
    ) -> str:
        """
        Convert MJCF to URDF format.

        Args:
            source: MJCF file path or XML string
            output_path: Optional path to save output

        Returns:
            URDF XML string
        """
        # Load MJCF
        if source is None:
            raise ValueError("source must be provided")
        if isinstance(source, Path) or (
            isinstance(source, str) and not source.strip().startswith("<")
        ):
            xml_string = Path(source).read_text()
        else:
            xml_string = source

        urdf_xml = self.mjcf_string_to_urdf(xml_string)

        if output_path:
            Path(output_path).write_text(urdf_xml)

        return urdf_xml

    def mjcf_string_to_urdf(self, xml_string: str) -> str:
        """Convert MJCF document content to URDF XML.

        Raises:
            TypeError: If ``xml_string`` is not a string.
            xml.etree.ElementTree.ParseError: If it is not well-formed XML.
        """
        if not isinstance(xml_string, str):
            raise TypeError("xml_string must be a str")
        self._rust_structural_precheck(xml_string)
        root = DefusedET.fromstring(xml_string)
        return str(self._parse_mjcf(root).to_urdf())

    def _rust_structural_precheck(self, xml_string: str) -> None:
        """Validate document structure through the Rust parser, if enabled.

        Opt-in via ``UPSTREAM_URDF_USE_RUST=1``. The Rust parser handles only
        document-level structure -- the pure-Python converter below still owns
        MJCF-to-URDF flattening -- so this is a fast structural validator that
        surfaces malformed MJCF earlier and with a clearer error. A failure is
        never fatal: the Python path is authoritative and runs either way.

        ``_mjcf_rust_facade`` kept its parity tests but lost this, its only
        call site, in the squash `b8d95ad25`, leaving the opt-in unreachable
        while nothing went red (#9675). See #5243 for the MJCF slice.
        """
        try:
            from model_generation.converters import (
                _mjcf_rust_facade as _mjcf_rust,
            )
        except ImportError:  # pragma: no cover - layout safety net
            return
        if not _mjcf_rust.should_use_rust():
            return
        try:
            _mjcf_rust.parse_mjcf_to_dict(xml_string)
        except Exception as exc:  # pragma: no cover - fallback path
            logger.warning(
                "upstream_urdf Rust MJCF parser failed (%s); "
                "falling back to pure Python",
                exc,
            )

    def _build_mjcf(self, model: ParsedModel) -> str:
        """Build MJCF XML from parsed model."""
        if model is None:
            raise ValueError("model must be provided")
        lines = []
        lines.append(f'<mujoco model="{model.name}">')

        # Compiler
        lines.append("  <compiler")
        lines.append(f'    angle="{self.config.angle_unit}"')
        lines.append(f'    coordinate="{self.config.coordinate}"')
        if self.config.inertiafromgeom:
            lines.append('    inertiafromgeom="true"')
        lines.append("  />")

        # Option
        g = self.config.gravity
        lines.append("  <option")
        lines.append(f'    gravity="{g[0]} {g[1]} {g[2]}"')
        lines.append(f'    timestep="{self.config.timestep}"')
        lines.append("  />")

        # Default
        lines.append("  <default>")
        f = self.config.default_friction
        lines.append(f'    <geom friction="{f[0]} {f[1]} {f[2]}"/>')
        lines.append(f'    <joint damping="{self.config.default_damping}"/>')
        lines.append("  </default>")

        # Assets (materials, meshes)
        if model.materials or any(
            link.visual_geometry
            and link.visual_geometry.geometry_type == GeometryType.MESH
            for link in model.links
        ):
            lines.append("  <asset>")
            for mat in model.materials.values():
                rgba = " ".join(f"{v:.4f}" for v in mat.color)
                lines.append(f'    <material name="{mat.name}" rgba="{rgba}"/>')

            # Collect mesh references
            for link in model.links:
                if (
                    link.visual_geometry
                    and link.visual_geometry.geometry_type == GeometryType.MESH
                ):
                    filename = link.visual_geometry.mesh_filename
                    mesh_name = Path(filename).stem if filename else link.name
                    lines.append(f'    <mesh name="{mesh_name}" file="{filename}"/>')
            lines.append("  </asset>")

        # Worldbody
        lines.append("  <worldbody>")

        # Build body hierarchy
        root_link = model.get_root_link()
        if root_link:
            body_lines = self._build_mjcf_body(model, root_link.name, 2)
            lines.extend(body_lines)

        lines.append("  </worldbody>")

        # Actuators (for non-fixed joints)
        actuator_lines = []
        for joint in model.joints:
            if joint.joint_type != JointType.FIXED:
                actuator_lines.append(
                    f'    <motor joint="{joint.name}" name="{joint.name}_motor"/>'
                )

        if actuator_lines:
            lines.append("  <actuator>")
            lines.extend(actuator_lines)
            lines.append("  </actuator>")

        lines.append("</mujoco>")

        return "\n".join(lines)

    def _build_mjcf_body(
        self,
        model: ParsedModel,
        link_name: str,
        indent_level: int,
    ) -> list[str]:
        """Recursively build body element."""
        if model is None:
            raise ValueError("model must be provided")
        lines: list[str] = []
        indent = "  " * indent_level

        link = model.get_link(link_name)
        if not link:
            return lines

        # Find joint connecting this link (if not root)
        connecting_joint = None
        for joint in model.joints:
            if joint.child == link_name:
                connecting_joint = joint
                break

        # Body element with position and orientation (URDF joint origin).
        pos = "0 0 0"
        quat_attr = ""
        mjcf_body_name = link_name
        if connecting_joint:
            xyz = connecting_joint.origin.xyz
            pos = f"{xyz[0]:.6g} {xyz[1]:.6g} {xyz[2]:.6g}"
            quat_attr = _rpy_to_mjcf_quat_attr(connecting_joint.origin.rpy)
            if connecting_joint.joint_type == JointType.FIXED:
                mjcf_body_name = _mjcf_body_name_for_fixed_joint(
                    link_name, connecting_joint.name
                )

        lines.append(f'{indent}<body name="{mjcf_body_name}" pos="{pos}"{quat_attr}>')

        lines.extend(_mjcf_inertial_lines(link, indent + "  "))

        if connecting_joint and connecting_joint.joint_type != JointType.FIXED:
            lines.append(_mjcf_dof_joint_line(connecting_joint, indent + "  "))

        # Geometry (visual)
        if link.visual_geometry and self.config.include_visuals:
            geom_line = self._build_mjcf_geom(
                link.visual_geometry,
                link.visual_origin,
                link.visual_material,
                indent + "  ",
            )
            lines.append(geom_line)

        # Child bodies
        for child_name in model.get_children(link_name):
            child_lines = self._build_mjcf_body(model, child_name, indent_level + 1)
            lines.extend(child_lines)

        lines.append(f"{indent}</body>")

        return lines

    def _build_mjcf_geom(
        self,
        geometry: Geometry,
        origin: Origin,
        material: Any,
        indent: str,
    ) -> str:
        """Build geometry element."""
        if geometry is None:
            raise ValueError("geometry must be provided")
        pos = origin.xyz
        pos_str = f"{pos[0]:.6g} {pos[1]:.6g} {pos[2]:.6g}"
        quat_attr = _rpy_to_mjcf_quat_attr(origin.rpy)

        if geometry.geometry_type == GeometryType.BOX:
            size = geometry.dimensions
            # MuJoCo uses half-sizes
            half_size = f"{size[0] / 2:.6g} {size[1] / 2:.6g} {size[2] / 2:.6g}"
            return (
                f'{indent}<geom type="box" size="{half_size}" '
                f'pos="{pos_str}"{quat_attr}/>'
            )

        if geometry.geometry_type == GeometryType.CYLINDER:
            radius, length = geometry.dimensions
            # MuJoCo cylinder: radius and half-length
            return (
                f'{indent}<geom type="cylinder" '
                f'size="{radius:.6g} {length / 2:.6g}" '
                f'pos="{pos_str}"{quat_attr}/>'
            )

        if geometry.geometry_type == GeometryType.SPHERE:
            radius = geometry.dimensions[0]
            return (
                f'{indent}<geom type="sphere" size="{radius:.6g}" '
                f'pos="{pos_str}"{quat_attr}/>'
            )

        if geometry.geometry_type == GeometryType.CAPSULE:
            radius, length = geometry.dimensions
            return (
                f'{indent}<geom type="capsule" '
                f'size="{radius:.6g} {length / 2:.6g}" '
                f'pos="{pos_str}"{quat_attr}/>'
            )

        if geometry.geometry_type == GeometryType.MESH:
            mesh_name = (
                Path(geometry.mesh_filename).stem if geometry.mesh_filename else "mesh"
            )
            return (
                f'{indent}<geom type="mesh" mesh="{mesh_name}" '
                f'pos="{pos_str}"{quat_attr}/>'
            )

        return (
            f'{indent}<geom type="box" size="0.05 0.05 0.05" '
            f'pos="{pos_str}"{quat_attr}/>'
        )

    def _parse_mjcf(self, root: ET.Element) -> ParsedModel:
        """Parse MJCF into ParsedModel."""
        if root is None:
            raise ValueError("root must be provided")
        model_name = root.get("model", "mjcf_model")
        angle_unit = _mjcf_compiler_angle_unit(root)

        links: list[Link] = []
        joints: list[Joint] = []
        materials = {}

        # Parse assets
        asset_elem = root.find("asset")
        if asset_elem is not None:
            for mat_elem in asset_elem.findall("material"):
                name = mat_elem.get("name", "default")
                rgba_str = mat_elem.get("rgba", "0.8 0.8 0.8 1.0")
                rgba = tuple(float(v) for v in rgba_str.split())
                materials[name] = type(
                    "Material", (), {"name": name, "color": rgba, "texture": None}
                )()

        # Parse worldbody
        worldbody = root.find("worldbody")
        if worldbody is not None:
            self._parse_mjcf_body(worldbody, None, links, joints, angle_unit)

        # Convert materials to proper type
        from src.shared.python.model_generation.core.types import Material

        proper_materials = {}
        for name, mat in materials.items():
            proper_materials[name] = Material(
                name=mat.name, color=mat.color, texture=mat.texture
            )

        return ParsedModel(
            name=model_name,
            links=links,
            joints=joints,
            materials=proper_materials,
        )

    @staticmethod
    def _parse_body_inertial(body_elem: ET.Element) -> Inertia:
        """Parse inertial properties from an MJCF body element."""
        inertia = Inertia(ixx=0.1, iyy=0.1, izz=0.1, mass=1.0)
        inertial_elem = body_elem.find("inertial")
        if inertial_elem is None:
            return inertia

        mass = float(inertial_elem.get("mass", 1.0))
        com_str = inertial_elem.get("pos", "0 0 0")
        com = tuple(float(v) for v in com_str.split())

        diag_str = inertial_elem.get("diaginertia")
        full_str = inertial_elem.get("fullinertia")

        if diag_str:
            diag = [float(v) for v in diag_str.split()]
            return Inertia(
                ixx=diag[0],
                iyy=diag[1],
                izz=diag[2],
                mass=mass,
                center_of_mass=com,
            )
        if full_str:
            full = [float(v) for v in full_str.split()]
            return Inertia(
                ixx=full[0],
                iyy=full[1],
                izz=full[2],
                ixy=full[3] if len(full) > 3 else 0,
                ixz=full[4] if len(full) > 4 else 0,
                iyz=full[5] if len(full) > 5 else 0,
                mass=mass,
                center_of_mass=com,
            )
        return Inertia(ixx=0.1, iyy=0.1, izz=0.1, mass=mass, center_of_mass=com)

    def _parse_body_visual(
        self,
        body_elem: ET.Element,
        body_name: str,
        angle_unit: str,
    ) -> tuple[Geometry | None, Origin, Any]:
        """Parse visual geometry and material from an MJCF body element."""
        if body_elem is None:
            raise ValueError("body_elem must be provided")
        from src.shared.python.model_generation.core.types import Material

        geom_elems = body_elem.findall("geom")
        if not geom_elems:
            return None, Origin(), None

        geom_elem = geom_elems[0]
        visual_geom, visual_origin = self._parse_mjcf_geom(geom_elem, angle_unit)

        visual_material = None
        rgba_str = geom_elem.get("rgba")
        mat_name = geom_elem.get("material")
        if rgba_str:
            rgba = tuple(float(v) for v in rgba_str.split())
            visual_material = Material(name=f"{body_name}_material", color=rgba)
        elif mat_name:
            visual_material = Material(name=mat_name)

        return visual_geom, visual_origin, visual_material

    @staticmethod
    def _parse_body_joint(
        body_elem: ET.Element,
        parent_name: str,
        body_name: str,
        origin: Origin,
        angle_unit: str,
        joint_elem: ET.Element | None = None,
        fixed_joint_name: str | None = None,
    ) -> Joint:
        """Parse joint elements and create a URDF joint connecting to parent.

        ``joint_elem`` selects one specific ``<joint>`` of the body (used to
        unroll multi-joint bodies); by default the first non-free joint wins.
        """
        if body_elem is None:
            raise ValueError("body_elem must be provided")
        from src.shared.python.model_generation.core.types import (
            JointDynamics,
            JointLimits,
        )

        joint_elems = body_elem.findall("joint")
        if not joint_elems:
            return Joint(
                name=fixed_joint_name or f"{parent_name}_to_{body_name}",
                joint_type=JointType.FIXED,
                parent=parent_name,
                child=body_name,
                origin=origin,
            )

        # Use the requested joint, else the first non-free joint, else the first
        primary_joint = joint_elem if joint_elem is not None else joint_elems[0]
        if joint_elem is None:
            for je in joint_elems:
                if je.get("type", "hinge") != "free":
                    primary_joint = je
                    break

        joint_name = primary_joint.get("name", f"{parent_name}_to_{body_name}")
        mjcf_type = primary_joint.get("type", "hinge")
        joint_type = MJCF_TO_URDF_JOINT.get(mjcf_type, JointType.REVOLUTE)

        axis_str = primary_joint.get("axis", "0 0 1")
        axis = tuple(float(v) for v in axis_str.split())

        limits = None
        range_str = primary_joint.get("range")
        if range_str:
            range_vals = [float(v) for v in range_str.split()]
            range_vals = _mjcf_angles_to_radians(range_vals, angle_unit)
            limits = JointLimits(lower=range_vals[0], upper=range_vals[1])

        damping = float(primary_joint.get("damping", 0.5))
        dynamics = JointDynamics(damping=damping)

        return Joint(
            name=joint_name,
            joint_type=joint_type,
            parent=parent_name,
            child=body_name,
            origin=origin,
            axis=axis,
            limits=limits,
            dynamics=dynamics,
        )

    def _parse_mjcf_body(
        self,
        elem: ET.Element,
        parent_name: str | None,
        links: list[Link],
        joints: list[Joint],
        angle_unit: str,
    ) -> None:
        """Recursively parse body elements."""
        for body_elem in elem.findall("body"):
            body_name = body_elem.get("name", f"body_{len(links)}")
            has_dof_joint = any(
                j.get("type") != "free" for j in body_elem.findall("joint")
            )
            link_name, fixed_joint_name = _decode_mjcf_fixed_joint_body_name(
                body_name, has_dof_joint=has_dof_joint
            )
            joint_origin = _origin_from_mjcf_element(body_elem, angle_unit)

            inertia = self._parse_body_inertial(body_elem)
            visual_geom, visual_origin, visual_material = self._parse_body_visual(
                body_elem, link_name, angle_unit
            )

            link = Link(
                name=link_name,
                inertia=inertia,
                visual_geometry=visual_geom,
                visual_origin=visual_origin,
                visual_material=visual_material,
                collision_geometry=visual_geom,
                collision_origin=visual_origin,
            )
            links.append(link)

            root_dofs = parent_name is None and any(
                j.get("type") != "free" for j in body_elem.findall("joint")
            )
            if root_dofs and not any(link.name == _WORLD_LINK for link in links):
                links.insert(len(links) - 1, _virtual_link(_WORLD_LINK))
            attach_to = _WORLD_LINK if root_dofs else parent_name
            if attach_to:
                self._append_body_joints(
                    body_elem,
                    attach_to,
                    link_name,
                    joint_origin,
                    links,
                    joints,
                    angle_unit,
                    fixed_joint_name=fixed_joint_name,
                )

            self._parse_mjcf_body(body_elem, link_name, links, joints, angle_unit)

    def _append_body_joints(
        self,
        body_elem: ET.Element,
        parent_name: str,
        body_name: str,
        origin: Origin,
        links: list[Link],
        joints: list[Joint],
        angle_unit: str,
        fixed_joint_name: str | None = None,
    ) -> None:
        """Append the joint(s) between ``parent_name`` and ``body_name``.

        URDF allows one joint per child link, but an MJCF body may carry
        several (a 3-DOF shoulder is three hinges). Every non-free joint is
        kept: all but the last end on a massless intermediate link, so no
        degree of freedom is silently dropped from the explored model.
        """
        dofs = [j for j in body_elem.findall("joint") if j.get("type") != "free"]
        if len(dofs) < 2:
            joints.append(
                self._parse_body_joint(
                    body_elem,
                    parent_name,
                    body_name,
                    origin,
                    angle_unit,
                    fixed_joint_name=fixed_joint_name,
                )
            )
            return
        current_parent, joint_origin = parent_name, origin
        for index, joint_elem in enumerate(dofs):
            child = body_name
            if index < len(dofs) - 1:
                joint_label = joint_elem.get("name", f"{body_name}_dof{index}")
                child = f"{body_name}__{joint_label}"
                links.insert(len(links) - 1, _virtual_link(child))
            joints.append(
                self._parse_body_joint(
                    body_elem,
                    current_parent,
                    child,
                    joint_origin,
                    angle_unit,
                    joint_elem=joint_elem,
                )
            )
            current_parent, joint_origin = child, Origin()

    def _parse_mjcf_geom(
        self,
        geom_elem: ET.Element,
        angle_unit: str = _MJCF_DEFAULT_COMPILER_ANGLE,
    ) -> tuple[Geometry | None, Origin]:
        """Parse a MuJoCo geom element into a Geometry and Origin."""
        if geom_elem is None:
            raise ValueError("geom_elem must be provided")
        geom_type = geom_elem.get("type", "sphere")
        origin = _origin_from_mjcf_element(geom_elem, angle_unit)
        pos = origin.xyz

        size_str = geom_elem.get("size", "")
        sizes = [float(v) for v in size_str.split()] if size_str else []

        fromto_str = geom_elem.get("fromto")

        if geom_type == "box" and len(sizes) >= 3:
            # MuJoCo uses half-sizes
            return (
                Geometry.box(sizes[0] * 2, sizes[1] * 2, sizes[2] * 2),
                origin,
            )
        if geom_type == "sphere" and len(sizes) >= 1:
            return Geometry.sphere(sizes[0]), origin
        if geom_type == "cylinder" and len(sizes) >= 2:
            # MuJoCo: size="radius half-length"
            return Geometry.cylinder(sizes[0], sizes[1] * 2), origin
        if geom_type == "capsule":
            if fromto_str:
                try:
                    vals = [float(v) for v in fromto_str.split()]
                except ValueError:
                    logger.warning(
                        "Ignoring capsule geom with non-numeric fromto='%s'",
                        fromto_str,
                    )
                    return None, origin
                if len(vals) != 6:
                    logger.warning(
                        "Ignoring capsule geom with malformed fromto='%s'",
                        fromto_str,
                    )
                    return None, origin
                dx = vals[3] - vals[0]
                dy = vals[4] - vals[1]
                dz = vals[5] - vals[2]
                length = (dx**2 + dy**2 + dz**2) ** 0.5
                radius = sizes[0] if sizes else 0.05
                midpoint = (
                    (vals[0] + vals[3]) / 2,
                    (vals[1] + vals[4]) / 2,
                    (vals[2] + vals[5]) / 2,
                )
                if length <= 1e-12:
                    return Geometry.sphere(radius), Origin(xyz=midpoint)
                return Geometry.capsule(radius, length), Origin(xyz=midpoint)
            if len(sizes) >= 2:
                return Geometry.capsule(sizes[0], sizes[1] * 2), origin
            if len(sizes) >= 1:
                return Geometry.sphere(sizes[0]), origin

        return None, origin
