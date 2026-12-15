"""TDD tests for URDF vs MJCF capsule half-length and fromto parity (#16730).

Convention:
- Canonical / MJCF capsule ``size = (r, h)`` encodes radius ``r`` and shaft
  half-length ``h = L_shaft / 2``.
- URDF has no native ``<capsule>`` and substitutes ``<cylinder>`` with
  tip-to-tip length ``L = 2*h + 2*r``.
- When MJCF ``fromto = (x1, y1, z1, x2, y2, z2)`` is given, the shaft length is
  ``||p2 - p1||``, the tip-to-tip URDF length is ``||p2 - p1|| + 2*r``, and the
  visual origin is placed at the midpoint with ``rpy`` aligning ``+Z`` to
  ``p2 - p1``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import defusedxml.ElementTree as ET
import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.model_converter.mjcf_exporter import export_mjcf  # noqa: E402
from tools.model_converter.schema_validator import (  # noqa: E402
    CanonicalModel,
    ValidationError,
    validate_canonical_model,
)
from tools.model_converter.urdf_exporter import (  # noqa: E402
    _capsule_cylinder_params,
    export_urdf,
)


def _minimal_model(geometry: dict[str, object]) -> CanonicalModel:
    return validate_canonical_model(
        {
            "description": "parity test",
            "units": {"length": "meters"},
            "coordinate_system": {"z": "up"},
            "root": {
                "name": "pelvis",
                "position": [0.0, 0.0, 1.0],
                "orientation": [0.0, 0.0, 0.0],
                "mass": 5.0,
                "inertia": {"ixx": 0.1, "iyy": 0.1, "izz": 0.1},
                "geometry": geometry,
            },
            "segments": [
                {
                    "name": "arm",
                    "parent": "pelvis",
                    "origin": {"xyz": [0.0, 0.0, 0.2], "rpy": [0.0, 0.0, 0.0]},
                    "joint": {
                        "type": "revolute",
                        "axis": [0.0, 1.0, 0.0],
                        "limits": [-1.0, 1.0],
                    },
                    "mass": 1.0,
                    "inertia": {"ixx": 0.1, "iyy": 0.1, "izz": 0.1},
                    "geometry": geometry,
                }
            ],
        }
    )


def test_capsule_urdf_length_matches_mjcf_tip_to_tip() -> None:
    """URDF cylinder length for capsule(r, h) must equal 2*h + 2*r."""
    r, h = 0.015, 0.5
    model = _minimal_model({"type": "capsule", "size": [r, h]})

    mjcf_root = ET.fromstring(export_mjcf(model))
    urdf_root = ET.fromstring(export_urdf(model))

    mjcf_geom = mjcf_root.find(".//geom[@name='arm_geom']")
    assert mjcf_geom is not None
    mjcf_r, mjcf_h = (float(x) for x in mjcf_geom.attrib["size"].split())
    assert mjcf_r == pytest.approx(r)
    assert mjcf_h == pytest.approx(h)

    arm_link = urdf_root.find(".//link[@name='arm']")
    assert arm_link is not None
    cyl = arm_link.find("./visual/geometry/cylinder")
    assert cyl is not None
    assert float(cyl.attrib["radius"]) == pytest.approx(r)
    assert float(cyl.attrib["length"]) == pytest.approx(2.0 * h + 2.0 * r)


def test_capsule_fromto_midpoint_orientation_and_tip_to_tip_length() -> None:
    """fromto=(0,0,0, 0,0.6,0) with r=0.05 produces midpoint, rpy, length=0.7."""
    model = _minimal_model(
        {
            "type": "capsule",
            "size": [0.05],
            "fromto": [0.0, 0.0, 0.0, 0.0, 0.6, 0.0],
        }
    )
    urdf_root = ET.fromstring(export_urdf(model))

    arm_link = urdf_root.find(".//link[@name='arm']")
    assert arm_link is not None
    origin = arm_link.find("./visual/origin")
    cyl = arm_link.find("./visual/geometry/cylinder")
    assert origin is not None and cyl is not None

    xyz = [float(x) for x in origin.attrib["xyz"].split()]
    rpy = [float(x) for x in origin.attrib["rpy"].split()]
    assert xyz == pytest.approx([0.0, 0.3, 0.0])
    assert rpy[0] == pytest.approx(-math.pi / 2.0, abs=1e-5)
    assert float(cyl.attrib["radius"]) == pytest.approx(0.05)
    assert float(cyl.attrib["length"]) == pytest.approx(0.7)


def test_capsule_rejects_bool_and_nonfinite_and_invalid_dimensions() -> None:
    """Fail-closed validation: reject bool, NaN/Inf, negative/zero radius, bad fromto."""
    with pytest.raises(ValueError, match="bool"):
        _capsule_cylinder_params((True, 0.2))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        _capsule_cylinder_params((0.05, False))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        _capsule_cylinder_params((float("nan"), 0.2))
    with pytest.raises(ValueError, match="positive"):
        _capsule_cylinder_params((0.0, 0.2))
    with pytest.raises(ValueError, match="non-negative"):
        _capsule_cylinder_params((0.05, -0.1))
    with pytest.raises(ValueError, match="2"):
        _capsule_cylinder_params((0.05,))
    with pytest.raises(ValueError, match="6"):
        _capsule_cylinder_params((0.05,), fromto=(0.0, 0.0, 0.0))


def test_schema_validator_rejects_bool_in_fromto() -> None:
    """Schema validator must fail closed on bool or malformed fromto."""
    bad = {
        "description": "bad",
        "units": {"length": "meters"},
        "coordinate_system": {"z": "up"},
        "root": {
            "name": "pelvis",
            "position": [0.0, 0.0, 1.0],
            "orientation": [0.0, 0.0, 0.0],
            "mass": 5.0,
            "inertia": {"ixx": 0.1, "iyy": 0.1, "izz": 0.1},
            "geometry": {
                "type": "capsule",
                "size": [0.05],
                "fromto": [0.0, 0.0, 0.0, True, 0.0, 0.5],
            },
        },
        "segments": [],
    }
    with pytest.raises(ValidationError):
        validate_canonical_model(bad)
