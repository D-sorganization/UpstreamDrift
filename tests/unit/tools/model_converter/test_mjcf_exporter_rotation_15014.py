"""Segment rotations survive URDF -> MJCF export (#15014 C4).

URDF ``rpy`` is fixed-axis x-y-z; MuJoCo ``euler`` is intrinsic x-y-z by default,
so writing ``rpy`` straight into ``euler`` rotates a multi-axis frame wrongly.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import defusedxml.ElementTree as ET
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.model_converter.mjcf_exporter import export_mjcf
from tools.model_converter.schema_validator import validate_canonical_model

CANONICAL_YAML = (
    REPO_ROOT
    / "src"
    / "engines"
    / "physics_engines"
    / "pinocchio"
    / "models"
    / "spec"
    / "golfer_canonical.yaml"
)
RPY = (0.3, -0.5, 0.7)


def _rotated_model():
    model = validate_canonical_model(CANONICAL_YAML)
    seg = model.segments[0]
    origin = dataclasses.replace(seg.origin, rpy=RPY)
    segments = (dataclasses.replace(seg, origin=origin), *model.segments[1:])
    return dataclasses.replace(model, segments=segments), seg.name


def _body_rotation(xml: str, name: str) -> Rotation:
    root = ET.fromstring(xml)
    body = next(b for b in root.iter("body") if b.get("name") == name)
    assert body.get("euler") is None, "multi-axis rpy must not be written as euler"
    w, x, y, z = (float(v) for v in body.get("quat", "").split())
    return Rotation.from_quat([x, y, z, w])


def _urdf_rotation_matrix(rpy: tuple[float, float, float]) -> np.ndarray:
    """URDF rpy by definition: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    roll, pitch, yaw = rpy
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def test_segment_rpy_is_written_as_fixed_axis_quaternion() -> None:
    model, name = _rotated_model()
    got = _body_rotation(export_mjcf(model), name)
    # Independent of scipy's euler-sequence letters: build Rz @ Ry @ Rx by hand.
    assert np.allclose(got.as_matrix(), _urdf_rotation_matrix(RPY), atol=1e-5)
    # ... and it is not the intrinsic x-y-z rotation MuJoCo's default euler means.
    intrinsic = Rotation.from_euler("XYZ", RPY).as_matrix()
    assert not np.allclose(got.as_matrix(), intrinsic, atol=1e-3)
