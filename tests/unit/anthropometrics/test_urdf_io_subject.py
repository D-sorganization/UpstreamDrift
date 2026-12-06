"""Tests for write_urdf_subject / read_urdf_subject — full subject round-trips.

Issue #16314: a multi-segment export wrote links but no joints, producing
invalid URDF for physics engines that require a kinematic chain.
"""

from __future__ import annotations

from pathlib import Path

import defusedxml.ElementTree as ET
import numpy as np
import pytest

from anthropometrics import SegmentProperties, SubjectAnthropometrics
from anthropometrics.engine_adapters._urdf_io import write_urdf_subject


# --------------------------------------------------------------------------- #
# Helpers.                                                                    #
# --------------------------------------------------------------------------- #
def _seg(name: str) -> tuple[str, SegmentProperties]:
    return name, SegmentProperties(
        name=name,
        body_part_id="test",
        length_m=0.30,
        proximal_marker=None,
        distal_marker=None,
        mass_kg=2.0,
        com_xyz_m=np.array([0.0, 0.0, 0.15]),
        inertia_tensor=np.diag([0.01, 0.01, 0.002]),
        source_method="unit_test",
        source_subject_height_m=1.80,
        source_subject_mass_kg=75.0,
    )


def _subject(*seg_names: str) -> SubjectAnthropometrics:
    return SubjectAnthropometrics(
        subject_id="test_subject",
        height_m=1.80,
        mass_kg=75.0,
        segments=tuple(_seg(n) for n in seg_names),
        source_method="unit_test",
        sex="unspecified",
        age_years=None,
    )


# --------------------------------------------------------------------------- #
# Tests.                                                                      #
# --------------------------------------------------------------------------- #
class TestWriteUrdfSubjectJoints:
    def test_two_segment_subject_produces_one_joint(self, tmp_path: Path) -> None:
        """Two links need exactly one joint — was missing before the fix."""
        out = tmp_path / "two_seg.urdf"
        write_urdf_subject(_subject("pelvis", "thigh"), out)

        root = ET.parse(str(out)).getroot()
        joints = root.findall("joint")
        assert len(joints) == 1, (
            f"expected 1 joint for 2 segments, got {len(joints)}"
        )

    def test_joint_connects_consecutive_links(self, tmp_path: Path) -> None:
        """The joint must name the correct parent and child links."""
        out = tmp_path / "chain.urdf"
        write_urdf_subject(_subject("pelvis", "thigh", "shank"), out)

        root = ET.parse(str(out)).getroot()
        joints = root.findall("joint")
        assert len(joints) == 2, f"expected 2 joints for 3 segments, got {len(joints)}"

        j0, j1 = joints
        assert j0.find("parent").get("link") == "pelvis"
        assert j0.find("child").get("link") == "thigh"
        assert j1.find("parent").get("link") == "thigh"
        assert j1.find("child").get("link") == "shank"

    def test_joint_is_fixed_type(self, tmp_path: Path) -> None:
        out = tmp_path / "fixed.urdf"
        write_urdf_subject(_subject("seg_a", "seg_b"), out)

        root = ET.parse(str(out)).getroot()
        joint = root.find("joint")
        assert joint is not None
        assert joint.get("type") == "fixed"

    def test_single_segment_produces_no_joints(self, tmp_path: Path) -> None:
        """Single link is a valid degenerate case — no joints expected."""
        out = tmp_path / "single.urdf"
        write_urdf_subject(_subject("pelvis"), out)

        root = ET.parse(str(out)).getroot()
        assert root.findall("joint") == []
