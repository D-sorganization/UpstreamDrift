"""``SegmentJoint`` groups the joint arguments of ``ParametricBuilder.add_segment``."""

from __future__ import annotations

import math

import pytest

from src.shared.python.model_generation.builders.parametric_builder import (
    ParametricBuilder,
    SegmentJoint,
)
from src.shared.python.model_generation.core.types import JointType

pytestmark = pytest.mark.unit


def test_defaults_match_the_previous_keyword_defaults() -> None:
    joint = SegmentJoint()
    assert joint.joint_type is JointType.REVOLUTE
    assert (
        joint.axis == (1, 0, 0) and joint.limits is None and joint.offset == (0, 0, 0)
    )


def test_inverted_limits_are_rejected() -> None:
    with pytest.raises(ValueError, match="lower"):
        SegmentJoint(limits=(1.0, -1.0))


def test_add_segment_builds_the_joint_from_the_spec() -> None:
    builder = ParametricBuilder("probe")
    builder.add_segment("root", None, 0.5, 0.2)
    builder.add_segment(
        "arm",
        "root",
        0.1,
        0.3,
        joint=SegmentJoint(
            JointType.REVOLUTE,
            axis=(0, 1, 0),
            limits=(0.0, math.pi / 2),
            offset=(0.0, 0.0, 0.25),
        ),
    )
    (joint,) = builder._joints
    assert joint.name == "root_to_arm" and joint.axis == (0, 1, 0)
    assert joint.origin.xyz == (0.0, 0.0, 0.25)
    assert joint.limits is not None and joint.limits.upper == pytest.approx(math.pi / 2)
