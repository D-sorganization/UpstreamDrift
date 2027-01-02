"""Contract tests for the shared strict physical-state/config base model.

``StrictPhysicalModel`` is the common Pydantic base for the core physical
state and configuration schemas. It forbids unknown fields so schema drift
fails loudly instead of being silently dropped at validation time.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.shared.python.motion_pipeline.contracts import (
    JointDef,
    JointLimit,
    JointStateFrame,
    JointTrajectory,
    MotionMatchingRequest,
    MotionMatchingResult,
    MotionTrajectory,
    MuscleActivationFrame,
    MuscleActivationTrajectory,
    SkeletonRig,
    StrictPhysicalModel,
    TorqueFrame,
    TorqueTrajectory,
)
from src.shared.python.motion_pipeline.orchestrator import (
    AdapterOverride,
    PipelineConfig,
    PreprocessingStep,
)
from src.shared.python.motion_pipeline.sixdof import (
    RigidBody6DOFTrajectory,
    RigidBodyPose,
    RigidBodyPoseFrame,
    SensorToSegmentCalibration,
)

pytestmark = pytest.mark.unit


#: Canonical enumeration of the core physical-state/config schemas that must
#: inherit the strict base. Adding a new core schema means adding it here.
EXPECTED_STRICT_SUBCLASSES = (
    AdapterOverride,
    JointDef,
    JointLimit,
    JointStateFrame,
    JointTrajectory,
    MotionMatchingRequest,
    MotionMatchingResult,
    MotionTrajectory,
    MuscleActivationFrame,
    MuscleActivationTrajectory,
    PipelineConfig,
    PreprocessingStep,
    RigidBody6DOFTrajectory,
    RigidBodyPose,
    RigidBodyPoseFrame,
    SensorToSegmentCalibration,
    SkeletonRig,
    TorqueFrame,
    TorqueTrajectory,
)


def test_strict_physical_model_forbids_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="extra_forbidden"):
        StrictPhysicalModel(unexpected_field=1.0)


def test_subclass_enumeration_is_exact() -> None:
    assert set(StrictPhysicalModel.__subclasses__()) == set(EXPECTED_STRICT_SUBCLASSES)


@pytest.mark.parametrize(
    "model_cls",
    EXPECTED_STRICT_SUBCLASSES,
    ids=lambda cls: cls.__name__,
)
def test_enumerated_subclass_inherits_extra_forbid(
    model_cls: type[StrictPhysicalModel],
) -> None:
    assert model_cls.model_config.get("extra") == "forbid"
    assert model_cls.model_json_schema().get("additionalProperties") is False


def test_joint_state_frame_rejects_unknown_field() -> None:
    with pytest.raises(ValidationError, match="unexpected_field"):
        JointStateFrame(timestamp=0.0, q=[0.0], unexpected_field=1.0)


def test_pipeline_config_rejects_unknown_field() -> None:
    with pytest.raises(ValidationError, match="unexpected_field"):
        PipelineConfig(
            adapter=AdapterOverride(format="c3d"),
            unexpected_field=1.0,
        )
