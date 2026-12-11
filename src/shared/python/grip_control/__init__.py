"""Pluggable per-finger clamp controllers (GB7, #15131).

Protocol + registry + provider-resolved force limits (default unlimited).
Nothing is welded; no physiological force value is claimed.
"""

from src.shared.python.grip_control.config import GripClampConfig
from src.shared.python.grip_control.controller import (
    ConstantSqueezeController,
    FingerClampController,
    ImpedanceClosureController,
    PdClosureController,
)
from src.shared.python.grip_control.mujoco_controller import (
    SUPPORTED_ENGINES,
    MujocoFingerClampController,
)
from src.shared.python.grip_control.registry import (
    create_finger_clamp_controller,
    register_finger_clamp_controller,
    registered_controller_names,
)
from src.shared.python.grip_control.types import (
    BuiltGrip,
    ContactReading,
    ControllerObservation,
    MappingSegmentForceProvider,
    SegmentCommand,
    SegmentForceProvider,
    SegmentStatus,
)

__all__ = [
    "SUPPORTED_ENGINES",
    "BuiltGrip",
    "ConstantSqueezeController",
    "ContactReading",
    "ControllerObservation",
    "FingerClampController",
    "GripClampConfig",
    "ImpedanceClosureController",
    "MappingSegmentForceProvider",
    "MujocoFingerClampController",
    "PdClosureController",
    "SegmentCommand",
    "SegmentForceProvider",
    "SegmentStatus",
    "create_finger_clamp_controller",
    "register_finger_clamp_controller",
    "registered_controller_names",
]
