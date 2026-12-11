"""Controller registry: swap clamp controllers by name (GB7, #15131)."""

from __future__ import annotations

from collections.abc import Callable

from src.shared.python.contracts import require
from src.shared.python.grip_control.config import GripClampConfig
from src.shared.python.grip_control.controller import (
    ConstantSqueezeController,
    FingerClampController,
    ImpedanceClosureController,
    PdClosureController,
)
from src.shared.python.grip_control.mujoco_controller import MujocoFingerClampController

ControllerFactory = Callable[[GripClampConfig], FingerClampController]
_REGISTRY: dict[str, ControllerFactory] = {}


def register_finger_clamp_controller(name: str, factory: ControllerFactory) -> None:
    """Register ``factory`` under ``name`` for later lookup."""
    require(bool(isinstance(name, str) and name.strip()), "controller name required")
    require(callable(factory), "factory must be callable")
    _REGISTRY[name] = factory


def registered_controller_names() -> tuple[str, ...]:
    """Return the registered controller names, sorted."""
    return tuple(sorted(_REGISTRY))


def create_finger_clamp_controller(
    name: str, config: GripClampConfig | None = None
) -> FingerClampController:
    """Build the controller registered under ``name``, or raise ``ValueError``."""
    if name not in _REGISTRY:
        raise ValueError(
            f"unknown finger clamp controller {name!r}; "
            f"known: {list(registered_controller_names())!r}"
        )
    return _REGISTRY[name](config or GripClampConfig())


register_finger_clamp_controller(
    "constant_squeeze", lambda c: ConstantSqueezeController(c)
)
register_finger_clamp_controller("pd_closure", lambda c: PdClosureController(c))
register_finger_clamp_controller("impedance", lambda c: ImpedanceClosureController(c))
register_finger_clamp_controller("mujoco_pd", lambda c: MujocoFingerClampController(c))
