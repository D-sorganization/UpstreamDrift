"""MuJoCo reference clamp controller (GB7, #15131); fails closed elsewhere."""

from __future__ import annotations

import math
from collections.abc import Mapping

from src.shared.python.contracts import require
from src.shared.python.grip_contact.grip_force_limit import finite_limit_n
from src.shared.python.grip_control.config import GripClampConfig
from src.shared.python.grip_control.controller import PdClosureController

SUPPORTED_ENGINES = frozenset({"mujoco"})
CLAMP_MECHANISM = "finger_clamp_controller"


class MujocoFingerClampController(PdClosureController):
    """PD closure bound to per-segment MuJoCo actuator force ranges."""

    def __init__(
        self, config: GripClampConfig | None = None, *, engine: str = "mujoco"
    ) -> None:
        if engine not in SUPPORTED_ENGINES:
            raise ValueError(
                f"engine {engine!r} does not declare clamp-controller "
                f"support (supported: {sorted(SUPPORTED_ENGINES)!r}); failing closed"
            )
        self._engine = engine
        super().__init__(config)

    @property
    def engine(self) -> str:
        """Return the engine this controller is bound to."""
        return self._engine

    def actuator_force_range(self, segment: str) -> tuple[float, float]:
        """(min, max) actuator force in N for one segment, from its limit."""
        limit = finite_limit_n(self.segment_limit(segment))
        return (0.0, math.inf if limit is None else limit)

    def configure_actuators(
        self, model: object, actuator_ids: Mapping[str, int]
    ) -> dict[str, tuple[float, float]]:
        """Write per-segment ranges onto the model's actuator arrays."""
        self._require_ready()
        for attr in ("actuator_forcerange", "actuator_ctrlrange"):
            require(hasattr(model, attr), f"model lacks {attr}; not a MuJoCo model")
        unknown = set(actuator_ids) - set(self._segments)
        require(not unknown, f"unknown segments {sorted(unknown)!r}")
        ranges: dict[str, tuple[float, float]] = {}
        for segment, actuator_id in actuator_ids.items():
            require(
                isinstance(actuator_id, int)
                and not isinstance(actuator_id, bool)
                and actuator_id >= 0,
                f"actuator id for {segment!r} must be a non-negative int",
            )
            lo, hi = self.actuator_force_range(segment)
            model.actuator_forcerange[actuator_id] = [lo, hi]  # type: ignore[attr-defined]
            model.actuator_ctrlrange[actuator_id] = [lo, hi]  # type: ignore[attr-defined]
            ranges[segment] = (lo, hi)
        return ranges
