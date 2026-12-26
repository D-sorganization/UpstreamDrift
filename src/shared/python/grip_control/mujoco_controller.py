"""MuJoCo reference clamp controller (GB7, #15131); fails closed elsewhere."""

from __future__ import annotations

import math
from collections.abc import Mapping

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
        """Set ranges and enable MuJoCo clamping for finite provider limits.

        A compiled actuator ignores its ranges unless its limit flags are set.
        Validate the complete mapping before changing any actuator. Return
        provider ranges. An unlimited provider leaves model settings intact,
        including any limits previously installed on this model.
        """
        self._require_ready()
        ids = dict(actuator_ids)
        unknown = set(ids) - set(self._segments)
        if unknown:
            raise ValueError(f"unknown segments {sorted(unknown)!r}")
        ranges = {segment: self.actuator_force_range(segment) for segment in ids}
        force_range = getattr(model, "actuator_forcerange", None)
        ctrl_range = getattr(model, "actuator_ctrlrange", None)
        if force_range is None or ctrl_range is None:
            raise ValueError("model lacks MuJoCo actuator ranges")
        force_flags = getattr(model, "actuator_forcelimited", None)
        ctrl_flags = getattr(model, "actuator_ctrllimited", None)
        arrays = (force_range, ctrl_range, force_flags, ctrl_flags)
        count = min(len(array) for array in arrays if array is not None)
        seen: set[int] = set()
        for segment, actuator_id in ids.items():
            if (
                not isinstance(actuator_id, int)
                or isinstance(actuator_id, bool)
                or not 0 <= actuator_id < count
                or actuator_id in seen
            ):
                raise ValueError(
                    f"invalid or duplicate actuator id for {segment!r}: {actuator_id!r}"
                )
            seen.add(actuator_id)

        finite = {s: pair for s, pair in ranges.items() if math.isfinite(pair[1])}
        if not finite:
            return ranges
        if force_flags is None or ctrl_flags is None:
            raise ValueError(
                "finite limits require actuator_forcelimited and actuator_ctrllimited"
            )
        for segment, bounds in finite.items():
            actuator_id = ids[segment]
            force_range[actuator_id] = list(bounds)
            ctrl_range[actuator_id] = list(bounds)
            force_flags[actuator_id] = True
            ctrl_flags[actuator_id] = True
        return ranges
