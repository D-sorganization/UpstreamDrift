"""Parameter object for the trajectory IK solver (issue #12845).

``solve_full_body_ik_trajectory`` historically took five tuning keywords.
They are grouped here so the public function stays inside the architecture
parameter budget while remaining keyword-compatible with existing callers.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from numbers import Integral, Real
from typing import Any, Literal

from src.shared.python.motion_matching.marker_calibration import Array

ClosureFn = Callable[[Array], Array]
CoordinateBounds = tuple[Array, Array]

__all__ = [
    "ClosureFn",
    "CoordinateBounds",
    "TrajectoryIkOptions",
    "resolve_trajectory_options",
]


@dataclass(frozen=True)
class TrajectoryIkOptions:
    """Tuning options for per-frame trajectory IK.

    Omitting ``coordinate_bounds`` preserves the original Levenberg-Marquardt
    solver; explicit finite bounds opt into bounded TRF.
    """

    closure_fn: ClosureFn | None = None
    closure_weight: float = 10.0
    reg_weight: float = 1e-3
    max_nfev: int = 50
    coordinate_bounds: CoordinateBounds | None = None
    method: Literal["lm", "trf"] | None = None

    def __post_init__(self) -> None:
        for name, weight in (
            ("closure_weight", self.closure_weight),
            ("reg_weight", self.reg_weight),
        ):
            try:
                valid = (
                    isinstance(weight, Real)
                    and not isinstance(weight, bool)
                    and math.isfinite(weight)
                    and weight >= 0
                )
            except OverflowError:
                valid = False
            if not valid:
                raise ValueError(f"{name} must be non-negative and finite")
        if (
            not isinstance(self.max_nfev, Integral)
            or isinstance(self.max_nfev, bool)
            or self.max_nfev <= 0
        ):
            raise ValueError("max_nfev must be a positive integer")
        if self.method is not None and self.method not in ("lm", "trf"):
            raise ValueError(f"Unknown trajectory IK method: {self.method}")


def resolve_trajectory_options(
    options: TrajectoryIkOptions | None,
    overrides: dict[str, Any],
) -> TrajectoryIkOptions:
    """Merge keyword overrides onto ``options`` (defaults when ``None``).

    Raises:
        TypeError: if ``options`` has the wrong type or an override name is
            not a ``TrajectoryIkOptions`` field.
        ValueError: if a merged weight, evaluation budget or method is invalid.
    """
    if options is not None and not isinstance(options, TrajectoryIkOptions):
        raise TypeError("options must be a TrajectoryIkOptions or None")
    base = TrajectoryIkOptions() if options is None else options
    if not overrides:
        return base
    return replace(base, **overrides)
