"""FingerClampController protocol and reference controllers (GB7, #15131).

DbC postconditions: commanded force never exceeds the provider limit, and a
RELEASED segment applies zero force. Release uses the GB5b hysteretic state
machine on margin ``(limit - required) / limit``. Nothing is welded.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from src.shared.python.contracts import require
from src.shared.python.grip_contact.grip_force_limit import (
    GripForceLimit,
    finite_limit_n,
    validate_grip_force_limit,
)
from src.shared.python.grip_contact.grip_loss_state import (
    GripPatchState,
    _PatchRuntime,
    advance_patch_state,
)
from src.shared.python.grip_control.config import GripClampConfig
from src.shared.python.grip_control.types import (
    BuiltGrip,
    ContactReading,
    ControllerObservation,
    SegmentCommand,
    SegmentStatus,
)
from src.shared.python.grip_spec.types import GripSpec


@runtime_checkable
class FingerClampController(Protocol):
    """Engine-agnostic per-segment clamp controller."""

    def reset(self, spec: GripSpec, built_grip: BuiltGrip) -> None:
        """Bind the controller to a grip spec and its built segment inventory."""

    def command(
        self,
        state: ControllerObservation,
        contacts: Mapping[str, ContactReading],
        t: float,
    ) -> dict[str, SegmentCommand]:
        """Return per-segment closure targets and actuation forces at ``t``."""

    def status(self) -> dict[str, SegmentStatus]:
        """Return the current grip state per segment."""


class _BaseClampController(ABC):
    """Shared lifecycle, provider clipping and hysteretic release."""

    def __init__(self, config: GripClampConfig | None = None) -> None:
        self._config = config or GripClampConfig()
        self._segments: tuple[str, ...] = ()
        self._limits: dict[str, GripForceLimit] = {}
        self._runtime: dict[str, _PatchRuntime] = {}
        self._prev_error: dict[str, float] = {}
        self._last_t: float | None = None

    @property
    def config(self) -> GripClampConfig:
        """Return the clamp configuration in use."""
        return self._config

    def reset(self, spec: GripSpec, built_grip: BuiltGrip) -> None:
        """Rebind segments, provider limits and hysteretic runtime state."""
        if not isinstance(spec, GripSpec):
            raise TypeError(f"spec must be a GripSpec, got {type(spec).__name__}")
        if not isinstance(built_grip, BuiltGrip):
            raise TypeError(
                f"built_grip must be a BuiltGrip, got {type(built_grip).__name__}"
            )
        provider = self._config.segment_provider_for(spec)
        self._segments = built_grip.segment_names
        self._limits = {
            s: validate_grip_force_limit(provider.segment_force_limit(s), s)
            for s in self._segments
        }
        self._runtime = {s: _PatchRuntime() for s in self._segments}
        self._prev_error = dict.fromkeys(self._segments, 0.0)
        self._last_t = None

    def _require_ready(self) -> None:
        if not self._segments:
            raise RuntimeError(
                "controller not reset; call reset(spec, built_grip) first"
            )

    def segment_limit(self, segment: str) -> GripForceLimit:
        """Return the validated force limit for ``segment``."""
        self._require_ready()
        require(segment in self._limits, f"unknown segment {segment!r}")
        return self._limits[segment]

    def status(self) -> dict[str, SegmentStatus]:
        """Return the current grip state per segment."""
        self._require_ready()
        return {s: self._runtime[s].state for s in self._segments}

    @abstractmethod
    def _requested(
        self, segment: str, closure: float, dt_s: float | None
    ) -> tuple[float, float]:
        """Return ``(target_closure, requested_force_n)`` for one segment."""

    def command(
        self,
        state: ControllerObservation,
        contacts: Mapping[str, ContactReading],
        t: float,
    ) -> dict[str, SegmentCommand]:
        """Return per-segment commands, clipped to provider limits."""
        self._require_ready()
        if not isinstance(state, ControllerObservation):
            raise TypeError("state must be a ControllerObservation")
        require(math.isfinite(t) and t >= 0.0, f"t must be finite and >= 0, got {t!r}")
        if self._last_t is not None:
            require(
                t >= self._last_t,
                f"t must be non-decreasing, got {t!r} after {self._last_t!r}",
            )
        unknown = (set(state.closures) | set(contacts)) - set(self._segments)
        require(not unknown, f"unknown segments {sorted(unknown)!r}")
        dt_s = None if self._last_t is None else t - self._last_t
        thresholds = self._config.thresholds
        out: dict[str, SegmentCommand] = {}
        for segment in self._segments:
            limit = finite_limit_n(self._limits[segment])
            required = (
                contacts[segment].required_force_n if segment in contacts else 0.0
            )
            if dt_s is not None and dt_s > 0.0:
                margin = (
                    thresholds.slip_exit_margin
                    if limit is None
                    else (limit - required) / limit
                )
                advance_patch_state(
                    self._runtime[segment],
                    margin,
                    dt_s=dt_s,
                    thresholds=thresholds,
                )
            if self._runtime[segment].state == GripPatchState.RELEASED:
                out[segment] = SegmentCommand(0.0, 0.0)
                continue
            target, requested = self._requested(
                segment, state.closures.get(segment, 0.0), dt_s
            )
            actuation = max(0.0, requested)
            if limit is not None:
                actuation = min(actuation, limit)
            out[segment] = SegmentCommand(target, actuation)
        self._last_t = t
        return out


class ConstantSqueezeController(_BaseClampController):
    """Requests the configured constant squeeze force per segment."""

    def _requested(
        self, segment: str, closure: float, dt_s: float | None
    ) -> tuple[float, float]:
        return self._config.target_closure, self._config.squeeze_force_n


class PdClosureController(_BaseClampController):
    """PD closure law from configured gains."""

    def _requested(
        self, segment: str, closure: float, dt_s: float | None
    ) -> tuple[float, float]:
        cfg = self._config
        error = cfg.target_closure - closure
        rate = (error - self._prev_error[segment]) / dt_s if dt_s else 0.0
        self._prev_error[segment] = error
        force = (
            cfg.kp_n_per_unit_closure * error + cfg.kd_n_per_unit_closure_per_s * rate
        )
        return cfg.target_closure, force


class ImpedanceClosureController(PdClosureController):
    """Impedance closure: PD law with stiffness/damping gains from config."""
