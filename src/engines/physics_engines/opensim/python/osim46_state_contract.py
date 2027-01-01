"""Finite-state and realization-stage guard for OpenSim 4.6 (#16346 AC-04).

Every generalized coordinate ``q``, speed ``u`` and force ``tau`` vector that
UpstreamDrift pushes into a ``SimTK::State`` passes this guard first. Booleans are
rejected *before* any ``np.float64`` coercion (``True`` silently becoming ``1.0``
is exactly the bug the guard exists to stop), non-finite values fail closed, and
the caller must prove the state is realized to at least the stage the consumer
needs. Accepted vectors are returned as private read-only float64 copies so a
later write to the caller's buffer can never change a validated state.

The module is pure contract code: it never imports ``opensim``, so it runs on
hosts without the native runtime.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.engines.physics_engines.opensim.python.osim46_plugin_contract import (
    OpenSim46ContractError,
)
from src.shared.python.contracts import ensure

FloatVector = NDArray[np.float64]

# ``SimTK::Stage`` ordering; ``State::getSystemStage()`` reports these ranks.
_STAGE_NAMES = (
    "Empty",
    "Topology",
    "Model",
    "Instance",
    "Time",
    "Position",
    "Velocity",
    "Dynamics",
    "Acceleration",
    "Report",
)
STAGE_RANKS = MappingProxyType({name: rank for rank, name in enumerate(_STAGE_NAMES)})


class OpenSim46NumericError(OpenSim46ContractError):
    """Raised when a state input is boolean, non-numeric or mis-shaped."""


class OpenSimNonFiniteStateError(OpenSim46ContractError):
    """Raised when a state input holds NaN or an infinity."""


class OpenSimStageViolationError(OpenSim46ContractError):
    """Raised when a state is not realized to the stage the consumer needs."""


@dataclass(frozen=True, slots=True)
class ValidatedOpenSimState:
    """A finite, stage-checked state snapshot with read-only float64 vectors."""

    time_s: float
    q: FloatVector
    u: FloatVector
    tau: FloatVector
    realized_stage_rank: int


def _is_bool(value: object) -> bool:
    return isinstance(value, (bool, np.bool_))


def _finite_time(time_s: object) -> float:
    if _is_bool(time_s) or not isinstance(
        time_s, (int, float, np.integer, np.floating)
    ):
        raise OpenSim46NumericError("time_s must be a real number, not bool", time_s)
    value = float(time_s)
    if not math.isfinite(value):
        raise OpenSimNonFiniteStateError("time_s must be finite", value)
    return value


def frozen_real_array(name: str, values: object, *, ndim: int) -> FloatVector:
    """Return a read-only float64 copy of a finite real ``ndim``-D array.

    Booleans are rejected before coercion, then non-real dtypes, the wrong
    number of dimensions, and NaN or infinities. The caller's buffer is never
    aliased.
    """
    # Inspect elements as Python objects first: ``np.asarray([True, 0.5])`` would
    # already have coerced the bool to 1.0.
    elements = np.asarray(values, dtype=object).ravel()
    if any(_is_bool(item) for item in elements):
        raise OpenSim46NumericError(f"{name} must not hold booleans", name)
    raw = np.asarray(values)
    if raw.ndim != ndim or raw.dtype.kind not in "iuf":
        raise OpenSim46NumericError(
            f"{name} must be a {ndim}-D real array, got dtype {raw.dtype} "
            f"ndim {raw.ndim}",
            name,
        )
    array = np.array(raw, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(array)):
        raise OpenSimNonFiniteStateError(f"{name} must be finite", name)
    array.flags.writeable = False
    return array


def _frozen_vector(name: str, values: Sequence[float] | NDArray[Any]) -> FloatVector:
    """Return a read-only float64 copy of one 1-D state vector."""
    return frozen_real_array(name, values, ndim=1)


def _stage_rank(label: str, rank: object) -> int:
    if _is_bool(rank) or not isinstance(rank, (int, np.integer)):
        raise OpenSimStageViolationError(f"{label} must be an int stage rank", rank)
    if not 0 <= int(rank) < len(_STAGE_NAMES):
        raise OpenSimStageViolationError(
            f"{label} {rank} is outside SimTK::Stage 0..{len(_STAGE_NAMES) - 1}", rank
        )
    return int(rank)


def validate_finite_opensim_state(
    time_s: float,
    q: Sequence[float] | NDArray[Any],
    u: Sequence[float] | NDArray[Any],
    tau: Sequence[float] | NDArray[Any],
    realized_stage_rank: int,
    required_stage_rank: int,
) -> ValidatedOpenSimState:
    """Validate one state snapshot before it reaches a realized ``SimTK::State``.

    Preconditions (DBC-16346-PRE-02): no boolean input, every value finite,
    ``len(u) == len(q)`` and ``realized_stage_rank >= required_stage_rank``.
    Postcondition (DBC-16346-POST-01): returned vectors are read-only float64
    copies; the caller's buffers are neither aliased nor mutated.
    """
    realized = _stage_rank("realized_stage_rank", realized_stage_rank)
    required = _stage_rank("required_stage_rank", required_stage_rank)
    if realized < required:
        raise OpenSimStageViolationError(
            f"state realized to {_STAGE_NAMES[realized]} but {_STAGE_NAMES[required]} "
            "is required; realize the state first",
            realized,
        )
    state = ValidatedOpenSimState(
        time_s=_finite_time(time_s),
        q=_frozen_vector("q", q),
        u=_frozen_vector("u", u),
        tau=_frozen_vector("tau", tau),
        realized_stage_rank=realized,
    )
    if state.u.shape != state.q.shape:
        raise OpenSim46NumericError(
            f"u has {state.u.size} speeds but q has {state.q.size} coordinates", "u"
        )
    q_vec, u_vec = state.q, state.u
    ensure(
        not (q_vec.flags.writeable or u_vec.flags.writeable),
        "validated state vectors must be read-only",
    )
    return state
