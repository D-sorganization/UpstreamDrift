"""Headless shaft flex control contract (#15684 F1 and F4 groundwork).

One UI-agnostic, fail-closed state for the club shaft a GUI, CLI or API
surface edits: the shaft model (``chain`` default, ``rigid`` only as the
explicit ballpark fallback of #15684 F1), the flex rating and the chain
stiffness scale. :class:`ShaftFlexControlController` validates every edit
before it lands, so a refused edit leaves the state unchanged, and moves a
state vector across a model switch.

Coordinate layout: ``ShaftChain.coordinates()`` appends the chain
coordinates after the body's, so the first ``body_nq`` entries of a chain
state are the body coordinates. A chain to rigid switch keeps that prefix and
drops the shaft tail; a rigid to chain switch pads the shaft coordinates and
velocities with zeros (an undeflected shaft at rest). Either switch
invalidates any trajectory recorded on the old model: the plant changed.

Flex ratings are read from ``src/config/shaft_flex_frequencies.json``, the
file ``SHAFT_FLEX_DATA`` loads, without importing the MuJoCo package (whose
import pulls in PyQt6). This module imports neither PyQt6 nor MuJoCo.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.shared.python.motion_matching.club_shaft_chain import (
    DEFAULT_FLEX,
    DEFAULT_LINKS,
    SHAFT_MODELS,
)

#: GUI control range of ``stiffness_scale`` (inclusive). ``build_shaft_chain``
#: accepts any finite positive scale; the control keeps a user to a factor of
#: two either side of the calibrated flex.
STIFFNESS_SCALE_BOUNDS: tuple[float, float] = (0.5, 2.0)
#: Chain bending coordinates per joint (``bend_x``, ``bend_z``; no torsion).
BEND_DOF_PER_JOINT = 2
DEFAULT_SHAFT_MODEL = "chain"
RIGID_FALLBACK_MODEL = "rigid"
_FLEX_CONFIG = (
    Path(__file__).resolve().parents[3] / "config" / ("shaft_flex_frequencies.json")
)


class ShaftFlexControlError(ValueError):
    """A shaft control edit or switch broke its precondition."""


class ShaftModelSwitchError(ShaftFlexControlError):
    """A state vector or trajectory does not match the shaft model's ``nq``."""


@functools.cache
def flex_ratings_from_config(path: Path = _FLEX_CONFIG) -> tuple[str, ...]:
    """Flex ratings of the settings file, most flexible (lowest cpm) first."""
    cpm: dict[str, float] = json.loads(path.read_text(encoding="utf-8"))["flex_cpm"]
    return tuple(sorted(cpm, key=lambda flex: float(cpm[flex])))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ShaftFlexControlError(message)


def _checked_count(value: Any, name: str) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool) and value > 0,
        f"{name} must be a positive int, got {value!r}",
    )
    return int(value)


def _checked_scale(value: Any) -> float:
    """``value`` as a float inside :data:`STIFFNESS_SCALE_BOUNDS`.

    Bools (Python and NumPy) and non-numbers are refused before coercion.
    """
    _require(
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (int, float, np.integer, np.floating)),
        f"stiffness_scale must be a real number, got {value!r}",
    )
    scale = float(value)
    low, high = STIFFNESS_SCALE_BOUNDS
    _require(
        math.isfinite(scale) and low <= scale <= high,
        f"stiffness_scale must be finite in [{low}, {high}], got {value!r}",
    )
    return scale


def _checked_flex(value: Any) -> str:
    ratings = flex_ratings_from_config()
    _require(
        isinstance(value, str) and value in ratings,
        f"unknown flex {value!r}; known {ratings}",
    )
    return str(value)


@dataclass(frozen=True)
class ShaftFlexControlState:
    """Immutable shaft control state.

    Invariants: ``shaft_model`` is a ``SHAFT_MODELS`` entry, ``flex`` a
    configured rating, ``stiffness_scale`` inside the control bounds and
    ``config_revision >= 0``. ``flex`` and ``stiffness_scale`` are kept while
    the rigid fallback is active so the chain comes back as it was.
    """

    shaft_model: str
    flex: str
    stiffness_scale: float
    body_nq: int
    n_links: int
    config_revision: int

    def __post_init__(self) -> None:
        _require(
            self.shaft_model in SHAFT_MODELS,
            f"unknown shaft model {self.shaft_model!r}; known {SHAFT_MODELS}",
        )
        _checked_flex(self.flex)
        _checked_scale(self.stiffness_scale)
        _checked_count(self.body_nq, "body_nq")
        _checked_count(self.n_links, "n_links")
        _require(
            isinstance(self.config_revision, int)
            and not isinstance(self.config_revision, bool)
            and self.config_revision >= 0,
            f"config_revision must be a non-negative int, got {self.config_revision!r}",
        )

    @classmethod
    def default(cls, body_nq: int) -> ShaftFlexControlState:
        """The current model: Stiff chain, unit scale, revision 0."""
        return cls(DEFAULT_SHAFT_MODEL, DEFAULT_FLEX, 1.0, body_nq, DEFAULT_LINKS, 0)

    @property
    def n_shaft_dof(self) -> int:
        """Chain bending coordinates (zero for the rigid club)."""
        if self.shaft_model == RIGID_FALLBACK_MODEL:
            return 0
        return BEND_DOF_PER_JOINT * self.n_links

    @property
    def nq(self) -> int:
        """Generalized coordinates of the body plus the shaft."""
        return self.body_nq + self.n_shaft_dof

    @property
    def is_ballpark_rigid_fallback(self) -> bool:
        """True while the explicit rigid fallback is active (#15684 F1)."""
        return self.shaft_model == RIGID_FALLBACK_MODEL

    def shaft_options(self) -> dict[str, Any]:
        """``build_shaft_chain`` keywords; ``{}`` for the rigid club.

        Postcondition: ``checked_shaft_options(self.shaft_model, result)``
        accepts the result unchanged.
        """
        if self.is_ballpark_rigid_fallback:
            return {}
        return {
            "flex": self.flex,
            "stiffness_scale": self.stiffness_scale,
            "n_links": self.n_links,
        }


@dataclass(frozen=True)
class ModelSwitchResult:
    """Outcome of a shaft model switch: both states and the moved vectors."""

    previous_state: ShaftFlexControlState
    state: ShaftFlexControlState
    qpos: np.ndarray
    qvel: np.ndarray
    invalidated_prior_trajectory: bool


def validate_trajectory_switch_compat(
    state: ShaftFlexControlState, trajectory_nq: int
) -> None:
    """Refuse pairing a trajectory with a shaft model of another ``nq``.

    Raises:
        ShaftModelSwitchError: ``trajectory_nq != state.nq`` (a rigid
            trajectory against a chain plant or the reverse).
    """
    if isinstance(trajectory_nq, bool) or trajectory_nq != state.nq:
        raise ShaftModelSwitchError(
            f"trajectory has nq={trajectory_nq!r} but the {state.shaft_model} "
            f"shaft model has nq={state.nq}; re-run it on this model"
        )


def _checked_vector(values: Any, nq: int, name: str) -> np.ndarray:
    """``values`` as a finite float64 copy of shape ``(nq,)``.

    Only integer or floating dtypes are accepted: bool, string, complex and
    object arrays are refused before any coercion.
    """
    array = np.asarray(values)
    _require(
        np.issubdtype(array.dtype, np.integer)
        or np.issubdtype(array.dtype, np.floating),
        f"{name} must be a real numeric vector, got dtype {array.dtype}",
    )
    array = np.array(array, dtype=np.float64)
    if array.shape != (nq,):
        raise ShaftModelSwitchError(f"{name} shape {array.shape} != ({nq},)")
    _require(bool(np.all(np.isfinite(array))), f"{name} must be finite")
    return array


def project_state_across_shaft_model(
    values: np.ndarray, source: ShaftFlexControlState, target: ShaftFlexControlState
) -> np.ndarray:
    """Move one state vector from ``source`` to ``target`` coordinates.

    The body prefix is copied exactly; shaft coordinates are dropped or set
    to zero. Preconditions: ``source.body_nq == target.body_nq`` and
    ``values`` is a finite real vector of shape ``(source.nq,)``.
    Postcondition: the result has shape ``(target.nq,)``.

    Raises:
        ShaftModelSwitchError: the body sizes differ, or ``values`` has the
            wrong shape.
        ShaftFlexControlError: ``values`` is non-numeric or non-finite.
    """
    if source.body_nq != target.body_nq:
        raise ShaftModelSwitchError(
            f"source body_nq={source.body_nq} != target body_nq={target.body_nq}; "
            "the body prefix cannot move across different bodies"
        )
    checked = _checked_vector(values, source.nq, "values")
    result = np.zeros(target.nq, dtype=np.float64)
    result[: source.body_nq] = checked[: source.body_nq]
    return result


class ShaftFlexControlController:
    """Transactional facade over :class:`ShaftFlexControlState`.

    Every edit builds the next state first and assigns it only when valid, so
    a refused edit leaves :attr:`state` and its revision bit-identical.
    """

    def __init__(self, body_nq: int, n_links: int = DEFAULT_LINKS) -> None:
        default = ShaftFlexControlState.default(_checked_count(body_nq, "body_nq"))
        self._state = dataclasses.replace(
            default, n_links=_checked_count(n_links, "n_links")
        )

    @property
    def state(self) -> ShaftFlexControlState:
        """Return the current committed, immutable shaft-flex control state."""
        return self._state

    def _commit(self, **changes: Any) -> ShaftFlexControlState:
        revision = self._state.config_revision + 1
        self._state = dataclasses.replace(
            self._state, config_revision=revision, **changes
        )
        return self._state

    def set_flex(self, flex: str) -> ShaftFlexControlState:
        """Select a flex rating (kept across the rigid fallback)."""
        return self._commit(flex=_checked_flex(flex))

    def set_stiffness_scale(self, stiffness_scale: float) -> ShaftFlexControlState:
        """Set the chain spring scale inside :data:`STIFFNESS_SCALE_BOUNDS`."""
        return self._commit(stiffness_scale=_checked_scale(stiffness_scale))

    def switch_shaft_model(
        self, target_model: str, *, qpos: Any, qvel: Any
    ) -> ModelSwitchResult:
        """Switch between the chain and the rigid fallback, moving the state.

        Preconditions: ``target_model`` is a ``SHAFT_MODELS`` entry other than
        the current one; ``qpos`` and ``qvel`` are finite, numeric and of
        shape ``(state.nq,)``. Postconditions: the result vectors have shape
        ``(new nq,)``, the body prefix is unchanged, new shaft entries are
        zero, and the revision rises by one.
        """
        source = self._state
        _require(
            target_model in SHAFT_MODELS and target_model != source.shaft_model,
            f"switch target must be the other of {SHAFT_MODELS}, got {target_model!r}",
        )
        q = _checked_vector(qpos, source.nq, "qpos")
        v = _checked_vector(qvel, source.nq, "qvel")
        target = dataclasses.replace(
            source,
            shaft_model=target_model,
            config_revision=source.config_revision + 1,
        )
        result = ModelSwitchResult(
            previous_state=source,
            state=target,
            qpos=project_state_across_shaft_model(q, source, target),
            qvel=project_state_across_shaft_model(v, source, target),
            invalidated_prior_trajectory=True,
        )
        self._state = target
        return result
