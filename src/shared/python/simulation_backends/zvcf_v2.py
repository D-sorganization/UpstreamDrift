"""ADR-0062 canonical split ``zvcf/2 = H B tau``, versioned ids, capabilities.

Kept apart from :mod:`ztcf_zvcf`, whose legacy ``zvcf/1`` evidence is
hash-pinned: ``zvcf/2`` is a new versioned surface, never an edit of ``zvcf/1``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from src.shared.python.core.contracts import check_finite, ensure, require
from src.shared.python.loop_nullspace.constrained_dynamics import (
    constrained_acceleration,
)
from src.shared.python.simulation_backends.constrained_ztcf_zvcf import (
    constraint_operators,
)


class CounterfactualId(str, Enum):
    """ADR-0062 D2 identifier carried by every persisted counterfactual array."""

    ZTCF_V1 = "ztcf/1"
    ZVCF_V2 = "zvcf/2"
    ZVBL_V1 = "zvbl/1"
    ZVCP_V1 = "zvcp/1"
    ZVCF_V1_LEGACY = "zvcf/1"

    @property
    def writable(self) -> bool:
        """Whether new code may write this identifier (``zvcf/1`` is read-only)."""
        return self is not CounterfactualId.ZVCF_V1_LEGACY


def read_counterfactual_id(tag: str | None) -> CounterfactualId:
    """Resolve a persisted tag; an untagged legacy array reads as ``zvcf/1``.

    Never reads an untagged array as ``zvcf/2`` (ADR-0062 D2). Raises
    ``ValueError`` for an unknown tag.
    """
    if tag is None:
        return CounterfactualId.ZVCF_V1_LEGACY
    try:
        return CounterfactualId(tag)
    except ValueError as exc:
        raise ValueError(f"unknown counterfactual identifier {tag!r}") from exc


class AdapterCapability(str, Enum):
    """ADR-0062 D5: exactly one capability per adapter model configuration."""

    DIRECT_OPERATOR = "direct_operator"
    SAME_BRANCH = "same_branch"
    UNSUPPORTED = "unsupported"


class UnsupportedCounterfactualError(TypeError):
    """An adapter cannot certify the requested counterfactual; never a fallback."""


def require_counterfactual_capability(
    capability: AdapterCapability, *, sub_components: bool = False
) -> None:
    """Fail closed unless ``capability`` can certify the request (D5).

    ``unsupported`` never yields a value; only ``direct_operator`` may publish
    the D3/D4 sub-components beyond the ZTCF and ZVCF totals.
    """
    if capability is AdapterCapability.UNSUPPORTED:
        raise UnsupportedCounterfactualError(
            "adapter declares 'unsupported': no zvcf/1, M^-1 tau or zero fallback"
        )
    if sub_components and capability is not AdapterCapability.DIRECT_OPERATOR:
        raise UnsupportedCounterfactualError(
            f"sub-components need 'direct_operator', adapter is {capability.value!r}"
        )


_FORCE_TERMS = ("gravity", "coriolis", "elastic", "damping", "preload")
DRIFT_COMPONENTS = (*_FORCE_TERMS, "baumgarte", "constraint_curvature")
_CLOSURE_TERMS = ("constraint_curvature", "baumgarte", "baumgarte_static")


@dataclass(frozen=True)
class AffinePlantState:
    """Direct-operator plant terms at one state ``(q, v)`` (ADR-0062 D1).

    Force terms are generalised vectors as they appear on the left of
    ``M a + C v + g + k + D v - p = B tau + J^T lambda``: ``gravity`` is
    ``g(q)``, ``coriolis`` is ``C(q, v) v``, ``elastic`` is ``k(q)``,
    ``damping`` is ``D v`` and ``preload`` is ``p``. Closure terms are
    ``constraint_curvature`` (``Jdot v``), ``baumgarte`` (``beta(q, v)``) and
    ``baumgarte_static`` (``beta(q, 0)``). Omitted terms are zero.

    Preconditions (``ValueError``): ``mass`` finite square ``(n, n)``,
    ``actuation`` ``(n, n_act)``, force terms ``(n,)``, jacobian ``(m, n)``
    and closure terms ``(m,)``, all finite. ``C v``, ``D v`` and ``Jdot v``
    must vanish at ``v = 0`` (they are omitted from the static baseline).
    """

    mass: Any
    actuation: Any
    gravity: Any = None
    coriolis: Any = None
    elastic: Any = None
    damping: Any = None
    preload: Any = None
    constraint_jacobian: Any = None
    constraint_curvature: Any = None
    baumgarte: Any = None
    baumgarte_static: Any = None

    def __post_init__(self) -> None:
        """Normalise every term to a finite read-only array of checked shape."""
        mass = self._freeze("mass", self.mass, None)
        n = mass.shape[0] if mass.ndim else 0
        require(mass.shape == (n, n), "mass must be square (n, n)", mass.shape)
        act = np.asarray(self.actuation, dtype=float)
        require(act.ndim == 2 and act.shape[0] == n, "actuation must be (n, k)", n)
        self._freeze("actuation", act, act.shape)
        for name in _FORCE_TERMS:
            self._freeze(name, getattr(self, name), (n,))
        jac = self.constraint_jacobian
        m = 0 if jac is None else np.asarray(jac).reshape(-1, n).shape[0]
        self._freeze("constraint_jacobian", jac, (m, n))
        for name in _CLOSURE_TERMS:
            self._freeze(name, getattr(self, name), (m,))

    def _freeze(self, name: str, value: Any, shape: tuple[int, ...] | None) -> Any:
        """Store ``value`` (zeros if ``None``) as a finite read-only array."""
        arr = np.zeros(shape or ()) if value is None else np.array(value, dtype=float)
        require(shape in (None, arr.shape), f"{name} must be {shape}", arr.shape)
        require(check_finite(arr), f"{name} must be finite", value=arr)
        arr.flags.writeable = False
        object.__setattr__(self, name, arr)
        return arr


@dataclass(frozen=True)
class AffineCounterfactuals:
    """Canonical pointwise split at one state (ADR-0062 D2-D4).

    Postconditions (checked by :func:`affine_counterfactuals`):
    ``ztcf + zvcf == full``, ``zvbl + zvcf == zvcp``, the ``drift`` values sum
    to ``ztcf`` and ``per_actuator`` columns sum to ``zvcf``. Per-actuator
    columns are allocation-dependent under redundant closure actuation
    (``FAMILY_DEPENDENT``); only the totals are invariant.
    """

    ztcf: Any
    zvcf: Any
    zvbl: Any
    zvcp: Any
    full: Any
    drift: Mapping[str, Any]
    per_actuator: Any

    @property
    def tags(self) -> dict[str, CounterfactualId]:
        """The ADR-0062 identifier of each canonical array."""
        return {
            "ztcf": CounterfactualId.ZTCF_V1,
            "zvcf": CounterfactualId.ZVCF_V2,
            "zvbl": CounterfactualId.ZVBL_V1,
            "zvcp": CounterfactualId.ZVCP_V1,
        }


def affine_counterfactuals(
    plant: AffinePlantState, tau: np.ndarray
) -> AffineCounterfactuals:
    """Evaluate ``ztcf/1``, ``zvcf/2``, ``zvbl/1`` and ``zvcp/1`` (ADR-0062).

    ``zvcf/2 = H B tau``; every passive, velocity, Baumgarte and curvature
    term lives only in ZTCF, booked per :data:`DRIFT_COMPONENTS` through the
    same ``H``. ``full`` is re-solved independently by the KKT projector and
    the affine identity is asserted against it.

    Preconditions (``ValueError``): ``tau`` finite with length ``n_act``.
    Postconditions: see :class:`AffineCounterfactuals`.
    """
    tau_arr = np.asarray(tau, dtype=float).reshape(-1)
    n_act = plant.actuation.shape[1]
    require(tau_arr.shape == (n_act,), f"tau must have shape ({n_act},)", tau_arr)
    require(check_finite(tau_arr), "tau must be finite", value=tau_arr)
    h_op, g_op = constraint_operators(plant.mass, plant.constraint_jacobian)
    drift = {
        "gravity": h_op @ -plant.gravity,
        "coriolis": h_op @ -plant.coriolis,
        "elastic": h_op @ -plant.elastic,
        "damping": h_op @ -plant.damping,
        "preload": h_op @ plant.preload,
        "baumgarte": -g_op @ plant.baumgarte,
        "constraint_curvature": -g_op @ plant.constraint_curvature,
    }
    per_actuator = (h_op @ plant.actuation) * tau_arr
    zvcf = per_actuator.sum(axis=1)
    ztcf = np.sum(list(drift.values()), axis=0)
    static_force = plant.preload - plant.gravity - plant.elastic
    zvbl = h_op @ static_force - g_op @ plant.baumgarte_static
    bias = plant.gravity + plant.coriolis + plant.elastic + plant.damping
    full, _ = constrained_acceleration(
        plant.mass,
        bias - plant.preload,
        plant.actuation @ tau_arr,
        plant.constraint_jacobian,
        plant.constraint_curvature + plant.baumgarte,
    )
    err = float(np.max(np.abs(ztcf + zvcf - full)))
    scale = 1e-9 * (1.0 + float(np.max(np.abs(full))))
    ensure(err <= scale, f"a_ZTCF + a_ZVCF != a_full by {err:.3e}", value=err)
    zvcp = zvbl + zvcf
    return AffineCounterfactuals(ztcf, zvcf, zvbl, zvcp, full, drift, per_actuator)
