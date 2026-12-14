"""ADR-0062 ``zvcf/2 = H B tau``, its D4 control sub-components, and the ids."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

from src.shared.python.core.contracts import check_finite, ensure, require
from src.shared.python.loop_nullspace.constrained_dynamics import (
    _PINV_RTOL,
    constrained_acceleration,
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


# One sentence, on the identifier a later rename will read (#11553, #16152).
CounterfactualId.ZVCF_V1_LEGACY.__doc__ = (
    "Untagged arrays written by zvcf_acceleration are the control component "
    "(velocity and gravity off, #11553) and must not be read as zvbl/1."
)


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


def validated_fixed_state(
    q: Any, v: Any, tau: Any, *, nq: int, nv: int, n_act: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Finite ``q`` ``(nq,)``, ``v`` ``(nv,)`` and ``tau`` ``(n_act,)`` as arrays.

    Shared adapter precondition for ``compute_zvcf_v2``; raises ``ValueError``.
    """
    arrays = []
    for name, value, size in (("q", q, nq), ("v", v, nv), ("tau", tau, n_act)):
        require(value is not None, f"{name} must be provided")
        arr = np.asarray(value, dtype=float).reshape(-1)
        require(arr.shape == (size,), f"{name} must have shape ({size},)", arr.shape)
        require(check_finite(arr), f"{name} must be finite", value=arr)
        arrays.append(arr)
    return arrays[0], arrays[1], arrays[2]


_FORCE_TERMS = ("gravity", "coriolis", "elastic", "damping", "preload")
DRIFT_COMPONENTS = (*_FORCE_TERMS, "baumgarte", "constraint_curvature")
_CLOSURE_TERMS = ("constraint_curvature", "baumgarte", "baumgarte_static")


@dataclass(frozen=True)
class AffinePlantState:
    """Plant terms at one ``(q, v)``. Omitted terms are zero.

    Preconditions (``ValueError``): finite ``mass`` ``(n, n)``, ``actuation``
    ``(n, k)``, force terms ``(n,)``, jacobian ``(m, n)``, closure ``(m,)``.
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
    """Pointwise split. Postcondition: ``ztcf + zvcf == full`` and ``zvbl + zvcf == zvcp``."""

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


def _control_columns(
    plant: AffinePlantState, tau: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(tau, per_actuator, H, G)`` — the single implementation of ``H B`` (#16152).

    Column ``i`` of ``per_actuator`` is ``H b_i tau_i`` (ADR-0062 D4), so its sum
    is ``zvcf/2 = H B tau``. Preconditions (``ValueError``): finite ``tau`` of
    length ``n_act``, and ``plant.mass`` SPD through ``constraint_operators``.
    """
    from .constrained_ztcf_zvcf import constraint_operators

    tau_arr = np.asarray(tau, dtype=float).reshape(-1)
    n_act = plant.actuation.shape[1]
    require(tau_arr.shape == (n_act,), f"tau must have shape ({n_act},)", tau_arr)
    require(check_finite(tau_arr), "tau must be finite", value=tau_arr)
    h_op, g_op = constraint_operators(plant.mass, plant.constraint_jacobian)
    return tau_arr, (h_op @ plant.actuation) * tau_arr, h_op, g_op


def check_identity_residual(residual: Any, name: str, limit: float = 1e-13) -> None:
    """Reject a failed ADR-0062 identity even when runtime contracts are off.

    Raises ``ZvcfContractError`` when the array-like ``residual`` is non-empty and
    holds a non-finite entry or an infinity norm above ``limit``; an empty
    residual passes — there are no rows to close.
    """
    arr = np.asarray(residual, dtype=float)
    if arr.size and (not np.isfinite(arr).all() or np.linalg.norm(arr, np.inf) > limit):
        raise ZvcfContractError(f"{name} residual exceeds {limit}")


def affine_counterfactuals(
    plant: AffinePlantState, tau: np.ndarray
) -> AffineCounterfactuals:
    """``zvcf/2 = H B tau``. ``full`` is an independent KKT solve.

    Preconditions (``ValueError``): finite ``tau`` with length ``n_act``.
    """
    tau_arr, per_actuator, h_op, g_op = _control_columns(plant, tau)
    drift = {
        "gravity": h_op @ -plant.gravity,
        "coriolis": h_op @ -plant.coriolis,
        "elastic": h_op @ -plant.elastic,
        "damping": h_op @ -plant.damping,
        "preload": h_op @ plant.preload,
        "baumgarte": -g_op @ plant.baumgarte,
        "constraint_curvature": -g_op @ plant.constraint_curvature,
    }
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


class ZvcfContractError(ValueError):
    """The supplied fixed-state problem violates ADR-0062."""


class ZvcfNonSPDError(ZvcfContractError):
    """A physical mass matrix must be symmetric positive definite."""


class ZvcfUnsupportedError(UnsupportedCounterfactualError, ZvcfContractError):
    """No certified torque boundary."""


class ZvcfUnverifiedForceElementError(ZvcfUnsupportedError):
    """A force element has no certified control-independent law."""


class ZvcfActiveSetMismatchError(ZvcfUnsupportedError):
    """The two evaluations occupy different constraint branches."""


class ZvcfShapeMismatchError(ZvcfContractError):
    """A fixed-state argument has the wrong dimensions."""


class ZvcfNonFiniteInputError(ZvcfContractError):
    """The operator requires finite real numbers."""


ZvcfCapabilityMode = Literal["same_branch", "direct_operator", "unsupported"]


@dataclass(frozen=True)
class ZvcfCapabilitySpec:
    """Certification for one model configuration and actuation law."""

    mode: ZvcfCapabilityMode
    supports_closed_chain: bool
    verified_force_elements: bool
    reason: str

    def require_supported(
        self,
        *,
        closed_chain: bool = False,
        active_set: tuple[int, ...] | None = None,
        zero_active_set: tuple[int, ...] | None = None,
    ) -> None:
        """Require matching signatures for differences and verified passive forces."""
        if (
            self.mode not in ("direct_operator", "same_branch")
            or self.verified_force_elements is not True
            or (closed_chain and self.supports_closed_chain is not True)
        ):
            raise ZvcfUnsupportedError(self.reason or "uncertified affine operator")
        if self.mode == "same_branch" and (
            active_set is None or active_set != zero_active_set
        ):
            raise ZvcfActiveSetMismatchError("missing or changed active set")


def real_array(
    value: Any, name: str, shape: tuple[int, ...] | None = None
) -> np.ndarray:
    """Preserve booleans in heterogeneous sequences until after validation."""
    try:
        raw = np.asarray(
            value, dtype=object if not isinstance(value, np.ndarray) else None
        )
        if raw.dtype.kind == "O":
            if any(
                isinstance(x, (bool, np.bool_))
                or not isinstance(x, (float, int, np.integer, np.floating))
                for x in raw.flat
            ):
                raise TypeError(name)
        elif raw.dtype.kind not in "iuf":
            raise TypeError(name)
        arr = raw.astype(np.float64, copy=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ZvcfNonFiniteInputError(f"{name} requires real values") from exc
    if shape is not None and arr.shape != shape:
        raise ZvcfShapeMismatchError(f"{name} expected {shape}, got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ZvcfNonFiniteInputError(f"{name} must be finite")
    return arr


def validate_affine_inputs(
    q: Any, v: Any, tau: Any, actuation_matrix: Any, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Check minimal coordinates and a rectangular control map."""
    real_array(q, "q", (n,))
    velocity = real_array(v, "v", (n,))
    actuation = real_array(actuation_matrix, "B")
    if actuation.ndim != 2 or actuation.shape[0] != n:
        raise ZvcfShapeMismatchError("B must have shape (n, nu)")
    return velocity, actuation, real_array(tau, "tau", (actuation.shape[1],))


ZTCF_V1_ID = CounterfactualId.ZTCF_V1.value
ZVCF_V2_ID = CounterfactualId.ZVCF_V2.value
ZVBL_V1_ID = CounterfactualId.ZVBL_V1.value
ZVCP_V1_ID = CounterfactualId.ZVCP_V1.value


@dataclass(frozen=True)
class AffineDecompositionResult:
    """Instantaneous generalized accelerations in SI units."""

    a_ztcf: np.ndarray
    a_zvcf: np.ndarray
    a_zvbl: np.ndarray
    a_zvcp: np.ndarray
    a_full: np.ndarray
    a_curvature: np.ndarray
    ztcf_id = ZTCF_V1_ID
    zvcf_id = ZVCF_V2_ID
    zvbl_id = ZVBL_V1_ID
    zvcp_id = ZVCP_V1_ID


# --- ADR-0062 D4: additive control sub-components ----------------------------

# The two metrics D4 names: M (dynamically consistent) and I (kinematic). An
# unlabeled task split is invalid, so no other label exists.
CONTROL_METRIC_LABELS = ("M", "I")
_PARTITION_COVERAGE = "actuator partition must cover every actuator exactly once"


@dataclass(frozen=True)
class ZvcfControlPartition:
    """A declared partition of ``zvcf/2`` over the actuators (ADR-0062 D4).

    Invariant: every part is a read-only finite ``(n,)`` vector of one length, so
    :attr:`total` can neither double-count nor drop a control acceleration.
    """

    parts: Mapping[str, np.ndarray]
    zvcf_id = ZVCF_V2_ID

    def __post_init__(self) -> None:
        """Freeze each part as a read-only ``(n,)`` vector of a shared length."""
        require(bool(self.parts), "partition needs at least one part", self.parts)
        frozen: dict[str, np.ndarray] = {}
        for name, value in self.parts.items():
            arr = real_array(value, f"part {name!r}")
            if arr.ndim != 1:
                raise ZvcfShapeMismatchError(
                    f"part {name!r} must be 1-D, got {arr.shape}"
                )
            arr.flags.writeable = False
            frozen[str(name)] = arr
        shapes = {arr.shape for arr in frozen.values()}
        if len(shapes) != 1:
            raise ZvcfShapeMismatchError(
                f"every part must share one length, got {sorted(shapes)}"
            )
        object.__setattr__(self, "parts", MappingProxyType(frozen))

    @property
    def total(self) -> np.ndarray:
        """Sum of the parts; equals ``zvcf/2`` by the partition postcondition."""
        return np.sum(list(self.parts.values()), axis=0)


def _checked_indices(name: str, indices: Sequence[int], n_act: int) -> list[int]:
    """Return ``indices`` as distinct ints in ``[0, n_act)``.

    Raises ``ZvcfContractError`` for a bare index, a non-integer or a repeated
    entry; ``ZvcfShapeMismatchError`` for an actuator the plant lacks.
    """
    if isinstance(indices, (str, bytes, int, float, np.integer, np.floating, bool)):
        raise ZvcfContractError(
            f"partition part {name!r} needs a sequence of actuator indices, "
            f"got the single value {indices!r}"
        )
    checked: list[int] = []
    for raw in indices:
        if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)):
            raise ZvcfContractError(
                f"partition part {name!r} needs integer actuator indices, got {raw!r}"
            )
        index = int(raw)
        if not 0 <= index < n_act:
            raise ZvcfShapeMismatchError(
                f"partition part {name!r} index {index} outside [0, {n_act})"
            )
        if index in checked:
            raise ZvcfContractError(f"partition part {name!r} repeats index {index}")
        checked.append(index)
    return checked


def zvcf_control_partition(
    plant: AffinePlantState,
    tau: Any,
    groups: Mapping[str, Sequence[int]],
    *,
    capability: AdapterCapability,
) -> ZvcfControlPartition:
    """Split ``zvcf/2`` over a declared partition of the actuator indices (D4).

    ``groups`` maps each part name -- a golfer's ``"proximal"`` and ``"distal"``
    sets -- to the actuators whose ``H b_i tau_i`` column it owns.

    Preconditions: ``capability`` is ``direct_operator`` (D5, else
    ``UnsupportedCounterfactualError``); ``groups`` is a strict cover of
    ``range(n_act)`` under non-blank names, with integer in-range indices that
    appear in one part only. Postcondition: the parts sum to the ``zvcf/2`` of
    ``affine_counterfactuals(plant, tau)`` and carry no passive term, because
    ``H`` depends on neither ``v`` nor ``tau``.
    """
    require_counterfactual_capability(capability, sub_components=True)
    _tau, columns, _h_op, _g_op = _control_columns(plant, tau)
    n_act = columns.shape[1]
    parts: dict[str, np.ndarray] = {}
    seen: set[int] = set()
    for raw_name, raw_indices in groups.items():
        name = str(raw_name).strip()
        if not name:
            raise ZvcfContractError("actuator partition names must be non-blank")
        indices = _checked_indices(name, raw_indices, n_act)
        if seen.intersection(indices):
            raise ZvcfContractError(f"partition part {name!r} overlaps another part")
        seen.update(indices)
        parts[name] = columns[:, indices].sum(axis=1)
    if seen != set(range(n_act)):
        raise ZvcfContractError(_PARTITION_COVERAGE)
    split = ZvcfControlPartition(parts)
    check_identity_residual(
        split.total - columns.sum(axis=1),
        "zvcf/2 actuator partition",
        1e-12 * (1.0 + float(np.max(np.abs(split.total)))),
    )
    return split


def _checked_metric(metric: str) -> str:
    """Return ``metric`` when it is one of the D4 labels.

    An unlabeled task split is invalid (ADR-0062 D4): ``None``, an empty string
    and any other label raise ``ZvcfContractError``.
    """
    if metric not in CONTROL_METRIC_LABELS:
        raise ZvcfContractError(
            f"task split metric must be labeled {CONTROL_METRIC_LABELS}, got {metric!r}"
        )
    return metric


@dataclass(frozen=True)
class ZvcfTaskNullSpaceSplit:
    """Metric-labeled task / null-space split of ``zvcf/2`` (ADR-0062 D4).

    Invariant: ``metric`` carries a :data:`CONTROL_METRIC_LABELS` label, so an
    unlabeled split cannot be built, and the parts and projector agree on the
    plant's tangent dimension.
    """

    task: np.ndarray
    null_space: np.ndarray
    metric: str
    projector: np.ndarray
    zvcf_id = ZVCF_V2_ID

    def __post_init__(self) -> None:
        """Validate the metric label, then freeze the arrays read-only."""
        object.__setattr__(self, "metric", _checked_metric(self.metric))
        task = real_array(self.task, "task")
        if task.ndim != 1:
            raise ZvcfShapeMismatchError(f"task must be 1-D, got {task.shape}")
        rows: int = int(task.shape[0])
        task.flags.writeable = False
        null_space = real_array(self.null_space, "null_space", (rows,))
        null_space.flags.writeable = False
        projector = real_array(self.projector, "projector", (rows, rows))
        projector.flags.writeable = False
        object.__setattr__(self, "task", task)
        object.__setattr__(self, "null_space", null_space)
        object.__setattr__(self, "projector", projector)


def zvcf_task_nullspace_split(
    plant: AffinePlantState,
    tau: Any,
    task_jacobian: Any,
    *,
    metric: str,
    capability: AdapterCapability,
) -> ZvcfTaskNullSpaceSplit:
    """Split ``zvcf/2`` into its task and null-space parts (ADR-0062 D4).

    For the declared metric ``G`` -- ``M`` is ``plant.mass`` (dynamically
    consistent), ``I`` the kinematic split -- the oblique projector is
    ``N_G = G^-1 J_t^T (J_t G^-1 J_t^T)^+ J_t``, the task part is ``N_G a_ZVCF``
    and the null-space part ``(I - N_G) a_ZVCF``. ``(.)^+`` truncates at the
    shared ``_PINV_RTOL`` of ``kkt_projector``, so a rank-deficient ``J_t`` is
    admitted.

    Preconditions: ``capability`` is ``direct_operator`` (D5); ``metric`` is a D4
    label (an unlabeled split is invalid, ``ZvcfContractError``);
    ``task_jacobian`` is finite ``(p, n)`` on the tangent space
    (``ZvcfShapeMismatchError``). ``plant.mass`` is already certified symmetric
    positive definite when the operators are built, which licenses using it as
    ``G``. Postconditions: ``task + null_space == zvcf/2``, ``N_G`` is idempotent
    and ``J_t @ null_space`` vanishes -- the null-space part accelerates no task
    coordinate. The parts depend on ``G``, so the label is part of the result.
    """
    require_counterfactual_capability(capability, sub_components=True)
    metric = _checked_metric(metric)
    _tau, columns, _h_op, _g_op = _control_columns(plant, tau)
    n = columns.shape[0]
    jac = real_array(task_jacobian, "task_jacobian")
    if jac.ndim != 2 or jac.shape[1] != n:
        raise ZvcfShapeMismatchError(
            f"task_jacobian must have shape (p, {n}), got {jac.shape}"
        )
    inverse_metric_jt = jac.T if metric == "I" else np.linalg.solve(plant.mass, jac.T)
    mobility = jac @ inverse_metric_jt
    projector = (
        inverse_metric_jt
        @ np.linalg.pinv(
            0.5 * (mobility + mobility.T), rcond=_PINV_RTOL, hermitian=True
        )
        @ jac
    )
    a_zvcf = columns.sum(axis=1)
    task = projector @ a_zvcf
    null_space = a_zvcf - task
    check_identity_residual(
        projector @ projector - projector,
        "task projector idempotence",
        1e-11 * (1.0 + float(np.linalg.norm(projector, np.inf))),
    )
    check_identity_residual(
        jac @ null_space,
        "task closure of the null-space part",
        1e-11 * (1.0 + float(np.linalg.norm(jac @ a_zvcf, np.inf))),
    )
    return ZvcfTaskNullSpaceSplit(task, null_space, metric, projector)
