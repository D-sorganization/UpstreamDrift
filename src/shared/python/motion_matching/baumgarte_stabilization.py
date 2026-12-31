"""Opt-in, default-off Baumgarte weld stabilization (#18078, WP3b).

For a weld closure with error ``e = Phi(q)`` and rate ``e_dot = J_c v`` the
closure drift ``d`` (``J_c a = -d``) becomes ``d + alpha e_dot + beta e``, so
the error obeys ``e_ddot + alpha e_dot + beta e = 0``. ``alpha`` is in 1/s and
``beta`` in 1/s^2. This is a numerical correction, not physics, and is off by
default.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.shared.python.loop_nullspace.constrained_dynamics import Baumgarte

logger = logging.getLogger(__name__)

Array = NDArray[np.float64]
MAX_CONFIG_DEPTH = 16
_REL_TOL = 1e-12
_ALIASES = {"kv": "alpha", "kp": "beta"}
_KEYS = frozenset({"enabled", "omega", "alpha", "beta", "cfl_limit"})


class BaumgarteError(ValueError):
    """Base error; ``code`` is a stable machine-readable identifier."""

    default_code = "BAUMGARTE_ERROR"

    def __init__(self, message: str, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code or self.default_code


class BaumgarteTypeError(BaumgarteError, TypeError):
    default_code = "BAUMGARTE_TYPE_ERROR"


class BaumgarteGainError(BaumgarteError):
    default_code = "BAUMGARTE_GAIN_ERROR"


class BaumgarteTimeStepError(BaumgarteError):
    default_code = "BAUMGARTE_DT_ERROR"


class BaumgarteShapeError(BaumgarteError):
    default_code = "BAUMGARTE_SHAPE_ERROR"


class BaumgarteConfigDepthError(BaumgarteError):
    default_code = "BAUMGARTE_CONFIG_DEPTH_ERROR"


class BaumgarteRecordError(BaumgarteError):
    default_code = "BAUMGARTE_RECORD_ERROR"


def _number(value: object, name: str, error: type[BaumgarteError]) -> float:
    """``value`` as a finite float; booleans and non-numbers are refused."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise BaumgarteTypeError(f"{name} must be a real number, got {value!r}")
    try:
        number = float(value)
    except OverflowError as exc:
        raise error(f"{name} overflows a float") from exc
    if not math.isfinite(number):
        raise error(f"{name} must be finite, got {number}")
    return number


def _positive(value: object, name: str) -> float:
    number = _number(value, name, BaumgarteTimeStepError)
    if number <= 0.0:
        raise BaumgarteTimeStepError(f"{name} must be > 0, got {number}")
    return number


def _check_depth(raw: object) -> None:
    """Iterative DFS refusing cyclic, shared or too-deep containers."""
    stack: list[tuple[object, int]] = [(raw, 1)]
    seen: set[int] = set()
    while stack:
        node, depth = stack.pop()
        if not isinstance(node, (Mapping, list, tuple)):
            continue
        if depth > MAX_CONFIG_DEPTH or id(node) in seen:
            raise BaumgarteConfigDepthError("config is cyclic or nested too deeply")
        seen.add(id(node))
        children = node.values() if isinstance(node, Mapping) else node
        stack.extend((child, depth + 1) for child in children)


@dataclass(frozen=True, slots=True)
class BaumgarteConfig:
    """Stabilization settings: ``omega`` (critically damped) or ``alpha, beta``.

    Raises:
        BaumgarteError: If a field has the wrong type or is out of range, or if
            ``omega`` is combined with non-zero ``alpha`` or ``beta``.
    """

    enabled: bool = False
    omega: float | None = None
    alpha: float = 0.0
    beta: float = 0.0
    cfl_limit: float = 0.5

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise BaumgarteTypeError(f"enabled must be a bool, got {self.enabled!r}")
        for name in ("omega", "alpha", "beta"):
            value = getattr(self, name)
            if name == "omega" and value is None:
                continue
            number = _number(value, name, BaumgarteGainError)
            if number < 0.0:
                raise BaumgarteGainError(f"{name} must be >= 0, got {number}")
            object.__setattr__(self, name, number)
        if self.omega is not None:
            if self.alpha or self.beta:
                raise BaumgarteGainError("give either omega or alpha/beta, not both")
            if not math.isfinite(self.omega * self.omega):
                raise BaumgarteGainError("omega**2 overflows a float")
        object.__setattr__(self, "cfl_limit", _positive(self.cfl_limit, "cfl_limit"))

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> BaumgarteConfig:
        """Build from a mapping; ``kv``/``kp`` alias ``alpha``/``beta``."""
        if not isinstance(raw, Mapping):
            raise BaumgarteTypeError("config must be a mapping")
        _check_depth(raw)
        fields: dict[str, object] = {}
        for key, value in raw.items():
            name = _ALIASES.get(key, key)
            if name not in _KEYS:
                raise BaumgarteTypeError(f"unknown config key {key!r}")
            if name in fields:
                raise BaumgarteGainError(f"{name} is given twice")
            fields[name] = value
        return cls(**fields)  # type: ignore[arg-type]  # validated on construction

    def gains(self) -> tuple[float, float, float]:
        """``(alpha, beta, omega_eff)``."""
        if self.omega is not None:
            return 2.0 * self.omega, self.omega * self.omega, self.omega
        omega_eff = math.sqrt(self.beta) if self.beta > 0.0 else 0.5 * self.alpha
        return self.alpha, self.beta, omega_eff


@dataclass(frozen=True, slots=True)
class BaumgarteResult:
    """Stabilized drift plus the diagnostics recorded in solver metadata."""

    drift_stabilized: Array
    enabled: bool
    alpha: float
    beta: float
    omega_eff: float
    cfl_product: float | None
    stability_status: str
    phi_norm_pre: float
    phi_dot_norm_pre: float
    phi_norm_post: float | None = None
    phi_dot_norm_post: float | None = None

    def to_metadata(self) -> dict[str, object]:
        """Every field except the drift vector."""
        return {k: v for k, v in asdict(self).items() if k != "drift_stabilized"}


def _array(value: ArrayLike, name: str, ndim: int = 1) -> Array:
    """A finite ``float64`` copy of ``value`` with ``ndim`` dimensions."""
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        raise BaumgarteTypeError(f"{name} must be real numeric, got {raw.dtype}")
    if raw.ndim != ndim:
        raise BaumgarteShapeError(f"{name} must be {ndim}-D, got shape {raw.shape}")
    array = np.array(raw, dtype=np.float64, order="C")
    if not np.isfinite(array).all():
        raise BaumgarteTypeError(f"{name} must be finite", "BAUMGARTE_NONFINITE")
    return array


def _sized(value: ArrayLike, name: str, size: int) -> Array:
    array = _array(value, name)
    if array.size != size:
        raise BaumgarteShapeError(f"{name} must have length {size}, got {array.size}")
    return array


def _norm(value: ArrayLike | None, name: str, size: int) -> float | None:
    return None if value is None else float(np.linalg.norm(_sized(value, name, size)))


def _check_jacobian(
    jacobian: ArrayLike | None, q_vel: ArrayLike | None, rows: int
) -> None:
    """Shape and finiteness check of the optional ``J_c`` and ``v``."""
    if jacobian is None and q_vel is None:
        return
    if jacobian is None or q_vel is None:
        raise BaumgarteShapeError("jacobian and q_vel must be given together")
    matrix = _array(jacobian, "jacobian", ndim=2)
    velocity = _array(q_vel, "q_vel")
    if matrix.shape != (rows, velocity.size):
        raise BaumgarteShapeError(
            f"jacobian must have shape ({rows}, {velocity.size}), got {matrix.shape}"
        )


def _stability(
    config: BaumgarteConfig, active: bool, omega_eff: float, dt_s: float | None
) -> tuple[float | None, str]:
    """CFL-like explicit-step diagnostic; gains are never clipped."""
    if not active:
        return 0.0, "disabled"
    if dt_s is None:
        return None, "unchecked"
    product = dt_s * omega_eff
    if product <= config.cfl_limit:
        return product, "stable"
    return product, "cfl_exceeded"


def _stabilize(
    base: Array, error: Array, rate: Array, alpha: float, beta: float
) -> Array:
    # Baumgarte's convention is d + 2 a e_dot + b^2 e.
    out = Baumgarte(0.5 * alpha, math.sqrt(beta), error, rate).drift(base)
    if not np.isfinite(out).all():
        raise BaumgarteTypeError("stabilized drift overflow", "BAUMGARTE_NONFINITE")
    return out


def apply_baumgarte_stabilization(
    drift: ArrayLike,
    phi: ArrayLike,
    phi_dot: ArrayLike,
    *,
    config: BaumgarteConfig,
    dt_s: float | None = None,
    jacobian: ArrayLike | None = None,
    q_vel: ArrayLike | None = None,
    post_step: tuple[ArrayLike, ArrayLike] | None = None,
) -> BaumgarteResult:
    """Return ``drift + alpha phi_dot + beta phi`` with diagnostics.

    Preconditions: finite real 1-D ``drift``, ``phi`` and ``phi_dot`` of equal
    length; ``dt_s > 0`` when given. ``jacobian``/``q_vel`` are shape-checked.
    ``post_step`` is ``(phi, phi_dot)`` after the step, for its norms only.

    Postconditions: inputs are unchanged, ``drift_stabilized`` is a read-only
    copy, and it equals ``drift`` bit for bit when disabled or both gains are 0.
    """
    if not isinstance(config, BaumgarteConfig):
        raise BaumgarteTypeError("config must be a BaumgarteConfig")
    base = _array(drift, "drift")
    error = _sized(phi, "phi", base.size)
    rate = _sized(phi_dot, "phi_dot", base.size)
    _check_jacobian(jacobian, q_vel, base.size)
    step = None if dt_s is None else _positive(dt_s, "dt_s")
    phi_post, rate_post = post_step if post_step is not None else (None, None)
    alpha, beta, omega_eff = config.gains()
    active = config.enabled and (alpha > 0.0 or beta > 0.0)
    out = _stabilize(base, error, rate, alpha, beta) if active else base
    out.flags.writeable = False
    product, status = _stability(config, active, omega_eff, step)
    if status == "cfl_exceeded":
        logger.warning(
            "Baumgarte CFL limit exceeded: dt*omega=%g > %g", product, config.cfl_limit
        )
    return BaumgarteResult(
        drift_stabilized=out,
        enabled=config.enabled,
        alpha=alpha,
        beta=beta,
        omega_eff=omega_eff,
        cfl_product=product,
        stability_status=status,
        phi_norm_pre=float(np.linalg.norm(error)),
        phi_dot_norm_pre=float(np.linalg.norm(rate)),
        phi_norm_post=_norm(phi_post, "phi_post", base.size),
        phi_dot_norm_post=_norm(rate_post, "phi_dot_post", base.size),
    )


def _matches(claimed: object, expected: object) -> bool:
    if isinstance(expected, float):
        return isinstance(claimed, float) and math.isclose(
            claimed, expected, rel_tol=_REL_TOL
        )
    return type(claimed) is type(expected) and claimed == expected


def verify_baumgarte_result(
    result: BaumgarteResult,
    drift: ArrayLike,
    phi: ArrayLike,
    phi_dot: ArrayLike,
    **inputs: Any,
) -> None:
    """Recompute ``result`` from its inputs and refuse any disagreement.

    ``inputs`` are the keyword arguments of the original apply call.

    Raises:
        BaumgarteRecordError: If a recorded field or the drift differs.
    """
    expected = apply_baumgarte_stabilization(drift, phi, phi_dot, **inputs)
    claimed = result.to_metadata()
    wrong = [
        name
        for name, value in expected.to_metadata().items()
        if not _matches(claimed[name], value)
    ]
    actual, truth = np.asarray(result.drift_stabilized), expected.drift_stabilized
    if actual.shape != truth.shape or not np.allclose(
        actual, truth, rtol=_REL_TOL, atol=0.0
    ):
        wrong.append("drift_stabilized")
    if wrong:
        raise BaumgarteRecordError(f"record disagrees on: {', '.join(wrong)}")
