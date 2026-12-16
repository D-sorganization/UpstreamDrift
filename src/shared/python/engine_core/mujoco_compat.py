"""MuJoCo cross-version compatibility and state-validation helpers.

MuJoCo 3.13 removed ``MjData.qM`` and changed the signature of ``mj_fullM``
from ``mj_fullM(model, dst, data.qM)`` to ``mj_fullM(model, data, dst)``.
This module provides a unified helper that detects the available signature
at runtime while avoiding top-level imports of ``mujoco`` so that AST-based
import guards remain satisfied. It also hosts the strict model/MjData
argument validation shared by the MuJoCo analyzers and MJCF exporter.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np

from src.shared.python.contracts import ensure

__all__ = [
    "actuation_disabled",
    "copy_mjdata_state",
    "full_mass_matrix",
    "require_model_and_data",
    "require_strict_float64_vector",
]


@contextmanager
def actuation_disabled(model: Any, disable_bit: int) -> Iterator[None]:
    """Disable applied actuator torque for the enclosed forwards (SPEC section 4).

    ZTCF/drift set applied torque to zero. ``ctrl=0`` does not achieve that
    for position/velocity servo actuators (``kp>0`` applies torque at
    ``ctrl=0`` whenever ``q != 0``), so callers set ``mjDSBL_ACTUATION`` on
    ``model.opt.disableflags`` and restore the saved flags on exit.

    Preconditions:
        ``model`` is not None and ``disable_bit`` is the caller's
        ``mjtDisableBit.mjDSBL_ACTUATION`` value.

    Postconditions:
        ``model.opt.disableflags`` is restored even if the block raises.
    """
    saved = model.opt.disableflags
    model.opt.disableflags = saved | disable_bit
    try:
        yield
    finally:
        model.opt.disableflags = saved


def copy_mjdata_state(dst: Any, src: Any) -> None:
    """Copy dynamic simulation state slices from src MjData into dst MjData.

    Copies qpos, qvel, qacc, ctrl, act, qfrc_applied, xfrc_applied, and time
    without requiring full MjData cloning.
    """
    dst.time = float(src.time)
    np.copyto(dst.qpos, src.qpos)
    np.copyto(dst.qvel, src.qvel)
    np.copyto(dst.qacc, src.qacc)
    np.copyto(dst.ctrl, src.ctrl)
    np.copyto(dst.act, src.act)
    np.copyto(dst.qfrc_applied, src.qfrc_applied)
    np.copyto(dst.xfrc_applied, src.xfrc_applied)


def full_mass_matrix(
    mj: Any,
    model: Any,
    data: Any,
    dst: np.ndarray | None = None,
) -> np.ndarray:
    """Return the dense joint-space inertia matrix ``M(q)`` across MuJoCo versions.

    Handles MuJoCo < 3.13 (where ``mj_fullM(model, dst, data.qM)`` requires
    ``data.qM``) and MuJoCo >= 3.13 (where ``data.qM`` was removed and the
    signature changed to ``mj_fullM(model, data, dst)``).

    Preconditions:
        - ``model`` must have an ``nv`` attribute with integer value >= 0.
        - If ``dst`` is provided, ``dst.shape`` must equal ``(nv, nv)``.

    Postconditions:
        - Returns a 2-D float array of shape ``(nv, nv)``.

    Args:
        mj: The MuJoCo module or wrapper providing ``mj_fullM``.
        model: The MuJoCo model instance.
        data: The MuJoCo data instance.
        dst: Optional preallocated destination array of shape ``(nv, nv)``.

    Returns:
        The dense ``(nv, nv)`` inertia matrix (populating ``dst`` if provided).

    Raises:
        ValueError: If ``model.nv`` is missing or negative, or if ``dst`` shape
            does not match ``(nv, nv)``, or if the resulting array shape is invalid.
    """
    if not hasattr(model, "nv") or model.nv is None:
        raise ValueError(
            f"model must have 'nv' attribute >= 0, got {getattr(model, 'nv', None)}"
        )
    try:
        nv = int(model.nv)
    except (TypeError, ValueError) as err:
        raise ValueError(
            f"model.nv must be an integer >= 0, got {getattr(model, 'nv', None)}"
        ) from err
    if nv < 0:
        raise ValueError(f"model.nv must be >= 0, got {nv}")

    if dst is None:
        out = np.zeros((nv, nv), dtype=np.float64)
    else:
        if dst.shape != (nv, nv):
            raise ValueError(f"dst must have shape ({nv}, {nv}), got {dst.shape}")
        out = dst

    if hasattr(data, "qM"):
        mj.mj_fullM(model, out, data.qM)
    else:
        mj.mj_fullM(model, data, out)

    if out.shape != (nv, nv):
        raise ValueError(f"Result shape must be ({nv}, {nv}), got {out.shape}")

    return out


def require_model_and_data(model: Any, data: Any | None) -> None:
    """Validate a MuJoCo model and optional caller-supplied ``MjData``.

    Preconditions:
        ``model`` is not None; if ``data`` is provided, ``len(data.qpos)``
        equals ``model.nq``.

    Raises:
        ValueError: If a precondition is violated.
    """
    if model is None:
        raise ValueError("model must be provided")
    if data is not None and len(data.qpos) != model.nq:
        raise ValueError(f"data.qpos must have length {model.nq}, got {len(data.qpos)}")


def require_strict_float64_vector(
    value: Any, name: str = "value", *, length: int | None = None
) -> np.ndarray:
    """Return ``value`` as a finite 1-D float64 vector, rejecting bool/non-finite.

    DbC-16527-01: checks run *before* float64 coercion so ``bool`` /
    ``np.bool_`` never silently promote to 1.0/0.0. Always raises (independent
    of ``DBC_LEVEL``): ``TypeError`` for bool/complex/non-numeric input,
    ``ValueError`` for NaN/inf or shape mismatch.

    Preconditions:
        ``value`` is a numeric sequence; ``length``, when given, is the
        required element count.

    Postconditions:
        Returns a 1-D finite ``float64`` array (shape ``(length,)`` if given).

    Raises:
        TypeError: If ``value`` is None, boolean, complex, or non-numeric.
        ValueError: If ``value`` is not 1-D, has the wrong length, or is
            non-finite.
    """
    if value is None:
        raise TypeError(f"{name} must be provided, got None")
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be numeric, got bool")
    # Object-dtype view first: a mixed (float, bool) sequence would otherwise
    # coerce straight to float64 and the bool would be lost before checking.
    as_object = np.asarray(value, dtype=object)
    if any(isinstance(item, (bool, np.bool_)) for item in as_object.ravel()):
        raise TypeError(f"{name} must be numeric, got bool elements")
    raw = np.asarray(value)
    if raw.dtype == bool:
        raise TypeError(f"{name} must be numeric, got bool elements")
    if raw.dtype.kind == "c":
        raise TypeError(f"{name} must be real, got complex elements")
    if raw.dtype.kind not in "fiu":
        # Reject strings/bytes/objects before coercion: numeric-looking
        # strings would otherwise silently become float64 values.
        raise TypeError(
            f"{name} must be numeric, got elements of type {raw.dtype.kind!r}"
        )
    try:
        out = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be numeric: {exc}") from exc
    if out.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {out.shape}")
    if length is not None and out.shape != (length,):
        raise ValueError(f"{name} must have length {length}, got shape {out.shape}")
    if not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{name} must be finite (no NaN or +/-inf)")
    ensure(
        out.dtype == np.float64 and bool(np.all(np.isfinite(out))),
        f"{name} postcondition: finite float64 vector",
        out,
    )
    return out
