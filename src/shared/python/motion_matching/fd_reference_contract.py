"""Forward-dynamics reference contract for smoothed motion (#18315, #18311 WP6).

Defines what a forward-dynamics match tracks of a smoothed swing reference
(panel ``th_8e03cbbe6cb5``): spline ``q`` and ``qdot``, COM and clubhead,
each weighted by the inverse of its per-frame fit covariance (``W = Sigma^-1``).
Tolerance defaults to the fit uncertainty, one standard deviation
``sqrt(diag(Sigma))``, and may be loosened but never tightened below it, so the
match does not chase noise. Differentiated accelerations and the ground
reaction are never targets; ground reaction is an output of forward dynamics
only. A reference labelled ``GRF_UNVERIFIED`` (#18313) is refused. Inputs are
inspected before coercion, copied, exposed read-only and sealed with a SHA-256
receipt. Synthetic inputs only.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

Array: TypeAlias = NDArray[np.float64]

SCHEMA_VERSION: str = "fd-reference-contract/1"
TRACKED_CHANNELS: tuple[str, ...] = ("spline_q", "spline_qdot", "com", "clubhead")
OUTPUT_ONLY_QUANTITIES: tuple[str, ...] = ("ground_reaction_force",)
GROUND_REACTION_UNVERIFIED_LABEL: str = "GRF_UNVERIFIED"
REASON_DIFFERENTIATED_ACCELERATION = "DIFFERENTIATED_ACCELERATION_NOT_TRACKED"
REASON_GROUND_REACTION_OUTPUT_ONLY = "GROUND_REACTION_IS_OUTPUT_ONLY"
REASON_GRF_UNVERIFIED = "GRF_UNVERIFIED"
REASON_TOLERANCE_TOO_TIGHT = "TOLERANCE_BELOW_FIT_UNCERTAINTY"
REASON_UNKNOWN_CHANNEL = "UNKNOWN_TRACKED_CHANNEL"
REASON_NO_TRACKED_CHANNELS = "NO_TRACKED_CHANNELS"
REASON_MALFORMED_REFERENCE = "MALFORMED_REFERENCE"

_ACCELERATION_TOKENS = frozenset(
    {"qdd", "qddot", "ddq", "acc", "accel", "acceleration", "accelerations"}
)
_GROUND_REACTION_NAMES = frozenset(
    {
        "grf",
        "ground_reaction",
        "ground_reaction_force",
        "ground_reaction_forces",
        "ground_reaction_wrench",
        "ground_force",
        "contact_force",
        "contact_wrench",
        "external_force",
    }
)


class FdReferenceContractError(ValueError):
    """A forward-dynamics reference contract failed or was misused."""

    reason: str = "FD_REFERENCE_CONTRACT_ERROR"

    def __init__(self, message: str = "", *, reason: str | None = None) -> None:
        super().__init__(message)
        if reason is not None:
            self.reason = reason


class ReferenceHygieneError(FdReferenceContractError):
    """The smoothed reference is malformed (dtype, shape, finiteness, SPD)."""

    reason = REASON_MALFORMED_REFERENCE


class ForbiddenTrackingChannelError(FdReferenceContractError):
    """A caller asked to track a quantity the contract never tracks."""

    def __init__(self, channel: str, reason: str) -> None:
        super().__init__(f"channel {channel!r} is not a tracking target: {reason}")
        self.channel = channel
        self.reason = reason


class ToleranceBelowFitUncertaintyError(FdReferenceContractError):
    """A tolerance is tighter than the fit uncertainty it must not undercut."""

    reason = REASON_TOLERANCE_TOO_TIGHT


class UnverifiedGroundReactionError(FdReferenceContractError):
    """The reference is labelled GRF_UNVERIFIED and is refused."""

    reason = REASON_GRF_UNVERIFIED


def _forbidden_reason(name: str) -> str | None:
    """Contract reason code when ``name`` is never a tracking target."""
    key = name.strip().lower()
    tokens = set(key.split("_"))
    if key in _GROUND_REACTION_NAMES or key.startswith("ground_reaction"):
        return REASON_GROUND_REACTION_OUTPUT_ONLY
    if "grf" in tokens:
        return REASON_GROUND_REACTION_OUTPUT_ONLY
    if tokens & _ACCELERATION_TOKENS:
        return REASON_DIFFERENTIATED_ACCELERATION
    return None


def _readonly(values: Array) -> Array:
    out = np.array(values, dtype=np.float64, copy=True)
    out.setflags(write=False)
    return out


def _as_real_array(raw: object, name: str, ndim: int) -> Array:
    """Inspect ``raw`` before coercion and return a finite float64 copy."""
    try:
        probe = np.asarray(raw)
    except ValueError as exc:
        raise ReferenceHygieneError(f"{name} is not rectangular") from exc
    if probe.dtype.kind not in "iuf":
        raise ReferenceHygieneError(f"{name} must be real-valued, got {probe.dtype}")
    if probe.ndim != ndim:
        raise ReferenceHygieneError(f"{name} must be {ndim}-D, got {probe.ndim}-D")
    values = np.array(probe, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(values)):
        raise ReferenceHygieneError(f"{name} contains NaN or infinity")
    return values


def _clean_labels(labels: object) -> tuple[str, ...]:
    if isinstance(labels, str | bytes) or not isinstance(labels, Iterable):
        raise ReferenceHygieneError("labels must be a sequence of strings")
    raw_items: tuple[object, ...] = tuple(labels)
    if not all(isinstance(item, str) for item in raw_items):
        raise ReferenceHygieneError("labels must contain only strings")
    items = tuple(str(item) for item in raw_items)
    if GROUND_REACTION_UNVERIFIED_LABEL in items:
        raise UnverifiedGroundReactionError(
            "reference is labelled GRF_UNVERIFIED and is refused as a "
            "forward-dynamics tracking reference"
        )
    return items


def _check_target_name(name: str) -> None:
    """Refuse unknown, acceleration and ground-reaction target names."""
    if name in TRACKED_CHANNELS:
        return
    reason = _forbidden_reason(name)
    if reason is not None:
        raise ForbiddenTrackingChannelError(name, reason)
    raise ReferenceHygieneError(f"unknown channel {name!r}")


def _resolve_channels(requested: Sequence[str] | None) -> tuple[str, ...]:
    if requested is None:
        return TRACKED_CHANNELS
    if isinstance(requested, str | bytes) or not isinstance(requested, Sequence):
        raise ReferenceHygieneError("requested_channels must be a sequence of names")
    asked: set[str] = set()
    for raw_name in requested:
        if not isinstance(raw_name, str):
            raise ReferenceHygieneError("requested channel names must be strings")
        name = raw_name.strip()
        if name not in TRACKED_CHANNELS:
            reason = _forbidden_reason(name)
            if reason is not None:
                raise ForbiddenTrackingChannelError(name, reason)
            raise FdReferenceContractError(
                f"unknown tracking channel {name!r}", reason=REASON_UNKNOWN_CHANNEL
            )
        asked.add(name)
    resolved = tuple(name for name in TRACKED_CHANNELS if name in asked)
    if not resolved:
        raise FdReferenceContractError(
            "at least one channel must be tracked", reason=REASON_NO_TRACKED_CHANNELS
        )
    return resolved


def _clean_covariance(raw: object, name: str, n_frames: int, dim: int) -> Array:
    """Per-frame symmetric positive-definite fit covariance of one channel."""
    cov = _as_real_array(raw, f"fit_covariance[{name!r}]", 3)
    if cov.shape != (n_frames, dim, dim):
        raise ReferenceHygieneError(f"fit_covariance[{name!r}] has shape {cov.shape}")
    if not np.allclose(cov, np.swapaxes(cov, 1, 2), rtol=1e-9, atol=1e-12):
        raise ReferenceHygieneError(f"fit_covariance[{name!r}] must be symmetric")
    for frame in range(n_frames):
        try:
            np.linalg.cholesky(cov[frame])
        except np.linalg.LinAlgError as exc:
            raise ReferenceHygieneError(
                f"fit_covariance[{name!r}] not positive definite at frame {frame}"
            ) from exc
    return cov


def _clean_tolerance(raw: object, name: str, n_frames: int, dim: int) -> Array:
    """Broadcast a requested tolerance to ``(n_frames, dim)``."""
    try:
        probe = np.asarray(raw)
    except ValueError as exc:
        raise ReferenceHygieneError(f"tolerance for {name!r}: bad array") from exc
    if probe.dtype.kind not in "iuf":
        raise ReferenceHygieneError(f"tolerance for {name!r} must be real-valued")
    if probe.ndim == 0:
        seed = np.array(float(probe), dtype=np.float64)
    elif probe.shape in ((dim,), (n_frames, dim)):
        seed = np.array(probe, dtype=np.float64)
    else:
        raise ReferenceHygieneError(f"tolerance for {name!r} has shape {probe.shape}")
    tol = np.array(np.broadcast_to(seed, (n_frames, dim)), dtype=np.float64)
    if not np.all(np.isfinite(tol)) or np.any(tol < 0.0):
        raise ReferenceHygieneError(f"tolerance for {name!r} must be finite >= 0")
    return tol


@dataclass(frozen=True, slots=True)
class SmoothedMotionReference:
    """Smoothed swing reference offered to forward-dynamics matching.

    ``fit_covariance`` maps each tracked channel to its per-frame fit
    covariance ``(N, d, d)`` (``d = nq`` for the spline channels, ``3`` for COM
    and clubhead). ``labels`` travel from the ground-reaction plausibility gate
    (#18313); ``GRF_UNVERIFIED`` refuses the reference.
    """

    time_s: Array
    spline_q: Array
    spline_qdot: Array
    com: Array
    clubhead: Array
    fit_covariance: Mapping[str, Array]
    labels: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class FdTrackingChannel:
    """One tracked channel: target, inverse-covariance weight and tolerance.

    ``weight[f] = inv(covariance[f])``, ``uncertainty[f]`` is the fit standard
    deviation and ``tolerance[f] >= uncertainty[f]``; arrays are read-only.
    """

    name: str
    target: Array
    weight: Array
    uncertainty: Array
    tolerance: Array


def _receipt_sha256(
    time_s: Array,
    channels: Sequence[FdTrackingChannel],
    outputs: tuple[str, ...],
    labels: tuple[str, ...],
) -> str:
    """SHA-256 over metadata JSON followed by every channel's raw float64 bytes."""
    meta = {
        "schema_version": SCHEMA_VERSION,
        "frames": int(time_s.shape[0]),
        "channels": [c.name for c in channels],
        "outputs": list(outputs),
        "labels": list(labels),
    }
    digest = hashlib.sha256(
        json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    for arr in (time_s,) + tuple(
        a for c in channels for a in (c.target, c.weight, c.uncertainty, c.tolerance)
    ):
        digest.update(np.ascontiguousarray(arr, dtype="<f8").tobytes())
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class FdReferenceContract:
    """What a forward-dynamics match tracks, weighted and receipted."""

    schema_version: str
    time_s: Array
    channels: tuple[FdTrackingChannel, ...]
    outputs: tuple[str, ...]
    labels: tuple[str, ...]
    receipt_sha256: str

    def channel(self, name: str) -> FdTrackingChannel:
        """The tracked channel ``name`` (``KeyError`` when not tracked)."""
        for channel in self.channels:
            if channel.name == name:
                return channel
        raise KeyError(name)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable contract summary and receipt."""
        return {
            "schema_version": self.schema_version,
            "frames": int(self.time_s.shape[0]),
            "tracked_channels": [channel.name for channel in self.channels],
            "output_only": list(self.outputs),
            "labels": list(self.labels),
            "receipt_sha256": self.receipt_sha256,
        }


def _build_channel(
    name: str, target: Array, cov: Array, sigma: Array, tolerance: Array
) -> FdTrackingChannel:
    inverse = np.linalg.inv(cov)
    weight: Array = np.asarray(
        0.5 * (inverse + np.swapaxes(inverse, 1, 2)), dtype=np.float64
    )
    return FdTrackingChannel(
        name,
        _readonly(target),
        _readonly(weight),
        _readonly(sigma),
        _readonly(tolerance),
    )


def build_fd_reference_contract(
    reference: SmoothedMotionReference,
    *,
    requested_channels: Sequence[str] | None = None,
    tolerances: Mapping[str, float | Sequence[float] | NDArray[np.float64]]
    | None = None,
) -> FdReferenceContract:
    """Validate a smoothed reference and return its tracking contract.

    ``requested_channels`` is a subset of :data:`TRACKED_CHANNELS` (default:
    all four, canonical order). ``tolerances`` are optional per-channel
    absolute tolerances (scalar, ``(d,)`` or ``(N, d)`` in channel units); each
    must be at least the fit uncertainty at the same frame and component, and
    the default tolerance is exactly that uncertainty.

    Raises:
        TypeError: ``reference`` has the wrong type.
        UnverifiedGroundReactionError: reference labelled ``GRF_UNVERIFIED``.
        ForbiddenTrackingChannelError: acceleration or ground reaction offered
            as a target or in ``fit_covariance`` / ``tolerances``.
        ToleranceBelowFitUncertaintyError: tolerance tighter than uncertainty.
        FdReferenceContractError: unknown or empty channel request.
        ReferenceHygieneError: malformed labels, series, shapes or covariance.
    """
    if not isinstance(reference, SmoothedMotionReference):
        raise TypeError("reference must be a SmoothedMotionReference")
    labels = _clean_labels(reference.labels)
    names = _resolve_channels(requested_channels)

    time_s = _as_real_array(reference.time_s, "time_s", 1)
    if time_s.shape[0] < 2 or not np.all(np.diff(time_s) > 0.0):
        raise ReferenceHygieneError("time_s must hold >= 2 strictly increasing samples")
    n_frames = int(time_s.shape[0])

    spline_q = _as_real_array(reference.spline_q, "spline_q", 2)
    if spline_q.shape[0] != n_frames or spline_q.shape[1] < 1:
        raise ReferenceHygieneError(f"spline_q has shape {spline_q.shape}")
    nq = int(spline_q.shape[1])
    widths = {"spline_q": nq, "spline_qdot": nq, "com": 3, "clubhead": 3}
    arrays = {"spline_q": spline_q}
    for name in ("spline_qdot", "com", "clubhead"):
        arrays[name] = _as_real_array(getattr(reference, name), name, 2)
    for name, values in arrays.items():
        if values.shape != (n_frames, widths[name]):
            raise ReferenceHygieneError(f"{name} has shape {values.shape}")

    covariance = reference.fit_covariance
    if not isinstance(covariance, Mapping):
        raise ReferenceHygieneError("fit_covariance must be a mapping")
    for key in covariance:
        if not isinstance(key, str):
            raise ReferenceHygieneError("fit_covariance keys must be strings")
        _check_target_name(key)
    if tolerances is not None and not isinstance(tolerances, Mapping):
        raise ReferenceHygieneError("tolerances must be a mapping")
    overrides = dict(tolerances) if tolerances is not None else {}
    for key in overrides:
        _check_target_name(key)

    channels: list[FdTrackingChannel] = []
    for name in names:
        if name not in covariance:
            raise ReferenceHygieneError(f"fit_covariance misses channel {name!r}")
        dim = widths[name]
        cov = _clean_covariance(covariance[name], name, n_frames, dim)
        sigma: Array = np.asarray(
            np.sqrt(np.diagonal(cov, axis1=1, axis2=2)), dtype=np.float64
        )
        if name in overrides:
            tol = _clean_tolerance(overrides[name], name, n_frames, dim)
            below = np.argwhere(tol < sigma)
            if below.size:
                frame, comp = int(below[0, 0]), int(below[0, 1])
                raise ToleranceBelowFitUncertaintyError(
                    f"{name}: tolerance {tol[frame, comp]!r} is tighter than the "
                    f"fit uncertainty {sigma[frame, comp]!r} at frame {frame}"
                )
        else:
            tol = sigma.copy()
        channels.append(_build_channel(name, arrays[name], cov, sigma, tol))

    return FdReferenceContract(
        schema_version=SCHEMA_VERSION,
        time_s=_readonly(time_s),
        channels=tuple(channels),
        outputs=OUTPUT_ONLY_QUANTITIES,
        labels=labels,
        receipt_sha256=_receipt_sha256(
            time_s, channels, OUTPUT_ONLY_QUANTITIES, labels
        ),
    )
