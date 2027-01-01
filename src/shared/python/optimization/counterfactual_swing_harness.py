"""Paired counterfactual swing-intervention harness (#15808 WP-3).

A counterfactual claim ("adding torque ``u_int`` changes the swing by X") is
only meaningful when the control and counterfactual rollouts differ in exactly
one thing: the intervention torque channel. This harness enforces that:

* both arms receive the same initial state ``(q0, qd0)``, seed, feedforward
  torque and common-random-number (CRN) process-noise draws, all passed as
  read-only arrays;
* the control arm receives a zero intervention channel;
* after each rollout, the returned torque decomposition is checked so that the
  feedforward channel is the shared one and the intervention channel is exactly
  what was requested (no leakage into the control arm);
* each rollout is re-admitted through every WP-1 gate via
  :func:`evaluate_canonical_baseline_admission`; the pair is admitted only
  when both arms are.

The rollout itself (MuJoCo or any other plant) is supplied by the caller as a
:data:`RolloutFn`, keeping this module engine-agnostic.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.shared.python.optimization._finite_array import finite_real_array
from src.shared.python.optimization.canonical_baseline_admission import (
    BaselineAdmissionInput,
    BaselineAdmissionThresholds,
    CanonicalBaselineAdmissionResult,
    evaluate_canonical_baseline_admission,
)

SCHEMA_VERSION = 2
CHANNEL_ATOL_NM = 1e-12


def _frozen(value: ArrayLike, name: str, ndim: int) -> NDArray[np.float64]:
    """Return a finite, read-only float64 copy of ``value`` with ``ndim`` dims."""
    arr = finite_real_array(value, name).copy()
    if arr.ndim != ndim or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty {ndim}D array, got {arr.shape}")
    arr.setflags(write=False)
    return arr


def _sha256(*arrays: NDArray[np.float64]) -> str:
    """Digest arrays as little-endian ``<f8`` bytes prefixed by their shapes."""
    h = hashlib.sha256()
    for arr in arrays:
        h.update(repr(arr.shape).encode())
        h.update(np.ascontiguousarray(arr, dtype="<f8").tobytes())
    return h.hexdigest()


def _rms(values: NDArray[np.float64]) -> float:
    """Root-mean-square over all entries."""
    return float(np.sqrt(np.mean(values * values)))


@dataclass(frozen=True)
class RolloutRequest:
    """Read-only inputs handed to one arm of a paired rollout."""

    q0: NDArray[np.float64]
    qd0: NDArray[np.float64]
    seed: int
    crn_noise_nm: NDArray[np.float64]
    feedforward_nm: NDArray[np.float64]
    intervention_nm: NDArray[np.float64]

    def __post_init__(self) -> None:
        """Freeze every array and require matching ``(N, J)`` torque shapes."""
        for name in ("q0", "qd0"):
            object.__setattr__(self, name, _frozen(getattr(self, name), name, 1))
        for name in ("crn_noise_nm", "feedforward_nm", "intervention_nm"):
            object.__setattr__(self, name, _frozen(getattr(self, name), name, 2))
        shapes = {self.crn_noise_nm.shape, self.intervention_nm.shape}
        if shapes != {self.feedforward_nm.shape}:
            raise ValueError("crn/feedforward/intervention shapes must match (N, J)")


RolloutFn = Callable[[RolloutRequest], BaselineAdmissionInput]


@dataclass(frozen=True)
class CounterfactualPairSpec:
    """Shared initial state, seed and torques for a control/counterfactual pair.

    Preconditions: ``seed`` is a non-bool ``int >= 0``; ``noise_std_nm`` is a
    finite float ``>= 0``; ``q0``/``qd0`` are finite 1D; ``feedforward_nm`` and
    ``intervention_nm`` are finite real ``(N, J)`` arrays (no bools) and the
    intervention is non-zero somewhere.
    """

    q0: ArrayLike
    qd0: ArrayLike
    seed: int
    feedforward_nm: ArrayLike
    intervention_nm: ArrayLike
    noise_std_nm: float = 0.0

    def __post_init__(self) -> None:
        """Validate and freeze the spec (fail closed before any rollout)."""
        if isinstance(self.seed, bool | np.bool_) or not isinstance(self.seed, int):
            raise TypeError("seed must be a non-bool int")
        if self.seed < 0:
            raise ValueError("seed must be >= 0")
        std = self.noise_std_nm
        if isinstance(std, bool | np.bool_) or not (math.isfinite(std) and std >= 0):
            raise ValueError("noise_std_nm must be a finite non-bool float >= 0")
        if np.asarray(self.intervention_nm).dtype == np.bool_:
            raise TypeError("intervention_nm must not be boolean")
        req = self.request(intervention=True)
        if not np.any(req.intervention_nm):
            raise ValueError("intervention_nm must be non-zero for a counterfactual")

    def crn_noise_nm(self) -> NDArray[np.float64]:
        """Deterministic CRN process-noise draws shared by both arms."""
        shape = np.shape(self.feedforward_nm)
        rng = np.random.default_rng(self.seed)
        return rng.normal(0.0, float(self.noise_std_nm), size=shape)

    def request(self, *, intervention: bool) -> RolloutRequest:
        """Build the counterfactual (``True``) or zero-intervention control arm."""
        iv = np.asarray(self.intervention_nm)
        return RolloutRequest(
            q0=np.asarray(self.q0),
            qd0=np.asarray(self.qd0),
            seed=self.seed,
            crn_noise_nm=self.crn_noise_nm(),
            feedforward_nm=np.asarray(self.feedforward_nm),
            intervention_nm=iv if intervention else np.zeros(iv.shape),
        )


@dataclass(frozen=True)
class CounterfactualPairReceiptV2:
    """Tamper-evident receipt for one paired control/counterfactual rollout."""

    seed: int
    initial_state_sha256: str
    crn_sha256: str
    control_admitted: bool
    control_blockers: tuple[str, ...]
    counterfactual_admitted: bool
    counterfactual_blockers: tuple[str, ...]
    intervention_rms_nm: float
    realized_delta_rms_nm: float
    receipt_sha256: str = ""
    schema_version: int = SCHEMA_VERSION

    @property
    def paired_admitted(self) -> bool:
        """``True`` only when both arms pass every WP-1 admission gate."""
        return self.control_admitted and self.counterfactual_admitted

    def _payload(self) -> dict[str, Any]:
        """Return all fields except the receipt digest."""
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        d.pop("receipt_sha256")
        d["control_blockers"] = list(self.control_blockers)
        d["counterfactual_blockers"] = list(self.counterfactual_blockers)
        return d

    def sealed(self) -> CounterfactualPairReceiptV2:
        """Return a copy whose ``receipt_sha256`` seals the sorted-JSON payload."""
        blob = json.dumps(self._payload(), sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(blob.encode()).hexdigest()
        return CounterfactualPairReceiptV2(
            **{**self._payload(), "receipt_sha256": digest}
        )  # type: ignore[arg-type]

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable receipt including ``paired_admitted``."""
        payload = self._payload()
        return {
            **payload,
            "receipt_sha256": self.receipt_sha256,
            "paired_admitted": self.paired_admitted,
        }


def _run_arm(
    req: RolloutRequest,
    rollout: RolloutFn,
    thresholds: BaselineAdmissionThresholds | None,
) -> tuple[CanonicalBaselineAdmissionResult, NDArray[np.float64]]:
    """Run one arm, verify channel isolation, and re-admit through WP-1."""
    inp = rollout(req)
    tq = inp.torque_decomposition
    for name, want in (
        ("feedforward", req.feedforward_nm),
        ("intervention", req.intervention_nm),
    ):
        got = getattr(tq, name)
        if got.shape != want.shape or not np.allclose(
            got, want, rtol=0.0, atol=CHANNEL_ATOL_NM
        ):
            raise ValueError(f"rollout {name} channel differs from the requested one")
    res = evaluate_canonical_baseline_admission(inp, thresholds=thresholds)
    return res, tq.realized


def run_counterfactual_pair(
    spec: CounterfactualPairSpec,
    rollout: RolloutFn,
    *,
    thresholds: BaselineAdmissionThresholds | None = None,
) -> CounterfactualPairReceiptV2:
    """Run the control and counterfactual arms and return a sealed receipt.

    Postconditions: both arms saw identical ``(q0, qd0)``, seed, feedforward
    and CRN draws; the control intervention channel is exactly zero; both arms
    were re-evaluated against every WP-1 gate; ``receipt_sha256`` seals the
    returned fields. Raises ``ValueError`` if a rollout alters the feedforward
    channel or leaks torque into (or out of) the intervention channel.
    """
    ctrl_req = spec.request(intervention=False)
    cf_req = spec.request(intervention=True)
    ctrl, ctrl_tau = _run_arm(ctrl_req, rollout, thresholds)
    cf, cf_tau = _run_arm(cf_req, rollout, thresholds)
    if ctrl_tau.shape != cf_tau.shape:
        raise ValueError("control and counterfactual realized torque shapes differ")
    return CounterfactualPairReceiptV2(
        seed=spec.seed,
        initial_state_sha256=_sha256(ctrl_req.q0, ctrl_req.qd0),
        crn_sha256=_sha256(ctrl_req.crn_noise_nm),
        control_admitted=ctrl.admitted,
        control_blockers=ctrl.blockers,
        counterfactual_admitted=cf.admitted,
        counterfactual_blockers=cf.blockers,
        intervention_rms_nm=_rms(cf_req.intervention_nm),
        realized_delta_rms_nm=_rms(cf_tau - ctrl_tau),
    ).sealed()
