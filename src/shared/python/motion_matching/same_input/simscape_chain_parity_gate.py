"""Simscape chain parity gate for same-input bundles (#12691).

Simscape Multibody realizes the flexible-shaft chain through MATLAB, so a
Simscape chain bundle is accepted only against a parity receipt produced by
MATLAB R2025b (the fleet's required execution release, #9921). Receipts are
written by the offline Simscape run and evaluated here in pure Python: the
gate never spawns MATLAB, so CI stays offline and deterministic.
"""

from __future__ import annotations

import math
import numbers
import re
from dataclasses import dataclass
from typing import Final, Mapping

import numpy as np

from src.shared.python.contracts import require

SIMSCAPE_ENGINE: Final = "simscape"
REQUIRED_SIMSCAPE_RELEASE: Final = "R2025b"
CORE_CHAIN_PARITY_ENGINES: Final[frozenset[str]] = frozenset(
    {"drake", "pinocchio", "opensim", "myosuite"}
)
CHAIN_PARITY_ENGINES: Final[frozenset[str]] = CORE_CHAIN_PARITY_ENGINES | {
    SIMSCAPE_ENGINE
}
MAX_TIP_DEFLECTION_DIFF_M: Final = np.float64(1.0e-3)
MAX_HEAD_SPEED_DIFF_MPS: Final = np.float64(0.10)
MAX_F1_REL_DIFF: Final = np.float64(5.0e-3)

_SHAFT_MODES: Final[frozenset[str]] = frozenset({"chain", "ballpark_rigid"})
_SHA256_HEX: Final = re.compile(r"[0-9a-f]{64}")


class SimscapeChainBundleRefusedError(ValueError):
    """Raised when a Simscape chain bundle has no verified R2025b parity."""


@dataclass(frozen=True)
class EngineChainParityReceipt:
    """Recorded chain-parity evidence for one engine.

    ``tip_deflection_diff_m`` is in metres, ``head_speed_diff_mps`` in
    metres per second and ``f1_rel_diff`` is dimensionless. Numeric fields
    are validated by :func:`evaluate_chain_bundle_gate` so a receipt can be
    deserialized before it is trusted.
    """

    engine: str
    shaft_mode: str
    matlab_release: str | None
    tip_deflection_diff_m: np.float64
    head_speed_diff_mps: np.float64
    f1_rel_diff: np.float64
    parity_passed: bool
    receipt_sha256: str


@dataclass(frozen=True)
class BundleGateDecision:
    """Outcome of the chain-bundle gate for one engine and shaft mode."""

    engine: str
    shaft_mode: str
    allowed: bool
    reason: str
    verified_release: str | None = None


def _finite_non_negative(value: object, name: str, unit: str) -> np.float64:
    """Require ``value`` to be a finite, non-negative real number in ``unit``."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number in {unit}, got {value!r}")
    number = float(value)
    require(math.isfinite(number), f"{name} must be finite ({unit}), got {number!r}")
    require(number >= 0.0, f"{name} must be non-negative ({unit}), got {number!r}")
    return np.float64(number)


def _require_metric(
    value: object, name: str, unit: str, maximum: np.float64
) -> np.float64:
    """Require ``value`` to stay within the measured ``maximum`` in ``unit``."""
    measured = _finite_non_negative(value, name, unit)
    require(
        measured <= maximum,
        f"{name}={float(measured)!r} {unit} exceeds the chain parity budget "
        f"{float(maximum)!r} {unit}",
    )
    return measured


def _validate_receipt(
    engine: str, shaft_mode: str, receipt: EngineChainParityReceipt
) -> None:
    """Require ``receipt`` to describe ``engine``/``shaft_mode`` and be sane."""
    require(
        receipt.engine == engine,
        f"receipt engine {receipt.engine!r} does not match bundle engine {engine!r}",
    )
    require(
        receipt.shaft_mode == shaft_mode,
        f"receipt shaft mode {receipt.shaft_mode!r} does not match bundle "
        f"shaft mode {shaft_mode!r}",
    )
    require(
        isinstance(receipt.parity_passed, bool),
        f"parity_passed must be a bool, got {receipt.parity_passed!r}",
    )
    require(
        isinstance(receipt.receipt_sha256, str)
        and _SHA256_HEX.fullmatch(receipt.receipt_sha256) is not None,
        "receipt_sha256 must be 64 lowercase hexadecimal characters",
    )
    _require_metric(
        receipt.tip_deflection_diff_m,
        "tip_deflection_diff_m",
        "m",
        MAX_TIP_DEFLECTION_DIFF_M,
    )
    _require_metric(
        receipt.head_speed_diff_mps,
        "head_speed_diff_mps",
        "m/s",
        MAX_HEAD_SPEED_DIFF_MPS,
    )
    _require_metric(
        receipt.f1_rel_diff, "f1_rel_diff", "dimensionless", MAX_F1_REL_DIFF
    )
    if shaft_mode == "chain":
        require(
            receipt.parity_passed,
            f"chain bundle receipt for {engine} reports parity_passed=False",
        )


def _require_core_receipts(
    core_receipts: Mapping[str, EngineChainParityReceipt] | None,
) -> None:
    """Require a passing chain receipt from every core chain engine."""
    for engine in sorted(CORE_CHAIN_PARITY_ENGINES):
        receipt = None if core_receipts is None else core_receipts.get(engine)
        if receipt is None:
            raise ValueError(
                f"simscape chain bundle requires a {engine} core parity receipt"
            )
        _validate_receipt(engine, "chain", receipt)


def evaluate_chain_bundle_gate(
    engine: str,
    shaft_mode: str,
    *,
    receipt: EngineChainParityReceipt | None = None,
    core_receipts: Mapping[str, EngineChainParityReceipt] | None = None,
) -> BundleGateDecision:
    """Decide whether a chain bundle may be written or replayed for ``engine``.

    Preconditions: ``engine`` is a known chain engine, ``shaft_mode`` is
    ``chain`` or ``ballpark_rigid``, and every supplied receipt stays inside
    the measured R6 budgets. Simscape chain bundles additionally need an
    ``R2025b`` receipt and a passing receipt from every core chain engine.
    The decision never mutates ``shaft_mode``: a refused chain bundle stays
    a chain bundle.
    """
    require(
        engine in CHAIN_PARITY_ENGINES,
        f"unknown chain parity engine {engine!r}; expected one of "
        f"{sorted(CHAIN_PARITY_ENGINES)}",
    )
    require(
        shaft_mode in _SHAFT_MODES,
        f"unknown shaft mode {shaft_mode!r}; expected one of {sorted(_SHAFT_MODES)}",
    )
    if shaft_mode != "chain":
        return BundleGateDecision(
            engine=engine,
            shaft_mode=shaft_mode,
            allowed=True,
            reason="ballpark_rigid shaft is outside the chain parity gate",
        )
    if engine == SIMSCAPE_ENGINE and receipt is None:
        raise SimscapeChainBundleRefusedError(
            f"simscape chain bundle requires a verified "
            f"{REQUIRED_SIMSCAPE_RELEASE} parity receipt"
        )
    if receipt is None:
        raise ValueError(f"{engine} chain bundle requires an EngineChainParityReceipt")
    _validate_receipt(engine, shaft_mode, receipt)
    if engine == SIMSCAPE_ENGINE:
        if receipt.matlab_release != REQUIRED_SIMSCAPE_RELEASE:
            raise SimscapeChainBundleRefusedError(
                f"simscape chain bundle requires a verified "
                f"{REQUIRED_SIMSCAPE_RELEASE} parity receipt, got "
                f"{receipt.matlab_release!r}"
            )
        _require_core_receipts(core_receipts)
        return BundleGateDecision(
            engine=engine,
            shaft_mode=shaft_mode,
            allowed=True,
            reason="Simscape chain parity verified against every core engine",
            verified_release=REQUIRED_SIMSCAPE_RELEASE,
        )
    return BundleGateDecision(
        engine=engine,
        shaft_mode=shaft_mode,
        allowed=True,
        reason="R6 chain parity receipt inside tolerance",
    )


def enforce_chain_bundle_gate(
    engine: str,
    shaft_mode: str,
    *,
    receipt: EngineChainParityReceipt | None = None,
    core_receipts: Mapping[str, EngineChainParityReceipt] | None = None,
) -> BundleGateDecision:
    """Refuse a chain bundle unless ``engine`` has a verified parity receipt.

    One-hop facade for callers: it delegates to
    :func:`evaluate_chain_bundle_gate` and never inspects receipt fields
    itself.
    """
    return evaluate_chain_bundle_gate(
        engine, shaft_mode, receipt=receipt, core_receipts=core_receipts
    )
