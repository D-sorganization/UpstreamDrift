"""Five-engine norm-scaled flexible-shaft same-input parity (#12691).

Pure, ``python -O``-safe R11 verifier: sanitizes chain-shaft configs with an
iterative cycle/depth guard and SI-domain bounds, then scores each engine's
grip, tip-deflection, head-speed and clamped-mode-1 observables against the
MuJoCo chain trace with relative errors at the existing chain tolerance
(``CHAIN_RTOL`` of ``tests/cross_engine/test_flex_shaft_parity.py``); bare
absolute tolerances are forbidden.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

FIVE_PARITY_ENGINES = frozenset(
    {"drake", "pinocchio", "opensim", "myosuite", "simscape"}
)
VERIFIED_ENGINES = tuple(sorted(FIVE_PARITY_ENGINES))
REQUIRED_SHAFT_MODE = "chain"
SIMSCAPE_RELEASE = "R2025b"
MAX_CONFIG_DEPTH = 16
EPS_MACH = 2.220446049250313e-16  # IEEE-754 float64 machine epsilon
#: Existing engine-to-engine chain tolerance (#12691: do not loosen it).
CHAIN_RTOL = 1.0e-8
_GRIP_FACTOR = 16.0  # grip gate is 16*eps_mach*kappa, capped at CHAIN_RTOL
_REAL_TYPES = (int, float, np.integer, np.floating)
_REAL_KINDS = ("f", "i", "u")
_DOMAINS = {
    "ei_nm2": (0.5, 5.0e3, True, "N*m^2"),
    "stiffness_scale": (1.0e-2, 1.0e6, False, "dimensionless"),
    "damping_nms_per_rad": (0.0, 50.0, False, "N*m*s/rad"),
    "zeta": (0.0, 1.0, False, "dimensionless"),
    "kappa_eq": (1.0, 1.0e8, False, "dimensionless kappa_2(K~)"),
}


def _real(key: str, value: Any) -> float:
    """Finite float64; TypeError on bool/non-real, ValueError on NaN/Inf."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{key} must be a real number, got bool ({value!r})")
    if not isinstance(value, _REAL_TYPES):
        raise TypeError(f"{key} must be a real number, got {type(value).__name__}")
    try:
        val = float(value)
    except OverflowError as exc:
        raise ValueError(f"{key} overflows IEEE-754 float64 ({value!r})") from exc
    if not math.isfinite(val):
        raise ValueError(f"{key} must be finite (no NaN/Inf), got {val!r}")
    return val


def _real_array(name: str, value: Any) -> NDArray[np.float64]:
    """Real float64 array; TypeError on bool/complex/str/object/datetime input.

    Mirrors :func:`_real` for arrays: a dtype that is not real-valued is refused
    before coercion instead of silently losing information (NumPy drops the
    imaginary part of a complex trajectory with only a ``ComplexWarning``).
    """
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"{name} must hold real SI numbers, got {type(value).__name__}"
        ) from exc
    if raw.dtype.kind not in _REAL_KINDS:
        raise TypeError(
            f"{name} must hold real SI numbers, got dtype {raw.dtype} "
            f"(kind {raw.dtype.kind!r})"
        )
    return raw.astype(np.float64)


def _domain(key: str, value: Any) -> float:
    low, high, excl, unit = _DOMAINS[key]
    val = _real(key, value)
    below = val <= low if excl else val < low
    if below or val > high:
        edge = f"({low:g}, {high:g}]" if excl else f"[{low:g}, {high:g}]"
        raise ValueError(f"{key}={val:g} outside physical range {edge} {unit}")
    return val


def _reject_cycles_and_depth(config: Mapping[str, Any]) -> None:
    """Iterative walk; a cycle is a reference back to an ancestor container."""
    deepest: dict[int, int] = {}
    stack: list[tuple[Any, frozenset[int]]] = [(config, frozenset({id(config)}))]
    while stack:
        node, ancestors = stack.pop()
        depth = len(ancestors)
        for value in node.values() if isinstance(node, Mapping) else node:
            if not isinstance(value, (Mapping, list, tuple)):
                continue
            if id(value) in ancestors:
                raise ValueError(f"cyclic shaft config reference at depth {depth}")
            if depth > MAX_CONFIG_DEPTH:
                raise ValueError(f"shaft config nested too deep (> {MAX_CONFIG_DEPTH})")
            if deepest.get(id(value), 0) < depth:
                deepest[id(value)] = depth
                stack.append((value, ancestors | {id(value)}))


def validate_shaft_config_mapping(config: Mapping[str, Any]) -> dict[str, Any]:
    """DbC sanitizer for a chain-shaft config; pure, iterative, recursion-safe.

    Post: fresh dict of validated scalars, caller mapping never mutated.
    TypeError on a non-mapping root or bool/non-real scalars; ValueError on
    missing keys, NaN/Inf/overflow, SI-domain breaches, cyclic references or
    nesting deeper than MAX_CONFIG_DEPTH (never RecursionError).
    """
    if not isinstance(config, Mapping):
        raise TypeError(f"shaft config root must be a Mapping, got {type(config)}")
    sentinel = object()
    mode = config.get("shaft_mode", sentinel)
    if mode is sentinel:
        raise ValueError("missing config key 'shaft_mode'")
    if mode != REQUIRED_SHAFT_MODE:
        raise ValueError(f"shaft_mode must be 'chain', got {mode!r}")
    frame = config.get("coordinate_frame", "z_up_rh")
    if frame != "z_up_rh":
        raise ValueError(f"coordinate_frame must be 'z_up_rh', got {frame!r}")
    out: dict[str, Any] = {"shaft_mode": mode, "coordinate_frame": frame}
    for key, domain in _DOMAINS.items():
        value = config.get(key, sentinel)
        if value is sentinel:
            raise ValueError(f"missing config key {key!r} ({domain[3]})")
        out[key] = _domain(key, value)
    if out["ei_nm2"] * out["stiffness_scale"] > 1.0e300:
        raise ValueError("ei_nm2 * stiffness_scale overflows (<= 1.0e300) N*m^2")
    _reject_cycles_and_depth(config)
    return out


def _gates(kappa: float) -> dict[str, float]:
    return {
        "rel_grip_err": min(_GRIP_FACTOR * EPS_MACH * kappa, CHAIN_RTOL),
        "rel_tip_deflection_err": CHAIN_RTOL,
        "rel_head_speed_err": CHAIN_RTOL,
        "rel_f1_err": CHAIN_RTOL,
    }


@dataclass(frozen=True)
class EngineShaftTrace:
    """One engine's chain-shaft observables over the shared prescribed grip.

    Post: the three trajectories are float64.  TypeError on a non-real array
    dtype (bool/complex/str/object); ValueError on a non-chain mode, a shape
    mismatch or a non-finite value.
    """

    engine: str
    shaft_mode: str
    grip_pos_m: NDArray[np.float64]
    tip_deflection_m: NDArray[np.float64]
    head_speed_mps: NDArray[np.float64]
    f1_hz: np.float64
    matlab_release: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.engine, str) or not self.engine:
            raise TypeError("engine must be a non-empty str")
        if self.shaft_mode != REQUIRED_SHAFT_MODE:
            raise ValueError(f"shaft_mode must be 'chain', got {self.shaft_mode!r}")
        grip = _real_array("grip_pos_m", self.grip_pos_m)
        defl = _real_array("tip_deflection_m", self.tip_deflection_m)
        speed = _real_array("head_speed_mps", self.head_speed_mps)
        if grip.ndim != 2 or grip.shape[1:] != (3,) or grip.shape[0] == 0:
            raise ValueError("grip_pos_m must be a non-empty (N, 3) m trajectory")
        if defl.shape != (grip.shape[0],) or speed.shape != defl.shape:
            raise ValueError("tip/deflection and head/speed must be (N,) matching grip")
        names = ("grip_pos_m", "tip_deflection_m", "head_speed_mps")
        for name, arr in zip(names, (grip, defl, speed), strict=True):
            if not np.isfinite(arr).all():
                raise ValueError(f"{name} must contain only finite SI values")
        f1 = _real("f1_hz", self.f1_hz)
        if f1 <= 0.0:
            raise ValueError("f1_hz must be a positive clamped-mode-1 frequency in Hz")
        object.__setattr__(self, "grip_pos_m", grip)
        object.__setattr__(self, "tip_deflection_m", defl)
        object.__setattr__(self, "head_speed_mps", speed)
        object.__setattr__(self, "f1_hz", np.float64(f1))


@dataclass(frozen=True)
class EngineParityMetrics:
    """Dimensionless relative errors of one engine against the MuJoCo chain."""

    rel_grip_err: np.float64
    rel_tip_deflection_err: np.float64
    rel_head_speed_err: np.float64
    rel_f1_err: np.float64

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            val = _real(name, getattr(self, name))
            if val < 0.0:
                raise ValueError(f"{name} must be a non-negative dimensionless ratio")
            object.__setattr__(self, name, np.float64(val))


@dataclass(frozen=True)
class FiveEngineParityReport:
    """Immutable five-engine verdict; the postcondition recomputes itself."""

    metrics: Mapping[str, EngineParityMetrics]
    kappa: np.float64
    passed: bool
    verified_engines: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.metrics, Mapping):
            raise TypeError("metrics must be a mapping keyed by engine")
        if tuple(sorted(self.metrics)) != VERIFIED_ENGINES:
            raise ValueError(f"metrics must carry exactly {VERIFIED_ENGINES}")
        if tuple(self.verified_engines) != VERIFIED_ENGINES:
            raise ValueError(f"verified_engines must equal {VERIFIED_ENGINES}")
        if not isinstance(self.passed, bool):
            raise TypeError("passed must be a bool")
        kappa = _domain("kappa_eq", self.kappa)
        if not all(isinstance(m, EngineParityMetrics) for m in self.metrics.values()):
            raise TypeError("metrics values must be EngineParityMetrics")
        bad = [
            f"{eng}:{name} {float(getattr(m, name)):.3e}>{bound:.3e}"
            for eng, m in sorted(self.metrics.items())
            for name, bound in _gates(kappa).items()
            if float(getattr(m, name)) > bound
        ]
        if self.passed != (not bad):
            raise ValueError("forged: passed != recomputation " + "; ".join(bad))
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))
        object.__setattr__(self, "kappa", np.float64(kappa))

    @property
    def condition_factor(self) -> np.float64:
        """Condition amplification Phi(kappa) = 1 + 0.05*log10(max(1, kappa))."""
        return np.float64(1.0 + 0.05 * math.log10(max(1.0, float(self.kappa))))


def evaluate_five_engine_parity(
    reference: EngineShaftTrace,
    engines: Mapping[str, EngineShaftTrace],
    config: Mapping[str, Any],
) -> FiveEngineParityReport:
    """Score the five R11 engines against the canonical MuJoCo chain trace.

    Pre: reference is the mujoco chain trace, engines carries exactly the
    five-engine roster, each trace's ``engine`` equal to its key (simscape
    captured with R2025b), config passes
    :func:`validate_shaft_config_mapping`, every engine shares the reference
    grid.  Post: immutable all-pass report, gates are relative norms at
    CHAIN_RTOL (grip: min(16*eps_mach*kappa, CHAIN_RTOL)); the grip norm is
    taken about the reference centroid, so it ignores the frame origin.  TypeError on wrong argument types;
    ValueError on roster, release-lock, zero-norm reference or parity breach.
    """
    if not isinstance(reference, EngineShaftTrace):
        raise TypeError("reference must be an EngineShaftTrace")
    if reference.engine != "mujoco":
        raise ValueError(f"reference engine must be 'mujoco', got {reference.engine!r}")
    if not isinstance(engines, Mapping):
        raise TypeError(f"engines must be a mapping, got {type(engines)}")
    if set(engines) != set(FIVE_PARITY_ENGINES):
        raise ValueError(f"engines roster must be exactly {VERIFIED_ENGINES}")
    sanitized = validate_shaft_config_mapping(config)
    kappa = float(sanitized["kappa_eq"])
    norms = (
        float(np.linalg.norm(reference.grip_pos_m - reference.grip_pos_m.mean(axis=0))),
        float(np.linalg.norm(reference.tip_deflection_m)),
        float(np.linalg.norm(reference.head_speed_mps)),
        float(reference.f1_hz),
    )
    if min(norms) <= 0.0:
        raise ValueError("reference norms and f1_hz must all be positive")
    metrics: dict[str, EngineParityMetrics] = {}
    violations: list[str] = []
    for eng in VERIFIED_ENGINES:
        trace = engines[eng]
        if not isinstance(trace, EngineShaftTrace):
            raise TypeError(f"{eng} trace must be an EngineShaftTrace")
        if trace.engine != eng:
            raise ValueError(f"{eng}: trace engine must match, got {trace.engine!r}")
        rel = trace.matlab_release
        if eng == "simscape" and rel != SIMSCAPE_RELEASE:
            raise ValueError(
                f"simscape release must be {SIMSCAPE_RELEASE!r}, got {rel!r}"
            )
        if trace.grip_pos_m.shape != reference.grip_pos_m.shape:
            raise ValueError(f"{eng}: sampling grid must match the reference (N, 3)")
        diffs = (
            float(np.linalg.norm(trace.grip_pos_m - reference.grip_pos_m, "fro")),
            float(np.linalg.norm(trace.tip_deflection_m - reference.tip_deflection_m)),
            float(np.linalg.norm(trace.head_speed_mps - reference.head_speed_mps)),
            abs(float(trace.f1_hz) - norms[3]),
        )
        ratios = (np.float64(d / n) for d, n in zip(diffs, norms, strict=True))
        scored = EngineParityMetrics(*ratios)
        violations += [
            f"{eng}: {name} {float(getattr(scored, name)):.3e} exceeds bound {bound:.3e}"
            for name, bound in _gates(kappa).items()
            if float(getattr(scored, name)) > bound
        ]
        metrics[eng] = scored
    if violations:
        raise ValueError("flex-shaft parity violated: " + "; ".join(violations))
    return FiveEngineParityReport(
        metrics=metrics,
        kappa=np.float64(kappa),
        passed=True,
        verified_engines=VERIFIED_ENGINES,
    )


def verify_five_engine_parity_report(
    report: FiveEngineParityReport,
    reference: EngineShaftTrace,
    engines: Mapping[str, EngineShaftTrace],
    config: Mapping[str, Any],
) -> bool:
    """Recompute a report's verdict from its traces; reject forged records.

    The report dataclass only proves internal consistency, so a record with
    fabricated below-gate metrics can be constructed directly. This verifier
    closes that hole by re-scoring the traces.

    Pre: report/reference are the contract dataclasses, config passes
    :func:`validate_shaft_config_mapping` (its TypeError/ValueError cases
    propagate unchanged). Post: True only when the recomputation from
    ``reference``/``engines``/``config`` reproduces ``report`` exactly
    (within epsilon-scaled comparison); otherwise ValueError ("forged: ...").
    """
    if not isinstance(report, FiveEngineParityReport):
        raise TypeError(
            f"report must be a FiveEngineParityReport, got {type(report).__name__}"
        )
    if not isinstance(reference, EngineShaftTrace):
        raise TypeError(
            f"reference must be an EngineShaftTrace, got {type(reference).__name__}"
        )
    sanitized = validate_shaft_config_mapping(config)
    if float(report.kappa) != float(sanitized["kappa_eq"]):
        raise ValueError(
            f"forged: kappa {float(report.kappa):g} != config kappa_eq "
            f"{float(sanitized['kappa_eq']):g} dimensionless kappa_2(K~)"
        )
    if report.passed is not True:
        raise ValueError("forged: passed must be True for a verified report")
    try:
        recomputed = evaluate_five_engine_parity(reference, engines, config)
    except ValueError as exc:
        raise ValueError(
            f"forged: traces do not reproduce a passing report ({exc})"
        ) from exc
    for eng in VERIFIED_ENGINES:
        claimed = report.metrics[eng]
        actual = recomputed.metrics[eng]
        for name in _gates(float(recomputed.kappa)):
            got = float(getattr(claimed, name))
            want = float(getattr(actual, name))
            tol = 32.0 * EPS_MACH * max(1.0, abs(want))
            if not math.isclose(got, want, rel_tol=0.0, abs_tol=tol):
                raise ValueError(
                    f"forged: {eng}.{name} {got:.3e} != recomputed {want:.3e} "
                    "dimensionless relative error"
                )
    return True
