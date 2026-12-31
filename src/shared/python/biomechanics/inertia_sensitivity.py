"""Held-kinematics, prior-conditional inertia sensitivity (#18152).

The prior is an empirical distribution over *whole* segment configurations.
No independence, spread or population weights are inferred from point estimates.
Only the supplied deterministic evaluator computes loads. No fitting or replay.

Calculation notes for epic #18147, panel th_de923c1fa588
-------------------------------------------------------
Each segment has a fixed length L in m, mass m in kg, proximal origin and
principal axes with +z distal. COM = (0, 0, c L). Central moments in kg m²
are m (k_i L)². Require positive finite-volume tensors with strict triangle
margin and axial variance no larger than c (1 - c) L². Every row must meet
the declared total mass to 1e-12 relative. Never clip or rescale invalid rows.

Hold the complete motion fixed. Use the actual clock for trapezoidal signed
work ∫ torque × angular rate dt and RMS √(∫ signal² dt / duration). Reduce
per row before computing marginal empirical percentiles. For the net grip
wrench retain signed XYZ intervals per time and separate peak and RMS norms
for forces and moments. Component intervals need not form a single wrench.

For the synthetic test only, draw 128 equally likely whole rows with
replacement using PCG64 seed 18152. A marginal 2.5–97.5 percentile width
is material at or above 0.5 N m for torque, 0.25 J for work, 1 N for force
or 0.125 N m for grip moment. These are example thresholds only.

The repository's de Leva Table 4 whole rows are point estimates. No verified
joint sampling law for those parameters or Dumas cross-check is bundled.
These intervals quantify sensitivity only, without calibration, individual
accuracy or validation claims. Run the synthetic checks with
`python3 -m pytest -m unit tests/unit/biomechanics/test_inertia_sensitivity.py`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

from src.shared.python.anthropometrics.estimators.from_inertia_calc import (
    inertia_from_gyration_radii,
)
from src.shared.python.biomechanics.club_inertia_partition import RigidInertia
from src.shared.python.body_part_viz.inertia_geometry import finite_real_array
from src.shared.python.motion_matching.opensim_inertia_gate import (
    STRICT_TRIANGLE_REL_MIN,
    validate_inertia_realizability,
)


def _check_samples(value: object, name: str, remaining_axes: int) -> None:
    """Check masks before stacking rows, bounding nesting at the matrix rank."""
    if isinstance(value, (list, tuple)):
        if remaining_axes == 0:
            raise ValueError(f"{name} exceeds two dimensions")
        for item in value:
            _check_samples(item, name, remaining_axes - 1)
        return
    if isinstance(value, np.ndarray) and value.ndim > remaining_axes:
        raise ValueError(f"{name} exceeds two dimensions")
    if np.ma.is_masked(value):
        raise ValueError(f"{name} must not contain masked values")


def _observed(value: object, name: str) -> np.ndarray:
    _check_samples(value, name, 2)
    return finite_real_array(value, name)


def _positive(value: float, name: str) -> float:
    scalar = _observed(value, name)
    if scalar.ndim or scalar <= 0:
        raise ValueError(f"{name} must be one positive number")
    return float(scalar)


def _immutable(array: np.ndarray) -> np.ndarray:
    """Detach from caller storage and prevent callbacks re-enabling writes."""
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _matrix(value: np.ndarray, shape: tuple[int, int], name: str) -> np.ndarray:
    result = _observed(value, name)
    if result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    return result


@dataclass(frozen=True, kw_only=True)
class SensitivityPlan:
    """Declare the random experiment and inclusive material interval widths."""

    kinematics: Literal["held"]
    draws: int
    seed: int
    torque_width_nm: float
    work_width_j: float
    force_width_n: float
    moment_width_nm: float

    def __post_init__(self) -> None:
        if not isinstance(self.kinematics, str) or self.kinematics != "held":
            raise ValueError("only held kinematics are supported")
        if type(self.draws) is not int or self.draws < 2:
            raise ValueError("draws must be an integer >= 2")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        for name in (
            "torque_width_nm",
            "work_width_j",
            "force_width_n",
            "moment_width_nm",
        ):
            object.__setattr__(self, name, _positive(getattr(self, name), name))

    def thresholds(self) -> dict[str, float]:
        """Return all output names and thresholds in their indicated SI units."""
        return {
            "peak_abs_torque_nm": self.torque_width_nm,
            "rms_torque_nm": self.torque_width_nm,
            "net_work_j": self.work_width_j,
            "grip_force_n": self.force_width_n,
            "grip_moment_nm": self.moment_width_nm,
            "peak_grip_force_n": self.force_width_n,
            "rms_grip_force_n": self.force_width_n,
            "peak_grip_moment_nm": self.moment_width_nm,
            "rms_grip_moment_nm": self.moment_width_nm,
        }


@dataclass(frozen=True, eq=False)
class HeldMotion:
    """Increasing clock (T,) and fixed revolute coordinates (T, joints)."""

    joint_names: tuple[str, ...]
    time_s: np.ndarray
    q_rad: np.ndarray
    qd_rad_s: np.ndarray
    qdd_rad_s2: np.ndarray

    def __post_init__(self) -> None:
        names = self.joint_names
        if (
            not isinstance(names, tuple)
            or not names
            or not all(isinstance(name, str) and name.strip() for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("joint_names must be a nonempty tuple of unique names")
        time = _observed(self.time_s, "time_s")
        if time.ndim != 1 or time.size < 2 or not np.all(time[1:] > time[:-1]):
            raise ValueError("time_s needs at least two strictly increasing samples")
        if not math.isfinite(float(time[-1]) - float(time[0])):
            raise ValueError("duration must be finite")
        object.__setattr__(self, "time_s", _immutable(time))
        for name in ("q_rad", "qd_rad_s", "qdd_rad_s2"):
            values = _matrix(getattr(self, name), (time.size, len(names)), name)
            object.__setattr__(self, name, _immutable(values))


@dataclass(frozen=True)
class SegmentPoint:
    """COM along proximal +z and three principal gyration radii, all divided by L."""

    mass_kg: float
    com_fraction: float
    radii_fraction: tuple[float, float, float]

    def _body(self, length_m: float) -> RigidInertia:
        mass = _positive(self.mass_kg, "mass_kg")
        length = _positive(length_m, "length_m")
        center = _positive(self.com_fraction, "com_fraction")
        k = _observed(self.radii_fraction, "radii_fraction")
        if center >= 1 or k.shape != (3,) or np.any((k <= 0) | (k >= 1)):
            raise ValueError("COM and three radii must be fractions in (0, 1)")
        tensor = inertia_from_gyration_radii(mass, length, (k[0], k[1], k[2]))
        lo, mid, hi = validate_inertia_realizability(mass, length, tensor)
        if lo + mid - hi <= STRICT_TRIANGLE_REL_MIN * hi:
            raise ValueError("finite-volume segments require strict inertia triangles")
        # For mass supported between the endpoints, E[(z/L)^2] <= E[z/L].
        var_z = (k[0] ** 2 + k[1] ** 2 - k[2] ** 2) / 2
        if var_z > center * (1 - center):
            raise ValueError("COM and axial second moment exceed the segment extent")
        return RigidInertia(mass, (0.0, 0.0, center * length), _immutable(tensor))


@dataclass(frozen=True)
class EmpiricalPrior:
    """Equally weighted complete rows, with one length and mass budget per run."""

    source: str
    total_mass_kg: float
    lengths_m: Mapping[str, float]
    rows: tuple[Mapping[str, SegmentPoint], ...]

    def _support(self) -> list[Mapping[str, RigidInertia]]:
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("an explicit prior source is required")
        if (
            not isinstance(self.rows, tuple)
            or not self.rows
            or not isinstance(self.lengths_m, Mapping)
            or not self.lengths_m
            or not all(
                isinstance(name, str) and name.strip() for name in self.lengths_m
            )
        ):
            raise ValueError("expected nonempty rows and named segments")
        budget = _positive(self.total_mass_kg, "total_mass_kg")
        support: list[Mapping[str, RigidInertia]] = []
        for row in self.rows:
            if not isinstance(row, Mapping) or not all(
                isinstance(point, SegmentPoint) for point in row.values()
            ):
                raise TypeError(
                    "each row must map segment names to SegmentPoint values"
                )
            if row.keys() != self.lengths_m.keys():
                raise ValueError("every row must cover exactly the declared segments")
            bodies = {
                name: row[name]._body(length) for name, length in self.lengths_m.items()
            }
            total = math.fsum(body.mass_kg for body in bodies.values())
            if not math.isclose(total, budget, rel_tol=1e-12):
                raise ValueError("row violates the fixed total_mass_kg budget")
            support.append(MappingProxyType(bodies))
        return support


@dataclass(frozen=True, eq=False)
class Loads:
    """Torques (T, joints) and net grip force and moment (T, 3) in world XYZ.

    The wrench acts on the gripped object about the grip midpoint. No hand split.
    """

    joint_torque_nm: np.ndarray
    grip_force_n: np.ndarray
    grip_moment_nm: np.ndarray


def _metrics(motion: HeldMotion, loads: Loads) -> dict[str, Any]:
    if not isinstance(loads, Loads):
        raise TypeError("evaluate must return Loads")
    time = motion.time_s
    velocity = motion.qd_rad_s
    torque = _matrix(loads.joint_torque_nm, velocity.shape, "joint_torque_nm")
    result = {"net_work_j": np.trapezoid(torque * velocity, x=time, axis=0)}
    for name, values in (
        ("grip_force_n", loads.grip_force_n),
        ("grip_moment_nm", loads.grip_moment_nm),
    ):
        result[name] = _matrix(values, (time.size, 3), name)
    for name, signal in (
        ("torque_nm", torque),
        ("grip_force_n", np.linalg.norm(result["grip_force_n"], axis=1)),
        ("grip_moment_nm", np.linalg.norm(result["grip_moment_nm"], axis=1)),
    ):
        peak = "peak_abs_" if name == "torque_nm" else "peak_"
        result[peak + name] = np.max(np.abs(signal), axis=0)
        mean_square = np.trapezoid(signal**2, x=time, axis=0) / (time[-1] - time[0])
        result["rms_" + name] = np.sqrt(mean_square)
    return result


def _interval(values: list[Any], counts: np.ndarray, width: float) -> dict[str, Any]:
    low, median, high = np.quantile(
        np.stack(values),
        [0.025, 0.5, 0.975],
        axis=0,
        method="inverted_cdf",
        weights=counts,
    )
    return {
        "p025": low.tolist(),
        "p50": median.tolist(),
        "p975": high.tolist(),
        "material": (high - low >= width).tolist(),
    }


def run_sensitivity(
    *,
    plan: SensitivityPlan,
    motion: HeldMotion,
    prior: EmpiricalPrior | None,
    evaluate: Callable[[Mapping[str, RigidInertia], HeldMotion], Loads],
) -> dict[str, Any]:
    """Sample intact rows and return JSON-ready marginal sensitivity intervals.

    A missing prior yields no estimates. Invalid support or loads fail the run.
    Every sampled row is evaluated once and weighted by its draw count. The
    evaluator must be deterministic and use the supplied motion without refit.
    """
    if not isinstance(plan, SensitivityPlan) or not isinstance(motion, HeldMotion):
        raise TypeError("a SensitivityPlan and HeldMotion are required")
    if prior is not None and not isinstance(prior, EmpiricalPrior):
        raise TypeError("prior must be an EmpiricalPrior or None")
    thresholds = plan.thresholds()
    report: dict[str, Any] = {
        "label": "prior-conditional sensitivity",
        "plan": asdict(plan),
        "thresholds": thresholds,
        "materiality": "marginal p97.5 minus p2.5 >= threshold in the output unit",
        "scope": "conditional on caller-supplied rows and evaluator only",
        "sampling": "PCG64, uniform row draws with replacement, inverse empirical CDF",
        "wrench_convention": "net on gripped object, world XYZ, about grip midpoint",
        "joint_names": list(motion.joint_names),
        "time_s": motion.time_s.tolist(),
    }
    if prior is None:
        return {
            **report,
            "status": "unavailable",
            "row_counts": [],
            "prior_source": None,
            "outputs": None,
            "reason": "No prior supplied. No verified de Leva or Dumas joint distribution is bundled.",
        }
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            support = prior._support()
            rng = np.random.Generator(np.random.PCG64(plan.seed))
            draws = rng.integers(len(support), size=plan.draws)
            counts = np.bincount(draws, minlength=len(support))
            used = np.flatnonzero(counts)
            rows = [_metrics(motion, evaluate(support[i], motion)) for i in used]
            outputs = {
                key: _interval([row[key] for row in rows], counts[used], width)
                for key, width in thresholds.items()
            }
    except (FloatingPointError, OverflowError) as error:
        raise ValueError("sensitivity calculation exceeds finite range") from error
    return {
        **report,
        "status": "ok",
        "prior_source": prior.source,
        "row_counts": counts.tolist(),
        "outputs": outputs,
    }
