"""Cross-engine parity contracts (#15794): SI/z_up_rh, wxyz, SPD inertia.

This module adds only the per-body inertial checks, the wxyz hemisphere
canonicalization, and the reference-vs-candidate parity evaluation. The
contracts it used to restate stay canonical on main and are reused here:

* ``hand_load_nullspace.simulation_output`` owns the frozen serializable
  ``SimulationOutput`` and the separate live ``DynamicsQuery`` seam (both are
  re-exported below so parity consumers import the one contract).
* ``parity_tolerances_loader`` owns the registered numerical budgets: every
  tolerance field is checked against ``parity_tolerances.yaml`` so a caller
  cannot widen a gate at the call site.
* ``scripts/validate_parity_capability_matrix`` owns the six-engine
  capability-matrix gate and its claim-expiry rule; the engine set used here
  is derived from the same committed v2 matrix.
"""

from dataclasses import dataclass

import numpy as np

from src.config.parity_adapter_conformance import (
    COMPARATOR_ENGINES,
    REFERENCE_ENGINE,
)
from src.config.parity_tolerances_loader import (
    ParityToleranceError,
    require_within_registered_budget,
)
from src.shared.python.hand_load_nullspace.simulation_output import (
    DynamicsQuery,
    SimulationOutput,
)

__all__ = [
    "CanonicalBodyInertiaV1",
    "CrossEngineParityContractError",
    "DynamicsQuery",
    "ParityToleranceSpecV1",
    "ParityVerdictV1",
    "SimulationOutput",
    "canonicalize_quaternion_wxyz",
    "evaluate_cross_engine_parity",
    "verify_spatial_inertia_spd",
]

Arr = np.ndarray
_ENGINES: frozenset[str] = frozenset({REFERENCE_ENGINE, *COMPARATOR_ENGINES})
_METRIC_KEYS = frozenset(
    {
        "pos_err_m",
        "ang_err_rad",
        "tau_ref_nm",
        "tau_cand_nm",
        "grip_closure_err_m",
        "tip_deflection_err_m",
        "modal_freqs_ref_hz",
        "modal_freqs_cand_hz",
        "net_impulse_ref_ns",
        "net_impulse_cand_ns",
        "fz_ref_n",
        "fz_cand_n",
        "cop_ref_m",
        "cop_cand_m",
    }
)


class CrossEngineParityContractError(ValueError):
    """Precondition/invariant violation in a cross-engine parity contract."""


def _req(ok: bool, msg: str) -> None:
    if not ok:
        raise CrossEngineParityContractError(msg)


def _scalar(n: str, v: object, pos: bool = False) -> float:
    _req(not isinstance(v, (bool, np.bool_)) and not callable(v), f"bool {n}")
    try:
        out = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise CrossEngineParityContractError(f"bad {n}") from exc
    _req(np.isfinite(out), f"nonfinite {n}")
    if pos:
        _req(out > 0.0, f"nonpositive {n}")
    return out


def _arr(n: str, v: object, nd: int) -> Arr:
    a = np.asarray(v)
    _req(a.dtype == np.float64, f"dtype {n}={a.dtype}")
    _req(a.ndim == nd and a.size > 0 and bool(np.all(np.isfinite(a))), f"bad array {n}")
    return a


def _pair(r: object, c: object, n: str, nd: int) -> tuple[Arr, Arr] | None:
    if r is None and c is None:
        return None
    _req(r is not None and c is not None, f"pair {n}")
    a, b = _arr(n + "r", r, nd), _arr(n + "c", c, nd)
    _req(a.shape == b.shape, f"shape {n}")
    return a, b


def _relative_l2(ref: Arr, cand: Arr, floor: float = 0.0) -> Arr:
    """Compute ||candidate − reference|| / max(||reference||, floor) per row.

    The torque floor is in N m. Impulse rows in N s require nonzero
    reference vectors. Scale each pair by the same power of two before
    subtracting to avoid overflowing the difference or squaring tiny values.
    """
    ref, cand = np.atleast_2d(ref), np.atleast_2d(cand)
    magnitude = np.maximum(np.max(np.abs(ref), axis=1), floor)
    _req(bool(np.all(magnitude > 0.0)), "zero net impulse ref")
    _, exponent = np.frexp(magnitude)
    with np.errstate(over="ignore", under="ignore"):
        baseline = np.ldexp(ref, -exponent[:, None])
        delta = np.ldexp(cand, -exponent[:, None]) - baseline
        divisor = np.maximum(
            np.linalg.norm(baseline, axis=1), np.ldexp(floor, -exponent)
        )
        relative = np.hypot.reduce(delta, axis=1) / divisor
    _req(bool(np.all(np.isfinite(relative))), "unrepresentable relative L2 error")
    return relative


#: Tolerance field -> (registered regime, registered bound, SI unit scale).
_TOLERANCE_BUDGETS = (
    ("pos_m", "prescribed_kinematics", "landmark_error_mm", 1.0e-3),
    ("ang_rad", "prescribed_kinematics", "angular_error_mrad", 1.0e-3),
    ("rel_l2", "instantaneous_dynamics", "relative_l2", 1.0),
    ("torque_floor_nm", "instantaneous_dynamics", "torque_floor_nm", 1.0),
    ("grip_closure_m", "grip_flexible_shaft", "loop_closure_mm", 1.0e-3),
    ("tip_deflection_m", "grip_flexible_shaft", "tip_deflection_mm", 1.0e-3),
    (
        "modal_freq_rel",
        "grip_flexible_shaft",
        "modal_frequency_relative_error",
        1.0,
    ),
    ("net_impulse_rel", "ground_contact", "net_impulse_relative_error", 1.0),
    ("cop_rms_m", "ground_contact", "cop_rms_mm", 1.0e-3),
    ("vertical_load_threshold_n", "ground_contact", "vertical_load_threshold_n", 1.0),
)


@dataclass(frozen=True)
class ParityToleranceSpecV1:
    """Versioned numerical gates, each bounded by its registered budget."""

    tolerance_id: str
    schema_version: str
    pos_m: float
    ang_rad: float
    rel_l2: float
    torque_floor_nm: float
    grip_closure_m: float
    tip_deflection_m: float
    modal_freq_rel: float
    net_impulse_rel: float
    cop_rms_m: float
    vertical_load_threshold_n: float

    def __post_init__(self) -> None:
        _req(self.schema_version == "parity_tolerances_v1", "bad schema_version")
        _req(bool(self.tolerance_id), "empty tolerance_id")
        sa = object.__setattr__
        for name, budget, bound, scale in _TOLERANCE_BUDGETS:
            try:
                value = require_within_registered_budget(
                    getattr(self, name),
                    budget,
                    bound,
                    unit_scale=scale,
                    parameter=name,
                )
            except ParityToleranceError as exc:
                raise CrossEngineParityContractError(str(exc)) from exc
            sa(self, name, value)


@dataclass(frozen=True)
class CanonicalBodyInertiaV1:
    """Mass/CoM/full inertia about CoM in z_up_rh-aligned body axes."""

    body_name: str
    mass_kg: float
    com_local_m: Arr
    inertia_com_kgm2: Arr

    def __post_init__(self) -> None:
        _req(bool(self.body_name), "empty body_name")
        object.__setattr__(self, "mass_kg", _scalar("mass_kg", self.mass_kg))
        for n, nd, sh in (("com_local_m", 1, (3,)), ("inertia_com_kgm2", 2, (3, 3))):
            _req(_arr(n, getattr(self, n), nd).shape == sh, f"shape {n}")


def verify_spatial_inertia_spd(body: CanonicalBodyInertiaV1) -> None:
    """Ensure mass>0, symmetric SPD inertia, and triangle inequality."""
    _req(isinstance(body, CanonicalBodyInertiaV1), "bad body")
    _req(_scalar("mass_kg", body.mass_kg) > 0.0, "bad mass_kg")
    inertia = _arr("inertia", body.inertia_com_kgm2, 2)
    _req(bool(np.linalg.norm(inertia - inertia.T) <= 1.0e-14), "asymmetric inertia")
    eig = np.sort(np.linalg.eigvalsh(inertia))
    _req(eig[0] > 0.0, "inertia not SPD")
    _req(eig[0] + eig[1] > eig[2], f"triangle violated: {eig.tolist()}")


def canonicalize_quaternion_wxyz(q: Arr) -> Arr:
    """Return unique wxyz hemisphere representative; require unit float64."""
    q = _arr("q", q, 1)
    _req(q.shape == (4,), "bad q shape")
    norm = float(np.linalg.norm(q))
    _req(abs(norm - 1.0) <= 1.0e-12, "q not unit")
    out = q / norm
    first = next((float(c) for c in out if abs(float(c)) > 1.0e-12), 0.0)
    return -out if first < 0.0 else out.copy()


@dataclass(frozen=True)
class ParityVerdictV1:
    """Result of one reference-vs-candidate parity evaluation."""

    reference_engine: str
    candidate_engine: str
    tolerance_id: str
    passed: bool
    failed_metrics: tuple[str, ...] = ()
    id_rel_l2_floored: float = 0.0
    cop_rms_m: float = 0.0


def evaluate_cross_engine_parity(
    reference_engine: str,
    candidate_engine: str,
    tolerances: ParityToleranceSpecV1,
    **kw: object,
) -> ParityVerdictV1:
    """Evaluate parity gates for metrics passed as keywords."""
    _req(isinstance(tolerances, ParityToleranceSpecV1), "bad tolerances")
    for eng in (reference_engine, candidate_engine):
        _req(eng in _ENGINES, f"bad engine {eng}")
    unknown = sorted(set(kw) - _METRIC_KEYS)
    _req(not unknown, f"unknown metrics {', '.join(unknown)}")
    failed, checked, t, g = [], [], tolerances, kw.get
    if (v := g("pos_err_m")) is not None:
        checked.append("pos_m")
        if np.max(np.abs(_arr("pos", v, 1))) > t.pos_m:
            failed.append("pos_m")
    if (v := g("ang_err_rad")) is not None:
        checked.append("ang_rad")
        if np.max(np.abs(_arr("ang", v, 1))) > t.ang_rad:
            failed.append("ang_rad")
    id_rel, cop_rms = 0.0, 0.0
    if (p := _pair(g("tau_ref_nm"), g("tau_cand_nm"), "tau", 1)) is not None:
        checked.append("id_rel_l2_floored")
        id_rel = float(_relative_l2(*p, t.torque_floor_nm)[0])
        if id_rel > t.rel_l2:
            failed.append("id_rel_l2_floored")
    for name in ("grip_closure_m", "tip_deflection_m"):
        key = name.replace("_m", "_err_m")
        if (v := g(key)) is not None:
            checked.append(name)
            if abs(_scalar(key, v)) > getattr(t, name):
                failed.append(name)
    if (
        p := _pair(g("modal_freqs_ref_hz"), g("modal_freqs_cand_hz"), "modal", 1)
    ) is not None:
        checked.append("modal_freq_rel")
        _req(not np.any(p[0] <= 0.0), "bad modal ref")
        if float(np.max(np.abs(p[1] - p[0]) / p[0])) > t.modal_freq_rel:
            failed.append("modal_freq_rel")
    if (
        p := _pair(g("net_impulse_ref_ns"), g("net_impulse_cand_ns"), "impulse", 2)
    ) is not None:
        checked.append("net_impulse_rel")
        _req(p[0].shape[1] == 3, "bad impulse shape")
        if float(np.max(_relative_l2(*p))) > t.net_impulse_rel:
            failed.append("net_impulse_rel")
    mask = None
    if (p := _pair(g("fz_ref_n"), g("fz_cand_n"), "fz", 1)) is not None:
        mask = p[0] >= t.vertical_load_threshold_n
    if (p := _pair(g("cop_ref_m"), g("cop_cand_m"), "cop", 2)) is not None:
        checked.append("cop_rms_m")
        _req(p[0].shape[1] == 2, "bad cop shape")
        norms = np.linalg.norm(p[1] - p[0], axis=1)
        if mask is not None:
            _req(len(mask) == len(norms), "fz/cop length mismatch")
        use = mask if mask is not None else np.ones(len(norms), dtype=bool)
        cop_rms = float(np.sqrt(np.mean(norms[use] ** 2))) if np.any(use) else 0.0
        if cop_rms > t.cop_rms_m:
            failed.append("cop_rms_m")
    _req(bool(checked), "no metrics evaluated")
    args = (reference_engine, candidate_engine, t.tolerance_id)
    return ParityVerdictV1(*args, not failed, tuple(failed), id_rel, cop_rms)
