"""Cross-engine parity contracts (#15794): SI/z_up_rh, wxyz, SPD inertia."""

import re
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable
import numpy as np

Arr = np.ndarray
_ENGINES: frozenset[str] = frozenset({"mujoco", "drake", "pinocchio", "opensim"})
_SHA = re.compile(r"^[0-9a-f]{64}$")
_ARR_NAMES = ("time_s", "qpos", "qvel", "qacc", "tau_applied")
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
    except (TypeError, ValueError):
        _req(False, f"bad {n}")
        raise AssertionError from None
    _req(np.isfinite(out), f"nonfinite {n}")
    if pos:
        _req(out > 0.0, f"nonpositive {n}")
    return out


def _arr(n: str, v: object, nd: int) -> Arr:
    a = np.asarray(v)
    _req(a.dtype == np.float64, f"dtype {n}={a.dtype}")
    _req(a.ndim == nd and bool(np.all(np.isfinite(a))), f"bad array {n}")
    return a


def _pair(r: object, c: object, n: str, nd: int) -> tuple[Arr, Arr] | None:
    if r is None and c is None:
        return None
    _req(r is not None and c is not None, f"pair {n}")
    a, b = _arr(n + "r", r, nd), _arr(n + "c", c, nd)
    _req(a.shape == b.shape, f"shape {n}")
    return a, b


_TOLERANCE_FIELDS = (
    "pos_m",
    "ang_rad",
    "rel_l2",
    "torque_floor_nm",
    "grip_closure_m",
    "tip_deflection_m",
    "modal_freq_rel",
    "net_impulse_rel",
    "cop_rms_m",
    "vertical_load_threshold_n",
)


@dataclass(frozen=True)
class ParityToleranceSpecV1:
    """Versioned numerical gates (parity_tolerances_v1)."""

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
        for name in _TOLERANCE_FIELDS:
            raw = getattr(self, name)
            _req(not isinstance(raw, str), f"bad {name}")
            sa(self, name, _scalar(name, raw, True))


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
class SimulationOutputV1:
    """Frozen serialized output only; live operators belong to DynamicsQuery."""

    engine_id: str
    model_sha256: str
    fixture_id: str
    tolerance_id: str
    frame_id: str
    time_s: Arr
    qpos: Arr
    qvel: Arr
    qacc: Arr
    tau_applied: Arr
    grf_wrenches: Arr | None = None

    def __post_init__(self) -> None:
        _req(not any(callable(getattr(self, n)) for n in _ARR_NAMES), "live handle")
        _req(self.engine_id in _ENGINES, f"bad engine {self.engine_id}")
        _req(self.frame_id == "z_up_rh", "bad frame_id")
        _req(bool(_SHA.match(self.model_sha256 or "")), "bad model_sha256")
        t = _arr("time_s", self.time_s, 1)
        for n in _ARR_NAMES[1:]:
            _req(_arr(n, getattr(self, n), 2).shape[0] == len(t), f"rows {n}")


@runtime_checkable
class DynamicsQueryProtocol(Protocol):
    """Live state-dependent operators, kept separate from SimulationOutputV1."""

    def mass_matrix(self, q: Arr) -> Arr:
        """Return generalized mass matrix M(q) at configuration *q*."""

    def bias_forces(self, q: Arr, v: Arr) -> Arr:
        """Return Coriolis, centrifugal, and gravity bias forces at (q, v)."""

    def midhand_jacobian(self, q: Arr) -> Arr:
        """Return mid-hand spatial Jacobian at configuration *q*."""


@dataclass(frozen=True)
class CapabilityMatrixCellV2:
    """One engine row of a capability in engine_capability_matrix v2."""

    capability_id: str
    engine: str
    status: str
    tolerance_id: str
    fixture_id: str = ""
    receipt_sha256: str = ""
    linked_issue: str = ""
    release_age: int = 0

    def __post_init__(self) -> None:
        _req(bool(self.capability_id and self.tolerance_id), "empty id/tolerance")
        _req(self.engine in _ENGINES, f"bad engine {self.engine}")
        _req(self.status in {"verified", "claimed", "unsupported"}, "bad status")
        bad_age = isinstance(self.release_age, (bool, np.bool_)) or self.release_age < 0
        _req(not bad_age, "bad release_age")


def validate_capability_matrix_v2(cells: list[CapabilityMatrixCellV2]) -> None:
    """Ensure 4-engine coverage, verified receipts, and claimed-cell expiry."""
    groups: dict[str, dict[str, CapabilityMatrixCellV2]] = {}
    for cell in cells:
        _req(isinstance(cell, CapabilityMatrixCellV2), "bad cell")
        slot = groups.setdefault(cell.capability_id, {})
        _req(cell.engine not in slot, f"dup {cell.engine}")
        slot[cell.engine] = cell
    _req(bool(groups), "empty matrix")
    for cap, slot in groups.items():
        missing = sorted(_ENGINES - slot.keys())
        _req(not missing, f"{cap} missing {', '.join(missing)}")
        for cell in slot.values():
            if cell.status == "verified":
                ok = bool(cell.fixture_id and _SHA.match(cell.receipt_sha256 or ""))
                _req(ok, "bad verified cell")
            elif cell.status == "unsupported":
                iss = cell.linked_issue
                _req(iss[:1] == "#" and iss[1:].isdigit(), "bad issue")
            elif cell.status == "claimed" and cell.release_age > 2:
                _req(False, f"claimed expired {cap}/{cell.engine}")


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
        floor = max(float(np.linalg.norm(p[0])), t.torque_floor_nm)
        id_rel = float(np.linalg.norm(p[1] - p[0])) / floor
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
        ref_norms = np.linalg.norm(p[0], axis=1)
        _req(bool(np.all(ref_norms > 0.0)), "zero net impulse ref")
        if float(np.max(np.linalg.norm(p[1] - p[0], axis=1) / ref_norms)) > (
            t.net_impulse_rel
        ):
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
