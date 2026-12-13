"""Cross-engine parity contracts (#15794 Slice 1): SI/z_up_rh, wxyz, SPD inertia."""

from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable
import numpy as np

CORE_ENGINES: frozenset[str] = frozenset({"mujoco", "drake", "pinocchio", "opensim"})
_FRAME = "z_up_rh"
_GRAVITY = np.array([0.0, 0.0, -9.80665], dtype=np.float64)
_SHA64 = re.compile(r"^[0-9a-f]{64}$")
_ISSUE = re.compile(r"^#\d+$")


class CrossEngineParityContractError(ValueError):
    """Precondition/invariant violation in a cross-engine parity contract."""


class ClaimedCellExpiredError(CrossEngineParityContractError):
    """A claimed capability cell exceeded the two-release expiry bound."""


def _fail(msg: str) -> None:
    raise CrossEngineParityContractError(msg)


def _scalar(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or callable(value):
        _fail(f"{name} must not be bool/callable")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        _fail(f"{name} must be a real number")
        raise AssertionError from None
    if not np.isfinite(out):
        _fail(f"{name} must be finite")
    return out


def _array(name: str, value: object, ndim: int) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype == bool or arr.dtype == object or arr.dtype != np.float64:
        _fail(f"{name} dtype must be float64, got {arr.dtype}")
    if arr.ndim != ndim or not np.all(np.isfinite(arr)):
        _fail(f"{name} must be finite with ndim={ndim}, shape={arr.shape}")
    return arr


def _positive(name: str, value: object) -> float:
    out = _scalar(name, value)
    if out <= 0.0:
        _fail(f"{name} must be > 0")
    return out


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
    mass_kg: float = 1.0e-12
    com_m: float = 1.0e-12
    inertia_fro: float = 1.0e-12

    def __post_init__(self) -> None:
        if self.schema_version != "parity_tolerances_v1":
            _fail("schema_version must be parity_tolerances_v1")
        if not self.tolerance_id:
            _fail("tolerance_id must be non-empty")
        for n in (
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
            "mass_kg",
            "com_m",
            "inertia_fro",
        ):
            object.__setattr__(self, n, _positive(n, getattr(self, n)))


@dataclass(frozen=True)
class CanonicalBodyInertiaV1:
    """Mass/CoM/full inertia about CoM in z_up_rh-aligned body axes."""

    body_name: str
    mass_kg: float
    com_local_m: np.ndarray
    inertia_com_kgm2: np.ndarray

    def __post_init__(self) -> None:
        if not self.body_name:
            _fail("body_name must be non-empty")
        object.__setattr__(self, "mass_kg", _scalar("mass_kg", self.mass_kg))
        _array("com_local_m", self.com_local_m, 1)
        if self.com_local_m.shape != (3,):
            _fail("com_local_m shape must be (3,)")
        _array("inertia_com_kgm2", self.inertia_com_kgm2, 2)
        if self.inertia_com_kgm2.shape != (3, 3):
            _fail("inertia_com_kgm2 shape must be (3, 3)")


def verify_spatial_inertia_spd(body: CanonicalBodyInertiaV1) -> None:
    """Ensure mass>0, symmetric SPD inertia, and physical triangle inequality."""
    if not isinstance(body, CanonicalBodyInertiaV1):
        _fail("body must be CanonicalBodyInertiaV1")
    if _scalar("mass_kg", body.mass_kg) <= 0.0:
        _fail("mass_kg must be > 0")
    inertia = _array("inertia_com_kgm2", body.inertia_com_kgm2, 2)
    if float(np.linalg.norm(inertia - inertia.T, ord="fro")) > 1.0e-14:
        _fail("inertia_com_kgm2 must be symmetric within 1e-14")
    try:
        np.linalg.cholesky(inertia)
    except np.linalg.LinAlgError:
        _fail("inertia_com_kgm2 must be SPD (Cholesky failed)")
    eig = np.sort(np.linalg.eigvalsh(inertia))
    if eig[0] <= 0.0:
        _fail("inertia_com_kgm2 must be SPD (min eigenvalue <= 0)")
    if not eig[0] + eig[1] > eig[2]:
        _fail(f"principal moments violate triangle inequality: {eig.tolist()}")


def canonicalize_quaternion_wxyz(q_quat: np.ndarray) -> np.ndarray:
    """Return unique wxyz hemisphere representative; require unit float64."""
    q = _array("q_quat", q_quat, 1)
    if q.shape != (4,):
        _fail("q_quat shape must be (4,)")
    norm = float(np.linalg.norm(q))
    if abs(norm - 1.0) > 1.0e-12:
        _fail("q_quat must satisfy | ||q|| - 1 | <= 1e-12")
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
    time_s: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    qacc: np.ndarray
    tau_applied: np.ndarray
    grf_wrenches: np.ndarray | None = None
    unit_system: str = "SI"
    gravity_mps2: np.ndarray = field(default_factory=lambda: _GRAVITY.copy())

    def __post_init__(self) -> None:
        names = (
            "engine_id",
            "model_sha256",
            "fixture_id",
            "tolerance_id",
            "frame_id",
            "time_s",
            "qpos",
            "qvel",
            "qacc",
            "tau_applied",
        )
        if any(callable(getattr(self, n)) for n in names):
            _fail("SimulationOutputV1 must not hold callables/live handles")
        if self.engine_id not in CORE_ENGINES:
            _fail(f"engine_id must be one of {sorted(CORE_ENGINES)}")
        if self.frame_id != _FRAME or self.unit_system != "SI":
            _fail('frame_id must be "z_up_rh" and unit_system must be "SI"')
        if not _SHA64.match(self.model_sha256 or ""):
            _fail("model_sha256 must be 64-hex lowercase SHA-256")
        g = _array("gravity_mps2", self.gravity_mps2, 1)
        if g.shape != (3,) or float(np.max(np.abs(g - _GRAVITY))) > 1.0e-12:
            _fail("gravity_mps2 must be [0, 0, -9.80665] within 1e-12")
        t = _array("time_s", self.time_s, 1)
        for name in ("qpos", "qvel", "qacc", "tau_applied"):
            if _array(name, getattr(self, name), 2).shape[0] != t.shape[0]:
                _fail(f"{name} rows must match time_s length")
        if self.grf_wrenches is not None:
            _array("grf_wrenches", self.grf_wrenches, 2)


@runtime_checkable
class DynamicsQueryProtocol(Protocol):
    """Live state-dependent operators, kept separate from SimulationOutputV1."""

    def mass_matrix(self, q: np.ndarray) -> np.ndarray: ...
    def bias_forces(self, q: np.ndarray, v: np.ndarray) -> np.ndarray: ...
    def midhand_jacobian(self, q: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class CapabilityMatrixCellV2:
    """One engine row of a capability in engine_capability_matrix v2."""

    capability_id: str
    engine: str
    status: str
    tolerance_id: str
    fixture_id: str = ""
    receipt_sha256: str = ""
    verdict: str = "PASS"
    linked_issue: str = ""
    release_age: int = 0
    previous_status: str | None = None
    codeowners_approved: bool = False
    changelog_entry: str = ""

    def __post_init__(self) -> None:
        if not self.capability_id or not self.tolerance_id:
            _fail("capability_id and tolerance_id must be non-empty")
        if self.engine not in CORE_ENGINES:
            _fail(f"engine must be one of {sorted(CORE_ENGINES)}")
        if self.status not in {"verified", "claimed", "unsupported"}:
            _fail("status must be verified, claimed, or unsupported")
        if isinstance(self.release_age, (bool, np.bool_)) or int(self.release_age) < 0:
            _fail("release_age must be a non-negative int")


def validate_capability_matrix_v2(cells: list[CapabilityMatrixCellV2]) -> None:
    """Ensure 4-engine coverage, verified receipts, expiry, and downgrade governance."""
    groups: dict[str, dict[str, CapabilityMatrixCellV2]] = {}
    for cell in cells:
        if not isinstance(cell, CapabilityMatrixCellV2):
            _fail("cells must be CapabilityMatrixCellV2")
        slot = groups.setdefault(cell.capability_id, {})
        if cell.engine in slot:
            _fail(f"duplicate {cell.engine} cell for {cell.capability_id}")
        slot[cell.engine] = cell
    if not groups:
        _fail("capability matrix must not be empty")
    for cap, slot in groups.items():
        missing = sorted(CORE_ENGINES - slot.keys())
        if missing:
            _fail(f"capability {cap} missing engine(s): {', '.join(missing)}")
        for cell in slot.values():
            if cell.status == "verified":
                if not cell.fixture_id or not cell.tolerance_id:
                    _fail("verified cell requires fixture_id and tolerance_id")
                if not _SHA64.match(cell.receipt_sha256 or ""):
                    _fail("verified cell requires 64-hex receipt_sha256")
                if cell.verdict not in {"PASS", ""}:
                    _fail('verified cell verdict must be "PASS"')
            elif cell.status == "unsupported" and not _ISSUE.match(
                cell.linked_issue or ""
            ):
                _fail("unsupported cell requires linked_issue like #15793")
            elif cell.status == "claimed" and int(cell.release_age) > 2:
                raise ClaimedCellExpiredError(
                    f"claimed cell for {cap}/{cell.engine} is expired (release_age={cell.release_age} > 2)"
                )
            if cell.previous_status == "verified" and cell.status != "verified":
                if not cell.codeowners_approved or not cell.changelog_entry:
                    _fail(
                        "downgrade from verified requires codeowners_approved and changelog_entry"
                    )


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
    pos_max_m: float = 0.0
    ang_max_rad: float = 0.0
    grip_closure_err_m: float = 0.0
    tip_deflection_err_m: float = 0.0
    modal_freq_rel_max: float = 0.0
    net_impulse_rel_err: float = 0.0


def evaluate_cross_engine_parity(
    *,
    reference_engine: str,
    candidate_engine: str,
    tolerances: ParityToleranceSpecV1,
    pos_err_m: np.ndarray | None = None,
    ang_err_rad: np.ndarray | None = None,
    tau_ref_nm: np.ndarray | None = None,
    tau_cand_nm: np.ndarray | None = None,
    grip_closure_err_m: float | None = None,
    tip_deflection_err_m: float | None = None,
    modal_freqs_ref_hz: np.ndarray | None = None,
    modal_freqs_cand_hz: np.ndarray | None = None,
    dt_s: float | None = None,
    fz_ref_n: np.ndarray | None = None,
    fz_cand_n: np.ndarray | None = None,
    cop_ref_m: np.ndarray | None = None,
    cop_cand_m: np.ndarray | None = None,
) -> ParityVerdictV1:
    """Evaluate kinematics, floor-guarded ID L2, subsystems, and filtered CoP gates."""
    if not isinstance(tolerances, ParityToleranceSpecV1):
        _fail("tolerances must be ParityToleranceSpecV1")
    for label, eng in (
        ("reference_engine", reference_engine),
        ("candidate_engine", candidate_engine),
    ):
        if eng not in CORE_ENGINES:
            _fail(f"{label} must be one of {sorted(CORE_ENGINES)}")
    failed: list[str] = []
    pos_max = (
        float(np.max(_array("pos_err_m", pos_err_m, 1)))
        if pos_err_m is not None
        else 0.0
    )
    if pos_err_m is not None and pos_max > tolerances.pos_m:
        failed.append("pos_m")
    ang_max = (
        float(np.max(_array("ang_err_rad", ang_err_rad, 1)))
        if ang_err_rad is not None
        else 0.0
    )
    if ang_err_rad is not None and ang_max > tolerances.ang_rad:
        failed.append("ang_rad")
    id_rel = 0.0
    if (tau_ref_nm is None) != (tau_cand_nm is None):
        _fail("tau_ref_nm and tau_cand_nm must be given together")
    if tau_ref_nm is not None and tau_cand_nm is not None:
        ref, cand = (
            _array("tau_ref_nm", tau_ref_nm, 1),
            _array("tau_cand_nm", tau_cand_nm, 1),
        )
        if ref.shape != cand.shape:
            _fail("tau_ref_nm and tau_cand_nm shapes must match")
        id_rel = float(np.linalg.norm(cand - ref)) / max(
            float(np.linalg.norm(ref)), tolerances.torque_floor_nm
        )
        if id_rel > tolerances.rel_l2:
            failed.append("id_rel_l2_floored")
    grip = (
        _scalar("grip_closure_err_m", grip_closure_err_m)
        if grip_closure_err_m is not None
        else 0.0
    )
    if grip_closure_err_m is not None and grip > tolerances.grip_closure_m:
        failed.append("grip_closure_m")
    tip = (
        _scalar("tip_deflection_err_m", tip_deflection_err_m)
        if tip_deflection_err_m is not None
        else 0.0
    )
    if tip_deflection_err_m is not None and tip > tolerances.tip_deflection_m:
        failed.append("tip_deflection_m")
    modal_rel = 0.0
    if (modal_freqs_ref_hz is None) != (modal_freqs_cand_hz is None):
        _fail("modal frequencies must be given together")
    if modal_freqs_ref_hz is not None and modal_freqs_cand_hz is not None:
        mref, mcand = (
            _array("modal_freqs_ref_hz", modal_freqs_ref_hz, 1),
            _array("modal_freqs_cand_hz", modal_freqs_cand_hz, 1),
        )
        if mref.shape != mcand.shape or np.any(mref <= 0.0):
            _fail("modal frequency shapes must match and references must be > 0")
        modal_rel = float(np.max(np.abs(mcand - mref) / mref))
        if modal_rel > tolerances.modal_freq_rel:
            failed.append("modal_freq_rel")
    if dt_s is not None:
        _positive("dt_s", dt_s)
    impulse_rel, cop_rms, mask = 0.0, 0.0, None
    if (fz_ref_n is None) != (fz_cand_n is None):
        _fail("fz_ref_n and fz_cand_n must be given together")
    if fz_ref_n is not None and fz_cand_n is not None:
        fref, fcand = _array("fz_ref_n", fz_ref_n, 1), _array("fz_cand_n", fz_cand_n, 1)
        if fref.shape != fcand.shape:
            _fail("fz shapes must match")
        mask = fref >= tolerances.vertical_load_threshold_n
        if np.any(mask) and abs(float(np.sum(fref[mask]))) > 0.0:
            impulse_rel = abs(float(np.sum(fcand[mask] - fref[mask]))) / abs(
                float(np.sum(fref[mask]))
            )
            if impulse_rel > tolerances.net_impulse_rel:
                failed.append("net_impulse_rel")
    if (cop_ref_m is None) != (cop_cand_m is None):
        _fail("cop_ref_m and cop_cand_m must be given together")
    if cop_ref_m is not None and cop_cand_m is not None:
        cref, ccand = (
            _array("cop_ref_m", cop_ref_m, 2),
            _array("cop_cand_m", cop_cand_m, 2),
        )
        if cref.shape != ccand.shape or cref.shape[1] != 2:
            _fail("CoP shapes must match with shape (n, 2)")
        norms = np.linalg.norm(ccand - cref, axis=1)
        use = mask if mask is not None else np.ones(cref.shape[0], dtype=bool)
        cop_rms = float(np.sqrt(np.mean(norms[use] ** 2))) if np.any(use) else 0.0
        if cop_rms > tolerances.cop_rms_m:
            failed.append("cop_rms_m")
    return ParityVerdictV1(
        reference_engine=reference_engine,
        candidate_engine=candidate_engine,
        tolerance_id=tolerances.tolerance_id,
        passed=not failed,
        failed_metrics=tuple(failed),
        id_rel_l2_floored=id_rel,
        cop_rms_m=cop_rms,
        pos_max_m=pos_max,
        ang_max_rad=ang_max,
        grip_closure_err_m=grip,
        tip_deflection_err_m=tip,
        modal_freq_rel_max=modal_rel,
        net_impulse_rel_err=impulse_rel,
    )
