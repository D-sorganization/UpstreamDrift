"""R11b Simscape flexible-shaft linearised-chain parity gate (#16921).

Pure-Python GS3DX / R6 revolute spring-damper shaft-chain gate vs the
MuJoCo R6 reference under ``M q̈ + C q̇ + K q = 0``; no matlab.engine,
mujoco, club_chain_meshes or PyQt6 imports (#12690 host-gating). A missing
export on an available host fails closed; the R6 floors (2 mm tip, 1 %
frequency, 1e-12 matrix/length/mass/inertia identity, 1e-9 joint-axis
identity) never widen. Refs #12691; #16921 stays open.
"""

from __future__ import annotations

import enum
import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any, cast

import numpy as np

from src.shared.python.contracts import ContractViolationError

SYMMETRY_ATOL = 1.0e-12


class R11bContractError(ContractViolationError):
    """Base fail-closed error for the R11b linearised-chain gate."""

    def __init__(self, message: str, value: Any = None) -> None:
        super().__init__("r11b-contract", message, value)


class R11bNumericHygieneError(R11bContractError):
    """bool/NaN/±Inf/int53/object-or-ragged input rejected."""


class R11bNestingDepthError(R11bContractError):
    """Cyclic or deeper-than-16 nested container payload rejected."""


class R11bTopologyConflictError(R11bContractError):
    """GS3DX "Rigid Shaft" export unreconciled to the R6 revolute chain."""


class R11bToleranceLooseningError(R11bContractError):
    """A parity tolerance wider than the canonical R6 tolerance."""


class R11bSpectralInstabilityError(R11bContractError):
    """Mass not SPD, or an active companion eigenvalue."""


class R11bParityFailureError(R11bContractError):
    """Strict-mode raise when the Simscape chain breaches an R6 bound."""


class R11bGateStatus(str, enum.Enum):
    """Tri-state host-gate outcome for an R11b chain evaluation."""

    SKIPPED_HOST_UNAVAILABLE = "skipped_host_unavailable"
    VERIFIED = "verified"
    FAILED_PARITY = "failed_parity"


_RIGID_SHAFT_KEY = "rigidshaft"


def normalise_native_body_name(name: str) -> str:
    """Return the casefolded, decoration-free form of a native body name.

    The GS3DX export, the MuJoCo loader (``endswith("Rigid Shaft")``) and the
    URDF exchange all accept decorated spellings of the same body, so the
    reconciliation gate must match the normalised form: the block path
    (``Model/Club/Rigid Shaft``), separators, casing and a trailing numeric
    suffix (``Rigid Shaft_1``) carry no meaning.
    """
    leaf = name.rstrip("/ ").rsplit("/", 1)[-1]
    tokens = [tok for tok in re.split(r"[^0-9a-z]+", leaf.casefold()) if tok]
    if len(tokens) > 1 and tokens[-1].isdigit():
        tokens.pop()
    return re.sub(r"\d+$", "", "".join(tokens))


def _hygiene_float(value: Any, field: str, bounds: tuple | None = None) -> float:
    real = (int, float, np.integer, np.floating)
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, real):
        raise R11bNumericHygieneError(f"{field} is not a plain real number", value)
    if isinstance(value, (int, np.integer)) and abs(int(value)) > 2**53:
        raise R11bNumericHygieneError(f"{field} exceeds int53 exactness", value)
    out = float(value)
    if not math.isfinite(out) or abs(out) > 1.0e150:
        raise R11bNumericHygieneError(f"{field} needs finite magnitude < 1e150", value)
    if bounds is not None and not bounds[0] <= out <= bounds[1]:
        raise R11bContractError(f"{field} outside SI bounds {bounds!r}", out)
    return out + 0.0


def _walk_container_safe(obj: Any, seen: set[int], depth: int, rect: str) -> None:
    if depth > 16:
        raise R11bNestingDepthError("nesting exceeds depth 16", depth)
    if not isinstance(obj, (list, tuple, set, frozenset, dict)):
        return
    if id(obj) in seen:
        raise R11bNestingDepthError("self-referential container cycle", obj)
    seen.add(id(obj))
    kids = list(obj.items()) if isinstance(obj, Mapping) else list(obj)
    if rect and not kids:
        raise R11bNumericHygieneError(f"{rect} has an empty axis", None)
    if rect:
        nested = [isinstance(k, (list, tuple)) for k in kids]
        if any(nested) != all(nested) or (any(nested) and len({*map(len, kids)}) > 1):
            raise R11bNumericHygieneError(f"{rect} is ragged", None)
    for kid in kids:
        _walk_container_safe(kid, seen, depth + 1, rect)
    seen.discard(id(obj))


@dataclass(frozen=True)
class R11bParityTolerancesV1:
    """Anti-loosening lock over the canonical R6 parity tolerances."""

    max_tip_deflection_err_m: float = 2.0e-3
    max_freq_rel_err: float = 1.0e-2
    max_param_ident_abs: float = 1.0e-12
    max_joint_axis_abs: float = 1.0e-9

    def __post_init__(self) -> None:
        flds = self.__dataclass_fields__
        for name in flds:
            limit = cast(float, flds[name].default)
            checked = _hygiene_float(getattr(self, name), name)
            if not 0.0 <= checked <= limit:
                raise R11bToleranceLooseningError(f"{name} beyond R6", checked)
            object.__setattr__(self, name, checked)


@dataclass(frozen=True)
class R11bChainSpecV1:
    """One exported N-DOF revolute spring-damper shaft chain (SI, z_up_rh)."""

    engine_id: str
    frame_id: str
    units: str
    matlab_release: str | None
    native_body_name: str
    reconciled_r6_revolute_chain: bool
    segment_lengths_m: tuple[float, ...]
    segment_masses_kg: tuple[float, ...]
    segment_inertias_kgm2: tuple[tuple[tuple[float, float, float], ...], ...]
    joint_axes: tuple[tuple[float, float, float], ...]
    mass_matrix: np.ndarray
    damping_matrix: np.ndarray
    stiffness_matrix: np.ndarray
    tip_deflection_m: float

    @staticmethod
    def _check_real_leaves(probe: np.ndarray, field: str) -> None:
        """Reject bool, string and object leaves before the numeric cast."""
        for leaf in probe.ravel().tolist():
            if isinstance(leaf, (bool, np.bool_)) or not isinstance(
                leaf, (int, float, np.integer, np.floating)
            ):
                raise R11bNumericHygieneError(
                    f"{field} leaf {type(leaf).__name__} is not a plain real", leaf
                )

    @staticmethod
    def validate_matrix(matrix: Any, *, field: str) -> np.ndarray:
        """Return a read-only finite 2-D ``<f8`` copy; raise on bad input.

        An ``ndarray`` must already carry a real numeric dtype; any other
        payload is probed as ``object`` first so string and bool leaves raise
        ``R11bNumericHygieneError`` instead of a bare ``ValueError`` from the
        cast.
        """
        _walk_container_safe(matrix, set(), 0, field)
        probe: np.ndarray
        if isinstance(matrix, np.ndarray):
            if (
                matrix.dtype == object
                or matrix.dtype == np.bool_
                or np.iscomplexobj(matrix)
            ):
                raise R11bNumericHygieneError(
                    f"{field} dtype {matrix.dtype} not numeric"
                )
            probe = matrix
        else:
            probe = np.asarray(matrix, dtype=object)
        if probe.ndim != 2:
            raise R11bNumericHygieneError(f"{field} must be 2-D", probe.ndim)
        R11bChainSpecV1._check_real_leaves(probe, field)
        try:
            arr = np.ascontiguousarray(probe, dtype="<f8")
        except (TypeError, ValueError, OverflowError) as exc:
            raise R11bNumericHygieneError(f"{field} not convertible to <f8") from exc
        if arr.size == 0 or not bool(np.isfinite(arr).all()):
            raise R11bNumericHygieneError(f"{field} empty or holding NaN/±Inf")
        if float(np.max(np.abs(arr))) > 1.0e150:
            raise R11bNumericHygieneError(f"{field} exceeds the 1e150 guard")
        arr = np.ascontiguousarray(np.where(arr == 0.0, 0.0, arr), dtype="<f8")
        arr.flags.writeable = False
        return arr

    @staticmethod
    def validate_metadata(metadata: Any) -> None:
        """Raise on cyclic, over-deep or numerically unsafe metadata."""
        _walk_container_safe(metadata, set(), 0, "")

    def __post_init__(self) -> None:
        body = self.native_body_name
        if self.engine_id not in ("mujoco", "simscape"):
            raise R11bContractError("engine_id not mujoco|simscape", self.engine_id)
        if self.frame_id != "z_up_rh" or self.units != "SI":
            raise R11bContractError("chain needs z_up_rh frame, SI units", None)
        if type(self.reconciled_r6_revolute_chain) is not bool:
            raise R11bContractError("reconciled flag needs bool", None)
        if not isinstance(body, str) or not body:
            raise R11bContractError("native_body_name needs a str", None)
        if self.engine_id == "simscape" or self.matlab_release is not None:
            if self.matlab_release != "R2025b":
                raise R11bContractError("matlab_release must pin R2025b", None)
        seg_l, seg_m = self.segment_lengths_m, self.segment_masses_kg
        lengths = tuple(_hygiene_float(v, "seg_len", (0.02, 1.5)) for v in seg_l)
        masses = tuple(_hygiene_float(v, "seg_mass", (1.0e-4, 2.0)) for v in seg_m)
        n, axes, inertias = len(lengths), self.joint_axes, self.segment_inertias_kgm2
        if not 2 <= n <= 32 or (len(masses), len(axes), len(inertias)) != (n, n, n):
            raise R11bContractError(f"DOF/segment counts invalid at n={n}", n)
        _hygiene_float(sum(lengths), "shaft_length_m", (0.50, 1.35))
        if (
            self.engine_id == "simscape"
            and not self.reconciled_r6_revolute_chain
            and normalise_native_body_name(body) == _RIGID_SHAFT_KEY
        ):
            raise R11bTopologyConflictError(
                "Rigid Shaft unreconciled to R6 chain", body
            )
        unit_axes: list[tuple[float, ...]] = []
        for axis in axes:
            vec = tuple(_hygiene_float(v, "joint_axis") for v in axis)
            if len(vec) != 3 or abs(math.hypot(*vec) - 1.0) > SYMMETRY_ATOL:
                raise R11bContractError("joint axes must be unit 3-vectors", vec)
            unit_axes.append(vec)
        tensors = tuple(
            tuple(tuple(row) for row in self._validate_inertia(t, i).tolist())
            for i, t in enumerate(inertias)
        )
        mass = self.validate_matrix(self.mass_matrix, field="mass_matrix")
        damp = self.validate_matrix(self.damping_matrix, field="damping_matrix")
        stiff = self.validate_matrix(self.stiffness_matrix, field="stiffness_matrix")
        for name, mat in (("mass", mass), ("damping", damp), ("stiffness", stiff)):
            if mat.shape != (n, n):
                raise R11bContractError(f"{name}_matrix must be ({n}, {n})", mat.shape)
            if float(np.max(np.abs(mat - mat.T))) > SYMMETRY_ATOL:
                raise R11bContractError(f"{name}_matrix not symmetric to 1e-12")
        _spectral_metrics(mass, damp, stiff)
        if float(np.linalg.eigvalsh(stiff)[0]) < 10.0:
            raise R11bContractError("clamped-base K needs λmin ≥ 10 N·m/rad")
        dmin = float(np.linalg.eigvalsh(damp)[0])
        if dmin < -SYMMETRY_ATOL or float(np.max(damp)) > 200.0:
            raise R11bContractError("damping needs PSD with max ≤ 200 N·m·s/rad")
        tip = _hygiene_float(self.tip_deflection_m, "tip_deflection_m", (0.0, 0.5))
        object.__setattr__(self, "segment_lengths_m", lengths)
        object.__setattr__(self, "segment_masses_kg", masses)
        object.__setattr__(self, "segment_inertias_kgm2", tensors)
        object.__setattr__(self, "joint_axes", tuple(unit_axes))
        object.__setattr__(self, "tip_deflection_m", tip)
        object.__setattr__(self, "mass_matrix", mass)
        object.__setattr__(self, "damping_matrix", damp)
        object.__setattr__(self, "stiffness_matrix", stiff)

    @staticmethod
    def _validate_inertia(inertia: Any, index: int) -> np.ndarray:
        mat = R11bChainSpecV1.validate_matrix(inertia, field=f"inertia[{index}]")
        if mat.shape != (3, 3) or float(np.max(np.abs(mat - mat.T))) > SYMMETRY_ATOL:
            raise R11bContractError(f"inertia {index} needs a symmetric 3x3", mat.shape)
        for v in np.linalg.eigvalsh(mat):
            _hygiene_float(float(v), f"seg_{index}_principal_inertia", (1.0e-8, 1.0))
        return mat


def _spectral_metrics(
    mass: np.ndarray, damp: np.ndarray, stiff: np.ndarray
) -> tuple[float, tuple[float, ...], tuple[float, ...]]:
    """(max Re λ of the companion, undamped, damped) frequencies in Hz."""
    try:
        chol = np.linalg.cholesky(mass)
    except np.linalg.LinAlgError as exc:
        raise R11bSpectralInstabilityError("mass matrix is not SPD") from exc
    if float(np.linalg.eigvalsh(mass)[0]) < 1.0e-9:
        raise R11bSpectralInstabilityError("mass needs λmin ≥ 1e-9 kg·m²")
    n = mass.shape[0]
    mk, mc = -np.linalg.solve(mass, stiff), -np.linalg.solve(mass, damp)
    companion = np.block([[np.zeros((n, n)), np.eye(n)], [mk, mc]])
    lam = np.linalg.eigvals(companion)
    mu = np.linalg.eigvalsh(np.linalg.solve(chol, np.linalg.solve(chol, stiff).T).T)
    two_pi = 2.0 * math.pi
    w = np.sqrt(np.clip(mu, 0.0, None)) / two_pi
    undamped = tuple(sorted(v + 0.0 for v in w))
    damped = tuple(sorted(im / two_pi for im in lam.imag if im > 1.0e-9))
    max_real = float(lam.real.max()) + 0.0
    if max_real > 1.0e-12:
        raise R11bSpectralInstabilityError("companion has Re(λ) > 1e-12", max_real)
    if float(damp.max()) > 0.0 and max_real >= 0.0:
        raise R11bSpectralInstabilityError("damped chain needs Re(λ) < 0", max_real)
    return max_real, undamped, damped


def _metrics_of(
    chain: R11bChainSpecV1,
) -> tuple[float, tuple[float, ...], tuple[float, ...]]:
    m, c, k = chain.mass_matrix, chain.damping_matrix, chain.stiffness_matrix
    return _spectral_metrics(m, c, k)


@dataclass(frozen=True)
class R11bChainGateReceiptV1:
    """Immutable, SHA-256-sealed outcome of one R11b gate evaluation."""

    status: R11bGateStatus
    passed: bool
    max_real_eig: float
    undamped_f_hz: tuple[float, ...]
    damped_f_hz: tuple[float, ...]
    tip_deflection_err_m: float | None
    freq_rel_err_max: float | None
    param_abs_err: float | None
    tolerances: R11bParityTolerancesV1
    violations: tuple[str, ...]
    evidence_sha256: str
    receipt_sha256: str

    def to_canonical_json(self) -> str:
        """Return sorted-key JSON of the receipt with the seal field blanked."""
        body = asdict(replace(self, receipt_sha256=""))
        return json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)


def seal_r11b_receipt_sha256(receipt: R11bChainGateReceiptV1) -> str:
    """RFC-8259 SHA-256 over the receipt's sorted-key canonical JSON."""
    return hashlib.sha256(receipt.to_canonical_json().encode("utf-8")).hexdigest()


def _chain_evidence(chain: R11bChainSpecV1) -> dict[str, Any]:
    """Return the chain fields one parity comparison actually consumes.

    Every field read by ``_parity_violations`` — the three system matrices, the
    segment lengths, masses and inertia tensors, the joint axes and the tip
    deflection — is included, so rewriting any compared quantity changes the
    digest.
    """
    return {
        "engine_id": chain.engine_id,
        "native_body_name": chain.native_body_name,
        "reconciled_r6_revolute_chain": chain.reconciled_r6_revolute_chain,
        "segment_lengths_m": list(chain.segment_lengths_m),
        "segment_masses_kg": list(chain.segment_masses_kg),
        "segment_inertias_kgm2": [
            [list(row) for row in tensor] for tensor in chain.segment_inertias_kgm2
        ],
        "joint_axes": [list(axis) for axis in chain.joint_axes],
        "mass_matrix": chain.mass_matrix.tolist(),
        "damping_matrix": chain.damping_matrix.tolist(),
        "stiffness_matrix": chain.stiffness_matrix.tolist(),
        "tip_deflection_m": chain.tip_deflection_m,
    }


def evidence_r11b_chain_sha256(
    simscape_chain: R11bChainSpecV1 | None, mujoco_ref: R11bChainSpecV1
) -> str:
    """RFC-8259 SHA-256 over both chains' compared evidence (an absent export is marked)."""
    payload = {
        "simscape": None if simscape_chain is None else _chain_evidence(simscape_chain),
        "mujoco": _chain_evidence(mujoco_ref),
    }
    body = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def verify_r11b_chain_receipt(
    receipt: R11bChainGateReceiptV1,
    *,
    simscape_chain: R11bChainSpecV1 | None = None,
    mujoco_ref: R11bChainSpecV1 | None = None,
) -> None:
    """Verify the seal, and recompute the verdict against the chains when given.

    Seal-only call: the receipt must be unsealed from its own canonical JSON
    and internally consistent (``passed``/``status``/margins/``violations``),
    which is all an unkeyed digest can enforce on its own. Supplying
    ``mujoco_ref`` (with ``simscape_chain=None`` meaning "no export", i.e. a
    SKIPPED receipt) additionally recomputes the evidence digest, the spectrum
    and every margin and violation label from the chains themselves, so a
    rewritten-and-re-sealed receipt raises ``R11bContractError``.
    """
    if type(receipt) is not R11bChainGateReceiptV1:
        raise R11bContractError("receipt needs the sealed receipt type")
    if receipt.receipt_sha256 != seal_r11b_receipt_sha256(receipt):
        raise R11bContractError("receipt_sha256 does not seal the canonical JSON")
    tol, param = receipt.tolerances, receipt.param_abs_err
    tip, freq = receipt.tip_deflection_err_m, receipt.freq_rel_err_max
    derived_pass = False
    if tip is not None and freq is not None and param is not None:
        m1 = tip - tol.max_tip_deflection_err_m
        m2 = freq - tol.max_freq_rel_err
        margins = (
            m1,
            m2,
            param - tol.max_param_ident_abs,
            receipt.max_real_eig - 1.0e-12,
        )
        derived_pass = not receipt.violations and max(margins) <= 0.0
    if receipt.passed is not derived_pass:
        raise R11bContractError("'passed' disagrees with recompute", receipt.passed)
    if receipt.passed != (receipt.status is R11bGateStatus.VERIFIED):
        raise R11bContractError("status/passed disagree", receipt.status)
    if tip is None and receipt.status is not R11bGateStatus.SKIPPED_HOST_UNAVAILABLE:
        raise R11bContractError("a parity-less receipt must be SKIPPED", receipt.status)
    if mujoco_ref is None:
        return
    digest = evidence_r11b_chain_sha256(simscape_chain, mujoco_ref)
    if receipt.evidence_sha256 != digest:
        raise R11bContractError("evidence digest does not cover these chains", digest)
    chain = mujoco_ref if simscape_chain is None else simscape_chain
    max_real, undamped, damped = _metrics_of(chain)
    spectrum = (receipt.max_real_eig, receipt.undamped_f_hz, receipt.damped_f_hz)
    if spectrum != (max_real, undamped, damped):
        raise R11bContractError("spectrum disagrees with the recompute", spectrum)
    if simscape_chain is None:
        if receipt.status is not R11bGateStatus.SKIPPED_HOST_UNAVAILABLE:
            raise R11bContractError("no export supplied but receipt is not SKIPPED")
        skipped = (receipt.tip_deflection_err_m, receipt.freq_rel_err_max)
        skipped_all = skipped + (receipt.param_abs_err,)
        if skipped_all != (None, None, None) or receipt.violations:
            raise R11bContractError("SKIPPED margins disagree with the recompute")
        return
    violations, tip, freq, param, _axis = _parity_violations(
        simscape_chain, mujoco_ref, tol
    )
    status = R11bGateStatus.FAILED_PARITY if violations else R11bGateStatus.VERIFIED
    if (receipt.tip_deflection_err_m, receipt.freq_rel_err_max) != (tip, freq):
        raise R11bContractError("margins disagree with the recompute", (tip, freq))
    if (receipt.param_abs_err, receipt.status) != (param, status):
        raise R11bContractError("param/status disagree with the recompute", param)
    if receipt.violations != violations:
        raise R11bContractError("violations disagree with the recompute", violations)


def _parity_violations(
    sim: R11bChainSpecV1, ref: R11bChainSpecV1, tol: R11bParityTolerancesV1
) -> tuple[tuple[str, ...], float, float, float, float]:
    def delta(a: Any, b: Any) -> float:
        d = np.abs(np.asarray(a, "<f8") - np.asarray(b, "<f8"))
        return float(np.max(d)) + 0.0

    violations: list[str] = []
    sa = (
        sim.mass_matrix,
        sim.damping_matrix,
        sim.stiffness_matrix,
        np.asarray(sim.segment_inertias_kgm2, "<f8"),
    )
    sb = (sim.segment_lengths_m, sim.segment_masses_kg)
    ra = (
        ref.mass_matrix,
        ref.damping_matrix,
        ref.stiffness_matrix,
        np.asarray(ref.segment_inertias_kgm2, "<f8"),
    )
    rb = (ref.segment_lengths_m, ref.segment_masses_kg)
    param = max(delta(x, y) for x, y in zip(sa + sb, ra + rb, strict=True))
    axis = delta(sim.joint_axes, ref.joint_axes)
    tip = abs(sim.tip_deflection_m - ref.tip_deflection_m) + 0.0
    _, s_f0, s_fd = _metrics_of(sim)
    _, r_f0, r_fd = _metrics_of(ref)
    freq_err = 0.0
    for lab, fs, fr in (("undamped", s_f0, r_f0), ("damped", s_fd, r_fd)):
        for mode in range(min(2, len(fs), len(fr))):
            rel = abs(fs[mode] - fr[mode]) / fr[mode]
            freq_err = max(freq_err, rel)
            if rel > tol.max_freq_rel_err:
                violations.append(f"{lab}_mode_{mode + 1}_rel_err={rel:.3e}")
    if param > tol.max_param_ident_abs:
        violations.append(f"param_identity_err={param:.3e}")
    if axis > tol.max_joint_axis_abs:
        violations.append(f"joint_axis_err={axis:.3e}")
    if tip > tol.max_tip_deflection_err_m:
        violations.append(f"tip_deflection_err={tip:.3e}")
    return tuple(violations), tip, freq_err, param, axis


def evaluate_r11b_simscape_chain_gate(
    simscape_chain: R11bChainSpecV1 | None,
    mujoco_ref: R11bChainSpecV1,
    *,
    host_r2025b_available: bool,
    strict: bool = False,
) -> R11bChainGateReceiptV1:
    """Gate one exported Simscape chain against the MuJoCo R6 reference.

    Post: an immutable receipt sealing both the margins and the digest of the
    compared chain evidence; ``verify_r11b_chain_receipt`` recomputes the
    verdict from those chains, so a rewritten margin is detected.
    """
    if type(host_r2025b_available) is not bool or type(strict) is not bool:
        raise R11bContractError("host/strict flags need plain bools", None)
    if getattr(mujoco_ref, "engine_id", "") != "mujoco":
        raise R11bContractError("mujoco_ref needs engine_id 'mujoco'", None)
    chain: R11bChainSpecV1 = mujoco_ref
    status = R11bGateStatus.SKIPPED_HOST_UNAVAILABLE
    par: tuple[tuple[str, ...], float, float, float, float] | None = None
    if simscape_chain is None:
        if host_r2025b_available:
            raise R11bContractError("R2025b host but no chain export")
    else:
        if getattr(simscape_chain, "engine_id", "") != "simscape":
            raise R11bContractError("simscape_chain needs engine_id 'simscape'", None)
        if simscape_chain.mass_matrix.shape != mujoco_ref.mass_matrix.shape:
            raise R11bContractError("chains must share one DOF count", None)
        chain = simscape_chain
        par = _parity_violations(chain, mujoco_ref, R11bParityTolerancesV1())
        if par[0] and strict:
            raise R11bParityFailureError("; ".join(par[0]), None)
        status = R11bGateStatus.FAILED_PARITY if par[0] else R11bGateStatus.VERIFIED
    max_real, undamped, damped = _metrics_of(chain)
    ok = par is not None and not par[0]
    e0 = (par[1], par[2], par[3]) if par else (None, None, None)
    vals: tuple[Any, ...] = (status, ok, max_real, undamped, damped) + e0
    vals += (
        R11bParityTolerancesV1(),
        par[0] if par else (),
        evidence_r11b_chain_sha256(simscape_chain, mujoco_ref),
        "",
    )
    receipt = R11bChainGateReceiptV1(*vals)
    return replace(receipt, receipt_sha256=seal_r11b_receipt_sha256(receipt))
