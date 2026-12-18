"""Small-export operator provenance and two-track residual gate for UpstreamDrift#12583."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
import hashlib
import hmac
import json
import math
import re
from typing import Any

import numpy as np

EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
SCHEMA_ID = "nsx55_operator_gate_receipt_v1"
TRACK_EXPORTED = "SNAPSHOT_EXPORTED_R2025B"
TRACK_DEFERRED = "DEFERRED_VALIDATION"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_RELPATH = re.compile(r"^[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)*$")
_DEFERRED = {"MATLAB_R2025B_UNAVAILABLE", "EXPORTED_SNAPSHOT_NOT_PROVISIONED"}


class Nsx55OperatorContractError(ValueError):
    """Base contract error for NSX-55 small-export operator gate."""


class Nsx55ProvenanceQuarantineError(Nsx55OperatorContractError):
    """Raised when provenance, path, digest, or synthetic origin fails quarantine."""


class Nsx55SingularOperatorError(Nsx55OperatorContractError):
    """Raised when M or J_c violates symmetry, SPD, or conditioning bounds."""


class Nsx55DeferredContractError(Nsx55OperatorContractError):
    """Raised when Track B DV-12583 deferral metadata or exclusivity is invalid."""


class Nsx55ToleranceWideningError(Nsx55OperatorContractError):
    """Raised when tolerance ceilings are widened beyond canonical bounds."""


@dataclass(frozen=True, slots=True)
class Nsx55ToleranceCeilingsV1:
    """Non-widening residual ceilings for Track A operator conformance."""

    max_projector_orthogonality_inf: float = 1.0e-12
    max_nullspace_task_leak_l2: float = 1.0e-10
    max_zvcf_affine_closure_inf: float = 1.0e-10
    max_kinematic_constraint_inf: float = 1.0e-10


@dataclass(frozen=True, slots=True)
class Nsx55ProvenanceV1:
    """Provenance metadata for an R2025b closed-loop Simscape export or deferral."""

    matlab_release: str
    adapter_origin: str
    slx_relpath: str
    slx_sha256: str
    export_sha256: str | None
    frame_id: str = "z_up_rh"
    units: str = "SI"


@dataclass(frozen=True, slots=True)
class Nsx55OperatorBundleV1:
    """Raw float64 bundle in SI / z_up_rh: M v_dot + h = B tau + J_c^T lambda."""

    mass_matrix: np.ndarray
    bias_h: np.ndarray
    jacobian_c: np.ndarray
    jdot_c_v: np.ndarray
    actuation_b: np.ndarray
    tau: np.ndarray
    a_exported: np.ndarray
    u_null_probe: np.ndarray


@dataclass(frozen=True, slots=True)
class Nsx55OperatorGateReceiptV1:
    """Immutable, RFC-8259 SHA-256 sealed gate receipt."""

    schema_id: str
    track: str
    conformance_passed: bool
    epic_12583_evidence_satisfied: bool
    a_ztcf: tuple[float, ...] | None = None
    a_zvcf: tuple[float, ...] | None = None
    projector_orthogonality_inf: float | None = None
    nullspace_task_leak_l2: float | None = None
    zvcf_affine_closure_inf: float | None = None
    kinematic_constraint_inf: float | None = None
    failure_reasons: tuple[str, ...] = ()
    receipt_sha256: str = ""
    # Provenance the verdict is bound to (sealed with the metrics): which export,
    # of which .slx, with which operator arrays.
    slx_relpath: str = ""
    slx_sha256: str = ""
    export_sha256: str | None = None
    operator_sha256: str | None = None
    # Ceilings the Track A verdict was judged under, in Nsx55ToleranceCeilingsV1
    # field order; sealed so the verifier can recompute the verdict.
    ceilings: tuple[float, ...] | None = None


def _cz(value: float) -> float:
    v = float(value)
    return 0.0 if v == 0.0 else v


def _req_scalar(raw: Any, name: str) -> float:
    ok_t = isinstance(raw, (int, float, np.integer, np.floating))
    if isinstance(raw, (bool, np.bool_)) or not ok_t:
        raise Nsx55OperatorContractError(f"{name} must be a real non-bool scalar")
    try:
        val = float(raw)
    except OverflowError as exc:
        raise Nsx55OperatorContractError(f"{name} outside float64 range") from exc
    if not math.isfinite(val):
        raise Nsx55OperatorContractError(f"{name} must be finite")
    return _cz(val)


def _req_arr(raw: Any, name: str, ndim: int) -> np.ndarray:
    if isinstance(raw, (bool, np.bool_)):
        raise Nsx55OperatorContractError(f"{name} must not be boolean")
    try:
        arr0 = raw if isinstance(raw, np.ndarray) else np.asarray(raw)
    except (ValueError, TypeError) as exc:
        raise Nsx55OperatorContractError(f"{name} is not a rectangular array") from exc
    if arr0.dtype.kind in {"b", "O", "c", "U", "S", "V"}:
        raise Nsx55OperatorContractError(f"{name} has disallowed dtype {arr0.dtype}")
    arr = np.array(arr0, dtype=np.float64, copy=True)
    bad = arr.ndim != ndim or min(arr.shape, default=0) <= 0
    if bad or not np.all(np.isfinite(arr)):
        raise Nsx55OperatorContractError(f"{name} must be finite non-empty {ndim}D")
    arr.setflags(write=False)
    return arr


def _sha256(mapping: dict[str, Any]) -> str:
    txt = json.dumps(mapping, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def _seal(rec: Nsx55OperatorGateReceiptV1) -> Nsx55OperatorGateReceiptV1:
    payload = asdict(rec)
    payload.pop("receipt_sha256")
    return replace(rec, receipt_sha256=_sha256(payload))


def _hex64_ok(val: object) -> bool:
    return isinstance(val, str) and bool(_HEX64.fullmatch(val)) and val != EMPTY_SHA256


def _operator_digest(arrays: list[np.ndarray]) -> str:
    """SHA-256 over the operator arrays (name order, shape, float64 bytes)."""
    h = hashlib.sha256()
    for arr in arrays:
        h.update(repr(arr.shape).encode("ascii"))
        h.update(np.ascontiguousarray(arr, dtype="<f8").tobytes())
    return h.hexdigest()


def _relpath_ok(rel: object) -> bool:
    """Allow-listed repo-relative ``.slx`` path (no URL, absolute, drive or ``..``)."""
    if not isinstance(rel, str):
        return False
    lo = rel.lower()
    bad_p = not rel.endswith(".slx") or rel.startswith("/") or "\\" in rel
    bad_u = any(s in lo for s in ("file://", "/users/", "/home/")) or ".." in rel.split(
        "/"
    )
    bad_p = bad_p or not _RELPATH.fullmatch(rel)  # allow-list: rejects URLs, spaces
    return not (bad_p or bad_u or (len(rel) >= 2 and rel[1] == ":"))


def _validate_provenance(prov: Nsx55ProvenanceV1, track: str) -> None:
    if not isinstance(prov, Nsx55ProvenanceV1):
        raise Nsx55ProvenanceQuarantineError("provenance must be Nsx55ProvenanceV1")
    strs = (prov.matlab_release, prov.adapter_origin, prov.slx_relpath, prov.slx_sha256)
    if not all(isinstance(v, str) for v in strs) or not (
        prov.export_sha256 is None or isinstance(prov.export_sha256, str)
    ):
        raise Nsx55ProvenanceQuarantineError("provenance fields must be strings")
    if (prov.matlab_release, prov.frame_id, prov.units) != ("R2025b", "z_up_rh", "SI"):
        raise Nsx55ProvenanceQuarantineError("Expected R2025b, z_up_rh, and SI")
    if not prov.adapter_origin.strip() or "synthetic" in prov.adapter_origin.lower():
        raise Nsx55ProvenanceQuarantineError("Synthetic or empty origin quarantined")
    if not _relpath_ok(prov.slx_relpath):
        raise Nsx55ProvenanceQuarantineError(
            f"Invalid repo-relative .slx path: {prov.slx_relpath}"
        )
    if not _hex64_ok(prov.slx_sha256):
        raise Nsx55ProvenanceQuarantineError("Invalid or empty slx_sha256")
    if track == TRACK_EXPORTED and not _hex64_ok(prov.export_sha256):
        raise Nsx55ProvenanceQuarantineError("Track A requires valid export_sha256")
    if track == TRACK_DEFERRED and prov.export_sha256 is not None:
        raise Nsx55ProvenanceQuarantineError("Track B requires export_sha256=None")


_REASON_CODES = (
    "PROJECTOR_ORTHOGONALITY_EXCEEDED",
    "NULLSPACE_TASK_LEAK_EXCEEDED",
    "ZVCF_AFFINE_CLOSURE_EXCEEDED",
    "KINEMATIC_CONSTRAINT_EXCEEDED",
)


def _failure_reasons(
    metrics: tuple[float, ...], ceilings: tuple[float, ...]
) -> tuple[str, ...]:
    """Reason codes for metrics above their ceilings (ceiling field order)."""
    if len(metrics) != len(_REASON_CODES) or len(ceilings) != len(_REASON_CODES):
        raise Nsx55OperatorContractError("expected four metrics and four ceilings")
    pairs = zip(_REASON_CODES, metrics, ceilings, strict=True)
    return tuple(code for code, m, c in pairs if m > c)


def _validate_ceilings(ceilings: Nsx55ToleranceCeilingsV1) -> None:
    if not isinstance(ceilings, Nsx55ToleranceCeilingsV1):
        raise Nsx55OperatorContractError("ceilings must be Nsx55ToleranceCeilingsV1")
    for k, lim in asdict(Nsx55ToleranceCeilingsV1()).items():
        val = _req_scalar(getattr(ceilings, k), k)
        if val <= 0.0 or val > lim:
            raise Nsx55ToleranceWideningError(f"{k}={val} violates (0, {lim}]")


def _unpack_bundle(b: Nsx55OperatorBundleV1) -> list[np.ndarray]:
    if not isinstance(b, Nsx55OperatorBundleV1):
        raise Nsx55OperatorContractError("operators must be Nsx55OperatorBundleV1")
    ndims = (2, 1, 2, 1, 2, 1, 1, 1)
    arrs = [
        _req_arr(getattr(b, f.name), f.name, d)
        for f, d in zip(fields(b), ndims, strict=True)
    ]
    m_mat, h_vec, j_c, jdot_v, b_mat, tau, a_exp, u_probe = arrs
    n_v, m_r, n_u = m_mat.shape[0], j_c.shape[0], b_mat.shape[1]
    if m_mat.shape != (n_v, n_v) or j_c.shape != (m_r, n_v) or not (1 <= m_r < n_v):
        raise Nsx55OperatorContractError("Invalid mass_matrix or jacobian_c shape")
    bad_v = h_vec.shape != (n_v,) or jdot_v.shape != (m_r,) or b_mat.shape != (n_v, n_u)
    if bad_v or tau.shape != (n_u,) or a_exp.shape != (n_v,) or u_probe.shape != (n_v,):
        raise Nsx55OperatorContractError("Inconsistent operator vector/actuation shape")
    if float(np.linalg.norm(m_mat - m_mat.T, ord=np.inf)) > 1.0e-12:
        raise Nsx55SingularOperatorError("mass_matrix symmetry residual exceeds 1e-12")
    min_eig = float(np.linalg.eigvalsh(0.5 * (m_mat + m_mat.T))[0])
    if min_eig <= 0.0 or float(np.linalg.cond(m_mat, 2)) > 1.0e10:
        raise Nsx55SingularOperatorError("mass_matrix is not well-conditioned SPD")
    if float(np.linalg.svd(j_c, compute_uv=False)[-1]) <= 1.0e-10:
        raise Nsx55SingularOperatorError("jacobian_c is rank-deficient")
    return arrs


def evaluate_nsx55_operator_gate(
    *,
    track: str,
    provenance: Nsx55ProvenanceV1,
    operators: Nsx55OperatorBundleV1 | None,
    ceilings: Nsx55ToleranceCeilingsV1 = Nsx55ToleranceCeilingsV1(),
    catalog_id: str | None = None,
    deferred_reason: str | None = None,
    requires_owner_workstation_r2025b: bool = False,
) -> Nsx55OperatorGateReceiptV1:
    """Evaluate Track A operator closure or Track B DV-12583 deferral contract."""
    if not isinstance(track, str) or track not in {TRACK_EXPORTED, TRACK_DEFERRED}:
        raise Nsx55OperatorContractError(f"Unknown track: {track}")
    _validate_ceilings(ceilings)
    _validate_provenance(provenance, track)
    if track == TRACK_DEFERRED:
        bad_r = not isinstance(deferred_reason, str) or deferred_reason not in _DEFERRED
        bad_d = catalog_id != "DV-12583" or bad_r
        if bad_d or not requires_owner_workstation_r2025b or operators is not None:
            raise Nsx55DeferredContractError("Invalid DV-12583 deferred contract")
        return _seal(
            Nsx55OperatorGateReceiptV1(
                SCHEMA_ID,
                track,
                True,
                False,
                slx_relpath=provenance.slx_relpath,
                slx_sha256=provenance.slx_sha256,
            )
        )
    if operators is None:
        raise Nsx55OperatorContractError("Track A requires non-None operators")
    arrays = _unpack_bundle(operators)
    m_mat, h_vec, j_c, jdot_v, b_mat, tau, a_exp, u_probe = arrays
    m_inv = np.linalg.inv(m_mat)
    g_inv = np.linalg.inv(j_c @ m_inv @ j_c.T)
    p_mat = np.eye(m_mat.shape[0], dtype=np.float64) - m_inv @ j_c.T @ g_inv @ j_c
    h_op = p_mat @ m_inv
    a_ztcf = -h_op @ h_vec - m_inv @ j_c.T @ g_inv @ jdot_v
    a_zvcf = h_op @ b_mat @ tau
    mats = (p_mat @ p_mat - p_mat, m_mat @ p_mat - p_mat.T @ m_mat, j_c @ p_mat)
    proj_inf = _cz(max(float(np.linalg.norm(x, ord=np.inf)) for x in mats))
    leak_l2 = _cz(float(np.linalg.norm(j_c @ (p_mat @ u_probe), ord=2)))
    aff_inf = _cz(float(np.linalg.norm((a_ztcf + a_zvcf) - a_exp, ord=np.inf)))
    kin_inf = _cz(float(np.linalg.norm(j_c @ (a_ztcf + a_zvcf) + jdot_v, ord=np.inf)))
    ceil_t = tuple(_req_scalar(v, k) for k, v in asdict(ceilings).items())
    reasons = _failure_reasons((proj_inf, leak_l2, aff_inf, kin_inf), ceil_t)
    passed = not reasons
    ztcf_t = tuple(_cz(v) for v in a_ztcf.tolist())
    zvcf_t = tuple(_cz(v) for v in a_zvcf.tolist())
    rec = Nsx55OperatorGateReceiptV1(
        SCHEMA_ID,
        track,
        passed,
        passed,
        ztcf_t,
        zvcf_t,
        proj_inf,
        leak_l2,
        aff_inf,
        kin_inf,
        tuple(reasons),
        slx_relpath=provenance.slx_relpath,
        slx_sha256=provenance.slx_sha256,
        export_sha256=provenance.export_sha256,
        operator_sha256=_operator_digest(arrays),
        ceilings=ceil_t,
    )
    return _seal(rec)


def _accel_ok(vec: object, n_v: int | None) -> bool:
    if not isinstance(vec, tuple) or not vec or (n_v is not None and len(vec) != n_v):
        return False
    real = (isinstance(v, float) and math.isfinite(v) for v in vec)
    return all(real)


def _bindings_ok(r: Nsx55OperatorGateReceiptV1) -> bool:
    """Re-apply the evaluator's provenance and binding contracts to a sealed receipt.

    The seal is an unkeyed SHA-256, so it proves integrity, not authenticity: a
    hand-built receipt can be resealed by anyone. The verifier therefore rejects any
    receipt the evaluator could not have produced.
    """
    if not _relpath_ok(r.slx_relpath) or not _hex64_ok(r.slx_sha256):
        return False
    if r.track != TRACK_EXPORTED:
        return True  # Track B emptiness is checked by the deferred branch
    if not (_hex64_ok(r.export_sha256) and _hex64_ok(r.operator_sha256)):
        return False
    return _accel_ok(r.a_ztcf, None) and _accel_ok(r.a_zvcf, len(r.a_ztcf or ()))


def _verdict_consistent(r: Nsx55OperatorGateReceiptV1) -> bool:
    """Recompute the verdict from the sealed metrics and ceilings (fail closed)."""
    metrics = (
        r.projector_orthogonality_inf,
        r.nullspace_task_leak_l2,
        r.zvcf_affine_closure_inf,
        r.kinematic_constraint_inf,
    )
    if r.schema_id != SCHEMA_ID or not _bindings_ok(r):
        return False
    if r.track == TRACK_DEFERRED:
        empty = (r.a_ztcf, r.a_zvcf, r.ceilings, r.operator_sha256, r.export_sha256)
        return (
            r.conformance_passed is True
            and r.epic_12583_evidence_satisfied is False
            and all(v is None for v in (*metrics, *empty))
            and r.failure_reasons == ()
        )
    if r.track != TRACK_EXPORTED or not isinstance(r.ceilings, tuple):
        return False
    _validate_ceilings(Nsx55ToleranceCeilingsV1(*r.ceilings))
    vals = tuple(_req_scalar(v, "metric") for v in metrics)
    if any(v < 0.0 for v in vals):
        return False  # every residual is a norm, so a negative one is forged
    reasons = _failure_reasons(
        vals, tuple(_req_scalar(c, "ceiling") for c in r.ceilings)
    )
    passed = not reasons
    return (
        r.failure_reasons == reasons
        and r.conformance_passed is passed
        and r.epic_12583_evidence_satisfied is passed
    )


def verify_operator_gate_digest(receipt: Nsx55OperatorGateReceiptV1) -> bool:
    """Verify the receipt seal and recompute its verdict; False on any bad input.

    The seal is an unkeyed digest (integrity, not authenticity), so the receipt is
    also re-checked against every provenance, binding and metric contract.
    """
    if not isinstance(receipt, Nsx55OperatorGateReceiptV1) or not isinstance(
        receipt.receipt_sha256, str
    ):
        return False
    try:
        payload = asdict(receipt)
        payload.pop("receipt_sha256")
        if not hmac.compare_digest(_sha256(payload), receipt.receipt_sha256):
            return False
        return _verdict_consistent(receipt)
    except (TypeError, ValueError):
        return False
