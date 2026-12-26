"""Spatial inertia realizability, URDF-to-MJCF extent parity, and SE(3) gate."""

from __future__ import annotations

import hashlib
import hmac
import math
from dataclasses import replace
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from ._spatial_gate_contracts import (
    _FROMTO_AXIS_KINDS,
    _SI_INERTIA_CEILING_KGM2,
    _SMALLEST_NORMAL_M,
    _URDF_EXTENT_ARITY,
    _VALID_EXTENT_STATUSES,
    _VALID_GEOM_KINDS,
    EMPTY_SHA256,
    FRAME_ID,
    TOL,
    UNITS,
    ExtentConversionParityError,
    ExtentParityAudit,
    FloatingBasePoseAudit,
    HeldAssetBoundaryError,
    InertiaTriangleInequalityError,
    QuaternionManifoldError,
    RightHandedFrameError,
    SpatialGateContractError,
    SpatialInertiaAudit,
    SpatialRigorReceiptV1,
    _frobenius_norm,
    _is_held_16387,
    _nz,
    _real_array,
    _real_float,
    _req,
    _scaled_asymmetry,
    _validate_asset_relpath,
    _validate_repo_relative_asset_path,
)

__all__ = [
    "EMPTY_SHA256",
    "FRAME_ID",
    "TOL",
    "UNITS",
    "ExtentConversionParityError",
    "ExtentParityAudit",
    "FloatingBasePoseAudit",
    "HeldAssetBoundaryError",
    "InertiaTriangleInequalityError",
    "QuaternionManifoldError",
    "RightHandedFrameError",
    "SpatialGateContractError",
    "SpatialInertiaAudit",
    "SpatialRigorReceiptV1",
    "build_spatial_rigor_receipt",
    "compute_rotated_rotational_ke_j",
    "validate_floating_base_pose",
    "validate_spatial_inertia",
    "verify_spatial_receipt_digest",
    "verify_urdf_mjcf_extent_parity",
]


def _realizable_principal_moments(
    inertia: NDArray[np.float64], label: str
) -> tuple[float, float, float]:
    """Return ascending principal moments of a physically realizable inertia.

    A rigid body requires a positive-definite tensor (``lambda_1 > 0``) and the
    3D principal-moment triangle law ``lambda_1 + lambda_2 >= lambda_3``. Both
    are preconditions of any rotational-energy query, so every caller that uses
    an inertia tensor for physics checks them here. Symmetrization halves each
    product before summing so finite entries cannot overflow to ``inf``, and
    the triangle margin is evaluated as ``l1 - (l3 - l2)`` so the law stays
    meaningful for a near-lamina tensor.
    """
    try:
        with np.errstate(all="ignore"):
            eig = np.linalg.eigvalsh(0.5 * inertia + 0.5 * inertia.T)
    except np.linalg.LinAlgError as exc:
        raise SpatialGateContractError(
            f"{label} eigenvalues are not computable", label
        ) from exc
    l1, l2, l3 = float(eig[0]), float(eig[1]), float(eig[2])
    _req(
        math.isfinite(l1) and math.isfinite(l2) and math.isfinite(l3),
        f"{label} principal moments must be finite",
        val=(l1, l2, l3),
    )
    _req(
        l3 <= _SI_INERTIA_CEILING_KGM2,
        f"{label} principal moment {l3} exceeds the SI ceiling "
        f"{_SI_INERTIA_CEILING_KGM2}",
        val=l3,
    )
    _req(l1 > 0.0, f"{label} not SPD ({l1})", val=l1)
    margin = float(l1 - (l3 - l2))
    _req(
        math.isfinite(margin),
        f"{label} triangle margin must be finite",
        val=margin,
    )
    msg = f"3D inertia triangle inequality violated for {label}: {margin}"
    # Rigid-body triangle law is I1 + I2 >= I3; equality is a realizable planar
    # (thin-rod / lamina) boundary, so admit it within a purely relative bound.
    _req(margin >= -TOL * l3, msg, InertiaTriangleInequalityError, margin)
    return l1, l2, l3


def validate_spatial_inertia(
    link_name: str,
    mass_kg: float,
    inertia_body_kgm2: object,
    *,
    com_offset_m: object = None,
    inertia_frame: Literal["com", "link_origin"] = "com",
) -> SpatialInertiaAudit:
    """Validate positive mass, symmetry, SPD, and 3D triangle inequality.

    Precondition: asymmetry is checked against ``TOL * ||I||_F`` and the
    triangle margin bound scales purely as ``TOL * I3``. A tensor measured at
    the link origin (``inertia_frame="link_origin"``) must name its CoM offset
    ``com_offset_m``; the Huygens-Steiner shift
    ``I_CoM = I_O - m (||c||^2 I - c c^T)`` is then required to be realizable,
    which is exactly the Schur-complement condition for the 6x6 spatial
    inertia to be positive definite.
    """
    _req(isinstance(link_name, str) and bool(link_name.strip()), "bad link_name")
    _req(
        isinstance(inertia_frame, str) and inertia_frame in ("com", "link_origin"),
        f"bad inertia_frame {inertia_frame!r}",
    )
    mass = _real_float("mass_kg", mass_kg)
    _req(mass > 0.0, f"mass_kg must be positive for {link_name}", val=mass)
    inertia = _real_array("inertia_body_kgm2", inertia_body_kgm2, (3, 3))
    if inertia_frame == "link_origin":
        _req(
            com_offset_m is not None,
            "com_offset_m is required when inertia_frame='link_origin'",
        )
        offset = _real_array("com_offset_m", com_offset_m, (3,))
        with np.errstate(all="ignore"):
            shift = mass * (
                float(offset @ offset) * np.eye(3, dtype=np.float64)
                - np.outer(offset, offset)
            )
            inertia = inertia - shift
        _req(
            bool(np.all(np.isfinite(inertia))),
            f"origin-referenced inertia for {link_name} overflows the CoM shift",
            val=link_name,
        )
    else:
        _req(
            com_offset_m is None,
            "com_offset_m is only valid when inertia_frame='link_origin'",
        )
    asym, asym_tol = _scaled_asymmetry(inertia)
    _req(
        asym <= asym_tol,
        f"inertia for {link_name} is asymmetric ({asym})",
        val=asym,
    )
    l1, l2, l3 = _realizable_principal_moments(inertia, link_name)
    margin = _nz(l1 - (l3 - l2))
    return SpatialInertiaAudit(
        link_name, _nz(mass), (_nz(l1), _nz(l2), _nz(l3)), margin, True
    )


def _urdf_to_mjcf_half_extents(
    geom_kind: str, urdf_extents: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the MJCF half-extents implied by URDF full extents.

    Box and ellipsoid carry full extents in URDF and half extents in MJCF; a
    sphere radius is already the MJCF size (``r -> r``); a cylinder/capsule
    carries ``(r, L)`` and becomes ``(r, L/2)``.
    """
    if geom_kind in ("box", "ellipsoid"):
        return 0.5 * urdf_extents
    if geom_kind == "sphere":
        return urdf_extents.copy()
    return np.array([urdf_extents[0], 0.5 * urdf_extents[1]], dtype=np.float64)


def verify_urdf_mjcf_extent_parity(
    geom_kind: str,
    urdf_extents_m: object,
    mjcf_size_m: object,
    *,
    asset_relpath: str,
    allow_held_skip: bool = True,
    mjcf_fromto_m: object = None,
) -> ExtentParityAudit:
    """Verify URDF full-extent to MJCF half-extent parity and #16387 boundary.

    Supported primitives: ``box`` (3 full extents -> 3 half extents),
    ``ellipsoid`` (3 full diameters -> 3 semi-axes), ``sphere`` (radius ->
    radius), and ``cylinder``/``capsule`` (``(r, L)`` -> ``(r, L/2)``). A
    cylinder/capsule may instead fix its axis with an MJCF ``fromto``
    six-vector; MuJoCo then ignores the stored half-length, so ``mjcf_size_m``
    carries only the radius and the half-length is measured from the endpoints.

    Precondition: both extent arrays (and ``mjcf_fromto_m`` when given) are
    validated as real, finite, positive, and correctly shaped on every code
    path, including the held-asset early return; half-extent parity error is
    checked against both relative ``TOL`` per component and absolute
    ``TOL = 1e-12`` m (matching the ``ExtentParityAudit`` receipt contract).
    """
    _validate_asset_relpath(asset_relpath)
    _req(
        isinstance(geom_kind, str) and geom_kind in _VALID_GEOM_KINDS,
        f"bad kind: {geom_kind!r}",
    )
    _req(isinstance(allow_held_skip, bool), "allow_held_skip must be bool")
    _req(
        mjcf_fromto_m is None or geom_kind in _FROMTO_AXIS_KINDS,
        f"mjcf_fromto_m is only valid for {_FROMTO_AXIS_KINDS}, got {geom_kind!r}",
    )
    held = _is_held_16387(asset_relpath)
    # Holds win over hygiene so a held asset spelled through a drive letter or
    # an alias still raises HeldAssetBoundaryError instead of a generic refusal.
    if not held:
        _validate_repo_relative_asset_path(asset_relpath)
    shape = (_URDF_EXTENT_ARITY[geom_kind],)
    urdf = _real_array("urdf_extents_m", urdf_extents_m, shape)
    axis_half_length: float | None = None
    if mjcf_fromto_m is None:
        mjcf = _real_array("mjcf_size_m", mjcf_size_m, shape)
    else:
        mjcf = _real_array("mjcf_size_m", mjcf_size_m, (1,))
        fromto = _real_array("mjcf_fromto_m", mjcf_fromto_m, (6,))
        with np.errstate(all="ignore"):
            span = _frobenius_norm(fromto[3:] - fromto[:3])
        _req(
            math.isfinite(span) and span > 0.0,
            "mjcf_fromto_m must span a non-zero axis length",
            val=span,
        )
        axis_half_length = 0.5 * span
    _req(bool(np.all(urdf > 0.0)) and bool(np.all(mjcf > 0.0)), "extents <= 0")
    if held:
        msg = f"Standing-hold #16387 asset refused: {asset_relpath}"
        _req(allow_held_skip, msg, HeldAssetBoundaryError)
        return ExtentParityAudit(asset_relpath, geom_kind, "SKIPPED_STANDING_HOLD", 0.0)
    with np.errstate(all="ignore"):
        exp = _urdf_to_mjcf_half_extents(geom_kind, urdf)
        _req(
            bool(np.all(urdf >= _SMALLEST_NORMAL_M)) and bool(np.all(exp > 0.0)),
            "extents must be at least the smallest normal float64 extent",
        )
        # A ``fromto`` axis replaces the stored half-length with the measured
        # span, so compare the radius and the measured half-length in turn.
        measured = (
            mjcf
            if axis_half_length is None
            else np.array([mjcf[0], axis_half_length], dtype=np.float64)
        )
        abs_diff = np.abs(measured - exp)
        err = float(np.max(abs_diff))
        rel_err = float(np.max(abs_diff / exp))
    msg = (
        f"URDF-to-MJCF half-extent parity failed for {geom_kind}: "
        f"err={err}, rel_err={rel_err}"
    )
    _req(err <= TOL and rel_err <= TOL, msg, ExtentConversionParityError, err)
    return ExtentParityAudit(asset_relpath, geom_kind, "VERIFIED", err)


def compute_rotated_rotational_ke_j(
    rotation_wb: object, inertia_body_kgm2: object, omega_world_rad_s: object
) -> float:
    """Compute 0.5 * omega_W^T (R I_B R^T) omega_W on right-handed SO(3).

    Precondition: orthogonality and ``det(R) == +1`` are checked against
    absolute ``TOL = 1e-12`` (unit scale); inertia symmetry against
    ``TOL * ||I||_F``; ``I_B`` must be realizable (SPD and triangle law);
    frame-invariance and non-negativity against
    ``TOL * |omega|^2 * ||I||_F``.
    """
    rot = _real_array("rotation_wb", rotation_wb, (3, 3))
    inertia_b = _real_array("inertia_body_kgm2", inertia_body_kgm2, (3, 3))
    omega_w = _real_array("omega_world_rad_s", omega_world_rad_s, (3,))
    with np.errstate(all="ignore"):
        ortho_err = float(np.max(np.abs(rot.T @ rot - np.eye(3, dtype=np.float64))))
    _req(ortho_err <= TOL, f"not orthogonal ({ortho_err})", RightHandedFrameError)
    with np.errstate(all="ignore"):
        det_r = float(np.linalg.det(rot))
    msg = f"rotation_wb must be right-handed SO(3) (det={det_r})"
    _req(abs(det_r - 1.0) <= TOL, msg, RightHandedFrameError, det_r)
    ke_asym, ke_asym_tol = _scaled_asymmetry(inertia_b)
    _req(ke_asym <= ke_asym_tol, "asymmetric inertia")
    # An unrealizable tensor makes T_rot meaningless (an indefinite I_B can
    # return positive energy for one omega and negative for another), so the
    # realizability precondition is enforced before any energy is computed.
    _realizable_principal_moments(inertia_b, "inertia_body_kgm2")
    with np.errstate(all="ignore"):
        ke_w = 0.5 * float(omega_w.T @ (rot @ inertia_b @ rot.T) @ omega_w)
        omega_b = rot.T @ omega_w
        ke_b = 0.5 * float(omega_b.T @ inertia_b @ omega_b)
    # Both forms are mathematically identical; bound roundoff purely relative
    # to |omega|^2 * ||I||_F with no bare absolute floor.
    omega_norm = _frobenius_norm(omega_w)
    inertia_norm = _frobenius_norm(inertia_b)
    scale = (omega_norm * inertia_norm) * omega_norm
    inv_tol = TOL * scale
    _req(
        math.isfinite(ke_w)
        and math.isfinite(ke_b)
        and math.isfinite(inv_tol)
        and abs(ke_w - ke_b) <= inv_tol
        and ke_w >= -inv_tol,
        "Frame-invariance failed",
    )
    # With a realizable I_B the quadratic form is non-negative; only signed
    # roundoff bounded by ``inv_tol`` can land below zero, so the clamp absorbs
    # that residue and never masks an unphysical inertia.
    return max(ke_w, 0.0)


def validate_floating_base_pose(
    position_m: object,
    quat_wxyz: object,
    *,
    frame_id: str = FRAME_ID,
    units: str = UNITS,
) -> FloatingBasePoseAudit:
    """Validate SE(3) floating-base position and scalar-first unit quaternion.

    Precondition: quaternion unit-norm error is checked against absolute
    ``TOL = 1e-12``. The sealed DTO is canonical: signed zeros are stripped and
    ``q`` and ``-q`` (the S^3 double cover of one rotation) collapse to the
    ``q_w >= 0`` hemisphere, with a first-nonzero-positive tie-break when
    ``q_w == 0``, so one pose has exactly one receipt digest.
    """
    _req(
        isinstance(frame_id, str) and frame_id == FRAME_ID,
        f"frame_id must be {FRAME_ID!r}, got {frame_id!r}",
    )
    _req(
        isinstance(units, str) and units == UNITS,
        f"units must be {UNITS!r}, got {units!r}",
    )
    pos = _real_array("position_m", position_m, (3,))
    quat = _real_array("quat_wxyz", quat_wxyz, (4,))
    qnorm = _frobenius_norm(quat)
    msg = f"quat_wxyz must be a unit quaternion on S^3 (norm={qnorm})"
    _req(abs(qnorm - 1.0) <= TOL, msg, QuaternionManifoldError, qnorm)
    p = (_nz(float(pos[0])), _nz(float(pos[1])), _nz(float(pos[2])))
    q = (
        _nz(float(quat[0])),
        _nz(float(quat[1])),
        _nz(float(quat[2])),
        _nz(float(quat[3])),
    )
    negate = q[0] < 0.0
    if q[0] == 0.0:
        first = next((v for v in q if v != 0.0), 0.0)
        negate = first < 0.0
    if negate:
        q = (_nz(-q[0]), _nz(-q[1]), _nz(-q[2]), _nz(-q[3]))
    return FloatingBasePoseAudit(p, q, qnorm, frame_id, units)


def _check_inertia_audit(audit: SpatialInertiaAudit) -> None:
    """Validate inertia audit types/finiteness, and inequalities when passing."""
    _req(
        isinstance(audit.passed, bool),
        f"receipt: passed flag must be bool for {audit.link_name}",
        val=audit.passed,
    )
    name = audit.link_name
    _req(isinstance(name, str) and bool(name.strip()), "receipt: bad link_name")
    mass = _real_float("mass_kg", audit.mass_kg)
    moments = audit.principal_moments_kgm2
    _req(
        isinstance(moments, tuple) and len(moments) == 3,
        f"receipt: bad principal moments for {name}",
    )
    vals = tuple(_real_float("principal_moment", m) for m in moments)
    margin = _real_float("triangle_margin_kgm2", audit.triangle_margin_kgm2)
    if not audit.passed:
        return
    _req(mass > 0.0, f"receipt: non-positive mass_kg for {name}", val=mass)
    _req(
        all(m > 0.0 for m in vals),
        f"receipt: non-positive principal moment for {name}",
        val=vals,
    )
    _req(
        vals[0] <= vals[1] <= vals[2],
        f"receipt: principal moments must be canonical ascending for {name}",
        val=vals,
    )
    l1, l2, l3 = vals
    _req(
        l3 <= _SI_INERTIA_CEILING_KGM2,
        f"receipt: principal moment {l3} exceeds the SI ceiling "
        f"{_SI_INERTIA_CEILING_KGM2} for {name}",
        val=l3,
    )
    with np.errstate(all="ignore"):
        actual_margin = l1 - (l3 - l2)
    scale = l3
    _req(
        actual_margin >= -TOL * scale
        and margin >= -TOL * scale
        and abs(margin - actual_margin) <= TOL * scale,
        f"receipt: triangle margin violated for {name}",
        InertiaTriangleInequalityError,
        margin,
    )


def _check_extent_audit(audit: ExtentParityAudit) -> None:
    """Re-check an extent audit's path, kind, status, hold boundary, and error."""
    _validate_asset_relpath(audit.asset_relpath, "receipt: ")
    _req(
        isinstance(audit.geom_kind, str) and audit.geom_kind in _VALID_GEOM_KINDS,
        f"receipt: bad geom_kind {audit.geom_kind!r}",
    )
    _req(
        isinstance(audit.status, str) and audit.status in _VALID_EXTENT_STATUSES,
        f"receipt: bad extent status {audit.status!r}",
    )
    err = _real_float("max_abs_err_m", audit.max_abs_err_m)
    _req(
        err >= 0.0,
        f"receipt: bad parity error for {audit.asset_relpath}",
        val=err,
    )
    held = _is_held_16387(audit.asset_relpath)
    if audit.status == "VERIFIED":
        _req(
            not held,
            f"receipt: held #16387 asset cannot be VERIFIED: {audit.asset_relpath}",
            HeldAssetBoundaryError,
            audit.asset_relpath,
        )
        _validate_repo_relative_asset_path(audit.asset_relpath)
        _req(
            err <= TOL,
            f"receipt: parity error {err} exceeds tolerance for {audit.asset_relpath}",
            ExtentConversionParityError,
            err,
        )
    else:
        _req(
            held,
            f"receipt: non-held asset cannot be SKIPPED_STANDING_HOLD: {audit.asset_relpath}",
            HeldAssetBoundaryError,
            audit.asset_relpath,
        )
        _req(
            err == 0.0,
            f"receipt: SKIPPED_STANDING_HOLD must have max_abs_err_m == 0.0 for {audit.asset_relpath}",
            val=err,
        )


def _validated_receipt_contents(
    inertia_audits: object,
    extent_audits: object,
    rotational_ke_samples_j: object,
    active_holds: object,
) -> tuple[tuple[float, ...], tuple[str, ...], bool]:
    """Re-check every receipt input and recompute the ready verdict from them."""
    for label, seq in (
        ("inertia_audits", inertia_audits),
        ("extent_audits", extent_audits),
        ("rotational_ke_samples_j", rotational_ke_samples_j),
        ("active_holds", active_holds),
    ):
        _req(
            isinstance(seq, tuple),
            f"{label} must be a tuple of audits or samples",
            val=type(seq).__name__,
        )
    inertia_items = tuple(cast(Any, inertia_audits))
    extent_items = tuple(cast(Any, extent_audits))
    for inertia_audit in inertia_items:
        _req(
            isinstance(inertia_audit, SpatialInertiaAudit),
            "inertia audit has bad type",
        )
        _check_inertia_audit(inertia_audit)
    for extent_audit in extent_items:
        _req(
            isinstance(extent_audit, ExtentParityAudit),
            "extent audit has bad type",
        )
        _check_extent_audit(extent_audit)
    ke = tuple(
        _nz(_real_float("ke", k)) for k in tuple(cast(Any, rotational_ke_samples_j))
    )
    _req(
        all(k >= 0.0 for k in ke),
        "receipt: rotational KE samples must be non-negative",
        val=ke,
    )
    _req(
        all(isinstance(h, str) for h in tuple(cast(Any, active_holds))),
        "active_holds must contain only strings",
    )
    holds = cast(tuple[str, ...], tuple(cast(Any, active_holds)))
    _req(
        all(bool(h.strip()) for h in holds),
        "active_holds labels must be non-blank",
        val=holds,
    )
    ready = (
        len(holds) == 0
        and len(inertia_items) > 0
        and len(extent_items) > 0
        and all(a.passed for a in inertia_items)
        and all(a.status == "VERIFIED" for a in extent_items)
    )
    return ke, holds, ready


def build_spatial_rigor_receipt(
    *,
    inertia_audits: tuple[SpatialInertiaAudit, ...],
    extent_audits: tuple[ExtentParityAudit, ...],
    rotational_ke_samples_j: tuple[float, ...],
    active_holds: tuple[str, ...] = (),
) -> SpatialRigorReceiptV1:
    """Build a deterministic, hold-aware SHA-256 receipt for spatial audits."""
    ke, holds, ready = _validated_receipt_contents(
        inertia_audits, extent_audits, rotational_ke_samples_j, active_holds
    )
    i_audits, e_audits = tuple(inertia_audits), tuple(extent_audits)
    draft = SpatialRigorReceiptV1(
        "spatial_rigor_receipt_v1",
        FRAME_ID,
        UNITS,
        i_audits,
        e_audits,
        ke,
        holds,
        ready,
        "",
    )
    digest = hashlib.sha256(draft.to_canonical_json().encode("utf-8")).hexdigest()
    _req(digest != EMPTY_SHA256 and len(digest) == 64, "Invalid SHA-256 digest")
    return replace(draft, receipt_sha256=digest)


def verify_spatial_receipt_digest(receipt: SpatialRigorReceiptV1) -> bool:
    """Verify receipt integrity, recomputing every verdict from its inputs.

    A correct digest alone is not sufficient: a directly constructed receipt
    can be sealed with a valid SHA-256, so the schema/frame/units, every
    audit, the KE samples, and the ``epic_ready_to_close`` flag are all
    re-checked here. Any forged or malformed content verifies as False.
    """
    _req(
        isinstance(receipt, SpatialRigorReceiptV1),
        "receipt must be a SpatialRigorReceiptV1",
        val=type(receipt).__name__,
    )
    if not isinstance(receipt.receipt_sha256, str):
        return False
    try:
        _req(
            isinstance(receipt.schema_version, str)
            and receipt.schema_version == "spatial_rigor_receipt_v1"
            and isinstance(receipt.coordinate_frame, str)
            and receipt.coordinate_frame == FRAME_ID
            and isinstance(receipt.units, str)
            and receipt.units == UNITS,
            "receipt metadata mismatch",
        )
        _req(
            isinstance(receipt.epic_ready_to_close, bool),
            "receipt ready flag must be bool",
        )
        _, _, ready = _validated_receipt_contents(
            receipt.inertia_audits,
            receipt.extent_audits,
            receipt.rotational_ke_samples_j,
            receipt.active_holds,
        )
        _req(
            receipt.epic_ready_to_close == ready,
            "receipt ready flag does not match recomputed verdict",
        )
        expected = hashlib.sha256(
            receipt.to_canonical_json().encode("utf-8")
        ).hexdigest()
    except (SpatialGateContractError, TypeError, ValueError, AttributeError):
        return False
    digest = receipt.receipt_sha256
    # hmac.compare_digest raises TypeError on non-ASCII str, so a tampered
    # digest field must be refused as a plain hex mismatch before comparing.
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        return False
    return hmac.compare_digest(expected, digest)
