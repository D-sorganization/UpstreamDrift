"""Failing-first offline TDD suite for UpstreamDrift#16527 spatial inertia & extent gate."""

from __future__ import annotations

import hashlib
import json
import math
from collections import deque
from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest

from src.shared.python.physics.spatial_inertia_extent_gate import (
    EMPTY_SHA256,
    FRAME_ID,
    UNITS,
    ExtentConversionParityError,
    ExtentParityAudit,
    HeldAssetBoundaryError,
    InertiaTriangleInequalityError,
    QuaternionManifoldError,
    RightHandedFrameError,
    SpatialGateContractError,
    SpatialInertiaAudit,
    SpatialRigorReceiptV1,
    build_spatial_rigor_receipt,
    compute_rotated_rotational_ke_j,
    validate_floating_base_pose,
    validate_spatial_inertia,
    verify_spatial_receipt_digest,
    verify_urdf_mjcf_extent_parity,
)

pytestmark = pytest.mark.unit


def _check(condition: bool, message: str) -> None:
    """python -O safe assertion helper (zero bare assert dependency)."""
    if not condition:
        raise AssertionError(message)


def test_ac01_inertia_accepts_physical_box_and_rejects_spd_triangle_violation() -> None:
    """AC-01: Uniform 2 kg box (0.2 x 0.3 x 0.4 m) passes; SPD diag(0.02, 0.02, 0.05) fails."""
    # Exact box moments: Ixx = 2/12*(0.09+0.16)=0.25/6, Iyy = 0.20/6, Izz = 0.13/6
    valid_inertia = np.diag(
        np.array([0.25 / 6.0, 0.20 / 6.0, 0.13 / 6.0], dtype=np.float64)
    )
    audit = validate_spatial_inertia("pelvis", 2.0, valid_inertia)
    _check(audit.passed is True, "Valid uniform box inertia should pass")
    _check(
        abs(audit.triangle_margin_kgm2 - (0.08 / 6.0)) <= 1.0e-12,
        f"Unexpected triangle margin: {audit.triangle_margin_kgm2}",
    )

    # Strictly SPD (all eigenvalues > 0), yet unphysical: 0.02 + 0.02 < 0.05
    unphysical_spd = np.diag(np.array([0.02, 0.02, 0.05], dtype=np.float64))
    with pytest.raises(InertiaTriangleInequalityError, match="triangle"):
        validate_spatial_inertia("upper_shank_r", 1.5, unphysical_spd)


def test_ac02_ac03_urdf_to_mjcf_half_extents_and_held_driver_head_boundary() -> None:
    """AC-02/AC-03: Enforces half-extent conversion and protects held driver-head-460cc.xml."""
    box_ok = verify_urdf_mjcf_extent_parity(
        "box",
        np.array([0.40, 0.20, 0.60], dtype=np.float64),
        np.array([0.20, 0.10, 0.30], dtype=np.float64),
        asset_relpath="models/golfer.xml",
    )
    _check(
        box_ok.status == "VERIFIED" and box_ok.max_abs_err_m <= 1.0e-12,
        "Box parity failed",
    )

    cyl_ok = verify_urdf_mjcf_extent_parity(
        "cylinder",
        np.array([0.04, 0.50], dtype=np.float64),
        np.array([0.04, 0.25], dtype=np.float64),
        asset_relpath="models/golfer.xml",
    )
    _check(
        cyl_ok.status == "VERIFIED" and cyl_ok.max_abs_err_m <= 1.0e-12,
        "Cylinder failed",
    )

    # Unhalved URDF length leaked into MJCF half-length must fail loud
    with pytest.raises(ExtentConversionParityError, match="half-extent"):
        verify_urdf_mjcf_extent_parity(
            "capsule",
            np.array([0.04, 0.50], dtype=np.float64),
            np.array([0.04, 0.50], dtype=np.float64),
            asset_relpath="models/golfer.xml",
        )

    # Standing hold #16387 skip in read-only audit vs hard refusal when skip disabled
    held_skip = verify_urdf_mjcf_extent_parity(
        "box",
        np.array([0.10, 0.10, 0.10], dtype=np.float64),
        np.array([0.05, 0.05, 0.05], dtype=np.float64),
        asset_relpath="assets/club_heads/driver-head-460cc.xml",
        allow_held_skip=True,
    )
    _check(
        held_skip.status == "SKIPPED_STANDING_HOLD",
        f"Unexpected status: {held_skip.status}",
    )

    with pytest.raises(HeldAssetBoundaryError, match="16387"):
        verify_urdf_mjcf_extent_parity(
            "box",
            np.array([0.10, 0.10, 0.10], dtype=np.float64),
            np.array([0.05, 0.05, 0.05], dtype=np.float64),
            asset_relpath="assets/club_heads/driver-head-460cc.xml",
            allow_held_skip=False,
        )


def test_ac04_right_handed_so3_and_rotated_anisotropic_rotational_ke() -> None:
    """AC-04: Rz(pi/2) swaps X/Y principal moments (10.0 J vs unrotated 5.0 J); rejects det=-1."""
    inertia_body = np.diag(np.array([0.10, 0.20, 0.25], dtype=np.float64))
    rz_90 = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    omega_world = np.array([10.0, 0.0, 0.0], dtype=np.float64)
    ke_j = compute_rotated_rotational_ke_j(rz_90, inertia_body, omega_world)
    _check(abs(ke_j - 10.0) <= 1.0e-12, f"Expected 10.0 J under Rz(pi/2), got {ke_j}")

    reflection_lh = np.diag(np.array([1.0, -1.0, 1.0], dtype=np.float64))
    with pytest.raises(RightHandedFrameError, match="right-handed"):
        compute_rotated_rotational_ke_j(reflection_lh, inertia_body, omega_world)


def test_ac05_se3_quaternion_manifold_and_pre_coercion_hygiene() -> None:
    """AC-05: Unit scalar-first quaternion passes; unnormalized/bool/NaN/Inf/bad-frame fail."""
    pos = np.array([0.0, 0.0, 0.95], dtype=np.float64)
    quat_ok = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    pose_ok = validate_floating_base_pose(pos, quat_ok, frame_id="z_up_rh", units="SI")
    _check(
        abs(pose_ok.quat_norm - 1.0) <= 1.0e-12, "Normalized quaternion check failed"
    )

    with pytest.raises(QuaternionManifoldError, match="unit quaternion"):
        validate_floating_base_pose(
            pos,
            np.array([1.0, 0.2, 0.0, 0.0], dtype=np.float64),
            frame_id="z_up_rh",
            units="SI",
        )

    for bad_mass in (True, np.bool_(True), float("nan"), float("inf"), -1.0):
        with pytest.raises(SpatialGateContractError):
            validate_spatial_inertia(
                "thorax",
                cast(Any, bad_mass),
                np.diag(np.array([0.10, 0.12, 0.15], dtype=np.float64)),
            )

    with pytest.raises(SpatialGateContractError, match="z_up_rh"):
        validate_floating_base_pose(pos, quat_ok, frame_id="y_up_rh", units="SI")


def test_ac06_deterministic_sha256_receipt_and_16387_hold_lock() -> None:
    """AC-06: Canonical JSON receipt is order-independent, tamper-evident, and hold-aware."""
    inertia_ok = validate_spatial_inertia(
        "pelvis",
        2.0,
        np.diag(np.array([0.25 / 6.0, 0.20 / 6.0, 0.13 / 6.0], dtype=np.float64)),
    )
    extent_ok = verify_urdf_mjcf_extent_parity(
        "box",
        np.array([0.4, 0.2, 0.6], dtype=np.float64),
        np.array([0.2, 0.1, 0.3], dtype=np.float64),
        asset_relpath="models/golfer.xml",
    )

    r1 = build_spatial_rigor_receipt(
        inertia_audits=(inertia_ok,),
        extent_audits=(extent_ok,),
        rotational_ke_samples_j=(-0.0, 10.0),
        active_holds=("#16387",),
    )
    r2 = build_spatial_rigor_receipt(
        inertia_audits=(inertia_ok,),
        extent_audits=(extent_ok,),
        rotational_ke_samples_j=(0.0, 10.0),
        active_holds=("#16387",),
    )
    _check(r1.receipt_sha256 == r2.receipt_sha256, "-0.0 vs +0.0 digest drift")
    _check(
        r1.receipt_sha256 != EMPTY_SHA256 and len(r1.receipt_sha256) == 64,
        "Bad SHA-256",
    )
    _check(
        verify_spatial_receipt_digest(r1) is True, "Receipt self-verification failed"
    )
    _check(
        r1.epic_ready_to_close is False,
        "Epic must remain open while #16387 is held",
    )

    payload = json.loads(r1.to_canonical_json())
    _check(
        payload["coordinate_frame"] == "z_up_rh" and payload["units"] == "SI",
        "Bad metadata",
    )


def test_review_large_scale_rotational_ke_uses_scaled_tolerance() -> None:
    """Frame invariance must hold for large magnitudes (roundoff only).

    Tensors are built from box principal moments, which satisfy the rigid-body
    triangle law; an arbitrary random SPD matrix usually violates I1 + I2 >= I3
    and is now refused by the KE realizability precondition.
    """
    rng = np.random.default_rng(16527)
    for _ in range(200):
        q, _r = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0.0:
            q[:, 0] = -q[:, 0]
        a, b, c = (float(v) for v in rng.uniform(0.5, 3.0, size=3) * 1.0e3)
        inertia = (1.0e3 / 12.0) * np.diag(
            np.array([b * b + c * c, a * a + c * c, a * a + b * b], dtype=np.float64)
        )
        omega = rng.normal(size=3) * 1.0e3
        ke = compute_rotated_rotational_ke_j(q, inertia, omega)
        _check(ke >= 0.0, "Rotational KE must be non-negative")


def test_review_empty_audits_never_mark_epic_ready() -> None:
    """A receipt with no inertia or extent audits must not be ready to close."""
    receipt = build_spatial_rigor_receipt(
        inertia_audits=(), extent_audits=(), rotational_ke_samples_j=()
    )
    _check(receipt.epic_ready_to_close is False, "Vacuous receipt marked ready")


def test_review_degenerate_thin_rod_triangle_boundary_is_realizable() -> None:
    """I3 == I1 + I2 is a physically realizable (planar) rigid-body boundary."""
    audit = validate_spatial_inertia(
        "thin_rod", 1.0, np.diag(np.array([0.01, 0.01, 0.02], dtype=np.float64))
    )
    _check(audit.passed is True, "Degenerate triangle boundary rejected")
    with pytest.raises(InertiaTriangleInequalityError):
        validate_spatial_inertia(
            "bad", 1.0, np.diag(np.array([0.01, 0.01, 0.0201], dtype=np.float64))
        )


def test_review_ragged_input_never_leaks_raw_value_error() -> None:
    """Ragged matrices must raise the contract error, never a bare ValueError."""
    with pytest.raises(SpatialGateContractError):
        validate_spatial_inertia("ragged", 1.0, [[1, 0, 0], [0, 1], [0, 0, 1]])
    with pytest.raises(SpatialGateContractError):
        compute_rotated_rotational_ke_j(
            [[1, 0, 0], [0, 1]], np.eye(3, dtype=np.float64), [1, 1, 1]
        )
    with pytest.raises(SpatialGateContractError):
        validate_floating_base_pose([[0, 0], [0, 0]], [1.0, 0.0, 0.0, 0.0])


def test_review_bool_elements_refused_before_float64_coercion() -> None:
    """AC-05: bool elements inside real sequences never coerce to 0.0/1.0."""
    quat_ok = [0.5, 0.5, 0.5, 0.5]
    with pytest.raises(SpatialGateContractError):
        validate_floating_base_pose([True, 0.0, 0.95], quat_ok)
    with pytest.raises(SpatialGateContractError):
        validate_floating_base_pose([0.0, 0.0, 0.95], [True, 0.0, 0.0, 0.0])
    with pytest.raises(SpatialGateContractError):
        validate_floating_base_pose([np.bool_(True), 0.0, 0.95], quat_ok)
    with pytest.raises(SpatialGateContractError):
        verify_urdf_mjcf_extent_parity(
            "box",
            [True, 0.2, 0.6],
            [0.5, 0.1, 0.3],
            asset_relpath="models/golfer.xml",
        )
    with pytest.raises(SpatialGateContractError):
        compute_rotated_rotational_ke_j(
            np.eye(3, dtype=np.float64),
            np.diag(np.array([0.1, 0.2, 0.25], dtype=np.float64)),
            [True, 0.0, 0.0],
        )
    with pytest.raises(SpatialGateContractError):
        validate_spatial_inertia(
            "forged",
            1.0,
            [[True, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        )


def test_review_inertia_asymmetry_tolerance_scales_with_inertia_norm() -> None:
    """Asymmetry bound is relative: fp noise at 1e6 scale passes, 50% at 1e-12 fails."""
    big = np.diag(np.array([1.0e6, 2.0e6, 2.5e6], dtype=np.float64))
    big[0, 1] = 1.0e-9
    audit = validate_spatial_inertia("big", 1.0, big)
    _check(audit.passed is True, "Roundoff-level asymmetry at large scale rejected")
    ke = compute_rotated_rotational_ke_j(
        np.eye(3, dtype=np.float64), big, [1.0, 0.0, 0.0]
    )
    _check(ke >= 0.0, "KE with roundoff-level large-scale asymmetry rejected")

    tiny = np.array(
        [[1.0e-12, 5.0e-13, 0.0], [0.0, 1.0e-12, 0.0], [0.0, 0.0, 1.0e-12]],
        dtype=np.float64,
    )
    with pytest.raises(SpatialGateContractError, match="asymmetric"):
        validate_spatial_inertia("tiny", 1.0, tiny)
    with pytest.raises(SpatialGateContractError, match="asymmetric"):
        compute_rotated_rotational_ke_j(
            np.eye(3, dtype=np.float64), tiny, [1.0, 0.0, 0.0]
        )


def _verified_extent_audit() -> ExtentParityAudit:
    """Return a genuinely verified extent audit for receipt-builder tests."""
    return verify_urdf_mjcf_extent_parity(
        "box",
        np.array([0.4, 0.2, 0.6], dtype=np.float64),
        np.array([0.2, 0.1, 0.3], dtype=np.float64),
        asset_relpath="models/golfer.xml",
    )


def _verified_inertia_audit() -> SpatialInertiaAudit:
    """Return a genuinely verified inertia audit for receipt-builder tests."""
    return validate_spatial_inertia(
        "pelvis",
        2.0,
        np.diag(np.array([0.25 / 6.0, 0.20 / 6.0, 0.13 / 6.0], dtype=np.float64)),
    )


@pytest.mark.parametrize(
    "forged_inertia",
    [
        SpatialInertiaAudit("bad", -1.0, (0.1, 0.1, 0.15), 0.05, True),
        SpatialInertiaAudit("bad", 1.0, (-1.0, -1.0, 5.0), 1.0, True),
        SpatialInertiaAudit("bad", 1.0, (0.02, 0.02, 0.05), -0.01, True),
        SpatialInertiaAudit("bad", 1.0, (0.02, 0.02, 0.05), 0.5, True),
        SpatialInertiaAudit("bad", cast(Any, True), (0.1, 0.1, 0.15), 0.05, True),
    ],
    ids=[
        "negative-mass",
        "negative-moment",
        "violated-margin",
        "forged-positive-margin",
        "bool-mass",
    ],
)
def test_review_forged_inertia_audit_cannot_build_receipt(
    forged_inertia: SpatialInertiaAudit,
) -> None:
    """A self-declared passing inertia audit must be re-checked by the builder."""
    with pytest.raises(SpatialGateContractError):
        build_spatial_rigor_receipt(
            inertia_audits=(forged_inertia,),
            extent_audits=(_verified_extent_audit(),),
            rotational_ke_samples_j=(1.0,),
        )


def test_review_forged_extent_and_ke_cannot_build_receipt() -> None:
    """A 99 m parity error, bool error, or negative KE sample must be refused."""
    forged_extent = ExtentParityAudit("a.xml", "box", "VERIFIED", 99.0)
    with pytest.raises(SpatialGateContractError):
        build_spatial_rigor_receipt(
            inertia_audits=(_verified_inertia_audit(),),
            extent_audits=(forged_extent,),
            rotational_ke_samples_j=(1.0,),
        )
    bool_extent = ExtentParityAudit("a.xml", "box", "VERIFIED", cast(Any, False))
    with pytest.raises(SpatialGateContractError):
        build_spatial_rigor_receipt(
            inertia_audits=(_verified_inertia_audit(),),
            extent_audits=(bool_extent,),
            rotational_ke_samples_j=(1.0,),
        )
    with pytest.raises(SpatialGateContractError):
        build_spatial_rigor_receipt(
            inertia_audits=(_verified_inertia_audit(),),
            extent_audits=(_verified_extent_audit(),),
            rotational_ke_samples_j=(-5.0,),
        )


def test_review_failed_audit_stays_recordable_but_never_ready() -> None:
    """An honestly failing audit must still be recordable, and can never be ready."""
    failed = SpatialInertiaAudit("bad", 1.0, (0.02, 0.02, 0.05), -0.01, False)
    receipt = build_spatial_rigor_receipt(
        inertia_audits=(failed,),
        extent_audits=(_verified_extent_audit(),),
        rotational_ke_samples_j=(0.0,),
    )
    _check(receipt.epic_ready_to_close is False, "Failed audit marked ready")


def test_review_receipt_api_type_guards() -> None:
    """None arguments must raise the contract error, not TypeError/AttributeError."""
    with pytest.raises(SpatialGateContractError):
        build_spatial_rigor_receipt(
            inertia_audits=cast(Any, None),
            extent_audits=(),
            rotational_ke_samples_j=(),
        )
    with pytest.raises(SpatialGateContractError):
        verify_spatial_receipt_digest(cast(Any, None))


def _sealed_forged_receipt(**overrides: Any) -> SpatialRigorReceiptV1:
    """Build a directly-constructed receipt sealed with a correct digest."""
    fields: dict[str, Any] = {
        "schema_version": "spatial_rigor_receipt_v1",
        "coordinate_frame": FRAME_ID,
        "units": UNITS,
        "inertia_audits": (
            SpatialInertiaAudit("bad", -1.0, (-1.0, -1.0, 5.0), -7.0, True),
        ),
        "extent_audits": (ExtentParityAudit("a.xml", "box", "VERIFIED", 99.0),),
        "rotational_ke_samples_j": (-5.0,),
        "active_holds": (),
        "epic_ready_to_close": True,
        "receipt_sha256": "",
    }
    fields.update(overrides)
    draft = SpatialRigorReceiptV1(**fields)
    try:
        digest = hashlib.sha256(draft.to_canonical_json().encode("utf-8")).hexdigest()
    except ValueError:
        digest = "0" * 64
    return replace(draft, receipt_sha256=digest)


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"rotational_ke_samples_j": (cast(Any, True),)},
        {"rotational_ke_samples_j": (float("nan"),)},
        {"schema_version": "forged_v99"},
        {"coordinate_frame": "y_up_rh"},
        {"units": "imperial"},
        {"epic_ready_to_close": cast(Any, 1)},
    ],
    ids=["forged-audits", "bool-ke", "nan-ke", "schema", "frame", "units", "int-ready"],
)
def test_review_verify_recomputes_verdicts_and_refuses_forged_receipt(
    overrides: dict[str, Any],
) -> None:
    """A correctly sealed but forged receipt must never verify as ready."""
    forged = _sealed_forged_receipt(**overrides)
    _check(
        verify_spatial_receipt_digest(forged) is False,
        "Forged receipt verified by digest alone",
    )


def test_review_verify_refuses_ready_flip_under_active_hold() -> None:
    """Recomputing the verdict must catch a ready flip sealed with a new digest."""
    honest = build_spatial_rigor_receipt(
        inertia_audits=(_verified_inertia_audit(),),
        extent_audits=(_verified_extent_audit(),),
        rotational_ke_samples_j=(1.0,),
        active_holds=("#16387",),
    )
    flipped = replace(honest, epic_ready_to_close=True, receipt_sha256="")
    resealed = replace(
        flipped,
        receipt_sha256=hashlib.sha256(
            flipped.to_canonical_json().encode("utf-8")
        ).hexdigest(),
    )
    _check(
        verify_spatial_receipt_digest(resealed) is False,
        "Ready flip under an active hold verified",
    )
    _check(
        verify_spatial_receipt_digest(honest) is True,
        "Honest receipt no longer verifies",
    )


def test_review_held_asset_verified_forgery_refused_in_builder_and_verifier() -> None:
    """Blocker 1: Held #16387 asset with VERIFIED must not build or verify True."""
    forged_held = ExtentParityAudit(
        "models/driver-head-460cc.xml", "box", "VERIFIED", 0.0
    )
    with pytest.raises(SpatialGateContractError):
        build_spatial_rigor_receipt(
            inertia_audits=(_verified_inertia_audit(),),
            extent_audits=(forged_held,),
            rotational_ke_samples_j=(1.0,),
        )
    sealed = _sealed_forged_receipt(
        inertia_audits=(_verified_inertia_audit(),),
        extent_audits=(forged_held,),
        rotational_ke_samples_j=(1.0,),
        active_holds=(),
        epic_ready_to_close=True,
    )
    _check(
        verify_spatial_receipt_digest(sealed) is False,
        "Forged VERIFIED on held #16387 asset verified True",
    )

    held_skip = ExtentParityAudit(
        "models/driver-head-460cc.xml", "box", "SKIPPED_STANDING_HOLD", 0.0
    )
    honest_skip = build_spatial_rigor_receipt(
        inertia_audits=(_verified_inertia_audit(),),
        extent_audits=(held_skip,),
        rotational_ke_samples_j=(1.0,),
    )
    _check(
        honest_skip.epic_ready_to_close is False,
        "SKIPPED_STANDING_HOLD must never count toward epic_ready_to_close",
    )
    _check(
        verify_spatial_receipt_digest(honest_skip) is True,
        "Honest SKIPPED_STANDING_HOLD receipt should verify",
    )


@pytest.mark.parametrize(
    "bad_extent",
    [
        ExtentParityAudit("models/golfer.xml", "box", cast(Any, "BOGUS"), 0.0),
        ExtentParityAudit("models/golfer.xml", "mesh", "VERIFIED", 0.0),
        ExtentParityAudit("", "box", "VERIFIED", 0.0),
        ExtentParityAudit("   ", "box", "VERIFIED", 0.0),
        ExtentParityAudit("models/golfer.xml", "box", "SKIPPED_STANDING_HOLD", 0.0),
        ExtentParityAudit(
            "models/driver-head-460cc.xml", "box", "SKIPPED_STANDING_HOLD", 1.0e-13
        ),
    ],
    ids=[
        "bogus-status",
        "bogus-geom-kind",
        "empty-path",
        "blank-path",
        "skip-on-non-held",
        "nonzero-err-on-skip",
    ],
)
def test_review_extent_audit_status_kind_and_path_validated(
    bad_extent: ExtentParityAudit,
) -> None:
    """Blocker 2: ExtentParityAudit status, geom_kind, path, and skip error are checked."""
    with pytest.raises(SpatialGateContractError):
        build_spatial_rigor_receipt(
            inertia_audits=(_verified_inertia_audit(),),
            extent_audits=(bad_extent,),
            rotational_ke_samples_j=(1.0,),
        )
    sealed = _sealed_forged_receipt(
        inertia_audits=(_verified_inertia_audit(),),
        extent_audits=(bad_extent,),
        rotational_ke_samples_j=(1.0,),
        active_holds=(),
        epic_ready_to_close=bad_extent.status == "VERIFIED",
    )
    _check(
        verify_spatial_receipt_digest(sealed) is False,
        f"Forged extent audit {bad_extent!r} verified True",
    )


@pytest.mark.parametrize(
    "bad_non_passing",
    [
        SpatialInertiaAudit("bad", float("nan"), (0.1, 0.1, 0.15), 0.05, False),
        SpatialInertiaAudit("bad", 1.0, (float("inf"), 0.1, 0.15), 0.05, False),
        SpatialInertiaAudit("bad", 1.0, (0.1, 0.1, 0.15), float("nan"), False),
        SpatialInertiaAudit("", 1.0, (0.1, 0.1, 0.15), 0.05, False),
        SpatialInertiaAudit("bad", cast(Any, True), (0.1, 0.1, 0.15), 0.05, False),
    ],
    ids=["nan-mass", "inf-moment", "nan-margin", "empty-name", "bool-mass"],
)
def test_review_non_passing_inertia_audit_still_validates_finiteness_and_types(
    bad_non_passing: SpatialInertiaAudit,
) -> None:
    """Blocker 3: Non-passing inertia audit with NaN/bad types raises SpatialGateContractError."""
    with pytest.raises(SpatialGateContractError):
        build_spatial_rigor_receipt(
            inertia_audits=(bad_non_passing,),
            extent_audits=(_verified_extent_audit(),),
            rotational_ke_samples_j=(1.0,),
        )


def test_review_canonical_digest_normalizes_negative_zero_in_audit_floats() -> None:
    """Should-fix 4: -0.0 and 0.0 in extent/inertia audit floats yield identical digests."""
    e_neg = ExtentParityAudit("models/golfer.xml", "box", "VERIFIED", -0.0)
    e_pos = ExtentParityAudit("models/golfer.xml", "box", "VERIFIED", 0.0)
    i_neg = SpatialInertiaAudit("thin_rod", 1.0, (0.01, 0.01, 0.02), -0.0, True)
    i_pos = SpatialInertiaAudit("thin_rod", 1.0, (0.01, 0.01, 0.02), 0.0, True)
    r_neg = build_spatial_rigor_receipt(
        inertia_audits=(i_neg,),
        extent_audits=(e_neg,),
        rotational_ke_samples_j=(0.0,),
    )
    r_pos = build_spatial_rigor_receipt(
        inertia_audits=(i_pos,),
        extent_audits=(e_pos,),
        rotational_ke_samples_j=(0.0,),
    )
    _check(
        r_neg.receipt_sha256 == r_pos.receipt_sha256,
        "-0.0 vs 0.0 in audit floats caused digest drift",
    )


def test_review_verify_extent_validates_kind_and_allow_held_skip_early() -> None:
    """Should-fix 5: geom_kind and allow_held_skip bool are validated before held return."""
    with pytest.raises(SpatialGateContractError):
        verify_urdf_mjcf_extent_parity(
            cast(Any, 123),
            np.array([0.1, 0.1, 0.1], dtype=np.float64),
            np.array([0.05, 0.05, 0.05], dtype=np.float64),
            asset_relpath="models/driver-head-460cc.xml",
            allow_held_skip=True,
        )
    with pytest.raises(SpatialGateContractError):
        verify_urdf_mjcf_extent_parity(
            "box",
            np.array([0.1, 0.1, 0.1], dtype=np.float64),
            np.array([0.05, 0.05, 0.05], dtype=np.float64),
            asset_relpath="models/driver-head-460cc.xml",
            allow_held_skip=cast(Any, "no"),
        )


def test_review_non_spd_inertia_does_not_raise_triangle_inequality_error() -> None:
    """Nit: l1 <= 0 (non-SPD) should raise base SpatialGateContractError, not triangle error."""
    non_spd = np.diag(np.array([-0.01, 0.1, 0.1], dtype=np.float64))
    with pytest.raises(SpatialGateContractError) as exc_info:
        validate_spatial_inertia("non_spd", 1.0, non_spd)
    _check(
        not isinstance(exc_info.value, InertiaTriangleInequalityError),
        f"Expected base SpatialGateContractError for non-SPD, got {type(exc_info.value).__name__}",
    )


@pytest.mark.parametrize(
    "bad_path",
    [
        "models/driver-head-460cc.xml ",
        "models/driver-head-460cc.xml\t",
        " models/driver-head-460cc.xml",
        "\tmodels/driver-head-460cc.xml",
        "models/driver-head-460cc.xml\x00",
        "models/driver-head-460cc.stl\n",
    ],
    ids=[
        "trailing-space",
        "trailing-tab",
        "leading-space",
        "leading-tab",
        "trailing-nul",
        "trailing-newline",
    ],
)
def test_review_held_path_whitespace_and_control_chars_refused(bad_path: str) -> None:
    """Review 6420390673: whitespace edges and control chars must fail closed everywhere."""
    with pytest.raises(SpatialGateContractError):
        verify_urdf_mjcf_extent_parity(
            "box",
            np.array([2.0, 2.0, 2.0], dtype=np.float64),
            np.array([1.0, 1.0, 1.0], dtype=np.float64),
            asset_relpath=bad_path,
            allow_held_skip=True,
        )

    forged_extent = ExtentParityAudit(bad_path, "box", "VERIFIED", 0.0)
    with pytest.raises(SpatialGateContractError):
        build_spatial_rigor_receipt(
            inertia_audits=(_verified_inertia_audit(),),
            extent_audits=(forged_extent,),
            rotational_ke_samples_j=(1.0,),
        )

    sealed = _sealed_forged_receipt(
        inertia_audits=(_verified_inertia_audit(),),
        extent_audits=(forged_extent,),
        rotational_ke_samples_j=(1.0,),
        active_holds=(),
        epic_ready_to_close=True,
    )
    _check(
        verify_spatial_receipt_digest(sealed) is False,
        f"Forged extent audit with whitespace/control path {bad_path!r} verified True",
    )


def test_review_skipped_hold_validates_geom_kind_and_sibling_held_spellings() -> None:
    """Non-blocking: SKIPPED_STANDING_HOLD validates geom_kind; .obj/underscore are held."""
    bad_skip = ExtentParityAudit(
        "models/driver-head-460cc.xml", "mesh", "SKIPPED_STANDING_HOLD", 0.0
    )
    with pytest.raises(SpatialGateContractError):
        build_spatial_rigor_receipt(
            inertia_audits=(_verified_inertia_audit(),),
            extent_audits=(bad_skip,),
            rotational_ke_samples_j=(1.0,),
        )
    sealed = _sealed_forged_receipt(
        inertia_audits=(_verified_inertia_audit(),),
        extent_audits=(bad_skip,),
        rotational_ke_samples_j=(1.0,),
        active_holds=(),
        epic_ready_to_close=False,
    )
    _check(
        verify_spatial_receipt_digest(sealed) is False,
        "SKIPPED_STANDING_HOLD with invalid geom_kind verified True",
    )

    for sibling in ("models/driver-head-460cc.obj", "models/driver_head_460cc.xml"):
        res = verify_urdf_mjcf_extent_parity(
            "box",
            np.array([2.0, 2.0, 2.0], dtype=np.float64),
            np.array([1.0, 1.0, 1.0], dtype=np.float64),
            asset_relpath=sibling,
            allow_held_skip=True,
        )
        _check(
            res.status == "SKIPPED_STANDING_HOLD",
            f"Expected SKIPPED_STANDING_HOLD for {sibling}, got {res.status}",
        )


_WINDOWS_HELD_ALIASES: tuple[str, ...] = (
    "models/driver-head-460cc.xml.",
    "models/driver-head-460cc.xml..",
    "models/driver-head-460cc.xml::$DATA",
    "models/driver-head-460cc.urdf",
    "models/driver-head-460cc.mjcf.xml",
    "C:driver-head-460cc.xml",
    "c:driver-head-460cc.xml",
)


@pytest.mark.parametrize("alias", _WINDOWS_HELD_ALIASES)
def test_review_windows_aliases_of_held_asset_are_held(alias: str) -> None:
    """Blocker: spellings Windows opens as the held file must stay held (#16387).

    Trailing dots and the NTFS ``::$DATA`` stream resolve to
    ``driver-head-460cc.xml``; ``.urdf`` and ``.mjcf.xml`` share its stem.
    """
    full = np.array([2.0, 2.0, 2.0], dtype=np.float64)
    half = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    res = verify_urdf_mjcf_extent_parity(
        "box", full, half, asset_relpath=alias, allow_held_skip=True
    )
    _check(
        res.status == "SKIPPED_STANDING_HOLD",
        f"Expected SKIPPED_STANDING_HOLD for {alias!r}, got {res.status}",
    )
    with pytest.raises(HeldAssetBoundaryError):
        verify_urdf_mjcf_extent_parity(
            "box", full, half, asset_relpath=alias, allow_held_skip=False
        )
    forged = ExtentParityAudit(alias, "box", "VERIFIED", 0.0)
    with pytest.raises(SpatialGateContractError):
        build_spatial_rigor_receipt(
            inertia_audits=(_verified_inertia_audit(),),
            extent_audits=(forged,),
            rotational_ke_samples_j=(1.0,),
        )
    sealed = _sealed_forged_receipt(
        inertia_audits=(_verified_inertia_audit(),),
        extent_audits=(forged,),
        rotational_ke_samples_j=(1.0,),
        active_holds=(),
        epic_ready_to_close=True,
    )
    _check(
        verify_spatial_receipt_digest(sealed) is False,
        f"Forged VERIFIED on held alias {alias!r} verified True",
    )


def test_review_triangle_inequality_tolerance_scales_without_absolute_floor() -> None:
    """Triangle inequality bound scales purely by I3 (no bare 1e-12 floor)."""
    tiny_bad = np.diag(np.array([1.0e-13, 1.0e-13, 5.0e-13], dtype=np.float64))
    with pytest.raises(InertiaTriangleInequalityError, match="triangle"):
        validate_spatial_inertia("tiny_bad", 1.0e-6, tiny_bad)

    forged_tiny = SpatialInertiaAudit(
        "tiny_bad", 1.0e-6, (1.0e-13, 1.0e-13, 5.0e-13), -3.0e-13, True
    )
    with pytest.raises(InertiaTriangleInequalityError):
        build_spatial_rigor_receipt(
            inertia_audits=(forged_tiny,),
            extent_audits=(_verified_extent_audit(),),
            rotational_ke_samples_j=(1.0,),
        )
    sealed_tiny = _sealed_forged_receipt(
        inertia_audits=(forged_tiny,),
        extent_audits=(_verified_extent_audit(),),
        rotational_ke_samples_j=(1.0,),
        active_holds=(),
        epic_ready_to_close=True,
    )
    _check(
        verify_spatial_receipt_digest(sealed_tiny) is False,
        "Forged tiny triangle violation verified True via absolute 1e-12 floor",
    )

    forged_margin = SpatialInertiaAudit(
        "tiny_forged_margin", 1.0e-6, (1.0e-13, 1.0e-13, 1.5e-13), 5.0e-13, True
    )
    with pytest.raises(InertiaTriangleInequalityError):
        build_spatial_rigor_receipt(
            inertia_audits=(forged_margin,),
            extent_audits=(_verified_extent_audit(),),
            rotational_ke_samples_j=(1.0,),
        )
    sealed_margin = _sealed_forged_receipt(
        inertia_audits=(forged_margin,),
        extent_audits=(_verified_extent_audit(),),
        rotational_ke_samples_j=(1.0,),
        active_holds=(),
        epic_ready_to_close=True,
    )
    _check(
        verify_spatial_receipt_digest(sealed_margin) is False,
        "Forged 10x triangle margin at tiny scale verified True",
    )

    tiny_planar = np.diag(np.array([1.0e-13, 1.0e-13, 2.0e-13], dtype=np.float64))
    audit_ok = validate_spatial_inertia("tiny_planar", 1.0e-6, tiny_planar)
    _check(audit_ok.passed is True, "Valid tiny planar lamina rejected")
    receipt_ok = build_spatial_rigor_receipt(
        inertia_audits=(audit_ok,),
        extent_audits=(_verified_extent_audit(),),
        rotational_ke_samples_j=(0.0,),
    )
    _check(
        verify_spatial_receipt_digest(receipt_ok) is True,
        "Valid tiny planar receipt failed verification",
    )


def test_review_rotational_ke_tolerance_scales_without_absolute_floor() -> None:
    """Rotational KE bound scales purely by |omega|^2 * ||I||_F without overflow."""
    neg_tiny = -np.eye(3, dtype=np.float64) * 1.0e-13
    # An indefinite tensor is refused by the realizability precondition, which
    # now runs before the frame-invariance bound; the energy never reaches the
    # signed-roundoff branch that this test used to exercise.
    with pytest.raises(SpatialGateContractError, match="SPD"):
        compute_rotated_rotational_ke_j(
            np.eye(3, dtype=np.float64), neg_tiny, [1.0, 0.0, 0.0]
        )

    rz_90 = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    pos_tiny = np.diag(np.array([1.0e-13, 2.0e-13, 2.5e-13], dtype=np.float64))
    ke_tiny = compute_rotated_rotational_ke_j(rz_90, pos_tiny, [1.0, 0.0, 0.0])
    _check(abs(ke_tiny - 1.0e-13) <= 1.0e-25, f"Unexpected tiny KE: {ke_tiny}")

    ke_zero = compute_rotated_rotational_ke_j(rz_90, pos_tiny, [0.0, 0.0, 0.0])
    _check(ke_zero == 0.0, f"Expected 0.0 J at zero omega, got {ke_zero}")

    huge_asym = np.array(
        [[1.0e200, 1.0e199, 0.0], [0.0, 1.0e200, 0.0], [0.0, 0.0, 1.0e200]],
        dtype=np.float64,
    )
    with pytest.raises(SpatialGateContractError, match="asymmetric"):
        validate_spatial_inertia("huge_asym", 1.0, huge_asym)
    with pytest.raises(SpatialGateContractError, match="asymmetric"):
        compute_rotated_rotational_ke_j(
            np.eye(3, dtype=np.float64), huge_asym, [1.0, 0.0, 0.0]
        )


def test_review_extent_parity_rejects_tiny_unhalved_extents() -> None:
    """Relative extent parity refuses unhalved tiny geometries (no bare 1e-12 floor)."""
    with pytest.raises(ExtentConversionParityError, match="half-extent"):
        verify_urdf_mjcf_extent_parity(
            "box",
            [1.0e-13, 1.0e-13, 1.0e-13],
            [1.0e-13, 1.0e-13, 1.0e-13],
            asset_relpath="models/golfer.xml",
        )
    ok = verify_urdf_mjcf_extent_parity(
        "box",
        [1.0e-13, 1.0e-13, 1.0e-13],
        [5.0e-14, 5.0e-14, 5.0e-14],
        asset_relpath="models/golfer.xml",
    )
    _check(ok.status == "VERIFIED", f"Expected VERIFIED for tiny box, got {ok.status}")


def test_review_standard_validation_edge_cases_across_entrypoints() -> None:
    """Cover NaN, inf, out-of-range, and wrong types across all public entrypoints."""
    eye = np.eye(3, dtype=np.float64)
    quat_ok = [1.0, 0.0, 0.0, 0.0]
    pos_ok = [0.0, 0.0, 1.0]

    for bad_scalar in (
        0.0,
        -0.5,
        float("nan"),
        float("inf"),
        float("-inf"),
        "1.0",
        None,
        1 + 0j,
    ):
        with pytest.raises(SpatialGateContractError):
            validate_spatial_inertia("link", cast(Any, bad_scalar), eye)

    for bad_vec3 in (
        [float("nan"), 0.0, 0.0],
        [float("inf"), 0.0, 0.0],
        [float("-inf"), 0.0, 0.0],
        [1.0 + 0j, 0.0, 0.0],
        ["1.0", "0.0", "0.0"],
        [1.0, 0.0],
        None,
    ):
        with pytest.raises(SpatialGateContractError):
            validate_floating_base_pose(bad_vec3, quat_ok)
        with pytest.raises(SpatialGateContractError):
            compute_rotated_rotational_ke_j(eye, eye, bad_vec3)

    for bad_quat in (
        [float("nan"), 0.0, 0.0, 0.0],
        [float("inf"), 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        None,
    ):
        with pytest.raises(SpatialGateContractError):
            validate_floating_base_pose(pos_ok, bad_quat)

    for bad_extent in (
        [0.0, 0.2, 0.2],
        [-0.2, 0.2, 0.2],
        [float("nan"), 0.2, 0.2],
        [float("inf"), 0.2, 0.2],
        None,
    ):
        with pytest.raises(SpatialGateContractError):
            verify_urdf_mjcf_extent_parity(
                "box", bad_extent, [0.1, 0.1, 0.1], asset_relpath="models/golfer.xml"
            )


@pytest.mark.parametrize(
    ("inertia", "exc_type", "match"),
    [
        (np.diag(np.array([0.10, 0.10, -5.0])), SpatialGateContractError, "SPD"),
        (
            np.diag(np.array([-1.0e-13, -1.0e-13, -1.0e-13])),
            SpatialGateContractError,
            "SPD",
        ),
        (np.zeros((3, 3)), SpatialGateContractError, "SPD"),
        (
            np.diag(np.array([0.02, 0.02, 0.05])),
            InertiaTriangleInequalityError,
            "triangle",
        ),
    ],
    ids=["indefinite", "negative-definite", "zero", "triangle-violating"],
)
def test_audit2930_ke_rejects_unrealizable_inertia_before_energy(
    inertia: np.ndarray, exc_type: type[Exception], match: str
) -> None:
    """F-01: 0.5*w^T(R I R^T)w needs I_B > 0 and I1 + I2 >= I3 on every path.

    Previously an indefinite tensor returned 5.0 J and a triangle violator
    returned 1.0 J because the energy helper never checked realizability and
    clamped negative energy to 0.0.
    """
    with pytest.raises(exc_type, match=match):
        compute_rotated_rotational_ke_j(
            np.eye(3, dtype=np.float64),
            inertia.astype(np.float64),
            np.array([10.0, 0.0, 0.0], dtype=np.float64),
        )


def test_audit2930_ke_never_masks_unphysical_energy_as_zero() -> None:
    """F-01/POST-01: unrealizable inertia must raise, not silently clamp to 0 J."""
    indefinite = np.diag(np.array([0.10, 0.10, -5.0], dtype=np.float64))
    with pytest.raises(SpatialGateContractError):
        compute_rotated_rotational_ke_j(
            np.eye(3, dtype=np.float64),
            indefinite,
            np.array([1.0, 0.0, 0.0], dtype=np.float64),
        )


def test_audit2930_real_array_rejects_lossy_numeric_dtypes() -> None:
    """F-04: float64 coercion must not silently round int64 > 2**53 or widen float16."""
    quat_ok = [1.0, 0.0, 0.0, 0.0]
    with pytest.raises(SpatialGateContractError):
        validate_floating_base_pose(
            np.array([2**53 + 1, 0, 0], dtype=np.int64), quat_ok
        )
    with pytest.raises(SpatialGateContractError):
        validate_floating_base_pose(
            np.array([1.0, 0.0, 0.0], dtype=np.float16), quat_ok
        )
    with pytest.raises(SpatialGateContractError):
        validate_floating_base_pose(np.array([], dtype=np.int64), quat_ok)
    # Exactly representable integers and float32 still coerce losslessly.
    exact = validate_floating_base_pose(
        np.array([2**53, 0, 0], dtype=np.int64), quat_ok
    )
    _check(exact.position_m[0] == float(2**53), "2**53 must coerce exactly")
    narrow = validate_floating_base_pose(
        np.array([1.0, 0.0, 0.0], dtype=np.float32), quat_ok
    )
    _check(narrow.position_m == (1.0, 0.0, 0.0), "float32 must coerce exactly")


def test_audit2930_held_skip_still_validates_extent_inputs() -> None:
    """F-05: the #16387 early return must not bypass extent preconditions."""
    held = "assets/club_heads/driver-head-460cc.xml"
    with pytest.raises(SpatialGateContractError):
        verify_urdf_mjcf_extent_parity(
            "box",
            cast(Any, [float("nan"), -1.0, True]),
            cast(Any, "not_an_array"),
            asset_relpath=held,
            allow_held_skip=True,
        )
    with pytest.raises(SpatialGateContractError):
        verify_urdf_mjcf_extent_parity(
            "box",
            [0.2, 0.2, 0.2],
            [-0.1, -0.1, -0.1],
            asset_relpath=held,
            allow_held_skip=True,
        )
    with pytest.raises(SpatialGateContractError):
        verify_urdf_mjcf_extent_parity(
            "cylinder",
            [0.04, 0.50],
            [0.04, 0.25, 0.10],
            asset_relpath=held,
            allow_held_skip=True,
        )


def test_audit2930_receipt_requires_ascending_moments_and_nonblank_holds() -> None:
    """F-06: canonical ascending principal moments; blank hold labels refused."""
    extent = _verified_extent_audit()
    unsorted = SpatialInertiaAudit("pelvis", 2.0, (0.04, 0.02, 0.03), 0.01, True)
    with pytest.raises(SpatialGateContractError):
        build_spatial_rigor_receipt(
            inertia_audits=(unsorted,),
            extent_audits=(extent,),
            rotational_ke_samples_j=(1.0,),
        )
    with pytest.raises(SpatialGateContractError):
        build_spatial_rigor_receipt(
            inertia_audits=(_verified_inertia_audit(),),
            extent_audits=(extent,),
            rotational_ke_samples_j=(1.0,),
            active_holds=("   ",),
        )
    sealed = _sealed_forged_receipt(
        inertia_audits=(unsorted,),
        extent_audits=(extent,),
        rotational_ke_samples_j=(1.0,),
        active_holds=(),
        epic_ready_to_close=True,
    )
    _check(
        verify_spatial_receipt_digest(sealed) is False,
        "Receipt with unsorted principal moments verified True",
    )


# --- Audit 3028 (2026-12-20) live-head blockers -------------------------------


def test_audit3028_cyclic_containers_fail_closed() -> None:
    """P0-1: self-referential inputs must raise the contract error, not RecursionError."""
    cyc: list[object] = []
    cyc.append(cyc)
    cyc_obj = np.empty((1,), dtype=object)
    cyc_obj[0] = cyc_obj
    for bad in (cyc, (cyc,), cyc_obj):
        with pytest.raises(SpatialGateContractError):
            validate_spatial_inertia("pelvis", 5.0, cast(Any, bad))


def test_audit3028_non_list_sequences_cannot_hide_bool_elements() -> None:
    """P0-1: deque/custom sequences are coerced by numpy and must be walked too."""
    bool_deque = deque(
        [deque([True, 0.0, 0.0]), deque([0.0, 1.0, 0.0]), deque([0.0, 0.0, 1.0])]
    )
    with pytest.raises(SpatialGateContractError):
        validate_spatial_inertia("pelvis", 5.0, cast(Any, bool_deque))

    class BoolRows:
        def __len__(self) -> int:
            return 3

        def __getitem__(self, index: int) -> object:
            rows = [[True, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            return rows[index]

    with pytest.raises(SpatialGateContractError):
        validate_spatial_inertia("pelvis", 5.0, cast(Any, BoolRows()))
    with pytest.raises(SpatialGateContractError):
        validate_floating_base_pose(
            cast(Any, deque([np.bool_(True), 0.0, 0.0])), [1.0, 0.0, 0.0, 0.0]
        )


def test_audit3028_overflowing_inertia_never_leaks_or_fails_open() -> None:
    """P0-2: sym/floor and non-finite eigenvalues must raise, never pass as inf margin."""
    extreme = np.diag(np.array([1.0e308, 1.0e308, 1.5e308], dtype=np.float64))
    with pytest.raises(SpatialGateContractError):
        validate_spatial_inertia("extreme_link", 1.0, extreme)
    with pytest.raises(SpatialGateContractError):
        compute_rotated_rotational_ke_j(np.eye(3), extreme, [1.0, 0.0, 0.0])

    coupled = 1.0e308 * np.array(
        [[0.89, 0.50, 0.50], [0.50, 0.89, 0.50], [0.50, 0.50, 0.89]],
        dtype=np.float64,
    )
    with pytest.raises(SpatialGateContractError):
        validate_spatial_inertia("coupled", 1.0, coupled)


def test_audit3028_origin_referenced_inertia_requires_realizable_com_shift() -> None:
    """P0-3: link_origin tensors are checked through the Huygens-Steiner shift."""
    offset = np.array([0.0, 0.0, 0.35], dtype=np.float64)
    mass = 1.0
    shift = mass * ((offset @ offset) * np.eye(3) - np.outer(offset, offset))
    i_com = np.diag(np.array([0.2, 0.2, 0.1], dtype=np.float64))

    bad_origin = np.diag(np.array([0.12, 0.12, 0.02], dtype=np.float64))
    with pytest.raises(SpatialGateContractError):
        validate_spatial_inertia(
            "forearm",
            mass,
            bad_origin,
            com_offset_m=offset,
            inertia_frame="link_origin",
        )

    audit = validate_spatial_inertia(
        "forearm",
        mass,
        i_com + shift,
        com_offset_m=offset,
        inertia_frame="link_origin",
    )
    _check(audit.passed, "Realizable origin-referenced inertia was refused")

    with pytest.raises(SpatialGateContractError):
        validate_spatial_inertia("forearm", mass, i_com, inertia_frame="link_origin")
    with pytest.raises(SpatialGateContractError):
        validate_spatial_inertia("forearm", mass, i_com, com_offset_m=offset)
    with pytest.raises(SpatialGateContractError):
        validate_spatial_inertia(
            "forearm",
            mass,
            i_com + shift,
            com_offset_m=offset,
            inertia_frame=cast(Any, "bogus"),
        )


@pytest.mark.parametrize(
    "bad_path",
    [
        "../assets/box.xml",
        "C:/repo/assets/box.xml",
        "\\\\server\\share\\box.xml",
        "/abs/assets/box.xml",
        "assets/DRIVER~1.XML",
    ],
    ids=["parent", "drive", "unc", "absolute", "short-name"],
)
def test_audit3028_unsafe_asset_paths_fail_closed(bad_path: str) -> None:
    """P1-3: parent traversal, absolute/drive/UNC and 8.3 aliases are refused."""
    with pytest.raises(SpatialGateContractError):
        verify_urdf_mjcf_extent_parity(
            "box",
            [0.2, 0.2, 0.2],
            [0.1, 0.1, 0.1],
            asset_relpath=bad_path,
        )


@pytest.mark.parametrize(
    "bad_path",
    [
        "../assets/box.xml",
        "C:/repo/assets/box.xml",
        "\\\\server\\share\\box.xml",
        "/abs/assets/box.xml",
        "assets/DRIVER~1.XML",
    ],
    ids=["parent", "drive", "unc", "absolute", "short-name"],
)
def test_audit3028_receipt_refuses_unsafe_verified_paths(bad_path: str) -> None:
    """P1-3 at the receipt layer: forged VERIFIED audits must not seal ready."""
    inertia = (SpatialInertiaAudit("link", 1.0, (0.1, 0.1, 0.15), 0.05, True),)
    forged = (ExtentParityAudit(bad_path, "box", "VERIFIED", 0.0),)
    with pytest.raises(SpatialGateContractError):
        build_spatial_rigor_receipt(
            inertia_audits=inertia,
            extent_audits=forged,
            rotational_ke_samples_j=(0.0,),
        )
    draft = SpatialRigorReceiptV1(
        "spatial_rigor_receipt_v1",
        FRAME_ID,
        UNITS,
        inertia,
        forged,
        (0.0,),
        (),
        True,
        "",
    )
    sealed = replace(
        draft,
        receipt_sha256=hashlib.sha256(
            draft.to_canonical_json().encode("utf-8")
        ).hexdigest(),
    )
    _check(
        verify_spatial_receipt_digest(sealed) is False,
        f"Sealed forged receipt verified True for {bad_path!r}",
    )


def test_audit3028_held_stem_survives_parent_segments() -> None:
    """P1-3: a path that opens the held file through .. must still be held."""
    with pytest.raises(HeldAssetBoundaryError):
        verify_urdf_mjcf_extent_parity(
            "box",
            [0.2, 0.2, 0.2],
            [0.1, 0.1, 0.1],
            asset_relpath="assets/club_heads/driver-head-460cc.xml/..",
            allow_held_skip=False,
        )


def test_audit3028_pose_dto_canonicalizes_signed_zero_and_double_cover() -> None:
    """P1-2: DTO fields are canonical (-0.0 stripped, q_w  hemisphere)."""
    rec = validate_floating_base_pose(
        np.array([-0.0, 0.0, 1.0]),
        np.array([-1.0, -0.0, 0.0, 0.0]),
    )
    _check(
        math.copysign(1.0, float(rec.position_m[0])) == 1.0,
        f"position -0.0 not canonicalized: {rec.position_m}",
    )
    _check(
        rec.quat_wxyz == (1.0, 0.0, 0.0, 0.0),
        f"antipodal quaternion not canonicalized: {rec.quat_wxyz}",
    )
    half_turn = validate_floating_base_pose(
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, -1.0, -0.0, 0.0]),
    )
    _check(
        half_turn.quat_wxyz == (0.0, 1.0, 0.0, 0.0),
        f"q_w == 0 tie-break not canonicalized: {half_turn.quat_wxyz}",
    )


@pytest.mark.parametrize(
    "bad_path",
    [
        "assets/box.xml:evil",
        "assets/box.xml::$DATA",
        "assets/box.xml.",
        "assets/dir./box.xml",
        "assets/box.xml /x.xml",
    ],
    ids=[
        "ads-stream",
        "ads-data",
        "trailing-dot-file",
        "trailing-dot-dir",
        "trailing-space",
    ],
)
def test_audit3028b_windows_alias_paths_fail_closed(bad_path: str) -> None:
    """P1-3 residue: ADS/trailing-dot/space aliases name a different stream
    or spelling than the recorded path, so VERIFIED must refuse them in the
    public API and at the receipt layer."""
    with pytest.raises(SpatialGateContractError):
        verify_urdf_mjcf_extent_parity(
            "box",
            [0.2, 0.2, 0.2],
            [0.1, 0.1, 0.1],
            asset_relpath=bad_path,
        )
    inertia = (SpatialInertiaAudit("link", 1.0, (0.1, 0.1, 0.15), 0.05, True),)
    forged = (ExtentParityAudit(bad_path, "box", "VERIFIED", 0.0),)
    with pytest.raises(SpatialGateContractError):
        build_spatial_rigor_receipt(
            inertia_audits=inertia,
            extent_audits=forged,
            rotational_ke_samples_j=(0.0,),
        )
    draft = SpatialRigorReceiptV1(
        "spatial_rigor_receipt_v1",
        FRAME_ID,
        UNITS,
        inertia,
        forged,
        (0.0,),
        (),
        True,
        "",
    )
    sealed = replace(
        draft,
        receipt_sha256=hashlib.sha256(
            draft.to_canonical_json().encode("utf-8")
        ).hexdigest(),
    )
    _check(
        verify_spatial_receipt_digest(sealed) is False,
        f"Sealed forged receipt verified True for {bad_path!r}",
    )


def test_audit3028b_non_string_kind_status_and_frame_refused() -> None:
    """Size-1 ndarrays equal their string element, so tuple membership alone
    accepts them; kind/status/frame must be ``str`` before membership."""
    inertia = (SpatialInertiaAudit("link", 1.0, (0.1, 0.1, 0.15), 0.05, True),)
    with pytest.raises(SpatialGateContractError):
        verify_urdf_mjcf_extent_parity(
            cast(Any, np.array(["box"])),
            [0.2, 0.2, 0.2],
            [0.1, 0.1, 0.1],
            asset_relpath="assets/box.xml",
        )
    with pytest.raises(SpatialGateContractError):
        validate_spatial_inertia(
            "link",
            1.0,
            np.eye(3) * 0.01,
            inertia_frame=cast(Any, np.array(["com"])),
        )
    with pytest.raises(SpatialGateContractError):
        build_spatial_rigor_receipt(
            inertia_audits=inertia,
            extent_audits=(
                ExtentParityAudit(
                    "assets/box.xml",
                    cast(Any, np.array(["box"])),
                    "VERIFIED",
                    0.0,
                ),
            ),
            rotational_ke_samples_j=(0.0,),
        )
    with pytest.raises(SpatialGateContractError):
        build_spatial_rigor_receipt(
            inertia_audits=inertia,
            extent_audits=(
                ExtentParityAudit(
                    "assets/box.xml",
                    "box",
                    cast(Any, np.array(["VERIFIED"])),
                    0.0,
                ),
            ),
            rotational_ke_samples_j=(0.0,),
        )


def test_audit3028b_errstate_overflow_never_leaks_floatingpointerror() -> None:
    """P0-2/P1-1 residue: caller ``errstate(all='raise')`` must not leak.

    Overflow-prone arithmetic is evaluated under a local ignore-and-check
    errstate, so extreme tensors, huge offsets, rotations and quaternions
    fail closed as ``SpatialGateContractError`` instead of escaping as a
    bare ``FloatingPointError``.
    """
    huge_asym = np.array(
        [[1.0, 1.0e308, 0.0], [-1.0e308, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    with np.errstate(all="raise"), pytest.raises(SpatialGateContractError):
        validate_spatial_inertia("x", 1.0, huge_asym)
    with np.errstate(all="raise"), pytest.raises(SpatialGateContractError):
        validate_spatial_inertia(
            "x",
            1.0,
            np.eye(3) * 0.2,
            com_offset_m=np.array([1.0e200, 0.0, 0.0]),
            inertia_frame="link_origin",
        )
    with np.errstate(all="raise"), pytest.raises(SpatialGateContractError):
        compute_rotated_rotational_ke_j(
            np.full((3, 3), 1.0e200), np.eye(3) * 0.1, [1.0, 0.0, 0.0]
        )
    with np.errstate(all="raise"), pytest.raises(SpatialGateContractError):
        validate_floating_base_pose([0.0, 0.0, 0.0], [1.0e200, 0.0, 0.0, 0.0])
    with np.errstate(all="raise"), pytest.raises(SpatialGateContractError):
        compute_rotated_rotational_ke_j(
            np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            np.diag([1.0e-100, 1.0e15, 1.0e15]),
            np.array([0.0, 1.0e150, 0.0]),
        )


def test_audit3028b_subnormal_extents_rejected_under_errstate() -> None:
    """P1-1 residue: subnormal extents underflow ``0.5 * urdf`` to zero and
    must fail closed as a contract error, never leak ``FloatingPointError``
    or a divide-by-zero warning under a strict caller errstate."""
    with np.errstate(all="raise"), pytest.raises(SpatialGateContractError):
        verify_urdf_mjcf_extent_parity(
            "box",
            [5.0e-324, 5.0e-324, 5.0e-324],
            [5.0e-324, 5.0e-324, 5.0e-324],
            asset_relpath="assets/box.xml",
        )


@pytest.mark.parametrize(
    "oversized_moments",
    [
        (1.0e13, 1.0e13, 1.0e13),
        (1.0e308, 1.0e308, 1.0e308),
    ],
    ids=["above-si-ceiling", "near-float64-max"],
)
def test_receipt_refuses_principal_moments_above_si_ceiling(
    oversized_moments: tuple[float, float, float],
) -> None:
    """Receipt layer must enforce the same SI inertia ceiling as the public API."""
    l1, l2, l3 = oversized_moments
    forged = (
        SpatialInertiaAudit("link", 1.0, oversized_moments, l1 - (l3 - l2), True),
    )
    extent = (ExtentParityAudit("assets/box.xml", "box", "VERIFIED", 0.0),)
    with pytest.raises(SpatialGateContractError):
        build_spatial_rigor_receipt(
            inertia_audits=forged,
            extent_audits=extent,
            rotational_ke_samples_j=(0.0,),
        )
    draft = SpatialRigorReceiptV1(
        "spatial_rigor_receipt_v1",
        FRAME_ID,
        UNITS,
        forged,
        extent,
        (0.0,),
        (),
        True,
        "",
    )
    sealed = replace(
        draft,
        receipt_sha256=hashlib.sha256(
            draft.to_canonical_json().encode("utf-8")
        ).hexdigest(),
    )
    _check(
        verify_spatial_receipt_digest(sealed) is False,
        f"Forged receipt above SI ceiling verified True for {oversized_moments}",
    )


def test_non_string_pose_frame_units_and_receipt_metadata_refused() -> None:
    """Size-1/multi-element ndarrays must be refused as frame_id, units, and receipt metadata."""
    pos = [0.0, 0.0, 1.0]
    quat = [1.0, 0.0, 0.0, 0.0]
    for bad_frame in (
        np.array([FRAME_ID]),
        np.array([FRAME_ID, FRAME_ID]),
    ):
        with pytest.raises(SpatialGateContractError):
            validate_floating_base_pose(pos, quat, frame_id=cast(Any, bad_frame))
    for bad_units in (
        np.array([UNITS]),
        np.array([UNITS, UNITS]),
    ):
        with pytest.raises(SpatialGateContractError):
            validate_floating_base_pose(pos, quat, units=cast(Any, bad_units))

    honest = build_spatial_rigor_receipt(
        inertia_audits=(
            SpatialInertiaAudit("link", 1.0, (0.1, 0.1, 0.15), 0.05, True),
        ),
        extent_audits=(ExtentParityAudit("assets/box.xml", "box", "VERIFIED", 0.0),),
        rotational_ke_samples_j=(0.0,),
    )
    for bad_meta in (
        {"schema_version": cast(Any, np.array(["spatial_rigor_receipt_v1"]))},
        {"coordinate_frame": cast(Any, np.array([FRAME_ID, FRAME_ID]))},
        {"units": cast(Any, np.array([UNITS, UNITS]))},
    ):
        forged = replace(honest, **bad_meta)
        _check(
            verify_spatial_receipt_digest(forged) is False,
            f"Non-string receipt metadata verified True: {bad_meta!r}",
        )


def test_valid_small_scale_physics_survives_strict_errstate_underflow() -> None:
    """Valid small-scale inputs must not leak FloatingPointError under errstate(all='raise')."""
    tiny_inertia = np.eye(3, dtype=np.float64) * 1.0e-308
    tiny_rot = np.array(
        [[1.0, -1.0e-200, 0.0], [1.0e-200, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    with np.errstate(all="raise"):
        tiny_audit = validate_spatial_inertia("tiny", 1.0, tiny_inertia)
        _check(tiny_audit.passed is True, "Tiny realizable inertia should pass")
        shift_audit = validate_spatial_inertia(
            "link",
            1.0,
            np.eye(3, dtype=np.float64) * 0.1,
            com_offset_m=np.array([1.0e-200, 0.0, 0.0], dtype=np.float64),
            inertia_frame="link_origin",
        )
        _check(shift_audit.passed is True, "Tiny CoM offset should pass")
        ke_rot = compute_rotated_rotational_ke_j(
            tiny_rot, np.eye(3, dtype=np.float64) * 0.1, [1.0, 0.0, 0.0]
        )
        _check(abs(ke_rot - 0.05) <= 1.0e-12, f"Unexpected KE: {ke_rot}")
        ke_tiny_omega = compute_rotated_rotational_ke_j(
            np.eye(3, dtype=np.float64),
            np.eye(3, dtype=np.float64) * 0.1,
            [1.0e-200, 0.0, 0.0],
        )
        _check(ke_tiny_omega == 0.0, f"Unexpected underflow KE: {ke_tiny_omega}")


def test_scalar_real_float_refuses_lossy_int_and_float16() -> None:
    """Scalar float64 coercion must match array precision checks (no >2**53 int or float16)."""
    eye = np.eye(3, dtype=np.float64) * 0.1
    inertia = (SpatialInertiaAudit("link", 1.0, (0.1, 0.1, 0.15), 0.05, True),)
    extent = (ExtentParityAudit("assets/box.xml", "box", "VERIFIED", 0.0),)

    exact = validate_spatial_inertia("link", cast(Any, 2**53), eye)
    _check(exact.mass_kg == float(2**53), "Exact 2**53 mass should be accepted")

    for bad_scalar in (2**53 + 1, -(2**53 + 1), np.float16(1.5)):
        with pytest.raises(SpatialGateContractError):
            validate_spatial_inertia("link", cast(Any, bad_scalar), eye)
    for bad_ke in (2**53 + 1, np.float16(1.0)):
        with pytest.raises(SpatialGateContractError):
            build_spatial_rigor_receipt(
                inertia_audits=inertia,
                extent_audits=extent,
                rotational_ke_samples_j=(cast(Any, bad_ke),),
            )


class _HostileLenGetItem:
    """Wrong-type object whose sequence protocol raises a bare RuntimeError."""

    def __len__(self) -> int:
        raise RuntimeError("hostile __len__")

    def __getitem__(self, index: int) -> float:
        raise RuntimeError("hostile __getitem__")


class _HostileArray:
    """Wrong-type object whose __array__ raises a bare RuntimeError."""

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        raise RuntimeError("hostile __array__")


def test_review_hostile_sequence_objects_fail_closed_as_contract() -> None:
    """Hostile __len__/__getitem__/__array__ must not leak raw errors from any entrypoint."""
    eye = np.eye(3, dtype=np.float64)
    for hostile in (_HostileLenGetItem(), _HostileArray()):
        with pytest.raises(SpatialGateContractError):
            validate_spatial_inertia("link", 1.0, cast(Any, hostile))
        with pytest.raises(SpatialGateContractError):
            compute_rotated_rotational_ke_j(cast(Any, hostile), eye, [1.0, 0.0, 0.0])
        with pytest.raises(SpatialGateContractError):
            validate_floating_base_pose(cast(Any, hostile), [1.0, 0.0, 0.0, 0.0])


def test_review_masked_arrays_refused_not_unmasked() -> None:
    """Masked entries must never be silently replaced by their underlying data."""
    masked_eye = np.ma.masked_array(
        np.eye(3, dtype=np.float64), mask=np.eye(3, dtype=bool)
    )
    with pytest.raises(SpatialGateContractError):
        validate_spatial_inertia("link", 1.0, cast(Any, masked_eye))
    with pytest.raises(SpatialGateContractError):
        compute_rotated_rotational_ke_j(
            np.eye(3, dtype=np.float64), cast(Any, masked_eye), [1.0, 0.0, 0.0]
        )
    with pytest.raises(SpatialGateContractError):
        validate_floating_base_pose(
            cast(Any, np.ma.masked_array([0.0, 0.0, 1.0], mask=[True, False, False])),
            [1.0, 0.0, 0.0, 0.0],
        )


class _MaskedArrayProvider:
    """Object whose __array__ hands back a MaskedArray (mask must not be dropped)."""

    def __array__(self, dtype: Any = None, copy: Any = None) -> Any:
        masked = np.ma.masked_array(
            np.eye(3, dtype=np.float64), mask=np.eye(3, dtype=bool)
        )
        return masked


def test_review_nested_masked_inputs_refused_not_unmasked() -> None:
    """Masked data nested in containers or via __array__ must fail closed."""
    masked_row = np.ma.masked_array(
        [1.0, 0.0, 0.0], mask=[True, False, False], dtype=np.float64
    )
    with pytest.raises(SpatialGateContractError):
        validate_spatial_inertia(
            "link",
            1.0,
            cast(Any, [masked_row, [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        )
    with pytest.raises(SpatialGateContractError):
        validate_spatial_inertia(
            "link",
            1.0,
            cast(
                Any,
                np.array([masked_row, [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=object),
            ),
        )
    masked_scalar = np.ma.masked_array([1.0], mask=[True])[0]
    with pytest.raises(SpatialGateContractError):
        validate_floating_base_pose(
            cast(Any, [masked_scalar, 0.0, 0.95]), [1.0, 0.0, 0.0, 0.0]
        )
    with pytest.raises(SpatialGateContractError):
        validate_spatial_inertia("link", 1.0, cast(Any, _MaskedArrayProvider()))
    with pytest.raises(SpatialGateContractError):
        compute_rotated_rotational_ke_j(
            np.eye(3, dtype=np.float64),
            np.eye(3, dtype=np.float64),
            cast(Any, [masked_scalar, 0.0, 0.0]),
        )


def test_review_degenerate_asset_paths_are_not_file_assets() -> None:
    """Directory spellings ('.', './', trailing slash) cannot seal a VERIFIED audit."""
    for degenerate in (".", "./", "models/", "models/."):
        with pytest.raises(SpatialGateContractError):
            verify_urdf_mjcf_extent_parity(
                "box",
                [1.0, 1.0, 1.0],
                [0.5, 0.5, 0.5],
                asset_relpath=degenerate,
            )


def test_review_receipt_containers_must_be_tuples_not_lists() -> None:
    """Declared tuple-typed receipt fields must refuse list spellings in builder and verifier."""
    inertia = (SpatialInertiaAudit("link", 1.0, (0.1, 0.1, 0.15), 0.05, True),)
    extent = (ExtentParityAudit("assets/box.xml", "box", "VERIFIED", 0.0),)
    honest = build_spatial_rigor_receipt(
        inertia_audits=inertia,
        extent_audits=extent,
        rotational_ke_samples_j=(0.0,),
    )
    with pytest.raises(SpatialGateContractError):
        build_spatial_rigor_receipt(
            inertia_audits=cast(Any, list(inertia)),
            extent_audits=extent,
            rotational_ke_samples_j=(0.0,),
        )
    with pytest.raises(SpatialGateContractError):
        build_spatial_rigor_receipt(
            inertia_audits=inertia,
            extent_audits=extent,
            rotational_ke_samples_j=cast(Any, [0.0]),
        )
    with pytest.raises(SpatialGateContractError):
        build_spatial_rigor_receipt(
            inertia_audits=(
                SpatialInertiaAudit(
                    "link", 1.0, cast(Any, [0.1, 0.1, 0.15]), 0.05, True
                ),
            ),
            extent_audits=extent,
            rotational_ke_samples_j=(0.0,),
        )
    forged = replace(
        honest,
        inertia_audits=cast(Any, list(inertia)),
        rotational_ke_samples_j=cast(Any, [0.0]),
    )
    _check(
        verify_spatial_receipt_digest(forged) is False,
        "List-container forged receipt verified True",
    )
    forged_moments = replace(
        honest,
        inertia_audits=(
            SpatialInertiaAudit("link", 1.0, cast(Any, [0.1, 0.1, 0.15]), 0.05, True),
        ),
    )
    _check(
        verify_spatial_receipt_digest(forged_moments) is False,
        "List-moments forged receipt verified True",
    )


def test_p2_sphere_radius_maps_one_to_one() -> None:
    """P2: a URDF sphere radius is already the MJCF size (r -> r), not halved."""
    audit = verify_urdf_mjcf_extent_parity(
        "sphere",
        np.array([0.05], dtype=np.float64),
        np.array([0.05], dtype=np.float64),
        asset_relpath="models/golfer.xml",
    )
    _check(audit.status == "VERIFIED", f"sphere parity refused: {audit.status}")
    _check(
        audit.max_abs_err_m == 0.0,
        f"sphere radius parity error {audit.max_abs_err_m}",
    )


def test_p2_sphere_diameter_leak_is_refused() -> None:
    """P2: a sphere diameter leaked into MJCF size must fail loud."""
    with pytest.raises(ExtentConversionParityError, match="half-extent"):
        verify_urdf_mjcf_extent_parity(
            "sphere",
            np.array([0.05], dtype=np.float64),
            np.array([0.10], dtype=np.float64),
            asset_relpath="models/golfer.xml",
        )


def test_p2_ellipsoid_semi_axes_half_extent_parity() -> None:
    """P2: URDF full diameters (2a, 2b, 2c) map to MJCF semi-axes (a, b, c)."""
    audit = verify_urdf_mjcf_extent_parity(
        "ellipsoid",
        np.array([0.20, 0.10, 0.30], dtype=np.float64),
        np.array([0.10, 0.05, 0.15], dtype=np.float64),
        asset_relpath="models/golfer.xml",
    )
    _check(audit.status == "VERIFIED", f"ellipsoid parity refused: {audit.status}")

    with pytest.raises(ExtentConversionParityError, match="half-extent"):
        verify_urdf_mjcf_extent_parity(
            "ellipsoid",
            np.array([0.20, 0.10, 0.30], dtype=np.float64),
            np.array([0.20, 0.10, 0.30], dtype=np.float64),
            asset_relpath="models/golfer.xml",
        )


def test_p2_fromto_axis_half_length_and_radius_parity() -> None:
    """P2: an MJCF ``fromto`` axis carries only the radius; its span is the length."""
    audit = verify_urdf_mjcf_extent_parity(
        "capsule",
        np.array([0.04, 0.50], dtype=np.float64),
        np.array([0.04], dtype=np.float64),
        asset_relpath="models/golfer.xml",
        mjcf_fromto_m=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5], dtype=np.float64),
    )
    _check(audit.status == "VERIFIED", f"fromto capsule refused: {audit.status}")

    with pytest.raises(ExtentConversionParityError, match="half-extent"):
        verify_urdf_mjcf_extent_parity(
            "capsule",
            np.array([0.04, 0.50], dtype=np.float64),
            np.array([0.04], dtype=np.float64),
            asset_relpath="models/golfer.xml",
            mjcf_fromto_m=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.4], dtype=np.float64),
        )


def test_p2_fromto_requires_axis_capable_kind_shape_and_span() -> None:
    """P2: fromto is a precondition only for cylinder/capsule, shape (6,), span > 0."""
    with pytest.raises(SpatialGateContractError):
        verify_urdf_mjcf_extent_parity(
            "box",
            np.array([0.4, 0.2, 0.6], dtype=np.float64),
            np.array([0.2, 0.1, 0.3], dtype=np.float64),
            asset_relpath="models/golfer.xml",
            mjcf_fromto_m=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5], dtype=np.float64),
        )
    with pytest.raises(SpatialGateContractError):
        verify_urdf_mjcf_extent_parity(
            "cylinder",
            np.array([0.04, 0.50], dtype=np.float64),
            np.array([0.04], dtype=np.float64),
            asset_relpath="models/golfer.xml",
            mjcf_fromto_m=np.array([0.0, 0.0, 0.0], dtype=np.float64),
        )
    with pytest.raises(SpatialGateContractError):
        # A zero-length axis names no capsule at all.
        verify_urdf_mjcf_extent_parity(
            "cylinder",
            np.array([0.04, 0.50], dtype=np.float64),
            np.array([0.04], dtype=np.float64),
            asset_relpath="models/golfer.xml",
            mjcf_fromto_m=np.array([0.1, 0.0, 0.0, 0.1, 0.0, 0.0], dtype=np.float64),
        )


def test_p2_fromto_validated_on_held_early_return_path() -> None:
    """P2: preconditions hold on every code path, including the held skip."""
    with pytest.raises(SpatialGateContractError):
        verify_urdf_mjcf_extent_parity(
            "capsule",
            np.array([0.04, 0.50], dtype=np.float64),
            np.array([0.04], dtype=np.float64),
            asset_relpath="assets/club_heads/driver-head-460cc.xml",
            mjcf_fromto_m=np.array(
                [0.0, 0.0, float("nan"), 0.0, 0.0, 0.5], dtype=np.float64
            ),
        )
    held = verify_urdf_mjcf_extent_parity(
        "sphere",
        np.array([0.05], dtype=np.float64),
        np.array([0.05], dtype=np.float64),
        asset_relpath="assets/club_heads/driver-head-460cc.xml",
    )
    _check(
        held.status == "SKIPPED_STANDING_HOLD",
        f"Expected SKIPPED_STANDING_HOLD for a held sphere, got {held.status}",
    )


def test_p2_receipt_accepts_sphere_and_ellipsoid_extent_kinds() -> None:
    """P2: the sealed receipt contract accepts the newly supported kinds."""
    sphere = verify_urdf_mjcf_extent_parity(
        "sphere",
        np.array([0.05], dtype=np.float64),
        np.array([0.05], dtype=np.float64),
        asset_relpath="models/golfer.xml",
    )
    receipt = build_spatial_rigor_receipt(
        inertia_audits=(_verified_inertia_audit(),),
        extent_audits=(sphere,),
        rotational_ke_samples_j=(1.0,),
    )
    _check(receipt.epic_ready_to_close is True, "sphere receipt not ready to close")
    _check(
        verify_spatial_receipt_digest(receipt) is True,
        "sphere receipt failed digest verification",
    )


def _sealed_valid_receipt(**overrides: Any) -> SpatialRigorReceiptV1:
    """Seal an otherwise-honest, verifiable receipt after one field override."""
    honest = build_spatial_rigor_receipt(
        inertia_audits=(_verified_inertia_audit(),),
        extent_audits=(_verified_extent_audit(),),
        rotational_ke_samples_j=(1.0,),
    )
    _check(
        verify_spatial_receipt_digest(honest) is True,
        "honest receipt does not verify",
    )
    draft = replace(honest, receipt_sha256="", **overrides)
    return replace(
        draft,
        receipt_sha256=hashlib.sha256(
            draft.to_canonical_json().encode("utf-8")
        ).hexdigest(),
    )


def test_review_non_ascii_receipt_digest_returns_false_not_type_error() -> None:
    """Blocker 1: a non-ASCII digest must fail closed, never leak TypeError."""
    forged = replace(_sealed_valid_receipt(), receipt_sha256="é" * 64)
    _check(
        verify_spatial_receipt_digest(forged) is False,
        "non-ASCII digest did not fail closed",
    )


def test_review_ac04_non_orthogonal_det_one_rotation_refused() -> None:
    """AC-04: a shear with det == +1 is not SO(3) and must be refused."""
    shear = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    with pytest.raises(RightHandedFrameError, match="not orthogonal"):
        compute_rotated_rotational_ke_j(shear, np.eye(3), [1.0, 0.0, 0.0])


def test_review_ke_refuses_overflowing_omega_instead_of_returning_inf() -> None:
    """Audit-3028 overflow: omega at 1e200 overflows both KE forms to inf."""
    with pytest.raises(SpatialGateContractError, match="Frame-invariance"):
        compute_rotated_rotational_ke_j(
            np.eye(3), np.diag([0.1, 0.2, 0.25]), [1.0e200, 0.0, 0.0]
        )


def test_review_extent_subnormal_urdf_extent_refused() -> None:
    """Subnormal extents are below the smallest normal float64 and refused."""
    with pytest.raises(SpatialGateContractError, match="smallest normal"):
        verify_urdf_mjcf_extent_parity(
            "box",
            [1.0e-310, 1.0e-310, 1.0e-310],
            [5.0e-311, 5.0e-311, 5.0e-311],
            asset_relpath="models/golfer.xml",
        )


def test_review_receipt_refuses_negative_extent_parity_error() -> None:
    """A sealed receipt with a negative parity error is not a valid audit."""
    forged = _sealed_valid_receipt(
        extent_audits=(ExtentParityAudit("models/golfer.xml", "box", "VERIFIED", -5.0),)
    )
    _check(
        verify_spatial_receipt_digest(forged) is False,
        "negative parity error verified",
    )


def test_review_receipt_refuses_nonpositive_principal_moments() -> None:
    """A passing inertia audit with a zero principal moment is impossible."""
    forged = _sealed_valid_receipt(
        inertia_audits=(SpatialInertiaAudit("pelvis", 2.0, (0.0, 1.0, 1.0), 0.0, True),)
    )
    _check(
        verify_spatial_receipt_digest(forged) is False,
        "non-positive principal moment verified",
    )


def test_review_receipt_refuses_unsorted_principal_moments() -> None:
    """Principal moments must be canonical ascending in a sealed receipt."""
    forged = _sealed_valid_receipt(
        inertia_audits=(SpatialInertiaAudit("pelvis", 2.0, (2.0, 1.0, 3.0), 0.0, True),)
    )
    _check(
        verify_spatial_receipt_digest(forged) is False,
        "unsorted principal moments verified",
    )


@pytest.mark.parametrize(
    "overrides",
    [{"coordinate_frame": "y_up_lh"}, {"units": "imperial"}],
    ids=["frame", "units"],
)
def test_review_resealed_wrong_frame_or_units_refused(
    overrides: dict[str, Any],
) -> None:
    """AC-06: re-sealing a wrong frame/units receipt must not verify."""
    _check(
        verify_spatial_receipt_digest(_sealed_valid_receipt(**overrides)) is False,
        "re-sealed wrong frame/units receipt verified",
    )


def test_review_blank_link_name_refused() -> None:
    """AC-01: a whitespace-only link name is not a link name."""
    with pytest.raises(SpatialGateContractError, match="link_name"):
        validate_spatial_inertia("  ", 1.0, np.eye(3))


def test_review_pose_dto_strips_signed_zero_from_position_and_quat() -> None:
    """The sealed pose DTO must not carry -0.0 in any component."""
    pose = validate_floating_base_pose([-0.0, 0.0, -0.0], [1.0, -0.0, 0.0, 0.0])
    _check(
        all(math.copysign(1.0, v) > 0.0 for v in pose.position_m),
        f"signed zero survived in position: {pose.position_m}",
    )
    _check(
        all(math.copysign(1.0, v) > 0.0 for v in pose.quat_wxyz),
        f"signed zero survived in quat: {pose.quat_wxyz}",
    )
