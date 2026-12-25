"""Public-API survivor-guard pins for the spatial inertia gate (#17131).

Spec: UpstreamDrift#17131 (gemini-specs/UpstreamDrift-17131-12231344.md).
Test-only slice: no runtime behavior changes. #17098 pinned the private
``_validated_receipt_contents`` helper; this module pins the same guards
through the public builder/verifier surface named in #17131, plus
per-field ``_nz`` normalization (mass and principal moments separately)
in ``canonical_payload``. Mutation proof is recorded in the PR.

The runtime lands with draft #16900, not yet on ``main``, so this PR must
merge after #16900. Until the gate file exists on the base, the module
skips at collection (``find_spec`` absence only); once present, imports
are plain so renamed symbols fail loudly instead of skipping.
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
from dataclasses import asdict, dataclass, replace
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

_GATE_MODULE = "src.shared.python.physics.spatial_inertia_extent_gate"


def _gate_module_present() -> bool:
    """True only when the gate runtime is importable from this tree.

    ``find_spec`` imports parent packages, and ``src`` raises
    ``ImportError`` in a fresh worktree whose vendored Tools submodule
    is not initialized; that must read as "absent" (skip), not as a
    collection error.
    """
    try:
        return importlib.util.find_spec(_GATE_MODULE) is not None
    except (ImportError, ValueError):
        return False


if not _gate_module_present():
    pytest.skip(
        "spatial inertia gate runtime not on this base (#16900)",
        allow_module_level=True,
    )

from src.shared.python.physics.spatial_inertia_extent_gate import (  # noqa: E402
    FRAME_ID,
    UNITS,
    ExtentParityAudit,
    SpatialGateContractError,
    SpatialInertiaAudit,
    SpatialRigorReceiptV1,
    build_spatial_rigor_receipt,
    validate_spatial_inertia,
    verify_spatial_receipt_digest,
    verify_urdf_mjcf_extent_parity,
)

pytestmark = pytest.mark.unit


def _check(condition: bool, message: str) -> None:
    """python -O safe assertion helper (zero bare assert dependency)."""
    if not condition:
        raise AssertionError(message)


def _verified_inertia() -> SpatialInertiaAudit:
    return validate_spatial_inertia(
        "pelvis",
        2.0,
        np.diag(np.array([0.25 / 6.0, 0.20 / 6.0, 0.13 / 6.0], dtype=np.float64)),
    )


def _verified_extent() -> ExtentParityAudit:
    return verify_urdf_mjcf_extent_parity(
        "box",
        np.array([0.4, 0.2, 0.6], dtype=np.float64),
        np.array([0.2, 0.1, 0.3], dtype=np.float64),
        asset_relpath="models/golfer.xml",
    )


def _honest_receipt() -> SpatialRigorReceiptV1:
    receipt = build_spatial_rigor_receipt(
        inertia_audits=(_verified_inertia(),),
        extent_audits=(_verified_extent(),),
        rotational_ke_samples_j=(1.0,),
    )
    _check(
        verify_spatial_receipt_digest(receipt) is True,
        "honest receipt does not verify",
    )
    return receipt


def _resealed(**overrides: Any) -> SpatialRigorReceiptV1:
    """Seal a forged receipt with its true recomputed digest (no fallback).

    The forged payload must serialize, so a digest mismatch can never be
    the reason the verifier refuses it.
    """
    draft = replace(_honest_receipt(), receipt_sha256="", **overrides)
    digest = hashlib.sha256(draft.to_canonical_json().encode("utf-8")).hexdigest()
    return replace(draft, receipt_sha256=digest)


@dataclass(frozen=True)
class _LookalikeInertiaAudit:
    """Same fields as ``SpatialInertiaAudit`` but not an instance of it."""

    link_name: str
    mass_kg: float
    principal_moments_kgm2: tuple[float, float, float]
    triangle_margin_kgm2: float
    passed: bool


@dataclass(frozen=True)
class _LookalikeExtentAudit:
    """Same fields as ``ExtentParityAudit`` but not an instance of it."""

    asset_relpath: str
    geom_kind: str
    status: str
    max_abs_err_m: float


class _StripInt(int):
    """Non-string hold that serializes and passes the non-blank check."""

    def strip(self) -> str:
        return "hold"


def _fake_inertia() -> SimpleNamespace:
    """Duck-typed fake satisfying every downstream inertia check."""
    return SimpleNamespace(
        passed=True,
        link_name="pelvis",
        mass_kg=1.0,
        principal_moments_kgm2=(0.01, 0.01, 0.02),
        triangle_margin_kgm2=0.0,
    )


def _fake_extent() -> SimpleNamespace:
    """Duck-typed fake satisfying every downstream extent check."""
    return SimpleNamespace(
        asset_relpath="models/golfer.xml",
        geom_kind="box",
        status="VERIFIED",
        max_abs_err_m=0.0,
    )


# --- Audit isinstance: builder refuses (public API) --------------------------


def test_builder_refuses_fake_inertia_audit() -> None:
    with pytest.raises(SpatialGateContractError, match="inertia audit has bad type"):
        build_spatial_rigor_receipt(
            inertia_audits=(cast(Any, _fake_inertia()),),
            extent_audits=(_verified_extent(),),
            rotational_ke_samples_j=(1.0,),
        )


def test_builder_refuses_fake_extent_audit() -> None:
    with pytest.raises(SpatialGateContractError, match="extent audit has bad type"):
        build_spatial_rigor_receipt(
            inertia_audits=(_verified_inertia(),),
            extent_audits=(cast(Any, _fake_extent()),),
            rotational_ke_samples_j=(1.0,),
        )


@pytest.mark.parametrize(
    "bad_audit",
    [None, 123, "pelvis", (_verified_inertia(),)],
    ids=["none", "int", "str", "tuple"],
)
def test_builder_refuses_non_audit_inertia_objects(bad_audit: Any) -> None:
    with pytest.raises(SpatialGateContractError, match="inertia audit has bad type"):
        build_spatial_rigor_receipt(
            inertia_audits=(bad_audit,),
            extent_audits=(_verified_extent(),),
            rotational_ke_samples_j=(1.0,),
        )


def test_builder_refuses_swapped_audit_kinds() -> None:
    """A real ExtentParityAudit is not an inertia audit (and vice versa)."""
    with pytest.raises(SpatialGateContractError, match="inertia audit has bad type"):
        build_spatial_rigor_receipt(
            inertia_audits=(cast(Any, _verified_extent()),),
            extent_audits=(_verified_extent(),),
            rotational_ke_samples_j=(1.0,),
        )
    with pytest.raises(SpatialGateContractError, match="extent audit has bad type"):
        build_spatial_rigor_receipt(
            inertia_audits=(_verified_inertia(),),
            extent_audits=(cast(Any, _verified_inertia()),),
            rotational_ke_samples_j=(1.0,),
        )


@pytest.mark.parametrize(
    "bad_mass",
    [True, float("nan"), float("inf"), "2.0"],
    ids=["bool", "nan", "inf", "str"],
)
def test_builder_refuses_bad_mass_inside_real_audit(bad_mass: Any) -> None:
    bad = replace(_verified_inertia(), mass_kg=bad_mass)
    with pytest.raises(SpatialGateContractError):
        build_spatial_rigor_receipt(
            inertia_audits=(bad,),
            extent_audits=(_verified_extent(),),
            rotational_ke_samples_j=(1.0,),
        )


@pytest.mark.parametrize(
    "bad_moment",
    [True, float("nan"), float("-inf"), "0.01"],
    ids=["bool", "nan", "inf", "str"],
)
def test_builder_refuses_bad_principal_moment_inside_real_audit(
    bad_moment: Any,
) -> None:
    honest = _verified_inertia()
    bad = replace(
        honest,
        principal_moments_kgm2=(
            bad_moment,
            honest.principal_moments_kgm2[1],
            honest.principal_moments_kgm2[2],
        ),
    )
    with pytest.raises(SpatialGateContractError):
        build_spatial_rigor_receipt(
            inertia_audits=(bad,),
            extent_audits=(_verified_extent(),),
            rotational_ke_samples_j=(1.0,),
        )


# --- Audit isinstance: verifier recomputes and refuses -----------------------


def test_resealed_lookalike_inertia_audit_verifies_false() -> None:
    """Only the inertia ``isinstance`` guard can refuse this forgery."""
    lookalike = _LookalikeInertiaAudit(**asdict(_verified_inertia()))
    forged = _resealed(inertia_audits=(lookalike,))
    _check(
        forged.receipt_sha256 == _honest_receipt().receipt_sha256,
        "lookalike payload differs from the honest payload",
    )
    _check(
        verify_spatial_receipt_digest(forged) is False,
        "resealed lookalike-inertia receipt verified",
    )


def test_resealed_lookalike_extent_audit_verifies_false() -> None:
    """Only the extent ``isinstance`` guard can refuse this forgery."""
    lookalike = _LookalikeExtentAudit(**asdict(_verified_extent()))
    forged = _resealed(extent_audits=(lookalike,))
    _check(
        forged.receipt_sha256 == _honest_receipt().receipt_sha256,
        "lookalike payload differs from the honest payload",
    )
    _check(
        verify_spatial_receipt_digest(forged) is False,
        "resealed lookalike-extent receipt verified",
    )


# --- Non-string active_holds: builder refuses, verifier False ----------------


@pytest.mark.parametrize(
    "bad_holds",
    [(123,), (None,), (True,), (b"hold-1",), (np.int64(7),), (1.5,)],
    ids=["int", "none", "bool", "bytes", "numpy-int", "float"],
)
def test_builder_refuses_non_string_active_holds(bad_holds: tuple[Any, ...]) -> None:
    with pytest.raises(
        SpatialGateContractError, match="active_holds must contain only strings"
    ):
        build_spatial_rigor_receipt(
            inertia_audits=(_verified_inertia(),),
            extent_audits=(_verified_extent(),),
            rotational_ke_samples_j=(1.0,),
            active_holds=cast(Any, bad_holds),
        )


def test_resealed_non_string_hold_receipt_verifies_false() -> None:
    """Only the hold ``isinstance`` guard can refuse this forgery."""
    forged = _resealed(
        active_holds=(_StripInt(7),),
        epic_ready_to_close=False,
    )
    _check(
        verify_spatial_receipt_digest(forged) is False,
        "resealed non-string hold receipt verified",
    )


def test_builder_accepts_string_holds_and_recomputes_not_ready() -> None:
    receipt = build_spatial_rigor_receipt(
        inertia_audits=(_verified_inertia(),),
        extent_audits=(_verified_extent(),),
        rotational_ke_samples_j=(1.0,),
        active_holds=("hold-16387",),
    )
    _check(receipt.epic_ready_to_close is False, "held receipt must not be ready")
    _check(
        verify_spatial_receipt_digest(receipt) is True,
        "honest held receipt does not verify",
    )


# --- _nz normalization per field in canonical_payload ------------------------


def _direct_receipt(
    mass: float, moments: tuple[float, float, float]
) -> SpatialRigorReceiptV1:
    """Direct construction (builder bypassed) for payload-level checks."""
    return SpatialRigorReceiptV1(
        "spatial_rigor_receipt_v1",
        FRAME_ID,
        UNITS,
        (SpatialInertiaAudit("thin_rod", mass, moments, 0.0, False),),
        (ExtentParityAudit("models/golfer.xml", "box", "VERIFIED", 0.0),),
        (0.0,),
        (),
        False,
        "",
    )


def _payload_inertia(receipt: SpatialRigorReceiptV1) -> dict[str, Any]:
    return receipt.canonical_payload()["inertia_audits"][0]


def test_nz_normalizes_negative_zero_mass_only() -> None:
    payload = _payload_inertia(_direct_receipt(-0.0, (0.01, 0.01, 0.02)))
    _check(payload["mass_kg"] == 0.0, "mass -0.0 not normalized to 0.0")
    _check(
        math.copysign(1.0, payload["mass_kg"]) == 1.0,
        "mass kept a negative zero sign bit",
    )
    _check(
        payload["principal_moments_kgm2"] == [0.01, 0.01, 0.02],
        "positive moments changed by mass _nz test",
    )


@pytest.mark.parametrize("index", [0, 1, 2])
def test_nz_normalizes_negative_zero_principal_moment(index: int) -> None:
    moments = [0.01, 0.02, 0.03]
    moments[index] = -0.0
    payload = _payload_inertia(
        _direct_receipt(1.5, cast(tuple[float, float, float], tuple(moments)))
    )
    got = payload["principal_moments_kgm2"][index]
    _check(got == 0.0, f"moment[{index}] -0.0 not normalized to 0.0")
    _check(
        math.copysign(1.0, got) == 1.0,
        f"moment[{index}] kept a negative zero sign bit",
    )
    _check(payload["mass_kg"] == 1.5, "mass changed by moment _nz test")


def test_nz_negative_zero_never_leaks_into_canonical_json() -> None:
    receipt = _direct_receipt(-0.0, (-0.0, -0.0, 0.02))
    _check(
        "-0.0" not in receipt.to_canonical_json(),
        "signed zero leaked into canonical JSON",
    )
    neg_digest = hashlib.sha256(receipt.to_canonical_json().encode("utf-8")).hexdigest()
    pos_digest = hashlib.sha256(
        _direct_receipt(0.0, (0.0, 0.0, 0.02)).to_canonical_json().encode("utf-8")
    ).hexdigest()
    _check(neg_digest == pos_digest, "-0.0 and 0.0 payloads digest differently")
