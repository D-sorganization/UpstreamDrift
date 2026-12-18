"""Failing-first TDD suite for Slice A0-XML (.osim XML & isolation gate, Refs #15793)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from src.shared.python.opensim_parity.osim_xml_wellformedness_gate import (
    QUARANTINED_BROKEN_OSIM_RELPATHS,
    OsimNumericContractError,
    OsimParityGateError,
    OsimPhysicalInvariantError,
    OsimQuarantinedAssetError,
    OsimRoleAdmissionError,
    OsimXmlParseError,
    OsimXmlSecurityError,
    UnscaledModelCloneError,
    admit_osim_model_for_role,
    inspect_osim_xml_model,
    verify_admission_receipt_sha256,
    verify_scaled_distinct_from_unscaled,
)

pytestmark = pytest.mark.unit


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _write_two_body_osim(
    path: Path,
    *,
    m1: str = "50.0",
    m2: str = "29.69",
    inertia1: str = "1.2 1.5 1.8 0.0 0.0 0.0",
    n_muscles: int = 0,
    gravity: str = "0.0 -9.80665 0.0",
) -> Path:
    muscles_xml = "".join(
        f'<DeGrooteFregly2016Muscle name="m_{k}"><max_isometric_force>500.0</max_isometric_force></DeGrooteFregly2016Muscle>'
        for k in range(n_muscles)
    )
    xml_text = f"""<?xml version="1.0" encoding="UTF-8" ?>
<OpenSimDocument Version="40600">
  <Model name="test_golfer">
    <gravity>{gravity}</gravity>
    <BodySet><objects>
      <Body name="pelvis">
        <mass>{m1}</mass>
        <mass_center>0.1 0.2 0.3</mass_center>
        <inertia>{inertia1}</inertia>
      </Body>
      <Body name="torso">
        <mass>{m2}</mass>
        <mass_center>0.0 -0.1 0.0</mass_center>
        <inertia>0.5 0.6 0.7 0.0 0.0 0.0</inertia>
      </Body>
    </objects></BodySet>
    <CoordinateSet><objects>
      <Coordinate name="pelvis_tilt" />
      <Coordinate name="lumbar_extension" />
    </objects></CoordinateSet>
    <ForceSet><objects>{muscles_xml}</objects></ForceSet>
  </Model>
</OpenSimDocument>
"""
    path.write_text(xml_text, encoding="utf-8")
    return path


def test_ac1_ac2_parse_error_dtd_block_and_anthro_driver_quarantine(
    tmp_path: Path,
) -> None:
    broken = tmp_path / "truncated.osim"
    broken.write_text('<?xml version="1.0"?><OpenSimDocument><Model>', encoding="utf-8")
    with pytest.raises(OsimXmlParseError) as exc_info:
        inspect_osim_xml_model(broken)
    _check(
        exc_info.value.line >= 1 and exc_info.value.column >= 1,
        "Expected line/col diagnostics",
    )

    xxe = tmp_path / "dtd.osim"
    xxe.write_text(
        '<?xml version="1.0"?><!DOCTYPE foo><OpenSimDocument/>', encoding="utf-8"
    )
    with pytest.raises(OsimXmlSecurityError):
        inspect_osim_xml_model(xxe)

    quarantined_rel = next(iter(QUARANTINED_BROKEN_OSIM_RELPATHS))
    fake_repo_file = tmp_path / quarantined_rel
    fake_repo_file.parent.mkdir(parents=True, exist_ok=True)
    _write_two_body_osim(fake_repo_file)
    with pytest.raises(OsimQuarantinedAssetError):
        admit_osim_model_for_role(
            fake_repo_file,
            role="track_a_canonical_v2",
            repo_root=tmp_path,
        )

    repo_root = Path(__file__).resolve().parents[3]
    live_quarantined = repo_root / quarantined_rel
    if live_quarantined.is_file():
        with pytest.raises(OsimXmlParseError):
            inspect_osim_xml_model(live_quarantined)


def test_ac3_y_up_to_z_up_float64_transform_and_inertia_spd_triangle(
    tmp_path: Path,
) -> None:
    model_path = _write_two_body_osim(tmp_path / "canonical.osim")
    summary = inspect_osim_xml_model(model_path)
    _check(summary.frame_id == "z_up_rh", "Expected canonical z_up_rh frame")
    _check(
        np.allclose(summary.gravity_z_up_m_s2, (0.0, 0.0, -9.80665), atol=1e-15),
        "Gravity mismatch",
    )
    _check(abs(summary.total_mass_kg - 79.69) <= 1e-12, "Expected 79.69 kg total mass")
    pelvis = summary.bodies[0]
    _check(
        np.allclose(pelvis.com_z_up_m, (0.1, -0.3, 0.2), atol=1e-15),
        "CoM y_up->z_up failed",
    )
    _check(
        np.allclose(np.diag(pelvis.inertia_z_up_kgm2), (1.2, 1.8, 1.5), atol=1e-15),
        "Inertia y_up->z_up failed",
    )

    bad_triangle = _write_two_body_osim(
        tmp_path / "bad_inertia.osim",
        inertia1="1.0 1.0 5.0 0.0 0.0 0.0",
    )
    with pytest.raises(OsimPhysicalInvariantError):
        inspect_osim_xml_model(bad_triangle)


def test_ac4_role_lock_and_unscaled_79_69_kg_clone_detection(tmp_path: Path) -> None:
    base_osim = _write_two_body_osim(tmp_path / "golf_humanoid.osim", n_muscles=0)
    clone_osim = _write_two_body_osim(
        tmp_path / "golf_humanoid_scaled.osim", n_muscles=0
    )
    receipt = admit_osim_model_for_role(
        base_osim,
        role="track_a_canonical_v2",
        expected_total_mass_kg=79.69,
        mass_atol_kg=1.0e-6,
    )
    _check(
        receipt.admitted is True and receipt.muscle_count == 0,
        "Track A admission failed",
    )
    _check(
        verify_admission_receipt_sha256(receipt) is True,
        "Receipt SHA-256 verification failed",
    )

    with pytest.raises(OsimRoleAdmissionError):
        admit_osim_model_for_role(base_osim, role="track_b_rajagopal_80m")

    base_summary = inspect_osim_xml_model(base_osim)
    clone_summary = inspect_osim_xml_model(clone_osim)
    with pytest.raises(UnscaledModelCloneError):
        verify_scaled_distinct_from_unscaled(
            base_summary, clone_summary, min_mass_delta_kg=1.0e-3
        )


def test_ac5_pre_coercion_bool_nan_inf_rejected(tmp_path: Path) -> None:
    valid = _write_two_body_osim(tmp_path / "valid.osim")
    for bad_val in (True, np.bool_(False), float("nan"), float("inf"), -float("inf")):
        with pytest.raises(OsimNumericContractError):
            admit_osim_model_for_role(
                valid,
                role="track_a_canonical_v2",
                expected_total_mass_kg=cast(Any, bad_val),
            )

    nan_osim = _write_two_body_osim(tmp_path / "nan_mass.osim", m1="NaN")
    with pytest.raises(OsimNumericContractError):
        inspect_osim_xml_model(nan_osim)


def test_gate_parses_via_defusedxml_not_stdlib_elementtree() -> None:
    """Merge-group Semgrep blocks stdlib ET (use-defused-xml); parse defused."""
    gate_source = (
        Path(__file__).resolve().parents[3]
        / "src/shared/python/opensim_parity/osim_xml_wellformedness_gate.py"
    ).read_text(encoding="utf-8")
    _check(
        "import xml.etree.ElementTree" not in gate_source,
        "Gate must not import stdlib xml.etree.ElementTree (Semgrep blocking)",
    )
    _check(
        "defusedxml.ElementTree" in gate_source,
        "Gate must parse via defusedxml.ElementTree",
    )


_REPO_ROOT = Path(__file__).resolve().parents[3]
_MODELS = _REPO_ROOT / "src/engines/physics_engines/opensim/models"


def test_opensim4_joint_coordinates_are_counted_on_the_real_golf_humanoid() -> None:
    real = _MODELS / "golf_humanoid.osim"
    if not real.is_file():
        pytest.skip("golf_humanoid.osim is not in this checkout")
    s = inspect_osim_xml_model(real)
    _check(
        (s.body_count, s.coordinate_count, s.muscle_count) == (23, 39, 0),
        f"Expected (23, 39, 0), got {(s.body_count, s.coordinate_count)}",
    )


def test_z_up_source_is_kept_and_unsupported_gravity_is_refused(
    tmp_path: Path,
) -> None:
    z_up = _write_two_body_osim(tmp_path / "z_up.osim", gravity="0 0 -9.80665")
    s = inspect_osim_xml_model(z_up)
    pelvis = s.bodies[0]
    _check(
        np.allclose(s.gravity_z_up_m_s2, (0.0, 0.0, -9.80665), atol=1e-15),
        "z-up gravity must stay on -Z",
    )
    _check(np.allclose(pelvis.com_z_up_m, (0.1, 0.2, 0.3)), "z-up CoM rotated")
    _check(
        np.allclose(np.diag(pelvis.inertia_z_up_kgm2), (1.2, 1.5, 1.8)),
        "z-up inertia rotated",
    )
    for g in ("0 0 0", "9.80665 0 0", "0 9.80665 0"):
        bad = _write_two_body_osim(tmp_path / "bad_g.osim", gravity=g)
        with pytest.raises(OsimPhysicalInvariantError):
            inspect_osim_xml_model(bad)


def test_malformed_generated_iron7_asset_is_quarantined(tmp_path: Path) -> None:
    rel = "src/engines/physics_engines/opensim/models/generated/"
    rel += "full_body_anthro_iron7.osim"
    _check(rel in QUARANTINED_BROKEN_OSIM_RELPATHS, "iron7 must be quarantined")
    fake = tmp_path / rel
    fake.parent.mkdir(parents=True, exist_ok=True)
    _write_two_body_osim(fake)
    with pytest.raises(OsimQuarantinedAssetError):
        admit_osim_model_for_role(fake, role="track_a_canonical_v2", repo_root=tmp_path)


def test_huge_ints_and_unhashable_role_raise_the_contract_errors(
    tmp_path: Path,
) -> None:
    valid = _write_two_body_osim(tmp_path / "valid.osim")
    for kw in ({"mass_atol_kg": 10**400}, {"expected_total_mass_kg": 10**400}):
        with pytest.raises(OsimNumericContractError):
            admit_osim_model_for_role(
                valid, role="track_a_canonical_v2", **cast(Any, kw)
            )
    s = inspect_osim_xml_model(valid)
    with pytest.raises(OsimNumericContractError):
        verify_scaled_distinct_from_unscaled(s, s, min_mass_delta_kg=10**400)
    with pytest.raises(OsimRoleAdmissionError):
        admit_osim_model_for_role(valid, role=cast(Any, ["x"]))


def test_receipt_verifier_fails_closed_on_hostile_receipts(tmp_path: Path) -> None:
    valid = _write_two_body_osim(tmp_path / "valid.osim")
    r = admit_osim_model_for_role(valid, role="track_a_canonical_v2")
    _check(verify_admission_receipt_sha256(r) is True, "valid receipt must verify")
    for bad in (
        cast(Any, None),
        replace(r, total_mass_kg=cast(Any, "x")),
        replace(r, total_mass_kg=float("nan")),
        replace(r, receipt_sha256=cast(Any, 5)),
        replace(r, model_name=cast(Any, object())),
    ):
        _check(verify_admission_receipt_sha256(bad) is False, f"accepted {bad!r}")


def test_total_mass_overflow_to_inf_is_refused(tmp_path: Path) -> None:
    huge = _write_two_body_osim(tmp_path / "huge.osim", m1="1e308", m2="1e308")
    with pytest.raises(OsimPhysicalInvariantError):
        inspect_osim_xml_model(huge)
    with pytest.raises(OsimPhysicalInvariantError):
        admit_osim_model_for_role(huge, role="track_a_canonical_v2")


def test_admit_rejects_non_path_inputs_with_the_contract_error(tmp_path: Path) -> None:
    valid = _write_two_body_osim(tmp_path / "valid.osim")
    for bad_path in (str(valid), None, 5):
        with pytest.raises(OsimXmlParseError):
            admit_osim_model_for_role(cast(Any, bad_path), role="track_a_canonical_v2")
    for bad_root in (str(tmp_path), 5):
        with pytest.raises(OsimParityGateError):
            admit_osim_model_for_role(
                valid, role="track_a_canonical_v2", repo_root=cast(Any, bad_root)
            )


def test_receipt_verifier_returns_false_on_non_ascii_or_non_hex_seal(
    tmp_path: Path,
) -> None:
    valid = _write_two_body_osim(tmp_path / "valid.osim")
    r = admit_osim_model_for_role(valid, role="track_a_canonical_v2")
    for seal in (
        "\u00e9" * 64,
        "z" * 64,
        r.receipt_sha256.upper(),
        r.receipt_sha256 + "0",
    ):
        _check(
            verify_admission_receipt_sha256(replace(r, receipt_sha256=seal)) is False,
            f"accepted seal {seal!r}",
        )
