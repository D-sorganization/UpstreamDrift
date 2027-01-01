"""Failing-first TDD & DbC parity suite for UpstreamDrift#16739.

Panel ``th_2bfb9bb4448c``; adopts the Two-Schema Angular-Speed &
Energy-Transfer Reporting Standard (aligned with #16735, the #16737 Run-3
equal-work trial and AffineDrift #6102 / PR #6103). Offline and zero-mock:
the fixtures are hand-built records and analytic vectors, so no engine is
imported -- engine parity here is the *reporting* contract each engine's
receipt must satisfy.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.biomechanics.two_schema_reporting import (
    ANGULAR_SPEED_SCHEMA_ID,
    ENERGY_TRANSFER_SCHEMA_ID,
    TwoSchemaContractError,
    absolute_norm_bounds,
    assess_energy_transfer_claim,
    canonical_sha256,
    validate_energy_ledger,
    validate_record,
    verify_body_world_angular_frame_parity,
)

pytestmark = pytest.mark.unit


def _valid_schema_a(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "schema_id": ANGULAR_SPEED_SCHEMA_ID,
        "schema_version": "1.0.0",
        "segment": "thorax",
        "rate_kind": "absolute",
        "quantity": "norm",
        "frame": "z_up_rh",
        "axis": None,
        "peak_value_rad_s": 14.25,
        "peak_time_s": -0.065,
        "time_origin": "impact_s_0",
        "filtering": "none_declared",
    }
    base.update(overrides)
    return base


def _valid_schema_b(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "schema_id": ENERGY_TRANSFER_SCHEMA_ID,
        "schema_version": "1.0.0",
        "source_segment": "pelvis",
        "target_segment": "thorax",
        "system_boundary": "pelvis_thorax_l5s1",
        "interface_work_j": 42.5,
        "source_energy_change_j": -18.0,
        "target_energy_change_j": 47.5,
        "external_work_on_source_j": 24.5,
        "external_work_on_target_j": 5.0,
        "method": "interface_power_integration",
        "closure_tolerance_j": 1e-6,
    }
    base.update(overrides)
    return base


def _chain_link(**overrides: object) -> dict[str, object]:
    """thorax -> lead_arm link of the #16737 Run-3 chain (closes on 47.5 J)."""
    link: dict[str, object] = {
        "source_segment": "thorax",
        "target_segment": "lead_arm",
        "system_boundary": "thorax_lead_arm_shoulder",
        "interface_work_j": 20.0,
        "source_energy_change_j": 47.5,
        "target_energy_change_j": 22.0,
        "external_work_on_source_j": 25.0,
        "external_work_on_target_j": 2.0,
    }
    link.update(overrides)
    return _valid_schema_b(**link)


def test_schema_a_separates_body_and_world_frames_and_rejects_free_text() -> None:
    world_rec = validate_record(
        ANGULAR_SPEED_SCHEMA_ID, _valid_schema_a(frame="z_up_rh")
    )
    body_rec = validate_record(
        ANGULAR_SPEED_SCHEMA_ID,
        _valid_schema_a(
            frame="segment_local_rh",
            quantity="signed_component",
            axis="z",
            peak_value_rad_s=-9.4,
        ),
    )
    assert world_rec["frame"] == "z_up_rh"
    assert body_rec["frame"] == "segment_local_rh"

    with pytest.raises(TwoSchemaContractError):
        validate_record(ANGULAR_SPEED_SCHEMA_ID, _valid_schema_a(frame="world"))
    with pytest.raises(TwoSchemaContractError):
        validate_record(
            ANGULAR_SPEED_SCHEMA_ID, _valid_schema_a(quantity="norm", axis="z")
        )
    with pytest.raises(TwoSchemaContractError):
        validate_record(
            ANGULAR_SPEED_SCHEMA_ID,
            _valid_schema_a(quantity="signed_component", axis=None),
        )


def test_ieee754_negative_zero_normalization_and_np_bool_rejection() -> None:
    rec_neg = validate_record(
        ANGULAR_SPEED_SCHEMA_ID,
        _valid_schema_a(peak_value_rad_s=-0.0, peak_time_s=-0.0),
    )
    rec_pos = validate_record(
        ANGULAR_SPEED_SCHEMA_ID, _valid_schema_a(peak_value_rad_s=0.0, peak_time_s=0.0)
    )
    assert canonical_sha256(rec_neg) == canonical_sha256(rec_pos)

    with pytest.raises(TwoSchemaContractError):
        validate_record(
            ANGULAR_SPEED_SCHEMA_ID, _valid_schema_a(peak_value_rad_s=np.bool_(True))
        )
    with pytest.raises(TwoSchemaContractError):
        validate_record(
            ANGULAR_SPEED_SCHEMA_ID, _valid_schema_a(peak_value_rad_s=float("nan"))
        )


def test_work_energy_conservation_residuals_and_peak_ordering_rejection() -> None:
    valid = validate_record(ENERGY_TRANSFER_SCHEMA_ID, _valid_schema_b())
    assert valid["interface_work_j"] == 42.5

    # Violate target energy conservation residual: 48.0 != 42.5 + 5.0 within 1e-6
    with pytest.raises(TwoSchemaContractError, match="target closure residual"):
        validate_record(
            ENERGY_TRANSFER_SCHEMA_ID, _valid_schema_b(target_energy_change_j=48.0)
        )

    # Multi-segment chain conservation (pelvis -> thorax -> lead_arm)
    seg2 = validate_record(ENERGY_TRANSFER_SCHEMA_ID, _chain_link())
    validate_energy_ledger([valid, seg2], closure_tolerance_j=1e-6)

    with pytest.raises(TwoSchemaContractError, match="peak ordering"):
        assess_energy_transfer_claim(
            {"evidence_type": "peak_ordering", "sequence": ["pelvis", "thorax"]}
        )


def test_mujoco_pinocchio_drake_frame_and_energy_parity() -> None:
    # Proper rotation R_WB (30 deg about Z) maps body-frame omega_B -> world
    theta = np.pi / 6.0
    cos_t, sin_t = float(np.cos(theta)), float(np.sin(theta))
    r_wb = np.array([[cos_t, -sin_t, 0.0], [sin_t, cos_t, 0.0], [0.0, 0.0, 1.0]])
    omega_body = np.array([1.2, -3.4, 12.5], dtype=np.float64)
    omega_world = r_wb @ omega_body
    engines = {
        "mujoco": (omega_body, omega_world, 0.0),
        "pinocchio": (omega_body + np.array([1e-13, -1e-13, 0.0]), omega_world, 2e-9),
        "drake": (omega_body, omega_world + np.array([0.0, 1e-13, -1e-13]), -2e-9),
    }
    baseline = validate_record(ENERGY_TRANSFER_SCHEMA_ID, _valid_schema_b())
    baseline_digest = canonical_sha256(baseline)

    for engine, (body, world, drift) in engines.items():
        verify_body_world_angular_frame_parity(
            omega_body=body,
            omega_world=world,
            r_world_from_body=r_wb,
            atol=1e-11,
        )
        record = validate_record(
            ENERGY_TRANSFER_SCHEMA_ID,
            _valid_schema_b(
                interface_work_j=42.5 + drift, target_energy_change_j=47.5 + drift
            ),
        )
        assert abs(record["interface_work_j"] - 42.5) <= 1e-8, (
            f"{engine} energy transfer drifted"
        )
        if engine == "mujoco":
            assert canonical_sha256(record) == baseline_digest

    lo, hi = absolute_norm_bounds(10.0, 4.25)
    assert (lo, hi) == pytest.approx((5.75, 14.25), abs=1e-12)


def test_frame_parity_rejects_body_rate_mislabelled_as_world() -> None:
    # A norm-only comparison accepts this: a proper rotation preserves the
    # norm, so |R omega_B| == |omega_B| even though the frames differ.
    r_wb = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    omega_body = np.array([1.0, 2.0, 3.0], dtype=np.float64)

    with pytest.raises(TwoSchemaContractError, match="frame parity"):
        verify_body_world_angular_frame_parity(
            omega_body=omega_body,
            omega_world=omega_body,
            r_world_from_body=r_wb,
        )


def test_closed_key_set_broken_chain_and_null_transfer_fail_closed() -> None:
    incomplete = _valid_schema_a()
    del incomplete["filtering"]
    for schema, record in (
        (ANGULAR_SPEED_SCHEMA_ID, incomplete),
        (ANGULAR_SPEED_SCHEMA_ID, _valid_schema_a(engine="mujoco")),
        (ANGULAR_SPEED_SCHEMA_ID, _valid_schema_a(schema_version="2.0.0")),
        (ANGULAR_SPEED_SCHEMA_ID, _valid_schema_a(segment="")),
        (ANGULAR_SPEED_SCHEMA_ID, _valid_schema_a(frame="world", axis="z")),
        (ENERGY_TRANSFER_SCHEMA_ID, _valid_schema_b(source_segment="thorax")),
        (ENERGY_TRANSFER_SCHEMA_ID, _valid_schema_b(closure_tolerance_j=-1.0)),
        (ENERGY_TRANSFER_SCHEMA_ID, _valid_schema_b(method="peak_timing")),
    ):
        with pytest.raises(TwoSchemaContractError):
            validate_record(schema, record)

    rec1 = validate_record(ENERGY_TRANSFER_SCHEMA_ID, _valid_schema_b())
    drifted = validate_record(
        ENERGY_TRANSFER_SCHEMA_ID, _chain_link(source_energy_change_j=47.0)
    )
    with pytest.raises(TwoSchemaContractError, match="declares inconsistent"):
        validate_energy_ledger([rec1, drifted])
    with pytest.raises(TwoSchemaContractError, match="key set mismatch"):
        validate_energy_ledger([{"schema_id": ENERGY_TRANSFER_SCHEMA_ID}])

    supported = assess_energy_transfer_claim(
        {"evidence_type": "interface_work", "record": _valid_schema_b()}
    )
    assert supported["verdict"] == "supported"
    null = assess_energy_transfer_claim(
        {
            "evidence_type": "interface_work",
            "record": _valid_schema_b(interface_work_j=0.0, target_energy_change_j=5.0),
        }
    )
    assert null["verdict"] == "rejected"

    with pytest.raises(TwoSchemaContractError, match="proper rotation"):
        verify_body_world_angular_frame_parity(
            omega_body=[1.0, 0.0, 0.0],
            omega_world=[1.0, 0.0, 0.0],
            r_world_from_body=np.diag([1.0, 1.0, -1.0]),
        )
