"""Independent suppression and numerical boundary tests for WP5."""

from collections.abc import Iterator, Mapping
from dataclasses import fields, replace
import math
from typing import Any

import numpy as np
import pytest
from src.shared.python.matched_swing import fd_calibration as fdc
from src.shared.python.matched_swing import quality_gates as q

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("contact", [np.bool_(True), np.bool_(False)])
def test_numpy_contact(contact: np.bool_) -> None:
    fd = q.ForwardDynamicsGateInput(0.008, 0.012, 0.018, contact, 0.0, 0.2, 12.0, 6.5)
    assert q.evaluate_fd_gate(fd, "optical_p17_p24_v1").passed is bool(contact)


@pytest.mark.parametrize("contact", ["yes", 1, None])
def test_invalid_contact(contact: Any) -> None:
    fd = q.ForwardDynamicsGateInput(0.008, 0.012, 0.018, contact, 0.0, 0.2, 12.0, 6.5)
    with pytest.raises(q.QualityGateError, match="contact_plausible"):
        q.evaluate_fd_gate(fd, "optical_p17_p24_v1")


def test_profiles() -> None:
    assert q.get_fd_thresholds("optical_p17_p24_v1").max_residual_force_n == 25
    assert q.get_fd_thresholds("multimodal_p17_p24_v1").max_residual_force_n == 40


def test_independent_suppression() -> None:
    body = q.BodyIkGateInput(0.012, 0.028, 0.04, {"hip": 0.25}, {"hip": (-0.7, 0.7)})
    club = q.EstimatedClubGateInput(
        "dual_hand_nominal_7iron", "ESTIMATED", 4.2, 0.65, 39.4, 40.0
    )
    fd = q.ForwardDynamicsGateInput(0.008, 0.012, 0.018, True, 0.0, 0.2, 12.0, 6.5)

    def run(
        b: q.BodyIkGateInput = body,
        c: q.EstimatedClubGateInput = club,
        f: q.ForwardDynamicsGateInput = fd,
    ) -> q.QualityGateReport:
        return q.evaluate_all_quality_gates(
            b,
            c,
            f,
            modality_version="optical_p17_p24_v1",
            body_output=1,
            club_output=2,
            fd_output=3,
        )

    assert run().all_passed
    incomplete = run(replace(body, rom_limits_rad={"hip": (-0.7, 0.7), "knee": (0, 2)}))
    assert incomplete.body_ik.reasons == ("IK_ANGLE_MISSING:knee",)
    assert incomplete.outputs == q.SuppressedOutputs(None, 2, 3)
    report = run(
        replace(
            body, marker_rms_m=0.031, marker_max_m=0.044, joint_angles_rad={"hip": 0.95}
        ),
        f=replace(fd, energy_drift_ratio=0.09, contact_plausible=False),
    )
    assert report.outputs == q.SuppressedOutputs(None, 2, None)
    assert report.body_ik.reasons == ("IK_MARKER_RMS_EXCEEDED", "IK_ROM_VIOLATION:hip")
    assert report.forward_dynamics.reasons == (
        "FD_ENERGY_DRIFT_EXCEEDED",
        "FD_CONTACT_IMPLAUSIBLE",
    )
    bad = replace(
        club,
        label="OBSERVED",
        impact_timing_offset_ms=10.5,
        club_path_deg=0.0,
        attack_angle_deg=-4.2,
    )
    report = run(c=bad)
    assert report.outputs == q.SuppressedOutputs(1, None, 3)
    assert set(report.estimated_club.reasons) == {
        "CLUB_LABEL_NOT_ESTIMATED",
        "CLUB_TIMING_WINDOW_EXCEEDED",
        "CLUB_PATH_MUST_BE_UNREPORTED",
        "CLUB_AOA_MUST_BE_UNREPORTED",
    }
    assert not run(f=replace(fd, replay_joint_rms_rad=0.04)).forward_dynamics.passed
    assert not run(b=replace(body, rom_limits_rad={})).body_ik.passed
    assert not run(b=replace(body, joint_rms_rad=0.09)).body_ik.passed
    assert not run(c=replace(club, estimated_club_speed_mps=38.0)).estimated_club.passed
    assert not run(
        c=replace(club, impact_timing_sensitivity_mps=1.51)
    ).estimated_club.passed
    mid = replace(fd, residual_force_rms_n=32.0)
    assert not run(f=mid).forward_dynamics.passed
    assert q.evaluate_fd_gate(mid, "multimodal_p17_p24_v1").passed
    with pytest.raises(q.QualityGateError, match="modality"):
        q.get_fd_thresholds("unknown")
    with pytest.raises(q.QualityGateError):
        q.evaluate_body_ik_gate(body, q.BodyIkThresholds(max_marker_rms_m=-0.01))
    cyc: dict[str, object] = {}
    cyc["self"] = cyc
    with pytest.raises(q.QualityGateError):
        q.validate_metadata_payload(cyc)


def test_stage_input_type_guards() -> None:
    """F-01: missing or wrong-type stage evidence raises a typed error."""
    body = q.BodyIkGateInput(0.012, 0.028, 0.04, {"hip": 0.25}, {"hip": (-0.7, 0.7)})
    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_body_ik_gate(None)  # type: ignore[arg-type]
    assert err.value.code == "INVALID_STAGE_INPUT"
    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_body_ik_gate(body, "ik_v1")  # type: ignore[arg-type]
    assert err.value.code == "INVALID_STAGE_INPUT"
    club = q.EstimatedClubGateInput(
        "dual_hand_nominal_7iron", "ESTIMATED", 4.2, 0.65, 39.4, 40.0
    )
    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_estimated_club_gate(club, object())  # type: ignore[arg-type]
    assert err.value.code == "INVALID_STAGE_INPUT"
    fd = q.ForwardDynamicsGateInput(0.008, 0.012, 0.018, True, 0.0, 0.2, 12.0, 6.5)
    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_fd_gate(None, "optical_p17_p24_v1")  # type: ignore[arg-type]
    assert err.value.code == "INVALID_STAGE_INPUT"
    with pytest.raises(q.QualityGateError):
        q.evaluate_fd_gate(fd, 3)  # type: ignore[arg-type]


def test_missing_optional_stage_is_unavailable_not_crash() -> None:
    """F-01: absent stage evidence is an explicit unavailable decision."""
    report = q.evaluate_all_quality_gates(
        None,
        None,
        None,
        modality_version="optical_p17_p24_v1",
        body_output=1,
        club_output=2,
        fd_output=3,
    )
    assert not report.all_passed
    assert report.body_ik.status == "unavailable"
    assert report.estimated_club.status == "unavailable"
    assert report.forward_dynamics.status == "unavailable"
    assert report.outputs == q.SuppressedOutputs(None, None, None)


def test_body_ik_rejects_max_below_rms() -> None:
    """F-02: L_inf >= RMS for any marker set, so max < rms is impossible."""
    bad = q.BodyIkGateInput(0.012, 0.004, 0.03, {"hip": 0.1}, {"hip": (-0.5, 0.5)})
    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_body_ik_gate(bad)
    assert err.value.code == "PHYSICAL_INVARIANT_VIOLATION"


def test_decision_status_and_metric_checks() -> None:
    """F-03: decisions carry a status and per-metric provenance."""
    decision = q.evaluate_body_ik_gate(
        q.BodyIkGateInput(0.031, 0.040, 0.04, {"hip": 0.25}, {"hip": (-0.7, 0.7)})
    )
    assert decision.status == "failed"
    assert decision.passed is False
    check = next(c for c in decision.checks if c.name == "marker_rms_m")
    assert check.measured == pytest.approx(0.031)
    assert check.threshold == pytest.approx(0.020)
    assert check.unit == "m"
    assert check.passed is False
    ok = q.evaluate_body_ik_gate(
        q.BodyIkGateInput(0.012, 0.028, 0.04, {"hip": 0.25}, {"hip": (-0.7, 0.7)})
    )
    assert ok.status == "passed"
    assert ok.passed is True


@pytest.mark.parametrize("bad_depth", [True, False, 0, -2, 1.5, "8"])
def test_validate_metadata_payload_rejects_invalid_max_depth(bad_depth: Any) -> None:
    """F-04: max_depth must be a strictly positive non-bool int."""
    with pytest.raises(q.QualityGateError) as err:
        q.validate_metadata_payload({"a": 1}, max_depth=bad_depth)
    assert err.value.code == "INVALID_MAX_DEPTH"


def test_validate_metadata_payload_inspects_set_containers() -> None:
    """F-04: set/frozenset containers are traversed, not treated as leaves."""
    with pytest.raises(q.QualityGateError):
        q.validate_metadata_payload({"bad_set": {float("nan")}})
    with pytest.raises(q.QualityGateError):
        q.validate_metadata_payload({"a": [{1}]}, max_depth=2)


def test_estimated_club_rejects_unvalidated_evidence() -> None:
    """F-05: spline_model type, optional floats and speeds are all validated."""
    club = q.EstimatedClubGateInput(
        "dual_hand_nominal_7iron", "ESTIMATED", 4.2, 0.65, 39.4, 40.0
    )
    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_estimated_club_gate(replace(club, spline_model=123))  # type: ignore[arg-type]
    assert err.value.code == "INVALID_SPLINE_MODEL"
    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_estimated_club_gate(replace(club, club_path_deg=float("nan")))
    assert err.value.code == "NON_FINITE_MEASUREMENT"
    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_estimated_club_gate(replace(club, attack_angle_deg=True))  # type: ignore[arg-type]
    assert err.value.code == "INVALID_MEASUREMENT_TYPE"
    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_estimated_club_gate(replace(club, estimated_club_speed_mps=0.0))
    assert err.value.code == "INVALID_DOMAIN"
    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_estimated_club_gate(
            replace(club, launch_monitor_club_speed_mps=-1.0)
        )
    assert err.value.code == "INVALID_DOMAIN"


def test_fd_grf_tolerance_is_versioned_threshold() -> None:
    """F-06: the normal-GRF lower bound lives in the threshold profile."""
    t = q.get_fd_thresholds("optical_p17_p24_v1")
    assert t.min_normal_grf_n_tolerance == pytest.approx(-1e-6)
    decision = q.evaluate_fd_gate(
        q.ForwardDynamicsGateInput(0.008, 0.012, 0.018, True, -2e-6, 0.2, 12.0, 6.5),
        "optical_p17_p24_v1",
    )
    assert decision.status == "failed"
    assert "FD_CONTACT_IMPLAUSIBLE" in decision.reasons
    check = next(c for c in decision.checks if c.name == "min_normal_grf_n")
    assert check.threshold == pytest.approx(-1e-6)
    assert check.passed is False


def test_all_gates_accept_threshold_overrides() -> None:
    """F-07: callers can override stage thresholds and keep version provenance."""
    report = q.evaluate_all_quality_gates(
        q.BodyIkGateInput(0.012, 0.028, 0.04, {"hip": 0.25}, {"hip": (-0.7, 0.7)}),
        q.EstimatedClubGateInput(
            "dual_hand_nominal_7iron", "ESTIMATED", 4.2, 0.65, 39.4, 40.0
        ),
        q.ForwardDynamicsGateInput(0.008, 0.012, 0.018, True, 0.0, 0.2, 12.0, 6.5),
        modality_version="optical_p17_p24_v1",
        body_output=1,
        club_output=2,
        fd_output=3,
        options=q.QualityGateOptions(
            metadata={"run": "override-check"},
            body_ik_thresholds=q.BodyIkThresholds(max_marker_rms_m=0.001),
            estimated_club_thresholds=q.EstimatedClubThresholds(
                max_speed_error_mps=0.001
            ),
        ),
    )
    assert not report.body_ik.passed
    assert not report.estimated_club.passed
    assert report.forward_dynamics.passed
    assert report.body_ik.threshold_version == "ik_v1"
    assert report.estimated_club.threshold_version == "club_v1"


def test_quality_gate_options_validation_and_docstrings() -> None:
    """Invalid options container or nested thresholds/metadata fail with typed errors."""
    assert isinstance(q.GateDecision.passed.__doc__, str)
    assert q.GateDecision.passed.__doc__.strip()

    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_all_quality_gates(
            None,
            None,
            None,
            modality_version="optical_p17_p24_v1",
            body_output=1,
            club_output=2,
            fd_output=3,
            options={"metadata": {}},  # type: ignore[arg-type]
        )
    assert err.value.code == "INVALID_STAGE_INPUT"

    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_all_quality_gates(
            None,
            None,
            None,
            modality_version="optical_p17_p24_v1",
            body_output=1,
            club_output=2,
            fd_output=3,
            options=q.QualityGateOptions(
                body_ik_thresholds=None,  # type: ignore[arg-type]
            ),
        )
    assert err.value.code == "INVALID_STAGE_INPUT"

    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_all_quality_gates(
            None,
            None,
            None,
            modality_version="optical_p17_p24_v1",
            body_output=1,
            club_output=2,
            fd_output=3,
            options=q.QualityGateOptions(
                estimated_club_thresholds="bad",  # type: ignore[arg-type]
            ),
        )
    assert err.value.code == "INVALID_STAGE_INPUT"

    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_all_quality_gates(
            None,
            None,
            None,
            modality_version="optical_p17_p24_v1",
            body_output=1,
            club_output=2,
            fd_output=3,
            options=q.QualityGateOptions(metadata={"bad": float("nan")}),
        )
    assert err.value.code == "INVALID_METADATA_PAYLOAD"


def test_optional_float_fields_are_validated() -> None:
    """F-08: float | None fields go through the numeric guard, not a type skip."""
    club = q.EstimatedClubGateInput(
        "dual_hand_nominal_7iron",
        "ESTIMATED",
        4.2,
        0.65,
        39.4,
        40.0,
        club_path_deg=True,  # type: ignore[arg-type]
    )
    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_estimated_club_gate(club)
    assert err.value.code == "INVALID_MEASUREMENT_TYPE"


@pytest.mark.parametrize(
    "value", [True, np.bool_(True), np.nan, np.inf, -np.inf, 10**400]
)
def test_invalid_scalars(value: Any) -> None:
    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_body_ik_gate(
            q.BodyIkGateInput(value, 0.02, 0.03, {"hip": 0.0}, {"hip": (-1.0, 1.0)})
        )
    assert err.value.code in {"INVALID_MEASUREMENT_TYPE", "NON_FINITE_MEASUREMENT"}


_VALID_STAGES: dict[str, Any] = {
    "body_ik": q.BodyIkGateInput(
        0.012, 0.028, 0.04, {"hip": 0.25}, {"hip": (-0.7, 0.7)}
    ),
    "estimated_club": q.EstimatedClubGateInput(
        "dual_hand_nominal_7iron", "ESTIMATED", 4.2, 0.65, 39.4, 40.0
    ),
    "forward_dynamics": q.ForwardDynamicsGateInput(
        0.008, 0.012, 0.018, True, 0.0, 0.2, 12.0, 6.5
    ),
}


def _evaluate_stage(stage: str, inp: Any) -> q.GateDecision:
    if stage == "body_ik":
        return q.evaluate_body_ik_gate(inp)
    if stage == "estimated_club":
        return q.evaluate_estimated_club_gate(inp)
    return q.evaluate_fd_gate(inp, "optical_p17_p24_v1")


@pytest.mark.parametrize(
    ("stage", "field"),
    [
        ("body_ik", "marker_rms_m"),
        ("body_ik", "marker_max_m"),
        ("body_ik", "joint_rms_rad"),
        ("estimated_club", "impact_timing_offset_ms"),
        ("estimated_club", "impact_timing_sensitivity_mps"),
        ("estimated_club", "estimated_club_speed_mps"),
        ("estimated_club", "launch_monitor_club_speed_mps"),
        ("forward_dynamics", "energy_drift_ratio"),
        ("forward_dynamics", "momentum_error_ratio"),
        ("forward_dynamics", "replay_joint_rms_rad"),
        ("forward_dynamics", "min_normal_grf_n"),
        ("forward_dynamics", "max_friction_cone_excess_n"),
        ("forward_dynamics", "residual_force_rms_n"),
        ("forward_dynamics", "residual_moment_rms_nm"),
    ],
)
def test_missing_required_measurement_raises_typed_error(
    stage: str, field: str
) -> None:
    """A required measurement set to None names the field in a typed error."""
    with pytest.raises(q.QualityGateError, match=field) as err:
        _evaluate_stage(stage, replace(_VALID_STAGES[stage], **{field: None}))
    assert err.value.code == "MISSING_REQUIRED_MEASUREMENT"


def test_unreported_club_angles_are_not_missing_measurements() -> None:
    """Path and attack angle are the only measurements that may be None."""
    decision = _evaluate_stage("estimated_club", _VALID_STAGES["estimated_club"])
    assert decision.passed
    assert not {"club_path_deg", "attack_angle_deg"} & set(decision.metrics)


def _valid_ik18103() -> q.BodyIkGateInput:
    return replace(
        _VALID_STAGES["body_ik"],
        joint_angles_rad={"hip_z": 0.25},
        rom_limits_rad={"hip_z": (-0.8, 0.8)},
    )


def _valid_club18103() -> q.EstimatedClubGateInput:
    return replace(
        _VALID_STAGES["estimated_club"],
        spline_model="cubic_b_spline_v1",
        label="estimated_kinematic",
        estimated_club_speed_mps=48.0,
        launch_monitor_club_speed_mps=48.5,
    )


def _valid_fd18103() -> q.ForwardDynamicsGateInput:
    return replace(
        _VALID_STAGES["forward_dynamics"],
        energy_drift_ratio=0.010,
        momentum_error_ratio=0.015,
        replay_joint_rms_rad=0.020,
        max_friction_cone_excess_n=1.5,
        residual_force_rms_n=12.0,
        residual_moment_rms_nm=8.0,
    )


def test_none_in_every_required_numeric_field_raises_typed_error() -> None:
    cases: list[tuple[Any, Any]] = [
        (_valid_ik18103, q.evaluate_body_ik_gate),
        (_valid_club18103, q.evaluate_estimated_club_gate),
        (_valid_fd18103, q.evaluate_fd_gate),
    ]
    total = 0
    for factory, evaluator in cases:
        for field_name in q.REQUIRED_NUMERIC_FIELDS_BY_TYPE[type(factory())]:
            total += 1
            broken = replace(factory(), **{field_name: None})
            with pytest.raises(q.QualityGateError) as exc_info:
                evaluator(broken)  # type: ignore[arg-type]
            assert not isinstance(exc_info.value, KeyError)
            assert exc_info.value.code == "MISSING_REQUIRED_MEASUREMENT", field_name
    assert total == 14


def test_optional_club_delivery_angles_remain_none_and_unreported() -> None:
    decision = q.evaluate_estimated_club_gate(_valid_club18103())
    assert "club_path_deg" not in decision.metrics
    assert "attack_angle_deg" not in decision.metrics
    for bad in (True, np.bool_(False), math.nan, math.inf, 10**400):
        with pytest.raises(q.QualityGateError):
            q.evaluate_estimated_club_gate(
                replace(_valid_club18103(), club_path_deg=bad)  # type: ignore[arg-type]
            )


@pytest.mark.parametrize(
    "bad_scalar", [True, False, np.bool_(True), math.nan, -math.inf, 10**400]
)
def test_bool_non_finite_and_overflow_rejected_across_gates(bad_scalar: object) -> None:
    with pytest.raises(q.QualityGateError):
        q.evaluate_body_ik_gate(replace(_valid_ik18103(), marker_rms_m=bad_scalar))  # type: ignore[arg-type]
    with pytest.raises(q.QualityGateError):
        q.evaluate_fd_gate(replace(_valid_fd18103(), residual_force_rms_n=bad_scalar))  # type: ignore[arg-type]


def test_zero_speed_denominator_hostile_mapping_and_cyclic_metadata() -> None:
    with pytest.raises(q.QualityGateError):
        q.evaluate_estimated_club_gate(
            replace(_valid_club18103(), launch_monitor_club_speed_mps=0.0)
        )

    class _HostileMap(Mapping[str, float]):
        def __getitem__(self, key: str) -> float:
            raise KeyError(key)

        def __iter__(self) -> Iterator[str]:
            return iter(("hip_z",))

        def __len__(self) -> int:
            return 1

    with pytest.raises(q.QualityGateError) as exc_info:
        q.evaluate_body_ik_gate(
            replace(_valid_ik18103(), joint_angles_rad=_HostileMap())
        )
    assert not isinstance(exc_info.value, KeyError)
    assert exc_info.value.code == "MALFORMED_MAPPING"

    cyclic: dict[str, object] = {}
    cyclic["self"] = cyclic  # fmt: skip
    with pytest.raises(q.QualityGateError):
        q.validate_metadata_payload(cyclic)


@pytest.fixture
def _restore_fd_profiles() -> Iterator[None]:
    """Drop any profile a test registers in the process-global registry."""
    before = dict(q.MODALITY_FD_THRESHOLDS)
    yield
    q._MODALITY_FD_THRESHOLDS.clear()
    q._MODALITY_FD_THRESHOLDS.update(before)


@pytest.mark.usefixtures("_restore_fd_profiles")
def test_fd_v2_calibration_enforces_subject_holdout_split_and_preserves_v1() -> None:
    v1_opt_before = q.MODALITY_FD_THRESHOLDS["optical_p17_p24_v1"]
    v1_mm_before = q.MODALITY_FD_THRESHOLDS["multimodal_p17_p24_v1"]

    def sample(
        i: int, subj: int, prefix: str, energy: float
    ) -> fdc.FdCalibrationSample:
        return fdc.FdCalibrationSample(
            f"P{subj}",
            f"{prefix}_{i}",
            "optical",
            replace(_valid_fd18103(), energy_drift_ratio=energy),
        )

    train = [
        sample(i, 17 + i % 5, "train_sw", 0.012 + 0.001 * (i % 4)) for i in range(8)
    ]
    holdout = [sample(j, 22 + j % 3, "hold_sw", 0.013) for j in range(4)]
    result = fdc.calibrate_fd_thresholds(train, holdout, modality="optical")
    assert result.profile_version == "optical_p17_p24_v2"
    assert 0.0 < result.thresholds.max_energy_drift_ratio <= 0.05
    assert 0.0 <= result.holdout_pass_ratio <= 1.0
    energies = np.array([abs(s.fd_input.energy_drift_ratio) for s in train], dtype=float)  # fmt: skip
    expected = round(max(float(np.quantile(energies, 0.99, method="linear")), 1.05 * float(np.quantile(energies, 0.95, method="linear"))), 6)  # fmt: skip
    assert result.thresholds.max_energy_drift_ratio == pytest.approx(expected)
    assert q.MODALITY_FD_THRESHOLDS["optical_p17_p24_v1"] == v1_opt_before
    assert q.MODALITY_FD_THRESHOLDS["multimodal_p17_p24_v1"] == v1_mm_before

    leaked_holdout = [replace(holdout[0], subject_id="P17"), *holdout[1:]]
    with pytest.raises(q.QualityGateError) as leak_exc:
        fdc.calibrate_fd_thresholds(train, leaked_holdout, modality="optical")
    assert leak_exc.value.code == "COHORT_LEAKAGE"

    breach_train = [replace(train[0], fd_input=replace(_valid_fd18103(), residual_force_rms_n=95.0)), *train[1:]]  # fmt: skip
    with pytest.raises(q.QualityGateError) as ceil_exc:
        fdc.calibrate_fd_thresholds(breach_train, holdout, modality="optical")
    assert ceil_exc.value.code == "CALIBRATION_CEILING_BREACH"

    with pytest.raises(q.QualityGateError) as forged_exc:
        q.register_calibrated_fd_profile(
            "optical_p17_p24_v1",
            q.ForwardDynamicsThresholds(9.0, 9.0, 9.0, 9.0, 9.0, 9.0),
        )
    assert forged_exc.value.code == "IMMUTABLE_THRESHOLD_VERSION"
    assert q.MODALITY_FD_THRESHOLDS["optical_p17_p24_v1"] == v1_opt_before


def _cohort18103(
    subject: str, swing: str, count: int, **fd_overrides: Any
) -> list[fdc.FdCalibrationSample]:
    fd_input = replace(_valid_fd18103(), **fd_overrides)
    return [
        fdc.FdCalibrationSample(f"{subject}{i}", f"{swing}{i}", "optical", fd_input)
        for i in range(count)
    ]


def _calibration_error18103(
    train: list[fdc.FdCalibrationSample],
    holdout: list[fdc.FdCalibrationSample],
    ceilings: fdc.FdPhysicalCeilings,
) -> q.QualityGateError:
    """Return the refusal, proving that no v2 profile was registered."""
    with pytest.raises(q.QualityGateError) as err:
        fdc.calibrate_fd_thresholds(
            train, holdout, modality="optical", ceilings=ceilings
        )
    assert "optical_p17_p24_v2" not in q.MODALITY_FD_THRESHOLDS
    return err.value


@pytest.mark.usefixtures("_restore_fd_profiles")
@pytest.mark.parametrize("field", [f.name for f in fields(fdc.FdPhysicalCeilings)])
@pytest.mark.parametrize(
    ("bad", "code"),
    [
        (None, "MISSING_REQUIRED_MEASUREMENT"),
        (True, "INVALID_MEASUREMENT_TYPE"),
        (np.bool_(True), "INVALID_MEASUREMENT_TYPE"),
        ("0.05", "INVALID_MEASUREMENT_TYPE"),
        (math.nan, "NON_FINITE_MEASUREMENT"),
        (math.inf, "NON_FINITE_MEASUREMENT"),
        (-math.inf, "NON_FINITE_MEASUREMENT"),
        pytest.param(10**400, "NON_FINITE_MEASUREMENT", id="overflow"),
    ],
)
def test_malformed_physical_ceiling_is_refused(field: str, bad: Any, code: str) -> None:
    ceilings = replace(fdc.FdPhysicalCeilings(), **{field: bad})
    error = _calibration_error18103(
        _cohort18103("P", "t", 8), _cohort18103("H", "h", 4), ceilings
    )
    assert error.code == code
    assert field in str(error)


@pytest.mark.usefixtures("_restore_fd_profiles")
@pytest.mark.parametrize("bad", [0.0, -1.0])
@pytest.mark.parametrize(
    "field",
    [f.name for f in fields(fdc.FdPhysicalCeilings) if f.name.startswith("max_")],
)
def test_non_positive_upper_ceiling_is_refused(field: str, bad: float) -> None:
    ceilings = replace(fdc.FdPhysicalCeilings(), **{field: bad})
    error = _calibration_error18103(
        _cohort18103("P", "t", 8), _cohort18103("H", "h", 4), ceilings
    )
    assert error.code == "INVALID_DOMAIN"
    assert field in str(error)


@pytest.mark.usefixtures("_restore_fd_profiles")
def test_nan_ceilings_cannot_admit_breaching_data() -> None:
    """The reviewed bypass: NaN caps let 99% energy drift register a profile."""
    breach = {"energy_drift_ratio": 0.99, "min_normal_grf_n": -50.0}
    train = _cohort18103("P", "t", 8, **breach)
    holdout = _cohort18103("H", "h", 4, **breach)
    nan_caps = fdc.FdPhysicalCeilings(
        max_energy_drift_ratio=math.nan, min_normal_grf_floor_n=math.nan
    )
    error = _calibration_error18103(train, holdout, nan_caps)
    assert error.code == "NON_FINITE_MEASUREMENT"
    error = _calibration_error18103(train, holdout, fdc.FdPhysicalCeilings())
    assert error.code == "CALIBRATION_CEILING_BREACH"


@pytest.mark.usefixtures("_restore_fd_profiles")
@pytest.mark.parametrize("field", ["subject_id", "swing_id"])
@pytest.mark.parametrize("padded_side", ["train", "holdout"])
def test_padded_ids_cannot_hide_cohort_leakage(field: str, padded_side: str) -> None:
    train = _cohort18103("P", "t", 8)
    holdout = _cohort18103("H", "h", 4)
    shared: dict[str, Any] = {
        "train": "SAME",
        "holdout": "SAME",
        padded_side: " SAME\t\n",
    }
    train[0] = replace(train[0], **{field: shared["train"]})
    holdout[0] = replace(holdout[0], **{field: shared["holdout"]})
    error = _calibration_error18103(train, holdout, fdc.FdPhysicalCeilings())
    assert error.code == "COHORT_LEAKAGE"
