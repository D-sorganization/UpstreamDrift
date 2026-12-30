"""Independent WP5 checks for right-handed Z-up reconstructions.

SI residuals are nonnegative. Timing is in ms. Limits are inclusive.
FD profiles are supplied by spec 8330, pending batch verification against WP4.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Literal

import numpy as np

GateName = Literal["body_ik", "estimated_club", "forward_dynamics"]


class QualityGateError(ValueError):
    """Malformed evidence cannot produce a gate decision."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class GateDecision:
    gate_name: GateName
    passed: bool
    reasons: tuple[str, ...]
    metrics: Mapping[str, float]
    threshold_version: str


@dataclass(frozen=True, slots=True)
class SuppressedOutputs:
    body_ik_output: object | None
    estimated_club_output: object | None
    fd_output: object | None


@dataclass(frozen=True, slots=True)
class QualityGateReport:
    body_ik: GateDecision
    estimated_club: GateDecision
    forward_dynamics: GateDecision
    outputs: SuppressedOutputs
    all_passed: bool


@dataclass(frozen=True, slots=True)
class BodyIkGateInput:
    marker_rms_m: float
    marker_max_m: float
    joint_rms_rad: float
    joint_angles_rad: Mapping[str, float]
    rom_limits_rad: Mapping[str, tuple[float, float]]


@dataclass(frozen=True, slots=True)
class BodyIkThresholds:
    max_marker_rms_m: float = 0.020
    max_marker_max_m: float = 0.045
    max_joint_rms_rad: float = 0.0873


@dataclass(frozen=True, slots=True)
class EstimatedClubGateInput:
    spline_model: str
    label: str
    impact_timing_offset_ms: float
    impact_timing_sensitivity_mps: float
    estimated_club_speed_mps: float
    launch_monitor_club_speed_mps: float
    club_path_deg: float | None = None
    attack_angle_deg: float | None = None


@dataclass(frozen=True, slots=True)
class EstimatedClubThresholds:
    max_timing_window_ms: float = 10.4
    max_timing_sensitivity_mps: float = 1.5
    max_speed_error_mps: float = 1.5


@dataclass(frozen=True, slots=True)
class ForwardDynamicsGateInput:
    energy_drift_ratio: float
    momentum_error_ratio: float
    replay_joint_rms_rad: float
    contact_plausible: bool | np.bool_
    min_normal_grf_n: float
    max_friction_cone_excess_n: float
    residual_force_rms_n: float
    residual_moment_rms_nm: float


@dataclass(frozen=True, slots=True)
class ForwardDynamicsThresholds:
    max_energy_drift_ratio: float
    max_momentum_error_ratio: float
    max_replay_joint_rms_rad: float
    max_friction_cone_n: float
    max_residual_force_n: float
    max_residual_moment_nm: float


MODALITY_FD_THRESHOLDS = MappingProxyType(
    {
        "optical_p17_p24_v1": ForwardDynamicsThresholds(0.02, 0.03, 0.0349, 5, 25, 15),
        "multimodal_p17_p24_v1": ForwardDynamicsThresholds(
            0.03, 0.04, 0.0524, 8, 40, 25
        ),
    }
)


def get_fd_thresholds(modality_version: str) -> ForwardDynamicsThresholds:
    """Reject unregistered modalities instead of borrowing another profile."""
    if (
        not isinstance(modality_version, str)
        or modality_version not in MODALITY_FD_THRESHOLDS
    ):
        raise QualityGateError(
            "Unknown modality version", code="UNKNOWN_MODALITY_VERSION"
        )
    return MODALITY_FD_THRESHOLDS[modality_version]


def validate_metadata_payload(meta: object, max_depth: int = 16) -> None:
    """Reject cycles on the active path, permitting shared sibling containers."""
    stack: list[tuple[object, frozenset[int]]] = [(meta, frozenset())]
    while stack:
        node, path = stack.pop()
        if isinstance(node, (Mapping, list, tuple)):
            if len(path) >= max_depth or id(node) in path:
                raise QualityGateError(
                    "Invalid metadata graph", code="CYCLIC_OR_DEEP_METADATA"
                )
            children = node.values() if isinstance(node, Mapping) else node
            stack.extend((child, path | {id(node)}) for child in children)


def _number(value: object) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise QualityGateError("Boolean measurement", code="BOOL_NOT_NUMERIC")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise QualityGateError("Expected numeric scalar", code="INVALID_TYPE")
    try:
        result = float(value)
    except OverflowError as exc:
        raise QualityGateError("Overflow", code="NON_FINITE_VALUE") from exc
    if not math.isfinite(result):
        raise QualityGateError("Nonfinite measurement", code="NON_FINITE_VALUE")
    return result


def _metrics(
    inp: BodyIkGateInput | EstimatedClubGateInput | ForwardDynamicsGateInput,
    thresholds: BodyIkThresholds | EstimatedClubThresholds | ForwardDynamicsThresholds,
) -> dict[str, float]:
    for field in fields(thresholds):
        if _number(getattr(thresholds, field.name)) <= 0:
            raise QualityGateError(field.name, code="INVALID_TOLERANCE")
    result = {}
    for field in fields(inp):
        if field.type in (float, "float"):
            key = field.name
            x = _number(getattr(inp, key))
            if x < 0 and key not in {
                "energy_drift_ratio",
                "min_normal_grf_n",
                "impact_timing_offset_ms",
            }:
                raise QualityGateError(key, code="NEGATIVE_MAGNITUDE")
            result[key] = x
    return result


def _decision(
    name: GateName, metrics: dict[str, float], checks: dict[str, bool], version: str
) -> GateDecision:
    reasons = tuple(code for code, failed in checks.items() if failed)
    return GateDecision(name, not reasons, reasons, MappingProxyType(metrics), version)


def evaluate_body_ik_gate(
    inp: BodyIkGateInput, thresholds: BodyIkThresholds = BodyIkThresholds()
) -> GateDecision:
    """Require residual bounds and declared physiological limits for every joint."""
    m = _metrics(inp, thresholds)
    checks = {
        "IK_MARKER_RMS_EXCEEDED": m["marker_rms_m"] > thresholds.max_marker_rms_m,
        "IK_MARKER_MAX_EXCEEDED": m["marker_max_m"] > thresholds.max_marker_max_m,
        "IK_JOINT_RMS_EXCEEDED": m["joint_rms_rad"] > thresholds.max_joint_rms_rad,
    }
    if (
        not isinstance(inp.joint_angles_rad, Mapping)
        or not inp.joint_angles_rad
        or not isinstance(inp.rom_limits_rad, Mapping)
    ):
        raise QualityGateError("Expected joint evidence", code="INVALID_JOINTS")
    for joint, pair in inp.rom_limits_rad.items():
        if (
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or _number(pair[0]) >= _number(pair[1])
        ):
            raise QualityGateError(joint, code="INVALID_TOLERANCE")
        if joint not in inp.joint_angles_rad:
            checks[f"IK_ANGLE_MISSING:{joint}"] = True
    for joint, value in inp.joint_angles_rad.items():
        angle = m[f"angle:{joint}"] = _number(value)
        if joint not in inp.rom_limits_rad:
            checks[f"IK_ROM_UNDECLARED:{joint}"] = True
        else:
            lo, hi = inp.rom_limits_rad[joint]
            checks[f"IK_ROM_VIOLATION:{joint}"] = not lo <= angle <= hi
    return _decision("body_ik", m, checks, "ik_v1")


def evaluate_estimated_club_gate(
    inp: EstimatedClubGateInput,
    thresholds: EstimatedClubThresholds = EstimatedClubThresholds(),
) -> GateDecision:
    """Accept only labeled estimates with no reported path or attack angle."""
    if not isinstance(inp.label, str):
        raise QualityGateError("Expected string label", code="INVALID_CLUB_LABEL_TYPE")
    m = _metrics(inp, thresholds)
    speed, monitor = m["estimated_club_speed_mps"], m["launch_monitor_club_speed_mps"]
    return _decision(
        "estimated_club",
        m,
        {
            "CLUB_SPLINE_MISMATCH": inp.spline_model != "dual_hand_nominal_7iron",
            "CLUB_LABEL_NOT_ESTIMATED": inp.label != "ESTIMATED",
            "CLUB_PATH_MUST_BE_UNREPORTED": inp.club_path_deg is not None,
            "CLUB_AOA_MUST_BE_UNREPORTED": inp.attack_angle_deg is not None,
            "CLUB_TIMING_WINDOW_EXCEEDED": abs(m["impact_timing_offset_ms"])
            > thresholds.max_timing_window_ms,
            "CLUB_TIMING_SENSITIVITY_EXCEEDED": m["impact_timing_sensitivity_mps"]
            > thresholds.max_timing_sensitivity_mps,
            "CLUB_SPEED_MISMATCH": min(speed, monitor) <= 0
            or abs(speed - monitor) > thresholds.max_speed_error_mps,
        },
        "club_v1",
    )


def evaluate_fd_gate(
    inp: ForwardDynamicsGateInput, modality_version: str
) -> GateDecision:
    """Check replay, conservation, ground reaction and residual loads together."""
    t = get_fd_thresholds(modality_version)
    if not isinstance(inp.contact_plausible, (bool, np.bool_)):
        raise QualityGateError(
            "Expected boolean contact_plausible", code="INVALID_CONTACT"
        )
    m = _metrics(inp, t)
    return _decision(
        "forward_dynamics",
        m,
        {
            "FD_ENERGY_DRIFT_EXCEEDED": abs(m["energy_drift_ratio"])
            > t.max_energy_drift_ratio,
            "FD_MOMENTUM_ERROR_EXCEEDED": m["momentum_error_ratio"]
            > t.max_momentum_error_ratio,
            "FD_REPLAY_ERROR_EXCEEDED": m["replay_joint_rms_rad"]
            > t.max_replay_joint_rms_rad,
            "FD_CONTACT_IMPLAUSIBLE": not inp.contact_plausible
            or m["min_normal_grf_n"] < -1e-6
            or m["max_friction_cone_excess_n"] > t.max_friction_cone_n,
            "FD_RESIDUAL_FORCE_EXCEEDED": m["residual_force_rms_n"]
            > t.max_residual_force_n,
            "FD_RESIDUAL_MOMENT_EXCEEDED": m["residual_moment_rms_nm"]
            > t.max_residual_moment_nm,
        },
        modality_version,
    )


def evaluate_all_quality_gates(
    body_in: BodyIkGateInput,
    club_in: EstimatedClubGateInput,
    fd_in: ForwardDynamicsGateInput,
    *,
    modality_version: str,
    body_output: object,
    club_output: object,
    fd_output: object,
    metadata: object = None,
) -> QualityGateReport:
    """Evaluate every valid input independently and retain only passing outputs."""
    validate_metadata_payload(metadata)
    body = evaluate_body_ik_gate(body_in)
    club = evaluate_estimated_club_gate(club_in)
    fd = evaluate_fd_gate(fd_in, modality_version)
    outputs = SuppressedOutputs(
        body_output if body.passed else None,
        club_output if club.passed else None,
        fd_output if fd.passed else None,
    )
    return QualityGateReport(
        body, club, fd, outputs, body.passed and club.passed and fd.passed
    )
