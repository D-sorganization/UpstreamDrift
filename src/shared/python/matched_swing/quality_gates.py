"""Independent WP5 checks for right-handed Z-up reconstructions.

SI residuals are nonnegative. Timing is in ms. Limits are inclusive.
FD profiles are supplied by spec 8330, pending batch verification against WP4.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Final, Literal

import numpy as np

GateName = Literal["body_ik", "estimated_club", "forward_dynamics"]
GateStatus = Literal["passed", "failed", "skipped", "unavailable"]


class QualityGateError(ValueError):
    """Malformed evidence cannot produce a gate decision."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class MetricCheck:
    """One measured value compared against a named, unit-bearing limit."""

    name: str
    measured: float
    threshold: float
    unit: str
    passed: bool


@dataclass(frozen=True, slots=True)
class GateDecision:
    gate_name: GateName
    status: GateStatus
    reasons: tuple[str, ...]
    metrics: Mapping[str, float]
    threshold_version: str
    checks: tuple[MetricCheck, ...] = ()

    def __post_init__(self) -> None:
        if (self.status == "passed") != (not self.reasons):
            raise QualityGateError(
                "Gate status contradicts its reasons", code="INCONSISTENT_DECISION"
            )

    @property
    def passed(self) -> bool:
        """Return whether this gate passed."""
        return self.status == "passed"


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
    min_normal_grf_n_tolerance: float = -1e-6


_MODALITY_FD_THRESHOLDS: dict[str, ForwardDynamicsThresholds] = {
    "optical_p17_p24_v1": ForwardDynamicsThresholds(0.02, 0.03, 0.0349, 5, 25, 15),
    "multimodal_p17_p24_v1": ForwardDynamicsThresholds(0.03, 0.04, 0.0524, 8, 40, 25),
}
MODALITY_FD_THRESHOLDS = MappingProxyType(_MODALITY_FD_THRESHOLDS)
_IMMUTABLE_FD_VERSIONS: Final[frozenset[str]] = frozenset({"optical_p17_p24_v1", "multimodal_p17_p24_v1"})  # fmt: skip

OPTIONAL_NUMERIC_FIELDS: Final[frozenset[str]] = frozenset({"club_path_deg", "attack_angle_deg"})  # fmt: skip
REQUIRED_NUMERIC_FIELDS_BY_TYPE: Final[dict[type, tuple[str, ...]]] = {
    BodyIkGateInput: ("marker_rms_m", "marker_max_m", "joint_rms_rad"),
    EstimatedClubGateInput: (
        "impact_timing_offset_ms",
        "impact_timing_sensitivity_mps",
        "estimated_club_speed_mps",
        "launch_monitor_club_speed_mps",
    ),  # fmt: skip
    ForwardDynamicsGateInput: (
        "energy_drift_ratio",
        "momentum_error_ratio",
        "replay_joint_rms_rad",
        "min_normal_grf_n",
        "max_friction_cone_excess_n",
        "residual_force_rms_n",
        "residual_moment_rms_nm",
    ),  # fmt: skip
}


def register_calibrated_fd_profile(
    version: str, thresholds: ForwardDynamicsThresholds
) -> None:
    """Register a calibrated FD profile; the v1 profiles are immutable."""
    if not isinstance(version, str) or not version.strip():
        raise QualityGateError(
            "Invalid FD profile version", code="INVALID_MEASUREMENT_TYPE"
        )
    if version in _IMMUTABLE_FD_VERSIONS:
        raise QualityGateError(
            f"FD threshold version is immutable: {version}",
            code="IMMUTABLE_THRESHOLD_VERSION",
        )
    if not isinstance(thresholds, ForwardDynamicsThresholds):
        raise QualityGateError(
            "Expected ForwardDynamicsThresholds", code="INVALID_MEASUREMENT_TYPE"
        )
    for field in fields(thresholds):
        limit = _number(getattr(thresholds, field.name))
        if field.name not in _SIGNED_THRESHOLD_FIELDS and limit <= 0:
            raise QualityGateError(field.name, code="INVALID_DOMAIN")
    _MODALITY_FD_THRESHOLDS[version] = thresholds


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


_JSON_SCALARS = (bool, int, float, str, type(None))


def validate_metadata_payload(meta: object, max_depth: int = 16) -> None:
    """Reject cycles on the active path, permitting shared sibling containers."""
    if type(max_depth) is not int or max_depth < 1:
        raise QualityGateError(
            "max_depth must be a positive integer", code="INVALID_MAX_DEPTH"
        )
    stack: list[tuple[object, frozenset[int]]] = [(meta, frozenset())]
    while stack:
        node, path = stack.pop()
        if isinstance(node, (Mapping, list, tuple, set, frozenset)):
            if len(path) >= max_depth or id(node) in path:
                raise QualityGateError(
                    "Invalid metadata graph", code="CYCLIC_OR_DEEP_METADATA"
                )
            children = node.values() if isinstance(node, Mapping) else node
            stack.extend((child, path | {id(node)}) for child in children)
        elif not isinstance(node, _JSON_SCALARS) or (
            isinstance(node, float) and not math.isfinite(node)
        ):
            raise QualityGateError(
                f"Unsupported metadata value {type(node).__name__}",
                code="INVALID_METADATA_PAYLOAD",
            )


def _number(value: object) -> float:
    if value is None:
        raise QualityGateError(
            "Missing required measurement", code="MISSING_REQUIRED_MEASUREMENT"
        )
    if isinstance(value, (bool, np.bool_)):
        raise QualityGateError("Boolean measurement", code="INVALID_MEASUREMENT_TYPE")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise QualityGateError(
            "Expected numeric scalar", code="INVALID_MEASUREMENT_TYPE"
        )
    try:
        result = float(value)
    except OverflowError as exc:
        raise QualityGateError(
            "Non-finite measurement", code="NON_FINITE_MEASUREMENT"
        ) from exc
    if not math.isfinite(result):
        raise QualityGateError("Non-finite measurement", code="NON_FINITE_MEASUREMENT")
    return result


@dataclass(frozen=True, slots=True)
class _MetricSpec:
    """Declared unit, sign and presence contract for one numeric input field."""

    unit: str
    allow_negative: bool = False
    optional: bool = False


_BODY_IK_METRICS = MappingProxyType(
    {
        "marker_rms_m": _MetricSpec("m"),
        "marker_max_m": _MetricSpec("m"),
        "joint_rms_rad": _MetricSpec("rad"),
    }
)

_ESTIMATED_CLUB_METRICS = MappingProxyType(
    {
        "impact_timing_offset_ms": _MetricSpec("ms", allow_negative=True),
        "impact_timing_sensitivity_mps": _MetricSpec("m/s"),
        "estimated_club_speed_mps": _MetricSpec("m/s"),
        "launch_monitor_club_speed_mps": _MetricSpec("m/s"),
        "club_path_deg": _MetricSpec("deg", allow_negative=True, optional=True),
        "attack_angle_deg": _MetricSpec("deg", allow_negative=True, optional=True),
    }
)

_FD_METRICS = MappingProxyType(
    {
        "energy_drift_ratio": _MetricSpec("ratio", allow_negative=True),
        "momentum_error_ratio": _MetricSpec("ratio"),
        "replay_joint_rms_rad": _MetricSpec("rad"),
        "min_normal_grf_n": _MetricSpec("N", allow_negative=True),
        "max_friction_cone_excess_n": _MetricSpec("N"),
        "residual_force_rms_n": _MetricSpec("N"),
        "residual_moment_rms_nm": _MetricSpec("N m"),
    }
)

_SIGNED_THRESHOLD_FIELDS = frozenset({"min_normal_grf_n_tolerance"})


def _metrics(
    inp: BodyIkGateInput | EstimatedClubGateInput | ForwardDynamicsGateInput,
    thresholds: BodyIkThresholds | EstimatedClubThresholds | ForwardDynamicsThresholds,
    specs: Mapping[str, _MetricSpec],
) -> dict[str, float]:
    for field in fields(thresholds):
        limit = _number(getattr(thresholds, field.name))
        if field.name not in _SIGNED_THRESHOLD_FIELDS and limit <= 0:
            raise QualityGateError(field.name, code="INVALID_TOLERANCE")
    result = {}
    for key, spec in specs.items():
        raw = getattr(inp, key)
        if raw is None:
            if spec.optional or key in OPTIONAL_NUMERIC_FIELDS:
                continue
            raise QualityGateError(
                f"Missing required measurement: {key}",
                code="MISSING_REQUIRED_MEASUREMENT",
            )
        x = _number(raw)
        if x < 0 and not spec.allow_negative:
            raise QualityGateError(key, code="INVALID_DOMAIN")
        result[key] = x
    return result


def _metric_check(
    name: str, measured: float, threshold: float, unit: str
) -> MetricCheck:
    return MetricCheck(name, measured, threshold, unit, measured <= threshold)


def _bounded_checks(
    metrics: Mapping[str, float],
    limits: tuple[tuple[str, str, float, str], ...],
) -> tuple[dict[str, bool], tuple[MetricCheck, ...]]:
    """Derive reason codes and provenance checks from one limit table."""
    checks: dict[str, bool] = {}
    provenances: list[MetricCheck] = []
    for code, metric_name, threshold, unit in limits:
        check = _metric_check(metric_name, metrics[metric_name], threshold, unit)
        checks[code] = not check.passed
        provenances.append(check)
    return checks, tuple(provenances)


def _decision(
    name: GateName,
    metrics: dict[str, float],
    checks: dict[str, bool],
    version: str,
    provenances: tuple[MetricCheck, ...] = (),
) -> GateDecision:
    reasons = tuple(code for code, failed in checks.items() if failed)
    return GateDecision(
        name,
        "failed" if reasons else "passed",
        reasons,
        MappingProxyType(metrics),
        version,
        provenances,
    )


def _unavailable(name: GateName, version: str) -> GateDecision:
    return GateDecision(
        name, "unavailable", ("STAGE_UNAVAILABLE",), MappingProxyType({}), version
    )


def evaluate_body_ik_gate(
    inp: BodyIkGateInput, thresholds: BodyIkThresholds = BodyIkThresholds()
) -> GateDecision:
    """Require residual bounds and declared physiological limits for every joint."""
    if not isinstance(inp, BodyIkGateInput):
        raise QualityGateError("Expected BodyIkGateInput", code="INVALID_STAGE_INPUT")
    if not isinstance(thresholds, BodyIkThresholds):
        raise QualityGateError("Expected BodyIkThresholds", code="INVALID_STAGE_INPUT")
    m = _metrics(inp, thresholds, _BODY_IK_METRICS)
    if m["marker_max_m"] + 1e-12 < m["marker_rms_m"]:
        raise QualityGateError(
            "marker_max_m cannot be below marker_rms_m",
            code="PHYSICAL_INVARIANT_VIOLATION",
        )
    checks, provenances = _bounded_checks(
        m,
        (
            (
                "IK_MARKER_RMS_EXCEEDED",
                "marker_rms_m",
                thresholds.max_marker_rms_m,
                "m",
            ),
            (
                "IK_MARKER_MAX_EXCEEDED",
                "marker_max_m",
                thresholds.max_marker_max_m,
                "m",
            ),
            (
                "IK_JOINT_RMS_EXCEEDED",
                "joint_rms_rad",
                thresholds.max_joint_rms_rad,
                "rad",
            ),
        ),
    )
    if (
        not isinstance(inp.joint_angles_rad, Mapping)
        or not inp.joint_angles_rad
        or not isinstance(inp.rom_limits_rad, Mapping)
    ):
        raise QualityGateError("Expected joint evidence", code="INVALID_JOINTS")
    joint_angles = _snapshot_mapping(inp.joint_angles_rad)
    rom_limits = _snapshot_mapping(inp.rom_limits_rad)
    for joint, pair in rom_limits.items():
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            if pair is None:
                raise QualityGateError(
                    f"Missing required measurement: {joint}",
                    code="MISSING_REQUIRED_MEASUREMENT",
                )
            raise QualityGateError(joint, code="INVALID_TOLERANCE")
        if _number(pair[0]) >= _number(pair[1]):
            raise QualityGateError(joint, code="INVALID_TOLERANCE")
        if joint not in joint_angles:
            checks[f"IK_ANGLE_MISSING:{joint}"] = True
    for joint, value in joint_angles.items():
        angle = m[f"angle:{joint}"] = _number(value)
        if joint not in rom_limits:
            checks[f"IK_ROM_UNDECLARED:{joint}"] = True
        else:
            raw_pair: object = rom_limits[joint]
            if not isinstance(raw_pair, (list, tuple)) or len(raw_pair) != 2:
                raise QualityGateError(joint, code="INVALID_TOLERANCE")
            lo, hi = _number(raw_pair[0]), _number(raw_pair[1])
            checks[f"IK_ROM_VIOLATION:{joint}"] = not lo <= angle <= hi
    return _decision("body_ik", m, checks, "ik_v1", provenances)


def evaluate_estimated_club_gate(
    inp: EstimatedClubGateInput,
    thresholds: EstimatedClubThresholds = EstimatedClubThresholds(),
) -> GateDecision:
    """Accept only labeled estimates with no reported path or attack angle."""
    if not isinstance(inp, EstimatedClubGateInput):
        raise QualityGateError(
            "Expected EstimatedClubGateInput", code="INVALID_STAGE_INPUT"
        )
    if not isinstance(thresholds, EstimatedClubThresholds):
        raise QualityGateError(
            "Expected EstimatedClubThresholds", code="INVALID_STAGE_INPUT"
        )
    if not isinstance(inp.label, str) or not inp.label.strip():
        raise QualityGateError(
            "Expected non-empty string label", code="INVALID_CLUB_LABEL_TYPE"
        )
    if not isinstance(inp.spline_model, str) or not inp.spline_model.strip():
        raise QualityGateError(
            "Expected non-empty spline_model", code="INVALID_SPLINE_MODEL"
        )
    m = _metrics(inp, thresholds, _ESTIMATED_CLUB_METRICS)
    speed, monitor = m["estimated_club_speed_mps"], m["launch_monitor_club_speed_mps"]
    if speed <= 0 or monitor <= 0:
        raise QualityGateError("Club speeds must be positive", code="INVALID_DOMAIN")
    timing = _metric_check(
        "impact_timing_offset_ms",
        abs(m["impact_timing_offset_ms"]),
        thresholds.max_timing_window_ms,
        "ms",
    )
    sensitivity = _metric_check(
        "impact_timing_sensitivity_mps",
        m["impact_timing_sensitivity_mps"],
        thresholds.max_timing_sensitivity_mps,
        "m/s",
    )
    speed_error = _metric_check(
        "club_speed_error_mps",
        abs(speed - monitor),
        thresholds.max_speed_error_mps,
        "m/s",
    )
    return _decision(
        "estimated_club",
        m,
        {
            "CLUB_SPLINE_MISMATCH": inp.spline_model != "dual_hand_nominal_7iron",
            "CLUB_LABEL_NOT_ESTIMATED": inp.label != "ESTIMATED",
            "CLUB_PATH_MUST_BE_UNREPORTED": inp.club_path_deg is not None,
            "CLUB_AOA_MUST_BE_UNREPORTED": inp.attack_angle_deg is not None,
            "CLUB_TIMING_WINDOW_EXCEEDED": not timing.passed,
            "CLUB_TIMING_SENSITIVITY_EXCEEDED": not sensitivity.passed,
            "CLUB_SPEED_MISMATCH": not speed_error.passed,
        },
        "club_v1",
        (timing, sensitivity, speed_error),
    )


def _snapshot_mapping(value: Mapping[str, object]) -> dict[str, object]:
    """Snapshot a mapping in one pass, failing closed on hostile mappings."""
    try:
        return dict(value)
    except (KeyError, RuntimeError, TypeError, ValueError) as exc:
        raise QualityGateError(
            "Malformed mapping evidence", code="MALFORMED_MAPPING"
        ) from exc


def evaluate_fd_gate(
    inp: ForwardDynamicsGateInput,
    modality_version: str = "optical_p17_p24_v1",
) -> GateDecision:
    """Check replay, conservation, ground reaction and residual loads together."""
    if not isinstance(inp, ForwardDynamicsGateInput):
        raise QualityGateError(
            "Expected ForwardDynamicsGateInput", code="INVALID_STAGE_INPUT"
        )
    t = get_fd_thresholds(modality_version)
    if inp.contact_plausible is None:
        raise QualityGateError(
            "Missing required measurement: contact_plausible",
            code="MISSING_REQUIRED_MEASUREMENT",
        )
    if not isinstance(inp.contact_plausible, (bool, np.bool_)):
        raise QualityGateError(
            "Expected boolean contact_plausible",
            code="INVALID_MEASUREMENT_TYPE",
        )
    m = _metrics(inp, t, _FD_METRICS)
    energy = _metric_check(
        "energy_drift_ratio",
        abs(m["energy_drift_ratio"]),
        t.max_energy_drift_ratio,
        "ratio",
    )
    normal_grf = MetricCheck(
        "min_normal_grf_n",
        m["min_normal_grf_n"],
        t.min_normal_grf_n_tolerance,
        "N",
        m["min_normal_grf_n"] >= t.min_normal_grf_n_tolerance,
    )
    friction = _metric_check(
        "max_friction_cone_excess_n",
        m["max_friction_cone_excess_n"],
        t.max_friction_cone_n,
        "N",
    )
    bounded, bounded_provenances = _bounded_checks(
        m,
        (
            (
                "FD_MOMENTUM_ERROR_EXCEEDED",
                "momentum_error_ratio",
                t.max_momentum_error_ratio,
                "ratio",
            ),
            (
                "FD_REPLAY_ERROR_EXCEEDED",
                "replay_joint_rms_rad",
                t.max_replay_joint_rms_rad,
                "rad",
            ),
            (
                "FD_RESIDUAL_FORCE_EXCEEDED",
                "residual_force_rms_n",
                t.max_residual_force_n,
                "N",
            ),
            (
                "FD_RESIDUAL_MOMENT_EXCEEDED",
                "residual_moment_rms_nm",
                t.max_residual_moment_nm,
                "N m",
            ),
        ),
    )
    return _decision(
        "forward_dynamics",
        m,
        {
            "FD_ENERGY_DRIFT_EXCEEDED": not energy.passed,
            "FD_CONTACT_IMPLAUSIBLE": not inp.contact_plausible
            or not normal_grf.passed
            or not friction.passed,
            **bounded,
        },
        modality_version,
        (energy, normal_grf, friction, *bounded_provenances),
    )


@dataclass(frozen=True, slots=True)
class QualityGateOptions:
    """Optional metadata and per-stage threshold overrides for gate evaluation."""

    metadata: object = None
    body_ik_thresholds: BodyIkThresholds = BodyIkThresholds()
    estimated_club_thresholds: EstimatedClubThresholds = EstimatedClubThresholds()


def evaluate_all_quality_gates(
    body_in: BodyIkGateInput | None,
    club_in: EstimatedClubGateInput | None,
    fd_in: ForwardDynamicsGateInput | None,
    *,
    modality_version: str,
    body_output: object,
    club_output: object,
    fd_output: object,
    options: QualityGateOptions | None = None,
) -> QualityGateReport:
    """Evaluate every valid input independently and retain only passing outputs."""
    resolved = QualityGateOptions() if options is None else options
    if not isinstance(resolved, QualityGateOptions):
        raise QualityGateError(
            "Expected QualityGateOptions", code="INVALID_STAGE_INPUT"
        )
    validate_metadata_payload(resolved.metadata)
    get_fd_thresholds(modality_version)
    ik_thresholds = resolved.body_ik_thresholds
    if not isinstance(ik_thresholds, BodyIkThresholds):
        raise QualityGateError("Expected BodyIkThresholds", code="INVALID_STAGE_INPUT")
    club_thresholds = resolved.estimated_club_thresholds
    if not isinstance(club_thresholds, EstimatedClubThresholds):
        raise QualityGateError(
            "Expected EstimatedClubThresholds", code="INVALID_STAGE_INPUT"
        )
    body = (
        _unavailable("body_ik", "ik_v1")
        if body_in is None
        else evaluate_body_ik_gate(body_in, ik_thresholds)
    )
    club = (
        _unavailable("estimated_club", "club_v1")
        if club_in is None
        else evaluate_estimated_club_gate(club_in, club_thresholds)
    )
    fd = (
        _unavailable("forward_dynamics", modality_version)
        if fd_in is None
        else evaluate_fd_gate(fd_in, modality_version)
    )
    outputs = SuppressedOutputs(
        body_output if body.passed else None,
        club_output if club.passed else None,
        fd_output if fd.passed else None,
    )
    return QualityGateReport(
        body, club, fd, outputs, body.passed and club.passed and fd.passed
    )
