"""Golf address joint norm & range-of-motion audit (#15297).

One sign space: the full-body v1 model coordinates. Callers pass the same
degrees the address solve produces, so the audit can never disagree with the
bounds that solve is enforced with.

Ranges are not restated here. ``range_of_motion.HUMAN_RANGES_DEG`` is the
repository's single source of truth and is read at load; a coordinate the
authority deliberately declines to bound (a shoulder-gimbal Euler component)
gets no range and no limit check rather than an invented one. Each row's
anatomical sense is asserted against the measured ``coordinate_sign_map.py``.
"""

from __future__ import annotations

import json
import math
from collections import namedtuple
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.shared.python.motion_matching.address_knee import (
    KNEE_FLEX_BAND_DEG,
    KNEE_FLEX_PRIOR_DEG,
)
from src.shared.python.motion_matching.coordinate_sign_map import (
    COORDINATE_SIGN_MAP,
    sign_for,
)
from src.shared.python.motion_matching.pipeline.constants import (
    ADDRESS_ELBOW_BOUNDS_DEG,
)
from src.shared.python.motion_matching.range_of_motion import HUMAN_RANGES_DEG

_EXPECTED_SCHEMA = "golf-address-norms-v2"
_EXPECTED_UNITS = "deg"
_EXPECTED_SIGN_SPACE = "model"
_NORM_SOURCES = frozenset(
    {
        "pipeline_address_bounds",
        "owner_knee_prior",
        "golf_address_prior",
        "unestablished",
    }
)
_DEFAULT_NORMS_PATH = (
    Path(__file__).resolve().parents[3] / "config" / "golf_address_joint_norms.json"
)


@dataclass(frozen=True)
class AddressJointNormSpec:
    """Address norm band and pinned range for one model coordinate."""

    coordinate: str
    anatomical_quantity: str
    positive_is: str
    sign_relation: int
    norm_range_deg: tuple[float, float] | None
    rom_range_deg: tuple[float, float] | None
    min_limit_margin_deg: float
    norm_source: str
    verified_from_primary: bool

    @property
    def norm_established(self) -> bool:
        """Whether a governed address band exists for this coordinate."""
        return self.norm_range_deg is not None

    @property
    def rom_pinned(self) -> bool:
        """Whether ``HUMAN_RANGES_DEG`` bounds this coordinate."""
        return self.rom_range_deg is not None

    def to_anatomical(self, model_deg: float) -> float:
        """Convert a model-coordinate reading to the row's anatomical sense."""
        return self.sign_relation * model_deg


@dataclass(frozen=True)
class GolfAddressNorms:
    """Loaded address norm specification set and the file it came from."""

    schema_version: str
    units: str
    sign_space: str
    path: str
    provenance: dict[str, Any] = field(default_factory=dict)
    joints: dict[str, AddressJointNormSpec] = field(default_factory=dict)


@dataclass(frozen=True)
class JointAddressAuditRow:
    """Per-coordinate audit result comparing address angle to norm and range."""

    coordinate: str
    anatomical_quantity: str
    model_angle_deg: float
    anatomical_angle_deg: float
    norm_min_deg: float | None
    norm_max_deg: float | None
    rom_min_deg: float | None
    rom_max_deg: float | None
    nearest_limit_margin_deg: float | None
    within_norm: bool
    near_or_past_limit: bool
    marker_accepted: bool
    outlier_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize row to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class AddressPositionReport:
    """Aggregate audit report for a golf address posture."""

    passed: bool
    rows: list[JointAddressAuditRow] = field(default_factory=list)
    outlier_joints: list[str] = field(default_factory=list)
    limit_risk_joints: list[str] = field(default_factory=list)
    marker_accepted_joints: list[str] = field(default_factory=list)
    marker_residual_m: float | None = None

    def row(self, coordinate: str) -> JointAddressAuditRow:
        """The audited row of ``coordinate``; ``ValueError`` names unknown ones."""
        for candidate in self.rows:
            if candidate.coordinate == coordinate:
                return candidate
        raise ValueError(f"{coordinate!r} was not audited")

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to a JSON-compatible dictionary."""
        return {
            "passed": self.passed,
            "rows": [row.to_dict() for row in self.rows],
            "outlier_joints": list(self.outlier_joints),
            "limit_risk_joints": list(self.limit_risk_joints),
            "marker_accepted_joints": list(self.marker_accepted_joints),
            "marker_residual_m": self.marker_residual_m,
        }


@dataclass(frozen=True)
class BeforeAfterAddressComparison:
    """Before/after address audit with marker residual non-regression."""

    before: AddressPositionReport
    after: AddressPositionReport
    residual_non_regression: bool
    improved_joints: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize comparison to a JSON-compatible dictionary."""
        return {
            "before": self.before.to_dict(),
            "after": self.after.to_dict(),
            "residual_non_regression": self.residual_non_regression,
            "improved_joints": list(self.improved_joints),
        }


def _require_finite_float(value: Any, label: str) -> float:
    """Validate that value is a finite float-like number."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{label} must be numeric, got {type(value).__name__}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{label} must be finite (non-finite value: {num})")
    return num


def _field(raw: Mapping[str, Any], key: str, coordinate: str) -> Any:
    """Read a required row field, failing as ValueError like every other error."""
    if key not in raw:
        raise ValueError(f"{coordinate} is missing required field {key!r}")
    return raw[key]


def _require_pair(raw: Mapping[str, Any], coordinate: str) -> tuple[float, float]:
    """Read the anatomical norm band as an ordered pair of finite numbers."""
    value = _field(raw, "anatomical_norm_deg", coordinate)
    if not isinstance(value, Sequence) or isinstance(value, str) or len(value) != 2:
        raise ValueError(f"{coordinate}.anatomical_norm_deg must be a pair of numbers")
    low = _require_finite_float(value[0], f"{coordinate}.anatomical_norm_deg[0]")
    high = _require_finite_float(value[1], f"{coordinate}.anatomical_norm_deg[1]")
    if low > high:
        raise ValueError(f"{coordinate}.anatomical_norm_deg is inverted")
    return low, high


def _check_governed_band(
    coordinate: str,
    source: str,
    anatomical: tuple[float, float],
    model: tuple[float, float],
) -> None:
    """Refuse a row whose stated band no longer matches the source it cites."""
    if source == "pipeline_address_bounds":
        expected = ADDRESS_ELBOW_BOUNDS_DEG.get(coordinate)
        if expected is None:
            raise ValueError(
                f"{coordinate} cites ADDRESS_ELBOW_BOUNDS_DEG which has no such key"
            )
        if model != tuple(expected):
            raise ValueError(
                f"{coordinate} disagrees with ADDRESS_ELBOW_BOUNDS_DEG: "
                f"states {model}, authority has {tuple(expected)}"
            )
    elif source == "owner_knee_prior":
        expected = (
            KNEE_FLEX_PRIOR_DEG - KNEE_FLEX_BAND_DEG,
            KNEE_FLEX_PRIOR_DEG + KNEE_FLEX_BAND_DEG,
        )
        if anatomical != expected:
            raise ValueError(
                f"{coordinate} disagrees with the #12684 owner knee prior: "
                f"states {anatomical}, ruling is {expected}"
            )


def _resolve_norm_range(
    coordinate: str,
    raw: Mapping[str, Any],
    source: str,
    relation: int,
) -> tuple[float, float] | None:
    """Convert the row's anatomical band to model space, checking its source."""
    if source == "unestablished":
        if "anatomical_norm_deg" in raw:
            raise ValueError(f"{coordinate} is unestablished but states a band")
        return None
    anatomical = _require_pair(raw, coordinate)
    first = float(relation * anatomical[0])
    second = float(relation * anatomical[1])
    model = (min(first, second), max(first, second))
    _check_governed_band(coordinate, source, anatomical, model)
    return model


def _parse_joint_spec(coordinate: str, raw: Mapping[str, Any]) -> AddressJointNormSpec:
    """Parse and validate a single row against the model's own authorities."""
    if coordinate not in COORDINATE_SIGN_MAP:
        raise ValueError(f"{coordinate!r} is not a model coordinate")
    anatomical = str(_field(raw, "anatomical", coordinate)).strip()
    if not anatomical:
        raise ValueError(f"{coordinate}.anatomical must be a non-empty name")
    positive_is = str(_field(raw, "positive_is", coordinate))
    if positive_is != sign_for(coordinate).meaning:
        raise ValueError(
            f"{coordinate}.positive_is does not match coordinate_sign_map: "
            f"states {positive_is!r}, authority is {sign_for(coordinate).meaning!r}"
        )
    relation = _field(raw, "sign_relation", coordinate)
    if relation not in (-1, 1):
        raise ValueError(f"{coordinate}.sign_relation must be -1 or 1")
    source = str(_field(raw, "norm_source", coordinate))
    if source not in _NORM_SOURCES:
        raise ValueError(
            f"{coordinate}.norm_source {source!r} is not one of {sorted(_NORM_SOURCES)}"
        )
    margin = _require_finite_float(
        _field(raw, "min_limit_margin_deg", coordinate),
        f"{coordinate}.min_limit_margin_deg",
    )
    if margin < 0.0:
        raise ValueError(f"{coordinate}.min_limit_margin_deg must be non-negative")
    verified = _field(raw, "verified_from_primary", coordinate)
    if not isinstance(verified, bool):
        raise ValueError(f"{coordinate}.verified_from_primary must be a bool")

    norm_range = _resolve_norm_range(coordinate, raw, source, int(relation))
    rom_range = HUMAN_RANGES_DEG.get(coordinate)
    if norm_range is not None and rom_range is not None:
        if norm_range[0] < rom_range[0] or norm_range[1] > rom_range[1]:
            raise ValueError(
                f"{coordinate} band {norm_range} is outside the pinned range "
                f"{rom_range} in HUMAN_RANGES_DEG"
            )
    return AddressJointNormSpec(
        coordinate=coordinate,
        anatomical_quantity=anatomical,
        positive_is=positive_is,
        sign_relation=int(relation),
        norm_range_deg=norm_range,
        rom_range_deg=rom_range,
        min_limit_margin_deg=margin,
        norm_source=source,
        verified_from_primary=verified,
    )


def load_golf_address_norms(path: Path | str | None = None) -> GolfAddressNorms:
    """Load and validate the address norms, deriving ranges from the authority."""
    target = Path(path) if path is not None else _DEFAULT_NORMS_PATH
    if not target.is_file():
        raise FileNotFoundError(f"Golf address norms config not found: {target}")
    data = json.loads(target.read_text(encoding="utf-8"))
    if data.get("schema_version") != _EXPECTED_SCHEMA:
        raise ValueError(f"Unsupported schema_version: {data.get('schema_version')}")
    if data.get("units") != _EXPECTED_UNITS:
        raise ValueError(f"Unsupported units: {data.get('units')}")
    if data.get("sign_space") != _EXPECTED_SIGN_SPACE:
        raise ValueError(
            f"Unsupported sign_space: {data.get('sign_space')!r}, "
            f"expected {_EXPECTED_SIGN_SPACE!r}"
        )
    raw_joints = data.get("joints")
    if not isinstance(raw_joints, Mapping) or not raw_joints:
        raise ValueError("Norms config must define a non-empty 'joints' mapping")
    joints = {
        str(name): _parse_joint_spec(str(name), spec)
        for name, spec in raw_joints.items()
    }
    provenance = data.get("provenance")
    if not isinstance(provenance, Mapping) or not provenance:
        raise ValueError("Norms config must include non-empty 'provenance'")
    return GolfAddressNorms(
        schema_version=str(data["schema_version"]),
        units=str(data["units"]),
        sign_space=str(data["sign_space"]),
        path=str(target),
        provenance=dict(provenance),
        joints=joints,
    )


def _outlier_reason(
    spec: AddressJointNormSpec,
    model_deg: float,
    margin_deg: float | None,
    within_norm: bool,
    near_or_past_limit: bool,
) -> str | None:
    """Build a diagnostic reason naming the anatomy, never a coordinate key."""
    parts: list[str] = []
    band = spec.norm_range_deg
    if not within_norm and band is not None:
        low, high = band
        parts.append(
            f"{spec.anatomical_quantity} outside norm "
            f"[{low:.2f}, {high:.2f}] deg (got {spec.to_anatomical(model_deg):.2f} "
            f"deg anatomical, {model_deg:.2f} deg model)"
        )
    if near_or_past_limit and margin_deg is not None:
        parts.append(
            f"{spec.anatomical_quantity} near/past limit (margin "
            f"{margin_deg:.2f} < {spec.min_limit_margin_deg:.2f} deg)"
        )
    return "; ".join(parts) if parts else None


def _validated_residual(marker_residual_m: Any) -> float | None:
    """Validate the reported marker residual, if any."""
    if marker_residual_m is None:
        return None
    residual = _require_finite_float(marker_residual_m, "marker_residual_m")
    if residual < 0.0:
        raise ValueError("marker_residual_m must be non-negative")
    return residual


def _validated_support(
    marker_supported: Sequence[str],
    norms: GolfAddressNorms,
    marker_residual_m: float | None,
) -> frozenset[str]:
    """Check a marker-evidence claim is backed and names audited coordinates."""
    supported = frozenset(str(name) for name in marker_supported)
    if not supported:
        return supported
    if marker_residual_m is None:
        raise ValueError(
            "marker_supported claims the markers show it, so marker_residual_m "
            "must be reported with it (#15297 acceptance item 3)"
        )
    unknown = sorted(supported - set(norms.joints))
    if unknown:
        raise ValueError(f"{unknown[0]!r} is not an audited coordinate")
    return supported


def _audit_model_posture(
    joint_angles_deg: Mapping[str, float],
    *,
    marker_residual_m: float | None = None,
    marker_supported: Sequence[str] = (),
    norms: GolfAddressNorms | None = None,
) -> AddressPositionReport:
    """Audit address joint angles against address norms and pinned ranges.

    ``joint_angles_deg`` is in model-coordinate degrees. A coordinate named in
    ``marker_supported`` may deviate and still pass, recording that the capture
    shows it; that claim requires a reported ``marker_residual_m``.
    """
    resolved = norms if norms is not None else load_golf_address_norms()
    if not resolved.joints:
        raise ValueError("GolfAddressNorms contains no joint specifications")
    residual = _validated_residual(marker_residual_m)
    supported = _validated_support(marker_supported, resolved, residual)

    rows: list[JointAddressAuditRow] = []
    outliers: list[str] = []
    limit_risks: list[str] = []
    accepted: list[str] = []
    for coordinate, spec in resolved.joints.items():
        if coordinate not in joint_angles_deg:
            raise ValueError(f"Missing required address joint angle: {coordinate}")
        angle = _require_finite_float(joint_angles_deg[coordinate], coordinate)
        margin = _limit_margin(spec, angle)
        within_norm = _is_within_norm(spec, angle)
        near_limit = margin is not None and margin < spec.min_limit_margin_deg
        excused = coordinate in supported and (not within_norm or near_limit)
        reason = (
            None
            if excused
            else _outlier_reason(spec, angle, margin, within_norm, near_limit)
        )
        if not within_norm and not excused:
            outliers.append(coordinate)
        if near_limit and not excused:
            limit_risks.append(coordinate)
        if excused:
            accepted.append(coordinate)
        low, high = spec.norm_range_deg or (None, None)
        rom_low, rom_high = spec.rom_range_deg or (None, None)
        rows.append(
            JointAddressAuditRow(
                coordinate=coordinate,
                anatomical_quantity=spec.anatomical_quantity,
                model_angle_deg=angle,
                anatomical_angle_deg=spec.to_anatomical(angle),
                norm_min_deg=low,
                norm_max_deg=high,
                rom_min_deg=rom_low,
                rom_max_deg=rom_high,
                nearest_limit_margin_deg=margin,
                within_norm=within_norm,
                near_or_past_limit=near_limit,
                marker_accepted=excused,
                outlier_reason=reason,
            )
        )
    return AddressPositionReport(
        passed=(not outliers) and (not limit_risks),
        rows=rows,
        outlier_joints=outliers,
        limit_risk_joints=limit_risks,
        marker_accepted_joints=accepted,
        marker_residual_m=residual,
    )


def _limit_margin(spec: AddressJointNormSpec, angle_deg: float) -> float | None:
    """Distance to the nearer pinned limit, or None where the range is declined."""
    if spec.rom_range_deg is None:
        return None
    low, high = spec.rom_range_deg
    return min(angle_deg - low, high - angle_deg)


def _is_within_norm(spec: AddressJointNormSpec, angle_deg: float) -> bool:
    """Whether an angle sits in the address band; vacuously true without one."""
    if spec.norm_range_deg is None:
        return True
    low, high = spec.norm_range_deg
    return low <= angle_deg <= high


def compare_address_before_after(
    before_angles: Mapping[str, float],
    after_angles: Mapping[str, float],
    *,
    before_residual_m: float,
    after_residual_m: float,
    marker_supported: Sequence[str] = (),
    norms: GolfAddressNorms | None = None,
    residual_tol_m: float = 1e-6,
) -> BeforeAfterAddressComparison:
    """Compare before/after address postures and verify residual non-regression."""
    before_res = _require_finite_float(before_residual_m, "before_residual_m")
    after_res = _require_finite_float(after_residual_m, "after_residual_m")
    tol = _require_finite_float(residual_tol_m, "residual_tol_m")
    if before_res < 0.0 or after_res < 0.0 or tol < 0.0:
        raise ValueError("Residuals and tolerance must be non-negative")

    before_rep = audit_address_posture(
        before_angles,
        marker_residual_m=before_res,
        marker_supported=marker_supported,
        norms=norms,
    )
    after_rep = audit_address_posture(
        after_angles,
        marker_residual_m=after_res,
        marker_supported=marker_supported,
        norms=norms,
    )
    before_flagged = set(before_rep.outlier_joints) | set(before_rep.limit_risk_joints)
    after_flagged = set(after_rep.outlier_joints) | set(after_rep.limit_risk_joints)
    improved = [
        row.coordinate
        for row in after_rep.rows
        if row.coordinate in before_flagged and row.coordinate not in after_flagged
    ]
    return BeforeAfterAddressComparison(
        before=before_rep,
        after=after_rep,
        residual_non_regression=after_res <= before_res + tol,
        improved_joints=improved,
    )


# --- ISB address review (#15297 spec): 29 DOFs in degrees at the audit boundary ---
class AddressPositionContractError(ValueError):
    """Fail-closed DbC violation for the ISB address review."""


try:
    ISB_ADDRESS_JOINTS: tuple[str, ...] = tuple(
        json.loads(_DEFAULT_NORMS_PATH.read_text(encoding="utf-8"))[
            "isb_address_norms_deg"
        ]
    )
except Exception:  # config missing at import: loader below fails closed on use
    ISB_ADDRESS_JOINTS = ()
RMS_TOLERANCE_M, MIN_SENSITIVITY_M_PER_RAD = 0.0005, 0.005
_FIELDS = (
    "joint_name before_deg after_deg norm_deg norm_band_deg rom_min_deg rom_max_deg margin_before_deg margin_after_deg within_norm_band margin_ok root_cause",
    "norm_deg norm_band_deg rom_min_deg rom_max_deg limit_margin_deg",
    "joint_name neutral_frame_offset_deg segment_length_error_m local_marker_residual_m neighbor_marker_residual_m posture_prior_offset_deg posture_weight",
)
AddressPositionReviewRow: Any = namedtuple(  # type: ignore[misc]
    "AddressPositionReviewRow", _FIELDS[0], defaults=[None]
)
GolfAddressIsbNorm: Any = namedtuple("GolfAddressIsbNorm", _FIELDS[1])  # type: ignore[misc]
AddressDiagnosticTelemetry: Any = namedtuple("AddressDiagnosticTelemetry", _FIELDS[2])  # type: ignore[misc]
AddressPositionReviewResult = namedtuple(
    "AddressPositionReviewResult",
    "rows passed marker_rms_before_m marker_rms_after_m marker_rms_non_regression_ok handedness",
    defaults=["right"],
)


def _isb_scalar(value: Any, label: str) -> float:
    """PRE-01: reject bool/np.bool_, NaN and +/-Inf before any coercion."""
    if isinstance(value, bool) or type(value).__name__ == "bool_":
        raise AddressPositionContractError(f"{label} must be numeric, got bool")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise AddressPositionContractError(f"{label} must be numeric") from exc
    if isinstance(value, str) or not math.isfinite(out):
        raise AddressPositionContractError(f"{label} must be finite, got {out}")
    return out


def load_golf_address_joint_norms() -> dict[str, Any]:
    """Load the 29 ISB address norms from ``golf_address_joint_norms.json``."""
    raw = json.loads(_DEFAULT_NORMS_PATH.read_text(encoding="utf-8")).get(
        "isb_address_norms_deg"
    )
    if not isinstance(raw, Mapping) or len(raw) != 29:
        raise AddressPositionContractError(
            "ISB norms must list the 29 canonical joints"
        )
    norms: dict[str, Any] = {}
    for name, vals in raw.items():
        seq = [_isb_scalar(v, f"{name}[{i}]") for i, v in enumerate(vals)]  # type: ignore[arg-type]
        if len(seq) != 5 or not seq[2] < seq[3] or seq[1] <= 0 or seq[4] <= 0:
            raise AddressPositionContractError(
                f"{name} ISB norm violates PRE-03 ROM/margin"
            )
        norms[name] = GolfAddressIsbNorm(*seq)
    return norms


def classify_outlier_cause(t: Any) -> str:
    """Deterministic precedence: frame > segment length > marker > posture."""
    if type(t).__name__ != "AddressDiagnosticTelemetry":
        raise AddressPositionContractError("diagnostic telemetry required")
    for f in _FIELDS[2].split()[1:]:
        _isb_scalar(getattr(t, f), f)
    if abs(t.neutral_frame_offset_deg) > 10.0:
        return "frame_neutral_misalignment"
    if t.segment_length_error_m > 0.015:
        return "segment_length"
    if t.local_marker_residual_m > 0.020 and t.neighbor_marker_residual_m <= 0.015:
        return "marker_registration"
    return "fit_posture_term"


def verify_marker_residual_non_regression(before_m: float, after_m: float) -> bool:
    """POST-04: RMS_after <= RMS_before + 0.5 mm, both strictly positive."""
    b, a = _isb_scalar(before_m, "rms_before"), _isb_scalar(after_m, "rms_after")
    if b <= 0.0 or a <= 0.0:
        raise AddressPositionContractError("marker RMS values must be > 0.0 m")
    return a <= b + RMS_TOLERANCE_M


def _isb_angles(raw: Any, label: str) -> dict[str, float]:
    if not isinstance(raw, Mapping) or set(raw) != set(ISB_ADDRESS_JOINTS):
        raise AddressPositionContractError(
            f"{label} must contain exactly the 29 ISB joints"
        )
    return {k: _isb_scalar(raw[k], f"{label}.{k}") for k in ISB_ADDRESS_JOINTS}


def _audit_isb(
    before_raw: Any, after_raw: Any, rms_b: Any, rms_a: Any, kw: dict[str, Any]
) -> Any:
    handedness = kw.get("handedness", "right")
    if handedness not in ("right", "left"):
        raise AddressPositionContractError(
            f"handedness must be 'right' or 'left', got {handedness!r}"
        )
    before, after = _isb_angles(before_raw, "before"), _isb_angles(after_raw, "after")
    rms_ok = verify_marker_residual_non_regression(rms_b, rms_a)
    ov = dict(kw.get("marker_evidence_override") or {})
    sens = dict(kw.get("marker_sensitivity_m_per_rad") or {})
    diag = dict(kw.get("diagnostics") or {})
    if bad := (set(ov) | set(sens) | set(diag)) - set(ISB_ADDRESS_JOINTS):
        raise AddressPositionContractError(
            f"unknown joint(s) in override dicts: {sorted(bad)}"
        )
    norms = load_golf_address_joint_norms()
    R: Any = AddressPositionReviewRow
    rows: list[Any] = []
    for name in ISB_ADDRESS_JOINTS:
        n, b_deg, a_deg = norms[name], before[name], after[name]
        m_after = min(a_deg - n.rom_min_deg, n.rom_max_deg - a_deg)
        m_before = min(b_deg - n.rom_min_deg, n.rom_max_deg - b_deg)
        within = abs(a_deg - n.norm_deg) <= n.norm_band_deg
        s_val = _isb_scalar(sens[name], f"sensitivity.{name}") if name in sens else 0.0
        margin_ok = m_after >= n.limit_margin_deg or (
            ov.get(name) is True and s_val >= MIN_SENSITIVITY_M_PER_RAD
        )
        cause = (
            classify_outlier_cause(diag[name])
            if name in diag
            else (None if within and margin_ok else "fit_posture_term")
        )
        rows.append(
            R(
                name,
                b_deg,
                a_deg,
                n.norm_deg,
                n.norm_band_deg,
                n.rom_min_deg,
                n.rom_max_deg,
                m_before,
                m_after,
                within,
                margin_ok,
                cause,
            )
        )
    result = AddressPositionReviewResult(
        tuple(rows),
        all(r.within_norm_band and r.margin_ok for r in rows) and rms_ok,
        float(rms_b),
        float(rms_a),
        rms_ok,
        handedness,
    )
    if len(result.rows) != 29 or not all(
        math.isfinite(r.after_deg) for r in result.rows
    ):
        raise AddressPositionContractError("POST-01: audit must emit 29 finite rows")
    return result


def audit_address_posture(joint_angles_deg: Any = None, *args: Any, **kw: Any) -> Any:  # noqa: F811
    """Legacy single-posture audit, or ISB before/after review when given both."""
    names = ("angles_after_deg", "marker_rms_before_m", "marker_rms_after_m")
    kw = {**dict(zip(names, args, strict=False)), **kw}
    if not args and kw.keys() <= {"marker_residual_m", "marker_supported", "norms"}:
        if joint_angles_deg is None:
            raise AddressPositionContractError("joint_angles_deg is required")
        legacy = ("marker_residual_m", "marker_supported", "norms")
        return _audit_model_posture(
            joint_angles_deg, **{k: kw[k] for k in legacy if k in kw}
        )
    before = kw.pop("angles_before_deg", joint_angles_deg)
    after, rms_b, rms_a = (
        kw.pop("angles_after_deg", None),
        kw.pop("marker_rms_before_m", None),
        kw.pop("marker_rms_after_m", None),
    )
    if before is None or after is None:
        raise AddressPositionContractError(
            "ISB audit requires angles_before_deg and angles_after_deg"
        )
    return _audit_isb(before, after, rms_b, rms_a, kw)


def format_address_review_table(result: Any) -> str:
    """Markdown before/after table; both marker RMS values reported verbatim."""
    lines = [
        "| Joint | Before (deg) | After (deg) | Norm (deg) | Within Band | Margin OK | Root Cause |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in result.rows:
        lines.append(
            f"| {r.joint_name} | {r.before_deg:.1f} | {r.after_deg:.1f} | {r.norm_deg:.1f} | {r.within_norm_band} | {r.margin_ok} | {r.root_cause or ''} |"
        )
    lines.append(
        f"Marker RMS before: {result.marker_rms_before_m:.4f} m; after: {result.marker_rms_after_m:.4f} m; non-regression ok: {result.marker_rms_non_regression_ok}"
    )
    return "\n".join(lines)
