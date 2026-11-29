"""Golf address joint norm & range-of-motion audit (#15297)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_EXPECTED_SCHEMA = "golf-address-norms-v1"
_EXPECTED_UNITS = "deg"
_DEFAULT_NORMS_PATH = (
    Path(__file__).resolve().parents[3] / "config" / "golf_address_joint_norms.json"
)


@dataclass(frozen=True)
class AddressJointNormSpec:
    """Anatomical ROM and golf address norm band for one joint."""

    joint_name: str
    rom_min_deg: float
    rom_max_deg: float
    norm_min_deg: float
    norm_max_deg: float
    min_limit_margin_deg: float
    isb_convention: str = ""


@dataclass(frozen=True)
class GolfAddressNorms:
    """Loaded golf address joint norm specification set."""

    schema_version: str
    units: str
    provenance: dict[str, Any] = field(default_factory=dict)
    joints: dict[str, AddressJointNormSpec] = field(default_factory=dict)


@dataclass(frozen=True)
class JointAddressAuditRow:
    """Per-joint audit result comparing address angle to norm and ROM."""

    joint_name: str
    angle_deg: float
    norm_min_deg: float
    norm_max_deg: float
    rom_min_deg: float
    rom_max_deg: float
    nearest_limit_margin_deg: float
    within_norm: bool
    near_or_past_limit: bool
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
    marker_residual_m: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to a JSON-compatible dictionary."""
        return {
            "passed": self.passed,
            "rows": [row.to_dict() for row in self.rows],
            "outlier_joints": list(self.outlier_joints),
            "limit_risk_joints": list(self.limit_risk_joints),
            "marker_residual_m": self.marker_residual_m,
        }


@dataclass(frozen=True)
class BeforeAfterAddressComparison:
    """Before/after address posture audit with marker residual non-regression."""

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


def _parse_joint_spec(joint_name: str, raw: Mapping[str, Any]) -> AddressJointNormSpec:
    """Parse and validate a single joint norm entry."""
    rom_min = _require_finite_float(raw["rom_min_deg"], f"{joint_name}.rom_min_deg")
    rom_max = _require_finite_float(raw["rom_max_deg"], f"{joint_name}.rom_max_deg")
    norm_min = _require_finite_float(raw["norm_min_deg"], f"{joint_name}.norm_min_deg")
    norm_max = _require_finite_float(raw["norm_max_deg"], f"{joint_name}.norm_max_deg")
    margin = _require_finite_float(
        raw["min_limit_margin_deg"], f"{joint_name}.min_limit_margin_deg"
    )
    if not (rom_min <= norm_min <= norm_max <= rom_max) or margin < 0.0:
        raise ValueError(f"Invalid ROM/norm bounds for joint {joint_name}")
    return AddressJointNormSpec(
        joint_name=joint_name,
        rom_min_deg=rom_min,
        rom_max_deg=rom_max,
        norm_min_deg=norm_min,
        norm_max_deg=norm_max,
        min_limit_margin_deg=margin,
        isb_convention=str(raw.get("isb_convention", "")),
    )


def load_golf_address_norms(path: Path | str | None = None) -> GolfAddressNorms:
    """Load and validate golf address joint norms from JSON config."""
    target = Path(path) if path is not None else _DEFAULT_NORMS_PATH
    if not target.is_file():
        raise FileNotFoundError(f"Golf address norms config not found: {target}")
    data = json.loads(target.read_text(encoding="utf-8"))
    if data.get("schema_version") != _EXPECTED_SCHEMA:
        raise ValueError(f"Unsupported schema_version: {data.get('schema_version')}")
    if data.get("units") != _EXPECTED_UNITS:
        raise ValueError(f"Unsupported units: {data.get('units')}")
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
        provenance=dict(provenance),
        joints=joints,
    )


def _format_outlier_reason(
    spec: AddressJointNormSpec,
    angle_deg: float,
    margin_deg: float,
    within_norm: bool,
    near_or_past_limit: bool,
) -> str | None:
    """Build a diagnostic outlier reason string when a joint fails checks."""
    if within_norm and not near_or_past_limit:
        return None
    parts: list[str] = []
    if not within_norm:
        if (
            spec.joint_name == "trail_shoulder_axial_rotation_deg"
            and angle_deg < spec.norm_min_deg
        ):
            parts.append(
                f"trail shoulder external rotation outlier ({angle_deg:.2f} deg "
                f"< norm [{spec.norm_min_deg:.2f}, {spec.norm_max_deg:.2f}])"
            )
        else:
            parts.append(
                f"outside norm [{spec.norm_min_deg:.2f}, {spec.norm_max_deg:.2f}] "
                f"(got {angle_deg:.2f} deg)"
            )
    if near_or_past_limit:
        parts.append(
            f"near/past ROM limit (margin {margin_deg:.2f} < "
            f"{spec.min_limit_margin_deg:.2f} deg)"
        )
    return "; ".join(parts)


def audit_address_posture(
    joint_angles_deg: Mapping[str, float],
    *,
    marker_residual_m: float | None = None,
    norms: GolfAddressNorms | None = None,
) -> AddressPositionReport:
    """Audit address joint angles against anatomical norms and ROM limits."""
    resolved_norms = norms if norms is not None else load_golf_address_norms()
    if not resolved_norms.joints:
        raise ValueError("GolfAddressNorms contains no joint specifications")
    if marker_residual_m is not None:
        res_m = _require_finite_float(marker_residual_m, "marker_residual_m")
        if res_m < 0.0:
            raise ValueError("marker_residual_m must be non-negative")
    else:
        res_m = None

    rows: list[JointAddressAuditRow] = []
    outliers: list[str] = []
    limit_risks: list[str] = []
    for joint_name, spec in resolved_norms.joints.items():
        if joint_name not in joint_angles_deg:
            raise ValueError(f"Missing required address joint angle: {joint_name}")
        angle = _require_finite_float(joint_angles_deg[joint_name], joint_name)
        margin = min(angle - spec.rom_min_deg, spec.rom_max_deg - angle)
        within_norm = spec.norm_min_deg <= angle <= spec.norm_max_deg
        near_limit = margin < spec.min_limit_margin_deg
        reason = _format_outlier_reason(spec, angle, margin, within_norm, near_limit)
        if not within_norm:
            outliers.append(joint_name)
        if near_limit:
            limit_risks.append(joint_name)
        rows.append(
            JointAddressAuditRow(
                joint_name=joint_name,
                angle_deg=angle,
                norm_min_deg=spec.norm_min_deg,
                norm_max_deg=spec.norm_max_deg,
                rom_min_deg=spec.rom_min_deg,
                rom_max_deg=spec.rom_max_deg,
                nearest_limit_margin_deg=margin,
                within_norm=within_norm,
                near_or_past_limit=near_limit,
                outlier_reason=reason,
            )
        )
    return AddressPositionReport(
        passed=(not outliers) and (not limit_risks),
        rows=rows,
        outlier_joints=outliers,
        limit_risk_joints=limit_risks,
        marker_residual_m=res_m,
    )


def compare_address_before_after(
    before_angles: Mapping[str, float],
    after_angles: Mapping[str, float],
    *,
    before_residual_m: float,
    after_residual_m: float,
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
        before_angles, marker_residual_m=before_res, norms=norms
    )
    after_rep = audit_address_posture(
        after_angles, marker_residual_m=after_res, norms=norms
    )
    before_flagged = set(before_rep.outlier_joints) | set(before_rep.limit_risk_joints)
    after_flagged = set(after_rep.outlier_joints) | set(after_rep.limit_risk_joints)
    improved = [
        row.joint_name
        for row in after_rep.rows
        if row.joint_name in before_flagged and row.joint_name not in after_flagged
    ]
    return BeforeAfterAddressComparison(
        before=before_rep,
        after=after_rep,
        residual_non_regression=after_res <= before_res + tol,
        improved_joints=improved,
    )
