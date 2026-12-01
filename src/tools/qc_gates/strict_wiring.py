"""Strict exporter wiring verification and per-frame telemetry sidecar (#16066)."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.tools.native_viewer_export.nullspace_ztcf_3d_feed import (
    require_pinocchio_rnea,
)

logger = logging.getLogger(__name__)

REQUIRED_HAND_BACKEND = "skinned_human"
REQUIRED_SPEC_REVISION = "skinned_hand_wrists"
REQUIRED_HAND_LOAD_OBJECTIVE = "min_cancellation"
TELEMETRY_SCHEMA_VERSION = "qc_telemetry.v1"


class StrictWiringError(RuntimeError):
    """Raised when strict exporter wiring checks fail and fallbacks are disallowed."""


@dataclass(frozen=True)
class StrictWiringConfig:
    """Configuration flags governing strict exporter wiring (#16066)."""

    strict_wiring: bool = True
    hand_visual_backend: str = REQUIRED_HAND_BACKEND
    spec_revision_configuration: str = REQUIRED_SPEC_REVISION
    hand_load_objective: str = REQUIRED_HAND_LOAD_OBJECTIVE
    isp_scene_enabled: bool = True
    isp_3d_overlay_enabled: bool = True
    require_ztcf_zvcf_pinocchio: bool = True

    def to_flags(self) -> dict[str, bool | str]:
        """Return a JSON-serializable dictionary of active wiring flags."""
        return {
            "strict_wiring": self.strict_wiring,
            "hand_visual_backend": self.hand_visual_backend,
            "spec_revision_configuration": self.spec_revision_configuration,
            "hand_load_objective": self.hand_load_objective,
            "isp_scene_enabled": self.isp_scene_enabled,
            "isp_3d_overlay_enabled": self.isp_3d_overlay_enabled,
            "require_ztcf_zvcf_pinocchio": self.require_ztcf_zvcf_pinocchio,
        }


@dataclass(frozen=True)
class StrictWiringReport:
    """Resolved exporter wiring state and any non-strict fallback warnings."""

    strict_wiring: bool
    hand_backend: str
    spec_revision_configuration: str
    hand_load_objective: str
    isp_scene_enabled: bool
    isp_3d_overlay_enabled: bool
    pinocchio_rnea_available: bool
    fallback_warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report to a JSON-compatible dictionary."""
        data = asdict(self)
        data["fallback_warnings"] = list(self.fallback_warnings)
        return data

    def to_flags(self) -> dict[str, bool | str]:
        """JSON-safe wiring flags for per-frame telemetry records (#16109).

        Mirrors :meth:`StrictWiringConfig.to_flags` but reports what this
        export actually observed, never the declared configuration defaults.
        """
        return {
            "strict_wiring": self.strict_wiring,
            "hand_backend": self.hand_backend,
            "spec_revision_configuration": self.spec_revision_configuration,
            "hand_load_objective": self.hand_load_objective,
            "isp_scene_enabled": self.isp_scene_enabled,
            "isp_3d_overlay_enabled": self.isp_3d_overlay_enabled,
            "pinocchio_rnea_available": self.pinocchio_rnea_available,
        }


@dataclass(frozen=True)
class FrameTelemetryRecord:
    """Per-frame mjData and projection telemetry record for QC sidecar export."""

    frame_index: int
    t_s: float
    pos_error_m: float
    ori_error_rad: float
    isp_valid: bool
    strict_wiring_flags: Mapping[str, bool | str]

    def __post_init__(self) -> None:
        """Validate frame index, finite residuals, and boolean flags."""
        if isinstance(self.frame_index, bool) or self.frame_index < 0:
            raise ValueError("frame_index must be a non-negative integer")
        for field_name in ("t_s", "pos_error_m", "ori_error_rad"):
            val = getattr(self, field_name)
            if isinstance(val, bool) or not isinstance(val, int | float):
                raise ValueError(f"{field_name} must be a numeric value")
            if not math.isfinite(float(val)):
                raise ValueError(f"{field_name} must be finite")
        if float(self.pos_error_m) < 0.0:
            raise ValueError("pos_error_m must be non-negative")
        if float(self.ori_error_rad) < 0.0:
            raise ValueError("ori_error_rad must be non-negative")
        if not isinstance(self.isp_valid, bool):
            raise ValueError("isp_valid must be a bool")

    def to_dict(self) -> dict[str, Any]:
        """Serialize this frame telemetry record to a JSON-compatible dict."""
        return {
            "frame_index": int(self.frame_index),
            "t_s": float(self.t_s),
            "pos_error_m": float(self.pos_error_m),
            "ori_error_rad": float(self.ori_error_rad),
            "isp_valid": bool(self.isp_valid),
            "strict_wiring_flags": dict(self.strict_wiring_flags),
        }


def _record_or_raise(message: str, strict: bool, warnings: list[str]) -> None:
    """Raise StrictWiringError when strict, otherwise log and record warning."""
    if strict:
        raise StrictWiringError(message)
    logger.warning(message)
    warnings.append(message)


def _resolve_hand_backend(
    spec: Mapping[str, Any] | None,
    config: StrictWiringConfig,
    warnings: list[str],
) -> tuple[str, str]:
    """Resolve hand visual backend and spec revision, rejecting legacy capsule."""
    if not isinstance(spec, Mapping):
        _record_or_raise(
            "Missing exporter spec: verify_strict_wiring requires the resolved export "
            "spec mapping; declared config defaults are never reported as observed "
            f"wiring (got {type(spec).__name__}).",
            config.strict_wiring,
            warnings,
        )
        return "", ""
    subject = spec.get("subject")
    subject_map = subject if isinstance(subject, Mapping) else {}
    backend = str(subject_map.get("hand_visual_backend", "capsule"))
    rev = spec.get("spec_revision")
    rev_map = rev if isinstance(rev, Mapping) else {}
    revision = str(rev_map.get("configuration", ""))

    if backend != REQUIRED_HAND_BACKEND:
        _record_or_raise(
            f"Legacy or unsupported hand_visual_backend '{backend}' rejected; "
            f"'{REQUIRED_HAND_BACKEND}' is required when strict_wiring=True.",
            config.strict_wiring,
            warnings,
        )
    if revision != REQUIRED_SPEC_REVISION:
        _record_or_raise(
            f"Spec revision '{revision or '<none>'}' rejected; "
            f"'{REQUIRED_SPEC_REVISION}' is required when strict_wiring=True.",
            config.strict_wiring,
            warnings,
        )
    return backend, revision


def _resolve_hand_load_objective(
    objective: str | None,
    config: StrictWiringConfig,
    warnings: list[str],
) -> str:
    """Resolve hand-load nullspace objective, rejecting norm-share fallback."""
    if objective is None:
        _record_or_raise(
            "Missing hand load nullspace objective: the exporter must report which "
            f"objective it used; '{REQUIRED_HAND_LOAD_OBJECTIVE}' is never echoed from "
            "config defaults.",
            config.strict_wiring,
            warnings,
        )
        return ""
    resolved = objective
    if resolved != REQUIRED_HAND_LOAD_OBJECTIVE:
        _record_or_raise(
            f"Hand load nullspace objective '{resolved}' rejected; "
            f"'{REQUIRED_HAND_LOAD_OBJECTIVE}' is required (no norm-share fallback).",
            config.strict_wiring,
            warnings,
        )
    return resolved


def _resolve_isp_wiring(
    isp_scene: Any,
    isp_3d_overlay: bool | None,
    config: StrictWiringConfig,
    warnings: list[str],
) -> tuple[bool, bool]:
    """Resolve isp_scene and isp_3d_overlay availability from observed inputs."""
    if isp_scene is None:
        _record_or_raise(
            "Missing isp_scene handle: strict_wiring=True requires the exporter to "
            "report its live isp_scene object; enabled is never echoed from defaults.",
            config.strict_wiring,
            warnings,
        )
    elif not isp_scene:
        _record_or_raise(
            "isp_scene is disabled; strict_wiring=True requires isp_scene.",
            config.strict_wiring,
            warnings,
        )
    if isp_3d_overlay is None:
        _record_or_raise(
            "Missing isp_3d_overlay flag: strict_wiring=True requires the exporter to "
            "report whether the 3D overlay is on.",
            config.strict_wiring,
            warnings,
        )
    elif not isp_3d_overlay:
        _record_or_raise(
            "isp_3d_overlay is disabled; strict_wiring=True requires isp_3d_overlay.",
            config.strict_wiring,
            warnings,
        )
    return bool(isp_scene), bool(isp_3d_overlay)


def _resolve_pinocchio_rnea(
    config: StrictWiringConfig,
    rnea_checker: Callable[[], Any] | None,
    warnings: list[str],
) -> bool:
    """Verify Pinocchio RNEA availability for strict ZTCF/ZVCF computation."""
    if not config.require_ztcf_zvcf_pinocchio:
        _record_or_raise(
            "Pinocchio requirement disabled: require_ztcf_zvcf_pinocchio=False is not "
            "allowed with strict_wiring=True, and a skipped ZTCF/ZVCF check is always "
            "recorded as a fallback warning.",
            config.strict_wiring,
            warnings,
        )
        return False
    checker = rnea_checker or require_pinocchio_rnea
    try:
        checker()
    except (ImportError, ModuleNotFoundError, RuntimeError) as exc:
        _record_or_raise(
            f"Pinocchio ztcf_zvcf RNEA check failed: {exc}",
            config.strict_wiring,
            warnings,
        )
        return False
    return True


def verify_strict_wiring(
    config: StrictWiringConfig | None = None,
    *,
    spec: Mapping[str, Any] | None = None,
    hand_load_objective: str | None = None,
    isp_scene: Any = None,
    isp_3d_overlay: bool | None = None,
    rnea_checker: Callable[[], Any] | None = None,
) -> StrictWiringReport:
    """Verify strict exporter wiring across hands, nullspace, ISP, and Pinocchio.

    Every setting must be observed: a missing ``spec``, objective or ISP flag is a
    violation (strict) or a recorded fallback warning (non-strict), never a
    :class:`StrictWiringConfig` default reported as verified wiring (#16109).
    """
    cfg = config if config is not None else StrictWiringConfig()
    warnings: list[str] = []
    backend, revision = _resolve_hand_backend(spec, cfg, warnings)
    objective = _resolve_hand_load_objective(hand_load_objective, cfg, warnings)
    scene_ok, overlay_ok = _resolve_isp_wiring(isp_scene, isp_3d_overlay, cfg, warnings)
    pinocchio_ok = _resolve_pinocchio_rnea(cfg, rnea_checker, warnings)
    return StrictWiringReport(
        strict_wiring=cfg.strict_wiring,
        hand_backend=backend,
        spec_revision_configuration=revision,
        hand_load_objective=objective,
        isp_scene_enabled=scene_ok,
        isp_3d_overlay_enabled=overlay_ok,
        pinocchio_rnea_available=pinocchio_ok,
        fallback_warnings=tuple(warnings),
    )


def write_telemetry_sidecar(
    output_path: str | Path,
    records: Sequence[FrameTelemetryRecord],
    *,
    wiring_report: StrictWiringReport | None = None,
    schema_version: str = TELEMETRY_SCHEMA_VERSION,
) -> Path:
    """Write per-frame mjData and projection telemetry records to a JSON sidecar."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": schema_version,
        "frame_count": len(records),
        "frames": [record.to_dict() for record in records],
    }
    if wiring_report is not None:
        payload["strict_wiring"] = wiring_report.to_dict()
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote %d telemetry frame(s) to %s", len(records), path)
    return path
