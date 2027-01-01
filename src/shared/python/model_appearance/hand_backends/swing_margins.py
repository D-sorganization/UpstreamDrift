"""Extract and audit real swing-refit trail wrist and elbow margins (#15329).

Bridges real swing-refit evidence (committed ``swing_refit_report.json`` files
or per-phase :class:`SwingFrame`-shaped payloads) to
:func:`wrist_blend_gate.verify_blended_wrist_swing_margins` without importing
MuJoCo or duplicating threshold rules. Checks raise explicitly under ``-O``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from src.shared.python.core.handedness import (
    DEFAULT_HANDEDNESS,
    Handedness,
    trail_side,
    validate_handedness,
)
from src.shared.python.model_appearance.hand_backends.wrist_blend_gate import (
    SwingMarginReport,
    SwingPhaseMarginSample,
    WristBlendGateConfig,
    _require_finite_float,
    verify_blended_wrist_swing_margins,
)

_FLEXION_KEY = "elbow_flexion_deg"
_MARGIN_KEY = "joint_limit_margin_deg"
_EVENTS_KEY = "events"
_BUNDLE_SHA_KEY = "bundle_sha256"


@runtime_checkable
class SwingFrameLike(Protocol):
    """Structural twin of ``skinned_swing_refit.SwingFrame`` (no MuJoCo import)."""

    @property
    def elbow_flexion_deg(self) -> Mapping[str, float]:
        """Elbow flexion in degrees, keyed ``lead`` and ``trail``."""

    @property
    def joint_limit_margin_deg(self) -> Mapping[str, float]:
        """Distance to the nearer joint limit in degrees, keyed by coordinate."""


def _require_mapping(name: str, value: object) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(value).__name__}")
    return value


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"swing refit report contains disallowed JSON constant {token!r}")


def _extract_event_mappings(
    phase: str, event: Mapping[str, Any] | SwingFrameLike
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    if isinstance(event, Mapping):
        for key in (_FLEXION_KEY, _MARGIN_KEY):
            if key not in event:
                raise ValueError(f"phase {phase!r} is missing {key!r}")
        flex_raw, margin_raw = event[_FLEXION_KEY], event[_MARGIN_KEY]
    elif isinstance(event, SwingFrameLike):
        flex_raw, margin_raw = event.elbow_flexion_deg, event.joint_limit_margin_deg
    else:
        raise TypeError(
            f"phase {phase!r} event must be mapping or SwingFrameLike, got {type(event).__name__}"
        )
    return (
        _require_mapping(f"{phase}.{_FLEXION_KEY}", flex_raw),
        _require_mapping(f"{phase}.{_MARGIN_KEY}", margin_raw),
    )


def _optional_bundle_sha(report_or_events: Mapping[str, Any]) -> str | None:
    raw = report_or_events.get(_BUNDLE_SHA_KEY)
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{_BUNDLE_SHA_KEY} must be a non-empty string")
    return raw


@dataclass(frozen=True)
class SwingMarginAudit:
    """Outcome of auditing extracted swing-phase margins against the wrist gate."""

    passed: bool
    handedness: Handedness
    samples: tuple[SwingPhaseMarginSample, ...]
    report: SwingMarginReport | None
    failure_reason: str | None
    bundle_sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.passed, bool):
            raise TypeError(f"passed must be bool, got {type(self.passed).__name__}")
        validate_handedness(self.handedness)
        if not isinstance(self.samples, tuple) or not self.samples:
            raise ValueError("samples must be a non-empty tuple")
        if not all(isinstance(s, SwingPhaseMarginSample) for s in self.samples):
            raise TypeError("samples must contain SwingPhaseMarginSample instances")
        if self.passed:
            if not isinstance(self.report, SwingMarginReport):
                raise TypeError("passing audit requires a SwingMarginReport")
            if self.failure_reason is not None:
                raise ValueError("passing audit must not carry a failure_reason")
        elif self.report is not None or not (
            isinstance(self.failure_reason, str) and self.failure_reason
        ):
            raise ValueError(
                "failing audit requires report=None and non-empty failure_reason"
            )

    def sample_for(self, phase: str) -> SwingPhaseMarginSample:
        """Return the extracted margin sample for ``phase`` or raise ``KeyError``."""
        for sample in self.samples:
            if sample.phase == phase:
                return sample
        raise KeyError(f"phase {phase!r} not found in audit samples")

    def worst_wrist_margin_deg(self) -> float:
        """Minimum trail-wrist limit margin across all audited swing phases."""
        return min(s.trail_wrist_margin_deg for s in self.samples)

    def worst_elbow_margin_deg(self) -> float:
        """Minimum trail-elbow limit margin across all audited swing phases."""
        return min(s.trail_elbow_margin_deg for s in self.samples)

    def min_elbow_flexion_deg(self) -> float:
        """Minimum trail-elbow flexion across all audited swing phases."""
        return min(s.trail_elbow_flexion_deg for s in self.samples)


def load_swing_refit_report(path: Path | str) -> dict[str, Any]:
    """Load a swing-refit JSON report fail-closed, rejecting ``NaN``/``Infinity``."""
    if not isinstance(path, (Path, str)) or not str(path).strip():
        raise TypeError("path must be a non-empty Path or str")
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"swing refit report not found: {target}")
    raw = json.loads(
        target.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
    )
    if not isinstance(raw, dict):
        raise TypeError(f"report must be a JSON mapping, got {type(raw).__name__}")
    return raw


def extract_phase_margin_sample(
    phase: str,
    event: Mapping[str, Any] | SwingFrameLike,
    *,
    handedness: Handedness = DEFAULT_HANDEDNESS,
) -> SwingPhaseMarginSample:
    """Extract one :class:`SwingPhaseMarginSample` from a phase event or frame.

    Preconditions: non-empty ``phase``, valid ``handedness``, finite trail elbow
    flexion, trail elbow margin ``<side>EInput``, and both trail wrist axes
    ``<side>WInputX`` and ``<side>WInputY``. Postcondition: unclamped minimum
    wrist margin.
    """
    if not isinstance(phase, str) or not phase:
        raise TypeError("phase must be a non-empty string")
    side = trail_side(handedness)
    flex_map, margin_map = _extract_event_mappings(phase, event)
    if "trail" not in flex_map:
        raise ValueError(f"phase {phase!r} {_FLEXION_KEY} is missing 'trail'")
    elbow_flexion = _require_finite_float(f"{phase}.trail", flex_map["trail"])
    elbow_key, wrist_prefix = f"{side}EInput", f"{side}WInput"
    if elbow_key not in margin_map:
        raise ValueError(f"phase {phase!r} {_MARGIN_KEY} is missing {elbow_key!r}")
    elbow_margin = _require_finite_float(f"{phase}.{elbow_key}", margin_map[elbow_key])
    wrist_keys = [f"{wrist_prefix}X", f"{wrist_prefix}Y"]
    for wrist_key in wrist_keys:
        if wrist_key not in margin_map:
            raise ValueError(f"phase {phase!r} {_MARGIN_KEY} is missing {wrist_key!r}")
    wrist_margins = [
        _require_finite_float(f"{phase}.{k}", margin_map[k]) for k in wrist_keys
    ]
    return SwingPhaseMarginSample(
        phase=phase,
        trail_wrist_margin_deg=min(wrist_margins),
        trail_elbow_margin_deg=elbow_margin,
        trail_elbow_flexion_deg=elbow_flexion,
    )


def _report_handedness(
    data: Mapping[str, Any], requested: Handedness | None
) -> Handedness:
    """Use the source spec's side when recorded. Legacy reports default to right."""
    _require_mapping("report_or_events", data)
    if _EVENTS_KEY in data and "handedness" in data:
        recorded = validate_handedness(data["handedness"])
        if requested is not None and validate_handedness(requested) != recorded:
            raise ValueError("handedness conflicts with the swing refit report")
        return recorded
    return DEFAULT_HANDEDNESS if requested is None else validate_handedness(requested)


def extract_swing_margin_samples(
    report_or_events: Mapping[str, Any],
    cfg: WristBlendGateConfig,
    *,
    handedness: Handedness | None = None,
) -> tuple[SwingPhaseMarginSample, ...]:
    """Extract all configured swing-phase margin samples in ``cfg.swing_phases`` order."""
    if not isinstance(cfg, WristBlendGateConfig):
        raise TypeError(f"cfg must be a WristBlendGateConfig, got {type(cfg).__name__}")
    hand = _report_handedness(report_or_events, handedness)
    events = (
        _require_mapping(_EVENTS_KEY, report_or_events[_EVENTS_KEY])
        if _EVENTS_KEY in report_or_events and _EVENTS_KEY not in cfg.swing_phases
        else report_or_events
    )
    expected, actual = set(cfg.swing_phases), set(events.keys())
    missing, unexpected = (
        sorted(expected - actual),
        sorted(str(k) for k in actual - expected),
    )
    if missing or unexpected:
        parts = [
            *(f"missing phases {missing}" for _ in (1,) if missing),
            *(f"unexpected phases {unexpected}" for _ in (1,) if unexpected),
        ]
        raise ValueError("swing margin events mismatch: " + "; ".join(parts))
    return tuple(
        extract_phase_margin_sample(p, events[p], handedness=hand)
        for p in cfg.swing_phases
    )


def audit_swing_refit_margins(
    report_or_events: Mapping[str, Any],
    cfg: WristBlendGateConfig,
    *,
    handedness: Handedness | None = None,
) -> SwingMarginAudit:
    """Extract real swing-phase margins and audit them via ``wrist_blend_gate``."""
    hand = _report_handedness(report_or_events, handedness)
    samples = extract_swing_margin_samples(report_or_events, cfg, handedness=hand)
    bundle_sha = _optional_bundle_sha(report_or_events)
    try:
        report = verify_blended_wrist_swing_margins(samples, cfg)
    except ValueError as exc:
        return SwingMarginAudit(False, hand, samples, None, str(exc), bundle_sha)
    return SwingMarginAudit(True, hand, samples, report, None, bundle_sha)


__all__ = [
    "SwingFrameLike",
    "SwingMarginAudit",
    "audit_swing_refit_margins",
    "extract_phase_margin_sample",
    "extract_swing_margin_samples",
    "load_swing_refit_report",
]
