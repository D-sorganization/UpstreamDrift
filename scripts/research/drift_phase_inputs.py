"""Validate two pinned signed-phase exports for the drift transfer render (#18157)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import cumulative_trapezoid

from src.shared.python.biomechanics.drift_control_transfer import (
    MIN_PHASE_NET_FRACTION,
    phase_array,
    phase_shares,
)

SCHEMA = "drift-phases-v1"
INTERFACES = (
    "right_shoulder",
    "right_elbow",
    "left_shoulder",
    "left_elbow",
    "hands_club",
)

# These fields are fixed by signed_phase_work.export_phase, never free text.
_CONVENTIONS = {
    "model": "two_arm_floating_club_closed_loop",
    "direction": "positive into distal segment",
    "split": "pointwise zero command at achieved state, control is the remainder",
    "grip_loop": "closed two-point grip, combined hand-to-club power",
    "shaft_spring": "rigid club, no spring energy",
}
_ERRORS = ("max_segment_error_j", "max_power_error_w", "max_drift_force_error_n")
_PARTS = ("total", "drift", "control")
_SERIES = ("force_power_w", "couple_power_w", "work_j")
_PERCENTAGES = "phase_end_drift_control_pct"
_RTOL = 1e-9
_TIME_RTOL = 1e-12


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("duplicate JSON key in drift phase input")
    return record


def _object(value: Any, *fields: str) -> dict[str, Any]:
    if not isinstance(value, dict) or value.keys() != set(fields):
        raise ValueError("missing or unexpected signed phase fields")
    return value


def _scalar(value: Any) -> float:
    number = phase_array(value)
    if number.ndim != 0:
        raise ValueError("expected a finite scalar")
    return float(number)


def _vector(value: Any, size: int) -> np.ndarray:
    samples = phase_array(value)
    if samples.shape != (size,):
        raise ValueError("signed phase arrays must align with their sample counts")
    return samples


def _check(actual: np.ndarray, expected: np.ndarray, scale: float, field: str) -> None:
    """Bound the residual by a physical scale, so a zero scale demands equality."""
    if np.any(np.abs(actual - expected) > _RTOL * scale):
        raise ValueError(f"inconsistent signed phase {field}")


def _interface(value: Any, time: np.ndarray) -> None:
    row = _object(value, *_PARTS, _PERCENTAGES)
    samples = {}
    powers = {}
    gross = {}
    for part in _PARTS:
        fields = _object(row[part], *_SERIES)
        data = {key: _vector(fields[key], time.size) for key in _SERIES}
        samples[part] = data
        powers[part] = data["force_power_w"] + data["couple_power_w"]
        magnitude = np.abs(data["force_power_w"]) + np.abs(data["couple_power_w"])
        gross[part] = float(np.trapezoid(magnitude, time))

    # Total work can cancel, so its round-off scales with both components. The
    # two hand powers are integrated separately before summation in the export.
    gross["total"] = gross["drift"] + gross["control"]
    for part in _PARTS:
        work = cumulative_trapezoid(powers[part], time, initial=0)
        _check(samples[part]["work_j"], work, gross[part], "cumulative work")

    # Every couple in this rigid two-arm model comes from a command.
    if np.any(samples["drift"]["couple_power_w"]):
        raise ValueError("inconsistent signed phase drift couple")
    for key in _SERIES:
        drift, control = samples["drift"][key], samples["control"][key]
        peak = float(np.max(np.abs(drift) + np.abs(control)))
        scale = gross["total"] if key == "work_j" else peak
        _check(samples["total"][key], drift + control, scale, key)

    expected = phase_shares(time, powers["drift"], powers["control"])
    reported = row[_PERCENTAGES]
    if (expected is None) != (reported is None):
        raise ValueError("phase share withholding disagrees with the net work rule")
    if expected is not None:
        shares = np.asarray(expected)
        scale = float(np.abs(shares).max())
        _check(_vector(reported, 2), shares, scale, "drift/control percentages")


def _phase(value: Any) -> dict[str, Any]:
    phase = _object(
        value, "time_s", "interfaces", "min_net_to_gross", *_CONVENTIONS, *_ERRORS
    )
    if any(phase[key] != label for key, label in _CONVENTIONS.items()):
        raise ValueError("unexpected signed phase conventions")
    if _scalar(phase["min_net_to_gross"]) != MIN_PHASE_NET_FRACTION:
        raise ValueError("unexpected phase share threshold")
    if any(_scalar(phase[key]) < 0 for key in _ERRORS):
        raise ValueError("phase error magnitudes must be nonnegative")
    time = phase_array(phase["time_s"])
    if time.ndim != 1 or time.size < 2 or not np.all(np.diff(time) > 0):
        raise ValueError("phase time requires at least two increasing samples")
    rows = _object(phase["interfaces"], *INTERFACES)
    for name in INTERFACES:
        _interface(rows[name], time)
    return phase


def load_phases(path: Path, sha256: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the original top-to-horizontal and horizontal-to-cutoff exports.

    The shared sample time must agree even when commands change at horizontal.
    This checks the signed accounting in the exports. The event labels and
    solver diagnostics cannot be independently recovered from power samples.

    Raises:
        ValueError: For a mismatched digest, malformed input or inconsistent phase.
    """
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("drift phase SHA-256 mismatch")
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
        doc = _object(value, "schema", "source", "impact_s", "phases")
        if doc["schema"] != SCHEMA or doc["source"] != "synthetic":
            raise ValueError("expected synthetic drift-phases-v1 input")
        phases = doc["phases"]
        if not isinstance(phases, list) or len(phases) != 2:
            raise ValueError("expected exactly two signed phases")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            impact = _scalar(doc["impact_s"])
            first, second = map(_phase, phases)
    except (FloatingPointError, OverflowError, RecursionError) as exc:
        raise ValueError("invalid drift phase data") from exc
    # Round-off in a clock grows with its largest reading, not with the interval.
    clock = (impact, *first["time_s"], *second["time_s"])
    tolerance = _TIME_RTOL * max(map(abs, clock))
    gap = second["time_s"][0] - first["time_s"][-1]
    if abs(gap) > tolerance:
        raise ValueError("phases must share the lead-arm horizontal sample time")
    cutoff = impact - second["time_s"][-1]
    if abs(cutoff - 0.020) > tolerance:
        raise ValueError("second phase must end 20 ms before impact")
    return first, second
