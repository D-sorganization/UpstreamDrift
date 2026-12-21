"""HRG-D4 (#13177) retention-receipt comparator: pure, fail-closed, no I/O.

HRG-D4 refits the best tour-average driver on full-body-v2 and accepts the
refit only if it *retains* the baseline fit. This module compares a baseline
receipt with a candidate receipt against the issue's contract fields:

* held-out marker RMS <= baseline + ``RMS_RETENTION_MARGIN_MM`` on an
  identical held-out mask and the same capture;
* coordinates pinned within ``PIN_TOLERANCE_DEG`` of a bound in at most
  ``MAX_PINNED_FRACTION`` of frames;
* every reported trunk angle inside ``HUMAN_RANGES_DEG``;
* the candidate records the spec sha, bundle sha and command (plus capture
  sha and verified main sha).

Missing or inconsistent evidence never produces a gate verdict: the result is
``INCOMPLETE`` with the defects listed. A trunk coordinate without a human
range is a defect, not a pass. A pass on synthetic evidence is reported but
never ``qualifies``. Checks are explicit raises/branches, so they hold under
``python -O``. This module runs no refit, renders nothing and reads no file.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
import re
from typing import Any

from src.shared.python.motion_matching.range_of_motion import HUMAN_RANGES_DEG

RECEIPT_SCHEMA = "hrg-d4-retention-receipt/v1"
RMS_RETENTION_MARGIN_MM = 1.0
PIN_TOLERANCE_DEG = 0.5
MAX_PINNED_FRACTION = 0.02
EVIDENCE_KINDS = ("synthetic", "measured")

_SHA256 = re.compile(r"[0-9a-f]{64}")
_GIT_SHA = re.compile(r"[0-9a-f]{40}")
_PROVENANCE_SHAS = ("spec_sha256", "bundle_sha256", "capture_sha256")


@dataclass(frozen=True)
class D4Gate:
    """One HRG-D4 gate: ``passed`` iff ``measured`` meets ``threshold``."""

    name: str
    passed: bool
    threshold: float | tuple[float, float]
    measured: float | tuple[float, float]
    unit: str


@dataclass(frozen=True)
class D4Verdict:
    """Comparator result.

    Invariant: ``status == "INCOMPLETE"`` iff ``evidence_defects`` is
    non-empty, and then ``gates`` is empty. ``qualifies`` is true only for a
    full pass on measured (non-synthetic) evidence.
    """

    status: str
    gates: tuple[D4Gate, ...]
    evidence_defects: tuple[str, ...]
    synthetic: bool

    @property
    def qualifies(self) -> bool:
        """Whether a measured full pass stands behind this verdict."""
        return self.status == "PASSED" and not self.synthetic


def _section(
    receipt: Mapping[str, Any], role: str, key: str, defects: list[str]
) -> Mapping[str, Any]:
    value = receipt.get(key)
    if not isinstance(value, Mapping):
        defects.append(f"{role}.{key}: missing or not a mapping")
        return {}
    return value


def _number(value: Any) -> float | None:
    """A finite real number, or None (bools are not numbers here)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def _count(value: Any) -> int | None:
    """An integer frame count, or None (bools and floats are not counts)."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _check_provenance(
    receipt: Mapping[str, Any], role: str, defects: list[str]
) -> Mapping[str, Any]:
    prov = _section(receipt, role, "provenance", defects)
    path = f"{role}.provenance"
    for key in _PROVENANCE_SHAS:
        if not _SHA256.fullmatch(str(prov.get(key, ""))):
            defects.append(f"{path}.{key}: missing or not a lowercase sha256")
    if not _GIT_SHA.fullmatch(str(prov.get("main_sha", ""))):
        defects.append(f"{path}.main_sha: missing or not a 40-char git sha")
    command = prov.get("command")
    if not isinstance(command, str) or not command.strip():
        defects.append(f"{path}.command: missing or blank")
    return prov


def _check_header(receipt: Mapping[str, Any], role: str, defects: list[str]) -> bool:
    """Schema and evidence kind; returns True when the receipt is synthetic."""
    if receipt.get("schema") != RECEIPT_SCHEMA:
        defects.append(f"{role}.schema: expected {RECEIPT_SCHEMA!r}")
    kind = receipt.get("evidence_kind")
    if kind not in EVIDENCE_KINDS:
        defects.append(f"{role}.evidence_kind: must be one of {EVIDENCE_KINDS}")
    return kind != "measured"


def _pinned_fraction(candidate: Mapping[str, Any], defects: list[str]) -> float | None:
    pin = _section(candidate, "candidate", "pinning", defects)
    path = "candidate.pinning"
    tol = _number(pin.get("tolerance_deg"))
    if tol != PIN_TOLERANCE_DEG:
        defects.append(f"{path}.tolerance_deg: must equal {PIN_TOLERANCE_DEG}")
    frames, pinned = _count(pin.get("frames")), _count(pin.get("pinned"))
    if frames is None or frames <= 0:
        defects.append(f"{path}.frames: must be a positive integer")
        return None
    if pinned is None or not 0 <= pinned <= frames:
        defects.append(f"{path}.pinned: must be an integer in 0..frames ({frames})")
        return None
    return pinned / frames


def _trunk_ranges(
    candidate: Mapping[str, Any], defects: list[str]
) -> dict[str, tuple[float, float]]:
    trunk = _section(candidate, "candidate", "trunk_angle_range_deg", defects)
    path = "candidate.trunk_angle_range_deg"
    if not trunk:
        defects.append(f"{path}: no trunk coordinates reported")
    out: dict[str, tuple[float, float]] = {}
    for name, span in trunk.items():
        if name not in HUMAN_RANGES_DEG:
            defects.append(f"{path}.{name}: no HUMAN_RANGES_DEG entry (unranged)")
            continue
        pair = list(span) if isinstance(span, list | tuple) else []
        lo, hi = (_number(v) for v in pair) if len(pair) == 2 else (None, None)
        if lo is None or hi is None or lo > hi:
            defects.append(f"{path}.{name}: must be a finite [min, max] pair")
            continue
        out[name] = (lo, hi)
    return out


def _cross_check(
    provs: tuple[Mapping[str, Any], Mapping[str, Any]],
    helds: tuple[Mapping[str, Any], Mapping[str, Any]],
    defects: list[str],
) -> None:
    """Baseline and candidate must share capture and mask, not the bundle."""
    (b_prov, c_prov), (b_held, c_held) = provs, helds
    if b_held.get("mask_sha256") != c_held.get("mask_sha256"):
        defects.append("held_out.mask_sha256: baseline and candidate masks differ")
    if b_prov.get("capture_sha256") != c_prov.get("capture_sha256"):
        defects.append("provenance.capture_sha256: baseline and candidate differ")
    if b_prov.get("bundle_sha256") == c_prov.get("bundle_sha256"):
        defects.append("provenance.bundle_sha256: candidate reuses baseline bundle")


def _held_out(
    receipt: Mapping[str, Any], role: str, defects: list[str]
) -> tuple[Mapping[str, Any], float | None]:
    """The held-out section and its finite positive marker RMS (or None)."""
    held = _section(receipt, role, "held_out", defects)
    path = f"{role}.held_out"
    if not _SHA256.fullmatch(str(held.get("mask_sha256", ""))):
        defects.append(f"{path}.mask_sha256: missing or not a sha256")
    rms = _number(held.get("marker_rms_mm"))
    if rms is None or rms <= 0.0:
        defects.append(f"{path}.marker_rms_mm: rms missing or not finite positive")
        return held, None
    return held, rms


def _require_mapping(value: Any, role: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{role} receipt must be a mapping, got {type(value)!r}")
    return value


def compare_retention_receipts(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any]
) -> D4Verdict:
    """Compare a candidate refit receipt with its baseline under HRG-D4.

    Preconditions: both receipts are mappings (``TypeError`` otherwise).
    The baseline needs ``schema``, ``evidence_kind``, ``provenance`` and
    ``held_out``; the candidate additionally needs ``pinning`` and
    ``trunk_angle_range_deg``. Inputs are never mutated.

    Postconditions: any missing or inconsistent field yields ``INCOMPLETE``
    with no gates; otherwise ``PASSED`` iff every gate passed, else
    ``REJECTED``. Thresholds and ``HUMAN_RANGES_DEG`` are fixed, not
    parameters, so no caller can loosen a gate.
    """
    base = _require_mapping(baseline, "baseline")
    cand = _require_mapping(candidate, "candidate")
    defects: list[str] = []
    synthetic = _check_header(base, "baseline", defects)
    synthetic = _check_header(cand, "candidate", defects) or synthetic
    provs = (
        _check_provenance(base, "baseline", defects),
        _check_provenance(cand, "candidate", defects),
    )
    b_held, b_rms = _held_out(base, "baseline", defects)
    c_held, c_rms = _held_out(cand, "candidate", defects)
    pinned = _pinned_fraction(cand, defects)
    trunk = _trunk_ranges(cand, defects)
    _cross_check(provs, (b_held, c_held), defects)
    if defects or b_rms is None or c_rms is None or pinned is None:
        return D4Verdict("INCOMPLETE", (), tuple(defects), synthetic)
    limit, cap = b_rms + RMS_RETENTION_MARGIN_MM, MAX_PINNED_FRACTION
    gates = [
        D4Gate("held_out_marker_rms_retention", c_rms <= limit, limit, c_rms, "mm"),
        D4Gate("pinned_frame_fraction", pinned <= cap, cap, pinned, "fraction"),
    ]
    for name, (lo, hi) in sorted(trunk.items()):
        bound = (float(HUMAN_RANGES_DEG[name][0]), float(HUMAN_RANGES_DEG[name][1]))
        inside = bound[0] <= lo and hi <= bound[1]
        gates.append(D4Gate(f"trunk_angle:{name}", inside, bound, (lo, hi), "deg"))
    status = "PASSED" if all(g.passed for g in gates) else "REJECTED"
    return D4Verdict(status, tuple(gates), (), synthetic)
