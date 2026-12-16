"""Always-visible HUD provenance for a kinetic match (#15685, K4).

A kinetic-match render must say how its efforts were produced and what they
are not. The HUD therefore always carries the replay mode, the shaft source
and a grip null-space disclosure (ADR-0054): with both hands on the club the
left/right hand wrenches are one regularised choice inside the 6-DoF internal
hand-to-hand null space, while the net club wrench is invariant.

When the ZTCF (drift, ``tau = 0``) and ZVCF (control) force split is given,
:func:`verify_ztcf_zvcf_hud_closure` checks drift + control = total and that
the tip-to-tail arrows close under one swing-locked glyph scale. The arrows
themselves are drawn by :mod:`src.shared.python.force_overlay.tip_to_tail`.

Contracts are always on (not tied to ``DBC_LEVEL``): a HUD that misstates its
provenance must fail, so every violation raises
:class:`KineticHudContractError`. Units are SI (N, N m, m), frame z-up
right-handed; inputs are ``float64`` after bool, NaN and infinity rejection.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

__all__ = [
    "BILATERAL_NOTE",
    "REPLAY_MODES",
    "SHAFT_SOURCES",
    "SINGLE_ANCHOR_NOTE",
    "KineticForceSplit",
    "KineticHudContractError",
    "KineticHudProvenance",
    "ZtcfZvcfHudClosure",
    "build_kinetic_hud_provenance",
    "verify_ztcf_zvcf_hud_closure",
]

#: Replay modes a kinetic match writes (``kinetic_match.REPLAY_MODE`` and
#: ``TRACKED_REPLAY_MODE``); repeated here to keep this module engine-free.
REPLAY_MODES = ("inverse_dynamics", "feedback_tracked_dynamics")
#: Shaft-bend sources of ``kinetic_match.SHAFT_SOURCES``.
SHAFT_SOURCES = ("response", "reference")
BILATERAL_NOTE = (
    "Grip null space (ADR-0054): left/right hand wrenches are regularised "
    "modulo the 6-DoF internal hand-to-hand grip null space; the net club "
    "wrench is invariant."
)
SINGLE_ANCHOR_NOTE = "Single-hand anchor: 6-DoF internal grip null-space inactive."
MAX_GLYPH_M = 3.0
_CLOSURE_RTOL = 1e-9
_TINY_N = 1e-12


class KineticHudContractError(ValueError):
    """A kinetic-match HUD input or result breaks its contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise KineticHudContractError(message)


def _finite(value: Any, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    """``value`` as finite float64, rejecting bools before coercion."""
    _require(not isinstance(value, (bool, np.bool_)), f"{name} must not be a bool")
    raw = np.asarray(value)
    _require(raw.dtype != np.bool_, f"{name} must not hold bools")
    _require(raw.dtype.kind in "iuf", f"{name} must be numeric")
    arr = raw.astype(np.float64)
    _require(bool(np.all(np.isfinite(arr))), f"{name} must be finite")
    if shape is not None:
        _require(arr.shape in {shape, (6,)}, f"{name} must have shape {shape} or (6,)")
    return arr


def _non_negative(value: Any, name: str) -> float:
    scalar = float(_finite(value, name, ()))
    _require(scalar >= 0.0, f"{name} must be >= 0")
    return scalar


@dataclass(frozen=True)
class ZtcfZvcfHudClosure:
    """How exactly drift + control reproduces the total, in N and in m."""

    algebraic_residual_inf: float
    tip_to_tail_closure_m: float
    effective_scale_m_per_n: float
    effective_max_glyph_m: float


@dataclass(frozen=True)
class KineticHudProvenance:
    """The always-visible kinetic-match HUD block."""

    replay_mode: str
    shaft_source: str
    bilateral_grip: bool
    regularisation_grip: float
    null_space_note: str
    lines: tuple[str, ...]
    closure: ZtcfZvcfHudClosure | None = None
    always_visible: bool = True

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready view; ``lines`` as a list."""
        data = asdict(self)
        data["lines"] = list(self.lines)
        return data


def verify_ztcf_zvcf_hud_closure(
    ztcf_wrench_si: Any,
    zvcf_wrench_si: Any,
    total_wrench_si: Any,
    scale_m_per_n: Any,
    max_glyph_m: float = MAX_GLYPH_M,
) -> ZtcfZvcfHudClosure:
    """Check drift + control = total and the tip-to-tail arrows close.

    Accepts 3-D forces or 6-D ``[force; torque]`` wrenches (same shape for
    all three). The glyph scale is the requested scale capped so the longest
    force arrow is at most ``max_glyph_m``.
    """
    ztcf = _finite(ztcf_wrench_si, "ztcf", (3,))
    zvcf = _finite(zvcf_wrench_si, "zvcf", (3,))
    total = _finite(total_wrench_si, "total", (3,))
    _require(ztcf.shape == zvcf.shape == total.shape, "split shapes must match")
    scale = float(_finite(scale_m_per_n, "scale_m_per_n", ()))
    _require(scale > 0.0, "scale_m_per_n must be > 0")
    _require(max_glyph_m > 0.0, "max_glyph_m must be > 0")
    residual = float(np.max(np.abs(ztcf + zvcf - total)))
    tolerance = _CLOSURE_RTOL * max(1.0, float(np.max(np.abs(total))))
    _require(residual <= tolerance, f"drift + control != total ({residual:.3g})")
    longest = max(float(np.linalg.norm(w[:3])) for w in (ztcf, zvcf, total))
    effective = min(scale, max_glyph_m / max(longest, _TINY_N))
    tail = effective * ztcf[:3] + effective * zvcf[:3]
    closure_m = float(np.linalg.norm(tail - effective * total[:3]))
    result = ZtcfZvcfHudClosure(
        algebraic_residual_inf=residual,
        tip_to_tail_closure_m=closure_m,
        effective_scale_m_per_n=effective,
        effective_max_glyph_m=effective * longest,
    )
    _require(closure_m <= _CLOSURE_RTOL, "tip-to-tail arrows do not close")
    _require(result.effective_max_glyph_m <= max_glyph_m + 1e-12, "glyph too long")
    return result


@dataclass(frozen=True)
class KineticForceSplit:
    """ZTCF (drift) and ZVCF (control) force split with its total, SI (N).

    Give all three forces or none; ``scale_m_per_n`` is the requested glyph
    scale, capped by :func:`verify_ztcf_zvcf_hud_closure`.
    """

    ztcf_force_n: Any = None
    zvcf_force_n: Any = None
    total_force_n: Any = None
    scale_m_per_n: float = 0.002


def _split_closure(split: KineticForceSplit | None) -> ZtcfZvcfHudClosure | None:
    if split is None:
        return None
    parts = (split.ztcf_force_n, split.zvcf_force_n, split.total_force_n)
    if all(p is None for p in parts):
        return None
    _require(all(p is not None for p in parts), "give all of ZTCF, ZVCF, total")
    return verify_ztcf_zvcf_hud_closure(*parts, split.scale_m_per_n)


def _peak_line(label: str, value: Any, unit: str) -> tuple[str, ...]:
    if value is None:
        return ()
    return (f"{label}: {_non_negative(value, label):.1f} {unit}",)


def build_kinetic_hud_provenance(
    *,
    replay_mode: str,
    shaft_source: str,
    bilateral_grip: bool,
    regularisation_grip: Any,
    peak_root_residual_n: Any = None,
    peak_grip_force_n: Any = None,
    force_split: KineticForceSplit | None = None,
) -> KineticHudProvenance:
    """The HUD block for one kinetic match; ``force_split`` is optional."""
    _require(replay_mode in REPLAY_MODES, f"replay_mode must be one of {REPLAY_MODES}")
    _require(
        shaft_source in SHAFT_SOURCES, f"shaft_source must be one of {SHAFT_SOURCES}"
    )
    _require(isinstance(bilateral_grip, bool), "bilateral_grip must be a bool")
    reg = _non_negative(regularisation_grip, "regularisation_grip")
    closure = _split_closure(force_split)
    note = BILATERAL_NOTE if bilateral_grip else SINGLE_ANCHOR_NOTE
    lines = (
        f"Replay Mode: {replay_mode}",
        f"Shaft Source: {shaft_source}",
        *_peak_line("Peak Grip Force", peak_grip_force_n, "N"),
        *_peak_line("Peak Root Residual", peak_root_residual_n, "N"),
        note,
    )
    hud = KineticHudProvenance(
        replay_mode=replay_mode,
        shaft_source=shaft_source,
        bilateral_grip=bilateral_grip,
        regularisation_grip=reg,
        null_space_note=note,
        lines=lines,
        closure=closure,
    )
    _require(hud.always_visible and note in hud.lines, "HUD must disclose null space")
    return hud
