"""Canonical momentum/energy ledger (#15688): SI float64, z_up_rh, fail-closed."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from src.shared.python.core.physics_constants import GRAVITY_M_S2

GRAVITY_Z_UP_RH: NDArray[np.float64] = np.array(
    [0.0, 0.0, -float(GRAVITY_M_S2)], dtype=np.float64
)
FRAME_PROVENANCE = "native_step_only"
FloatArr = NDArray[np.float64]


class LedgerUnitTag(StrEnum):
    ENERGY = "J"
    ANGULAR_MOMENTUM = "N*m*s"
    POWER = "W"
    LINEAR_MOMENTUM = "kg*m/s"


CANONICAL_UNITS: Mapping[str, str] = MappingProxyType(
    {
        "energy": LedgerUnitTag.ENERGY.value,
        "angular_momentum": LedgerUnitTag.ANGULAR_MOMENTUM.value,
        "power": LedgerUnitTag.POWER.value,
        "linear_momentum": LedgerUnitTag.LINEAR_MOMENTUM.value,
    }
)


class LedgerContractError(ValueError):
    """Ledger input violates the DbC contract."""


class LedgerNonFiniteError(LedgerContractError):
    pass


class LedgerUnitError(LedgerContractError):
    pass


class LedgerFabricatedFrameError(LedgerContractError):
    pass


class LedgerConservationError(LedgerContractError):
    pass


def _scalar(name: str, value: object) -> float:
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise LedgerContractError(f"{name} must be a real scalar, not bool/other")
    out = float(value)
    if not math.isfinite(out):
        raise LedgerNonFiniteError(f"{name} must be finite")
    return out


def _vec3(name: str, value: object) -> FloatArr:
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise LedgerContractError(f"{name} must be a length-3 numeric vector") from exc
    if raw.dtype == bool or raw.dtype == object or raw.shape != (3,):
        raise LedgerContractError(f"{name} must have shape (3,), numeric")
    out = np.array(raw, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(out)):
        raise LedgerNonFiniteError(f"{name} must be finite")
    return out


def _check_units(units: Mapping[str, str] | None) -> dict[str, str]:
    if units is None:
        return dict(CANONICAL_UNITS)
    if dict(units) != dict(CANONICAL_UNITS):
        raise LedgerUnitError(f"units must be exactly {dict(CANONICAL_UNITS)}")
    return dict(units)


def _atol(name: str, value: float | None, scale: float) -> float:
    if value is None:
        return max(1e-9, 1e-4 * scale)
    out = _scalar(name, value)
    if out < 0.0:
        raise LedgerContractError(f"{name} must be non-negative")
    return out


@dataclass(frozen=True)
class MomentumEnergyFrame:
    """One native-step ledger sample (SI, float64)."""

    time_s: float
    source_step_index: int
    is_interpolated: bool
    t_trans_j: float
    t_rot_j: float
    v_pot_j: float
    p_lin_kg_m_s: FloatArr
    l_com_n_m_s: FloatArr
    w_joint_j: float
    w_ext_j: float
    w_diss_j: float
    tau_ext_com_n_m: FloatArr
    f_ext_n: FloatArr
    total_mass_kg: float

    def __post_init__(self) -> None:
        if isinstance(self.source_step_index, bool | np.bool_) or not isinstance(
            self.source_step_index, int | np.integer
        ):
            raise LedgerContractError("source_step_index must be an integer")
        if type(self.is_interpolated) is not bool:
            raise LedgerContractError("is_interpolated must be a bool")
        for name in (
            "time_s",
            "t_trans_j",
            "t_rot_j",
            "v_pot_j",
            "w_joint_j",
            "w_ext_j",
            "w_diss_j",
            "total_mass_kg",
        ):
            object.__setattr__(self, name, _scalar(name, getattr(self, name)))
        if self.total_mass_kg <= 0.0:
            raise LedgerContractError("total_mass_kg must be positive")
        for name in ("p_lin_kg_m_s", "l_com_n_m_s", "tau_ext_com_n_m", "f_ext_n"):
            object.__setattr__(self, name, _vec3(name, getattr(self, name)))


@dataclass(frozen=True)
class MomentumEnergyLedger:
    """Validated ledger series with conservation residuals."""

    time_s: FloatArr
    source_step_index: NDArray[np.int64]
    t_trans_j: FloatArr
    t_rot_j: FloatArr
    v_pot_j: FloatArr
    p_lin_kg_m_s: FloatArr
    l_com_n_m_s: FloatArr
    w_joint_j: FloatArr
    w_ext_j: FloatArr
    w_diss_j: FloatArr
    total_mass_kg: FloatArr
    energy_residual_j: FloatArr
    angular_momentum_residual_n_m_s: FloatArr
    linear_momentum_residual_kg_m_s: FloatArr
    units: Mapping[str, str] = field(default_factory=lambda: dict(CANONICAL_UNITS))
    energy_atol_j: float = 1e-9
    ang_mom_atol_n_m_s: float = 1e-9
    frame_provenance: str = FRAME_PROVENANCE

    _ARRAY_FIELDS = (
        "time_s",
        "t_trans_j",
        "t_rot_j",
        "v_pot_j",
        "p_lin_kg_m_s",
        "l_com_n_m_s",
        "w_joint_j",
        "w_ext_j",
        "w_diss_j",
        "total_mass_kg",
        "energy_residual_j",
        "angular_momentum_residual_n_m_s",
        "linear_momentum_residual_kg_m_s",
    )

    def to_dict(self) -> dict[str, object]:
        """Strict-JSON-serializable dict (finite float64 only)."""
        if self.frame_provenance != FRAME_PROVENANCE:
            raise LedgerFabricatedFrameError("provenance must be native_step_only")
        out: dict[str, object] = {
            "frame_provenance": self.frame_provenance,
            "units": dict(self.units),
            "energy_atol_j": float(self.energy_atol_j),
            "ang_mom_atol_n_m_s": float(self.ang_mom_atol_n_m_s),
            "source_step_index": [int(x) for x in self.source_step_index],
        }
        for name in self._ARRAY_FIELDS:
            out[name] = np.asarray(getattr(self, name), dtype=np.float64).tolist()
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> MomentumEnergyLedger:
        """Rebuild from ``to_dict`` output, re-validating units/provenance."""
        if data.get("frame_provenance") != FRAME_PROVENANCE:
            raise LedgerFabricatedFrameError("provenance must be native_step_only")
        arrays = {n: np.array(data[n], dtype=np.float64) for n in cls._ARRAY_FIELDS}
        return cls(
            source_step_index=np.array(data["source_step_index"], dtype=np.int64),
            units=_check_units(data.get("units")),  # type: ignore[arg-type]
            energy_atol_j=float(data["energy_atol_j"]),  # type: ignore[arg-type]
            ang_mom_atol_n_m_s=float(data["ang_mom_atol_n_m_s"]),  # type: ignore[arg-type]
            **arrays,  # type: ignore[arg-type]
        )


def _cumtrapz(y: FloatArr, t: FloatArr) -> FloatArr:
    dt = np.diff(t)
    inc = 0.5 * (y[1:] + y[:-1]) * (dt if y.ndim == 1 else dt[:, None])
    out = np.zeros_like(y)
    if len(inc):
        out[1:] = np.cumsum(inc, axis=0)
    return out


def build_momentum_energy_ledger(
    frames: Sequence[MomentumEnergyFrame],
    units: Mapping[str, str] | None = None,
    energy_atol_j: float | None = None,
    ang_mom_atol_n_m_s: float | None = None,
) -> MomentumEnergyLedger:
    """Validate native-step frames; enforce energy/angular residuals.

    The linear-momentum residual is computed and exposed but not enforced
    here: discontinuous force steps are not trapezoidal-exact. Work terms
    are cumulative and anchored at frame 0.
    """
    checked = _check_units(units)
    if not frames:
        raise LedgerContractError("at least one frame is required")
    if any(fr.is_interpolated for fr in frames):
        raise LedgerFabricatedFrameError("interpolated frames are not native steps")
    t = np.array([f.time_s for f in frames], dtype=np.float64)
    steps = np.array([int(f.source_step_index) for f in frames], dtype=np.int64)
    if len(frames) > 1 and (np.any(np.diff(steps) <= 0) or np.any(np.diff(t) <= 0.0)):
        raise LedgerFabricatedFrameError("step and time must strictly increase")
    col = lambda name: np.array([getattr(f, name) for f in frames], dtype=np.float64)  # noqa: E731
    t_trans, t_rot, v_pot = col("t_trans_j"), col("t_rot_j"), col("v_pot_j")
    w_ext, w_diss = col("w_ext_j"), col("w_diss_j")
    if np.any(t_trans < 0.0) or np.any(t_rot < 0.0):
        raise LedgerConservationError("kinetic energies must be non-negative")
    if len(w_diss) > 1 and np.any(np.diff(w_diss) < -1e-15):
        raise LedgerConservationError("dissipated work must be non-decreasing")
    p_lin, l_com = col("p_lin_kg_m_s"), col("l_com_n_m_s")
    tau, f_ext, mass = col("tau_ext_com_n_m"), col("f_ext_n"), col("total_mass_kg")
    e_res = (
        (t_trans + t_rot + v_pot)
        - (t_trans[0] + t_rot[0] + v_pot[0])
        - (w_ext - w_ext[0])
        + (w_diss - w_diss[0])
    )
    tau_int = _cumtrapz(tau, t)
    ang_res = (l_com - l_com[0]) - tau_int
    net_f = f_ext + mass[:, None] * GRAVITY_Z_UP_RH[None, :]
    f_int = _cumtrapz(net_f, t)
    lin_res = (p_lin - p_lin[0]) - f_int
    e_atol = _atol(
        "energy_atol_j",
        energy_atol_j,
        float(np.max(np.abs(t_trans + t_rot + v_pot) + np.abs(w_ext) + np.abs(w_diss))),
    )
    if float(np.max(np.abs(e_res))) > e_atol:
        raise LedgerConservationError(f"work-energy residual exceeds {e_atol} J")
    l_atol = _atol(
        "ang_mom_atol_n_m_s",
        ang_mom_atol_n_m_s,
        float(np.max(np.abs(l_com)) + np.max(np.abs(tau_int))),
    )
    if float(np.max(np.abs(ang_res))) > l_atol:
        raise LedgerConservationError(
            f"angular-momentum residual exceeds {l_atol} N*m*s"
        )
    arrays = {
        "time_s": t,
        "t_trans_j": t_trans,
        "t_rot_j": t_rot,
        "v_pot_j": v_pot,
        "p_lin_kg_m_s": p_lin,
        "l_com_n_m_s": l_com,
        "w_joint_j": col("w_joint_j"),
        "w_ext_j": w_ext,
        "w_diss_j": w_diss,
        "total_mass_kg": mass,
        "energy_residual_j": e_res,
        "angular_momentum_residual_n_m_s": ang_res,
        "linear_momentum_residual_kg_m_s": lin_res,
    }
    return MomentumEnergyLedger(
        source_step_index=steps,
        units=checked,
        energy_atol_j=e_atol,
        ang_mom_atol_n_m_s=l_atol,
        **arrays,  # type: ignore[arg-type]
    )


def verify_ledger_invariants(ledger: MomentumEnergyLedger) -> None:
    """Re-check stored residuals against ledger tolerances."""
    _check_units(ledger.units)
    if ledger.frame_provenance != FRAME_PROVENANCE:
        raise LedgerFabricatedFrameError("provenance must be native_step_only")
    if np.any(ledger.t_trans_j < 0.0) or np.any(ledger.t_rot_j < 0.0):
        raise LedgerConservationError("kinetic energies must be non-negative")
    if len(ledger.w_diss_j) > 1 and np.any(np.diff(ledger.w_diss_j) < -1e-15):
        raise LedgerConservationError("dissipated work must be non-decreasing")
    checks = [
        (ledger.energy_residual_j, ledger.energy_atol_j, "work-energy"),
        (
            ledger.angular_momentum_residual_n_m_s,
            ledger.ang_mom_atol_n_m_s,
            "angular-momentum",
        ),
    ]
    for res, tol, label in checks:
        if float(np.max(np.abs(res))) > tol:
            raise LedgerConservationError(f"{label} residual exceeds tolerance")
