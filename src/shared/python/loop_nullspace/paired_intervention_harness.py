"""Paired balance-preserving counterfactual intervention harness (#15808 WP-3)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.shared.python.optimization import canonical_baseline_admission as cba
from src.shared.python.optimization._finite_array import finite_real_array

InterventionScope = Literal["joint", "hand"]


def _times(times_s: ArrayLike, n: int | None = None) -> NDArray[np.float64]:
    """Validate strictly increasing 1D time vector."""
    t = finite_real_array(times_s, "times_s")
    if t.ndim != 1 or t.size < 2 or np.any(np.diff(t) <= 0.0) or (n and t.size != n):
        raise ValueError("times_s must be strictly increasing 1D of matching length")
    return t


def _arr_2d(val: ArrayLike, name: str, rows: int) -> NDArray[np.float64]:
    """Validate finite 2D float64 array with expected row count."""
    arr = finite_real_array(val, name).copy()
    if arr.ndim != 2 or arr.shape[0] != rows or arr.shape[1] < 1:
        raise ValueError(f"{name} must be 2D ({rows}, >=1), got {arr.shape}")
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True)
class CentroidalBalanceSettings:
    """Immutable centroidal-balance controller and gate settings shared across runs."""

    kp_balance: float
    kd_balance: float
    reference_point_m: tuple[float, float, float]
    torque_capacity_nm: float | tuple[float, ...] | ArrayLike
    replay_joint_rms_deg: float = 2.0
    centroidal_force_bw_fraction: float = 0.02
    centroidal_moment_bw_height_fraction: float = 0.02

    def __post_init__(self) -> None:
        """Validate gains, reference point, capacity, and balance tolerances."""
        for nm in ("kp_balance", "kd_balance"):
            val = getattr(self, nm)
            if not (math.isfinite(val) and val >= 0.0):
                raise ValueError(f"{nm} must be finite and >= 0")
        ref = finite_real_array(self.reference_point_m, "reference_point_m")
        if ref.shape != (3,):
            raise ValueError("reference_point_m must have shape (3,)")
        object.__setattr__(self, "reference_point_m", tuple(float(x) for x in ref))
        cap = finite_real_array(self.torque_capacity_nm, "torque_capacity_nm")
        if cap.ndim > 1 or np.any(cap <= 0.0):
            raise ValueError("torque_capacity_nm must be positive scalar or 1D")
        norm_cap: float | tuple[float, ...] = (
            float(cap) if cap.ndim == 0 else tuple(float(x) for x in cap)
        )
        object.__setattr__(self, "torque_capacity_nm", norm_cap)
        for nm in (
            "replay_joint_rms_deg",
            "centroidal_force_bw_fraction",
            "centroidal_moment_bw_height_fraction",
        ):
            val = getattr(self, nm)
            if not (math.isfinite(val) and val > 0.0):
                raise ValueError(f"{nm} must be finite and > 0")


@dataclass(frozen=True)
class PhaseScopedPerturbation:
    """Phase-scoped joint or hand torque perturbation with zero out-of-phase leakage."""

    name: str
    scope: InterventionScope
    start_s: float
    end_s: float
    delta_torque: NDArray[np.float64]
    times_s: NDArray[np.float64]
    target_indices: tuple[int, ...] = ()
    hand_label: Literal["left", "right"] | None = None

    def __post_init__(self) -> None:
        """Enforce scope, time window, and zero torque outside [start_s, end_s]."""
        if not self.name.strip():
            raise ValueError("perturbation name must be non-empty")
        if self.scope not in ("joint", "hand"):
            raise ValueError(f"unsupported perturbation scope: {self.scope!r}")
        t = _times(self.times_s).copy()
        t.setflags(write=False)
        object.__setattr__(self, "times_s", t)
        s, e = float(self.start_s), float(self.end_s)
        if not (math.isfinite(s) and math.isfinite(e) and t[0] <= s < e <= t[-1]):
            raise ValueError("perturbation [start_s, end_s] must lie within times_s")
        delta = _arr_2d(self.delta_torque, "delta_torque", t.size)
        outside = (t < s - 1e-12) | (t > e + 1e-12)
        if np.any(outside) and not np.allclose(delta[outside], 0.0, atol=1e-12):
            raise ValueError("delta_torque must be zero outside [start_s, end_s]")
        object.__setattr__(self, "delta_torque", delta)

    @property
    def in_phase_mask(self) -> NDArray[np.bool_]:
        """Boolean mask of frames inside [start_s, end_s]."""
        return (self.times_s >= self.start_s - 1e-12) & (
            self.times_s <= self.end_s + 1e-12
        )


@dataclass(frozen=True)
class InterventionRolloutData:
    """Rollout kinematics, separated torque channels, and centroidal balance norms."""

    times_s: NDArray[np.float64]
    q: NDArray[np.float64]
    v: NDArray[np.float64]
    channels: cba.TorqueChannelDecomposition
    centroidal_force_bw: NDArray[np.float64]
    centroidal_moment_bw_height: NDArray[np.float64]
    balance_settings: CentroidalBalanceSettings

    def __post_init__(self) -> None:
        """Validate shapes, finiteness, and balance-norm non-negativity."""
        t = _times(self.times_s).copy()
        t.setflags(write=False)
        object.__setattr__(self, "times_s", t)
        q_arr = _arr_2d(self.q, "q", t.size)
        v_arr = _arr_2d(self.v, "v", t.size)
        object.__setattr__(self, "q", q_arr)
        object.__setattr__(self, "v", v_arr)
        if not isinstance(self.channels, cba.TorqueChannelDecomposition):
            raise TypeError("channels must be a TorqueChannelDecomposition")
        if self.channels.realized.shape[0] != t.size:
            raise ValueError("channels time dimension must match times_s")
        for nm in ("centroidal_force_bw", "centroidal_moment_bw_height"):
            arr = finite_real_array(getattr(self, nm), nm).copy()
            if arr.shape != (t.size,) or np.any(arr < 0.0):
                raise ValueError(f"{nm} must be non-negative 1D ({t.size},)")
            arr.setflags(write=False)
            object.__setattr__(self, nm, arr)
        if not isinstance(self.balance_settings, CentroidalBalanceSettings):
            raise TypeError("balance_settings must be CentroidalBalanceSettings")


@dataclass(frozen=True)
class PairedInterventionReport:
    """Verification and attribution report for a paired counterfactual intervention."""

    perturbation_name: str
    scope: InterventionScope
    baseline_reproduced: bool
    attribution_valid: bool
    badge: cba.ReplayEvidenceBadge
    blockers: tuple[str, ...]
    admitted_interval: cba.AdmittedIntervalRecord
    zero_intervention_rms_deg: float
    joint_rms_delta_deg: float
    in_phase_intervention_rms_nm: float
    out_of_phase_intervention_max_nm: float
    balance_correction_rms_delta_nm: float
    saturation_max_abs_nm: float
    baseline_work_audit: dict[str, float]
    perturbed_work_audit: dict[str, float]


def _prefix_interval(
    times_s: NDArray[np.float64], valid_frames: NDArray[np.bool_]
) -> tuple[float, float]:
    """Return longest contiguous valid prefix [t[0], t[k]] with >= 2 frames."""
    bad = np.flatnonzero(~valid_frames)
    end_idx = int(bad[0]) - 1 if bad.size else int(times_s.size - 1)
    end_idx = max(end_idx, 1)
    return float(times_s[0]), float(times_s[end_idx])


def evaluate_paired_intervention(
    reference: InterventionRolloutData,
    zero_intervention: InterventionRolloutData,
    perturbed: InterventionRolloutData,
    perturbation: PhaseScopedPerturbation,
) -> PairedInterventionReport:
    """Verify zero-intervention baseline reproduction and paired intervention attribution."""
    t = reference.times_s
    for other in (zero_intervention, perturbed):
        if other.times_s.shape != t.shape or not np.allclose(
            other.times_s, t, atol=1e-12
        ):
            raise ValueError("all paired rollouts must share identical times_s")
        if other.q.shape != reference.q.shape or other.v.shape != reference.v.shape:
            raise ValueError("all paired rollouts must share q and v shapes")
        if other.balance_settings != reference.balance_settings:
            raise ValueError(
                "centroidal balance settings must be identical across paired runs"
            )
    if perturbation.times_s.shape != t.shape or not np.allclose(
        perturbation.times_s, t, atol=1e-12
    ):
        raise ValueError("perturbation times_s must match reference times_s")
    if not np.allclose(zero_intervention.channels.intervention, 0.0, atol=1e-12):
        raise ValueError("zero_intervention rollout must have zero intervention torque")
    if not np.allclose(
        perturbed.channels.intervention, perturbation.delta_torque, atol=1e-9
    ):
        raise ValueError(
            "perturbed intervention channel must match perturbation.delta_torque"
        )

    cfg = reference.balance_settings
    zero_rms_deg = float(
        np.sqrt(np.mean(np.rad2deg(zero_intervention.q - reference.q) ** 2))
    )
    zero_bal_ok = bool(
        np.all(
            zero_intervention.centroidal_force_bw <= cfg.centroidal_force_bw_fraction
        )
        and np.all(
            zero_intervention.centroidal_moment_bw_height
            <= cfg.centroidal_moment_bw_height_fraction
        )
    )
    baseline_ok = zero_rms_deg < cfg.replay_joint_rms_deg and zero_bal_ok

    pert_valid = (perturbed.centroidal_force_bw <= cfg.centroidal_force_bw_fraction) & (
        perturbed.centroidal_moment_bw_height
        <= cfg.centroidal_moment_bw_height_fraction
    )
    pert_bal_ok = bool(np.all(pert_valid))

    blockers: list[str] = []
    if not baseline_ok:
        blockers.append("zero_intervention_reproduction_failed")
    if not pert_bal_ok:
        blockers.append("perturbed_centroidal_balance_exceeded")

    cand_iv = _prefix_interval(t, pert_valid)
    admitted = cba.AdmittedIntervalRecord.build(
        t,
        candidate_interval=cand_iv,
        replay_passed=not blockers,
        downgrade_reasons=blockers,
    )
    mask = np.asarray(admitted.frame_valid_mask, dtype=bool)
    in_phase = perturbation.in_phase_mask
    out_phase = ~in_phase

    iv_ch = perturbed.channels.intervention
    in_rms = float(np.sqrt(np.mean(iv_ch[in_phase] ** 2)))
    out_max = float(np.max(np.abs(iv_ch[out_phase]))) if np.any(out_phase) else 0.0
    bal_delta = (
        perturbed.channels.balance_correction[mask]
        - zero_intervention.channels.balance_correction[mask]
    )
    bal_rms_delta = float(np.sqrt(np.mean(bal_delta**2)))
    sat_max = float(np.max(np.abs(perturbed.channels.saturation[mask])))
    q_delta_deg = float(
        np.sqrt(np.mean(np.rad2deg(perturbed.q[mask] - zero_intervention.q[mask]) ** 2))
    )

    n_v, n_j = perturbed.v.shape[1], perturbed.channels.realized.shape[1]
    qd_work = perturbed.v[:, :n_j] if n_v >= n_j else perturbed.v
    qd_base = zero_intervention.v[:, :n_j] if n_v >= n_j else zero_intervention.v
    base_work = zero_intervention.channels.mechanical_work_audit(t, qd_base, mask=mask)
    pert_work = perturbed.channels.mechanical_work_audit(t, qd_work, mask=mask)

    return PairedInterventionReport(
        perturbation_name=perturbation.name,
        scope=perturbation.scope,
        baseline_reproduced=baseline_ok,
        attribution_valid=not blockers,
        badge=admitted.badge,
        blockers=tuple(blockers),
        admitted_interval=admitted,
        zero_intervention_rms_deg=zero_rms_deg,
        joint_rms_delta_deg=q_delta_deg,
        in_phase_intervention_rms_nm=in_rms,
        out_of_phase_intervention_max_nm=out_max,
        balance_correction_rms_delta_nm=bal_rms_delta,
        saturation_max_abs_nm=sat_max,
        baseline_work_audit=base_work,
        perturbed_work_audit=pert_work,
    )
