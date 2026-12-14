"""Fail-closed contracts for the MultiSenseGolf PNS 21-joint dataset.

Clean-room provenance: MultiSenseGolf, Oh et al., Scientific Data 2026 --
paper DOI 10.1038/s41597-026-08648-4, Harvard Dataverse DOI 10.7910/DVN/LCCLLW,
license CC0-1.0. Bools, NaN and +/-infinity are rejected before float coercion;
raw CSV header names and quaternion component order are caller supplied and
never inferred.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np

from src.shared.python.contracts import require

SCHEMA_VERSION: Final = "multisense_pns_v1"
DATASET_DOI: Final = "10.7910/DVN/LCCLLW"
PAPER_DOI: Final = "10.1038/s41597-026-08648-4"
LICENSE_SPDX: Final = "CC0-1.0"
PNS_JOINT_COUNT: Final = 21
# UNVERIFIED: the PNS hierarchy order is caller-mapped raw CSV metadata. Only
# the consumed joints are pinned (to the accepted fixtures), never guessed.
PNS_JOINT_NAMES: Final[tuple[str, ...]] = (
    "Hips",
    "RightUpLeg",
    "RightLeg",
    "RightFoot",
    "LeftUpLeg",
    "LeftLeg",
    "Head",
    "RightShoulder",
    "RightArm",
    "RightForeArm",
    "RightHand",
    "LeftShoulder",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "LeftFoot",
    "LeftAnkle",
    "RightAnkle",
    "Spine",
    "Spine1",
    "Neck",
)
PNS_JOINT_INDEX: Final[dict[str, int]] = {
    name: index for index, name in enumerate(PNS_JOINT_NAMES)
}
# UNVERIFIED: quaternion order is caller-declared; this maps it to [w, x, y, z].
QUAT_ORDER_TO_WXYZ: Final[dict[str, tuple[int, int, int, int]]] = {
    "wxyz": (0, 1, 2, 3),
    "xyzw": (3, 0, 1, 2),
}
LENGTH_UNIT_TO_METRES: Final[dict[str, float]] = {"m": 1.0, "cm": 0.01, "mm": 0.001}
PNS_NOMINAL_HZ: Final = 96.0
INSOLE_NOMINAL_HZ: Final = 10.0
HEAD_IMU_NOMINAL_HZ: Final = 200.0
RATE_TOLERANCE: Final = 0.05
MAX_GAP_PERIODS: Final = 3.0
MAX_QUAT_NORM_DRIFT: Final = 1e-3
ADC_BITS: Final = 12
ADC_MAX_COUNT: Final = 4095
_PARTICIPANT_RE: Final = re.compile(r"P(0[1-9]|1[0-9]|2[0-4])")
_SWING_ID_RE: Final = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_SKILL_GROUPS: Final = frozenset({"Beginner", "Intermediate", "Professional"})
_URL_SCHEMES: Final = ("file://", "http://", "https://", "s3://")


class MultiSenseContractError(ValueError):
    """Base class for fail-closed MultiSenseGolf contract violations."""


class MultiSenseSchemaError(MultiSenseContractError):
    """A schema, provenance, or explicit-mapping field is invalid."""


class NonFiniteTrajectoryValueError(MultiSenseContractError):
    """A trajectory scalar or array element is NaN or +/-infinity."""


class UnitScalePlausibilityError(MultiSenseContractError):
    """Joint reach is implausible for metres (unscaled cm/mm mislabeled as m)."""


class CoordinateFrameOrientationError(MultiSenseContractError):
    """The stance polarity is not upright z-up right-handed."""


class QuaternionManifoldError(MultiSenseContractError):
    """A root quaternion drifted off the unit-norm manifold."""


class NonMonotonicTimestampError(MultiSenseContractError):
    """A timestamp stream is not strictly increasing."""


class ClockSyncDriftError(MultiSenseContractError):
    """A rate, sample gap, or impact clock skew is out of tolerance."""


class InsoleBoundsError(MultiSenseContractError):
    """A CoP escaped its physical bounds."""


class UncalibratedModalityError(MultiSenseContractError):
    """A calibrated physical quantity was requested from an uncalibrated modality."""


def _require_real(name: str, value: Any) -> float:
    """Reject bool/non-finite scalars, then return the finite float value."""
    if isinstance(value, (bool, np.bool_)):
        raise MultiSenseSchemaError(f"{name} must be a real scalar, got bool")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise MultiSenseSchemaError(
            f"{name} must be real, got {type(value).__name__}"
        ) from exc
    if not math.isfinite(out):
        raise NonFiniteTrajectoryValueError(f"{name} must be finite, got {out!r}")
    return out


def _frozen(name: str, values: Any, shape: tuple[int, ...] | None = None) -> np.ndarray:
    """Copy to float64, reject bool/non-finite values, and freeze the buffer."""
    raw = np.asarray(values)
    if raw.dtype.kind == "b" or (
        raw.dtype.kind == "O" and any(isinstance(v, (bool, np.bool_)) for v in raw.flat)
    ):
        raise MultiSenseSchemaError(f"{name} must be numeric, got bool")
    arr = np.array(raw, dtype=np.float64, copy=True)
    if shape is not None and arr.shape != shape:
        raise MultiSenseSchemaError(f"{name} must have shape {shape}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise NonFiniteTrajectoryValueError(f"{name} contains NaN or infinity")
    arr.setflags(write=False)
    return arr


def _timestamps(name: str, values: Any, nominal_hz: float | None) -> np.ndarray:
    """Validate a strictly increasing timestamp series and its empirical rate."""
    arr = _frozen(name, values)
    if arr.ndim != 1 or arr.size < 2:
        raise MultiSenseSchemaError(f"{name} must be 1-D with >= 2 samples")
    deltas = np.diff(arr)
    if np.any(deltas <= 0.0):
        raise NonMonotonicTimestampError(f"{name} must be strictly increasing")
    if nominal_hz is not None:
        empirical = float(arr.size - 1) / float(arr[-1] - arr[0])
        if abs(empirical - nominal_hz) / nominal_hz > RATE_TOLERANCE:
            raise ClockSyncDriftError(
                f"{name} rate {empirical:.3f} Hz deviates >5% from {nominal_hz:g} Hz"
            )
        if float(deltas.max()) > MAX_GAP_PERIODS / nominal_hz:
            raise ClockSyncDriftError(
                f"{name} gap {float(deltas.max()):.4f} s > "
                f"{MAX_GAP_PERIODS:g}/{nominal_hz:g} s"
            )
    return arr


@dataclass(frozen=True)
class MultiSenseEventsV1:
    """Swing window event marks in seconds (SI): start < impact < end."""

    swing_start_s: float
    impact_s: float
    swing_end_s: float

    def __post_init__(self) -> None:
        """Validate ordering and non-negativity before any downstream use."""
        start = _require_real("swing_start_s", self.swing_start_s)
        impact = _require_real("impact_s", self.impact_s)
        end = _require_real("swing_end_s", self.swing_end_s)
        if start < 0.0 or not start < impact < end:
            raise MultiSenseSchemaError(
                f"events need 0 <= start < impact < end, got {start}, {impact}, {end}"
            )
        object.__setattr__(self, "swing_start_s", start)
        object.__setattr__(self, "impact_s", impact)
        object.__setattr__(self, "swing_end_s", end)


@dataclass(frozen=True, eq=False)
class PlantarInsoleMetaV1:
    """Uncalibrated 12-bit ADC plantar insole metadata at 10 Hz (ratios, not N)."""

    timestamps_s: np.ndarray
    lead_cop_uv: np.ndarray
    trail_cop_uv: np.ndarray
    calibration_state: str = "uncalibrated_adc_ratio"
    adc_bits: int = ADC_BITS
    adc_max_count: int = ADC_MAX_COUNT

    def __post_init__(self) -> None:
        """Validate the clock, CoP bounds, and the uncalibrated ADC tag."""
        t = _timestamps("insole.timestamps_s", self.timestamps_s, INSOLE_NOMINAL_HZ)
        lead = _frozen("insole.lead_cop_uv", self.lead_cop_uv, (t.size, 2))
        trail = _frozen("insole.trail_cop_uv", self.trail_cop_uv, (t.size, 2))
        if self.calibration_state != "uncalibrated_adc_ratio":
            raise MultiSenseSchemaError("insole must be tagged uncalibrated_adc_ratio")
        if (self.adc_bits, self.adc_max_count) != (ADC_BITS, ADC_MAX_COUNT):
            raise MultiSenseSchemaError(
                f"insole ADC must be {ADC_BITS}-bit/{ADC_MAX_COUNT}, "
                f"got {self.adc_bits}/{self.adc_max_count}"
            )
        for name, cop in (("lead", lead), ("trail", trail)):
            if np.any(cop < 0.0) or np.any(cop > 1.0):
                raise InsoleBoundsError(
                    f"insole.{name}_cop_uv outside [0, 1]: "
                    f"[{float(cop.min())}, {float(cop.max())}]"
                )
        object.__setattr__(self, "timestamps_s", t)
        object.__setattr__(self, "lead_cop_uv", lead)
        object.__setattr__(self, "trail_cop_uv", trail)

    def to_calibrated_vertical_grf_n(self) -> np.ndarray:
        """Always fail: ADC ratios need an external calibration to become Newtons."""
        raise UncalibratedModalityError(
            "MultiSenseGolf insoles are uncalibrated 12-bit ADC ratios; vertical "
            "GRF in Newtons requires an external calibration bridge"
        )


@dataclass(frozen=True, eq=False)
class HeadImuMetaV1:
    """Head-worn IMU channels at 200 Hz in SI units (m/s^2, rad/s)."""

    timestamps_s: np.ndarray
    accel_m_s2: np.ndarray
    gyro_rad_s: np.ndarray

    def __post_init__(self) -> None:
        """Validate the 200 Hz clock (catching cable dropouts) and shapes."""
        t = _timestamps("head_imu.timestamps_s", self.timestamps_s, HEAD_IMU_NOMINAL_HZ)
        accel = _frozen("head_imu.accel_m_s2", self.accel_m_s2, (t.size, 3))
        gyro = _frozen("head_imu.gyro_rad_s", self.gyro_rad_s, (t.size, 3))
        object.__setattr__(self, "timestamps_s", t)
        object.__setattr__(self, "accel_m_s2", accel)
        object.__setattr__(self, "gyro_rad_s", gyro)


@dataclass(frozen=True, eq=False)
class MultiSenseSequenceV1:
    """Validated native MultiSenseGolf PNS 21-joint swing sequence."""

    participant_id: str
    swing_id: str
    skill_group: str
    native_frame: str
    native_length_unit: str
    quat_order: str
    timestamps_s: np.ndarray
    joint_positions: np.ndarray
    root_quat: np.ndarray
    events: MultiSenseEventsV1
    insole: PlantarInsoleMetaV1 | None = None
    head_imu: HeadImuMetaV1 | None = None
    schema_version: str = SCHEMA_VERSION
    dataset_doi: str = DATASET_DOI
    paper_doi: str = PAPER_DOI
    license_spdx: str = LICENSE_SPDX

    def __post_init__(self) -> None:
        """Validate provenance, schema, kinematics, and quaternion norms."""
        provenance = (
            self.schema_version,
            self.dataset_doi,
            self.paper_doi,
            self.license_spdx,
        )
        if provenance != (SCHEMA_VERSION, DATASET_DOI, PAPER_DOI, LICENSE_SPDX):
            raise MultiSenseSchemaError(
                "schema version or clean-room provenance mismatch"
            )
        if _PARTICIPANT_RE.fullmatch(self.participant_id) is None:
            raise MultiSenseSchemaError(
                f"participant_id must match P01..P24, got {self.participant_id!r}"
            )
        if _SWING_ID_RE.fullmatch(self.swing_id) is None:
            raise MultiSenseSchemaError(
                f"swing_id must be an ASCII slug, got {self.swing_id!r}"
            )
        if self.skill_group not in _SKILL_GROUPS:
            raise MultiSenseSchemaError(f"unknown skill_group {self.skill_group!r}")
        if self.native_frame != "z_up_rh":
            raise MultiSenseSchemaError(
                f"native_frame must be 'z_up_rh', got {self.native_frame!r}"
            )
        if self.native_length_unit not in LENGTH_UNIT_TO_METRES:
            raise MultiSenseSchemaError(
                f"unknown native_length_unit {self.native_length_unit!r}"
            )
        if self.quat_order not in QUAT_ORDER_TO_WXYZ:
            raise MultiSenseSchemaError(
                "quat_order must be supplied explicitly ('wxyz' or 'xyzw')"
            )
        for name, value, cls in (
            ("events", self.events, MultiSenseEventsV1),
            ("insole", self.insole, PlantarInsoleMetaV1),
            ("head_imu", self.head_imu, HeadImuMetaV1),
        ):
            if value is not None and not isinstance(value, cls):
                raise MultiSenseSchemaError(f"{name} must be a {cls.__name__} or None")
        t = _timestamps("timestamps_s", self.timestamps_s, PNS_NOMINAL_HZ)
        pos = _frozen(
            "joint_positions", self.joint_positions, (t.size, PNS_JOINT_COUNT, 3)
        )
        quat = _frozen("root_quat", self.root_quat, (t.size, 4))
        drift = np.abs(np.linalg.norm(quat, axis=1) - 1.0)
        if np.any(drift > MAX_QUAT_NORM_DRIFT):
            raise QuaternionManifoldError(
                f"root_quat norm drift {float(drift.max()):.6f} > "
                f"{MAX_QUAT_NORM_DRIFT:g}"
            )
        object.__setattr__(self, "timestamps_s", t)
        object.__setattr__(self, "joint_positions", pos)
        object.__setattr__(self, "root_quat", quat)

    def root_quat_wxyz(self) -> np.ndarray:
        """Return root quaternions reordered to canonical [w, x, y, z]."""
        perm = QUAT_ORDER_TO_WXYZ[self.quat_order]
        return np.ascontiguousarray(self.root_quat[:, perm])


@dataclass(frozen=True, eq=False)
class ForcePlateSyncBridgeSpecV1:
    """Calibrated C3D / force-plate capture aligned to a canonical swing window."""

    c3d_sample_hz: float
    force_plate_sample_hz: float
    c3d_impact_time_s: float
    fp_timestamps_s: np.ndarray
    fp_vertical_force_n: np.ndarray
    fp_cop_xy_m: np.ndarray
    plate_bounds_xy_m: tuple[tuple[float, float], tuple[float, float]]
    fp_shear_force_n: np.ndarray | None = None
    fp_moment_nm: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Validate rates, sampling stability, wrench finiteness, and CoP bounds."""
        c3d_hz = _require_real("c3d_sample_hz", self.c3d_sample_hz)
        fp_hz = _require_real("force_plate_sample_hz", self.force_plate_sample_hz)
        impact = _require_real("c3d_impact_time_s", self.c3d_impact_time_s)
        if c3d_hz < PNS_NOMINAL_HZ or fp_hz < 500.0 or impact < 0.0:
            raise MultiSenseSchemaError(
                "need c3d >= 96 Hz, force plate >= 500 Hz, impact >= 0 s"
            )
        ratio = fp_hz / c3d_hz
        if abs(ratio - round(ratio)) > 1e-9 or round(ratio) < 1:
            raise ClockSyncDriftError(
                f"force-plate/C3D rate ratio must be an integer >= 1, got {ratio:g}"
            )
        t = _timestamps("fp_timestamps_s", self.fp_timestamps_s, fp_hz)
        fz = _frozen("fp_vertical_force_n", self.fp_vertical_force_n, (t.size,))
        cop = _frozen("fp_cop_xy_m", self.fp_cop_xy_m, (t.size, 2))
        (xmin, xmax), (ymin, ymax) = self.plate_bounds_xy_m
        xmin, xmax, ymin, ymax = (
            _require_real("plate bound", value) for value in (xmin, xmax, ymin, ymax)
        )
        if not (xmin < xmax and ymin < ymax):
            raise MultiSenseSchemaError("plate bounds must satisfy min < max per axis")
        if np.any(fz < -25.0):
            raise MultiSenseSchemaError(
                f"fp_vertical_force_n below the -25 N noise floor: {float(fz.min()):.3f}"
            )
        loaded = fz >= 50.0
        if np.any(loaded) and np.any(
            (cop[loaded, 0] <= xmin)
            | (cop[loaded, 0] >= xmax)
            | (cop[loaded, 1] <= ymin)
            | (cop[loaded, 1] >= ymax)
        ):
            raise InsoleBoundsError(
                "force-plate CoP left the plate bounds while loaded (Fz >= 50 N)"
            )
        shear = (
            None
            if self.fp_shear_force_n is None
            else _frozen("fp_shear_force_n", self.fp_shear_force_n, (t.size, 2))
        )
        moment = (
            None
            if self.fp_moment_nm is None
            else _frozen("fp_moment_nm", self.fp_moment_nm, (t.size, 3))
        )
        for name, value in (
            ("c3d_sample_hz", c3d_hz),
            ("force_plate_sample_hz", fp_hz),
            ("c3d_impact_time_s", impact),
            ("fp_timestamps_s", t),
            ("fp_vertical_force_n", fz),
            ("fp_cop_xy_m", cop),
            ("fp_shear_force_n", shear),
            ("fp_moment_nm", moment),
        ):
            object.__setattr__(self, name, value)


def validate_clean_room_mount_path(
    local_mount_root: str | Path, *, repo_root: str | Path
) -> Path:
    """Resolve an out-of-tree dataset mount, rejecting in-repo paths and URLs."""
    require(local_mount_root is not None, "local_mount_root is required")
    require(repo_root is not None, "repo_root is required")
    text = str(local_mount_root).strip()
    if "://" in text.lower() or text.lower().startswith(_URL_SCHEMES):
        raise MultiSenseSchemaError(
            f"local_mount_root must be a filesystem path, got {text!r}"
        )
    root = Path(repo_root).expanduser().resolve()
    candidate = Path(text).expanduser().resolve()
    if candidate.is_relative_to(root):
        raise MultiSenseSchemaError(
            f"local_mount_root must live outside {root}, got {candidate}"
        )
    return candidate
