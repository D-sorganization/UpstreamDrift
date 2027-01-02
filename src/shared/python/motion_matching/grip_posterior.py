"""Per-golfer 6-DOF lead-parented grip posterior shared across matching routes (#18296).

Parameterizes the constant transform from the lead hand frame to the club grip
frame as ``theta = (rx, ry, rz, tx, ty, tz)``: SO(3) rotation vector in radians
plus translation in metres expressed in the lead hand frame.

All three matching routes (``markerless``, ``ik_matching``,
``forward_dynamics``) share the same :class:`GripPosterior` through
:func:`posterior_for_route`. Key invariants (epic #18300, #18293, #18304):

- Tight translation priors keep the hand anchored to the grip.
- No injected wrist bow term and no forced face squaring: an optional face
  prior must be weak (``>= 5 deg`` std) and is explicitly labelled.
- At address, compare hand @ transform with the observed world grip using
  Euclidean distance and the relative SO(3) angle. Require the fitted pose
  within 15 mm and 10 degrees by default. Independently require the prior
  mean within the same distance and a fixed gross-frame rotation limit
  (35 degrees by default, independent of ``prior.std_rotvec_rad``). Widening
  the prior can never widen or disable the gross-frame screen.
- Without an independent ``reference_transform``, constant sign flips or
  frame offsets inside the gross-frame envelope cannot be distinguished from
  real grip geometry. ``fit_grip_posterior`` therefore reports
  ``verification_status = "unverified_no_reference"`` and
  ``reference_verified = False`` unless an independent reference transform is
  supplied and passes its tolerances (10 deg, 5 mm by default).
- An optional weak face prior constrains the club-shaft twist angle about
  club Y extracted via exact swing-twist decomposition
  (:func:`shaft_twist_angle_rad`), not ``rotvec[1]``.
- Held-out acceptance requires valid calibration, passing addresses, and
  neither pooled frame RMS (degrees, mm) exceeding the prior-mean baseline
  by more than ``0.25 * pooled_sigma`` (per-axis RMS observation noise).
  Evidence (200 synthetic seeds, 3 calibration + 2 held-out swings, 16 frames,
  noise 0.005 rad and 1 mm, truth == prior mean): the unmargined check failed
  187/200 seeds; max excess over baseline was 0.0359 deg (0.125 * sigma) and
  0.0991 mm (0.099 * sigma) for both identity and non-zero grips. A 0.25x
  factor provides ~2x headroom while rejecting real single-metric regressions.
- Forearm roll keeps the existing model axes and is explicitly labelled
  ``"forearm_roll"`` (per #18304).
- Only marked residuals contribute to the finite-difference information
  diagonal used for measurement labels. All wrist range contributors must
  be marked. Reproduce synthetic checks with
  ``python3 -m pytest tests/unit/motion_matching/test_grip_posterior.py``.
- :func:`select_trail_pivot` keeps a bounded trail-hand shaft pivot only when
  independent marked swings improve (#18292). The pivot is inferred.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from src.shared.python.motion_matching.grip_fit import wrist_angles

Array = NDArray[np.float64]

MATCHING_ROUTES: Final[tuple[str, ...]] = (
    "markerless",
    "ik_matching",
    "forward_dynamics",
)
DOF_NAMES: Final[tuple[str, ...]] = ("rx", "ry", "rz", "tx", "ty", "tz")
OBSERVABILITY_LABELS: Final[tuple[str, ...]] = (
    "measured",
    "prior-dominated",
    "limit-determined",
)
VERIFICATION_STATUSES: Final[tuple[str, ...]] = (
    "reference_verified",
    "reference_failed",
    "unverified_no_reference",
)

#: Minimum std for an optional face-angle prior (no forced face squaring).
MIN_WEAK_FACE_PRIOR_STD_RAD: Final[float] = math.radians(5.0)
#: Default tight translation prior std (metres, 5 mm).
DEFAULT_TRANSLATION_PRIOR_STD_M: Final[float] = 0.005
#: Default rotation prior std (radians, 20 deg).
DEFAULT_ROTATION_PRIOR_STD_RAD: Final[float] = math.radians(20.0)
#: Default per-swing address check tolerances.
DEFAULT_ADDRESS_TRANS_TOL_M: Final[float] = 0.015
DEFAULT_ADDRESS_ROT_TOL_DEG: Final[float] = 10.0
#: Fixed gross-frame rotation screen limit (deg), independent of prior width.
DEFAULT_GROSS_FRAME_ROT_LIMIT_DEG: Final[float] = 35.0
#: Default tolerances when comparing fitted transform to an independent reference.
DEFAULT_REFERENCE_ROT_TOL_DEG: Final[float] = 10.0
DEFAULT_REFERENCE_TRANS_TOL_M: Final[float] = 0.005
#: Noise-tied held-out RMS degradation margin factor (multiplies pooled sigma).
DEFAULT_HELD_OUT_NOISE_MARGIN_FACTOR: Final[float] = 0.25
#: 95% normal quantile for Laplace credible intervals.
_Z_95: Final[float] = 1.959963984540054


def _as_finite_array(value: object, name: str, shape: tuple[int, ...]) -> Array:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _require_positive_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive finite float, got {value!r}")
    return float(value)


def _require_non_negative_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a non-negative finite float, got {value!r}")
    return float(value)


def _wrap_angle_rad(angle_rad: float) -> float:
    """Wrap an angle in radians into ``(-pi, pi]``."""
    wrapped = (angle_rad + math.pi) % (2.0 * math.pi) - math.pi
    if wrapped == -math.pi:
        return math.pi
    return float(wrapped)


def shaft_twist_angle_rad(rotvec: Array | Sequence[float]) -> float:
    """Extract roll/twist angle (rad) about the club shaft (local +Y) axis.

    Uses the exact swing-twist quaternion decomposition ``R = R_swing @ R_twist``
    where ``R_twist`` rotates about club ``Y`` (``[0, 1, 0]``). Unlike
    ``rotvec[1]``, this equals the shaft roll even under large pitch/tilt.
    """
    rv = _as_finite_array(rotvec, "rotvec", (3,))
    qx, qy, qz, qw = Rotation.from_rotvec(rv).as_quat()
    _ = (qx, qz)
    norm_twist = math.hypot(qy, qw)
    if norm_twist == 0.0:
        return 0.0
    return _wrap_angle_rad(2.0 * math.atan2(qy, qw))


def _require_se3_stack(poses: object, name: str) -> Array:
    arr = np.asarray(poses, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1:] != (4, 4) or arr.shape[0] == 0:
        raise ValueError(f"{name} must be a non-empty (N, 4, 4) SE(3) array")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    bottom = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if not np.allclose(arr[:, 3, :], bottom, atol=1e-6):
        raise ValueError(f"{name} must have homogeneous bottom row [0, 0, 0, 1]")
    rot = arr[:, :3, :3]
    gram = rot @ np.swapaxes(rot, -1, -2)
    if not np.allclose(gram, np.eye(3), atol=1e-4):
        raise ValueError(f"{name} rotations must be orthonormal")
    if not np.allclose(np.linalg.det(rot), 1.0, atol=1e-4):
        raise ValueError(f"{name} rotations must have determinant +1")
    return arr


def transform_matrix_from_params(params: Array | Sequence[float]) -> Array:
    """Build a 4x4 SE(3) hand-to-club transform from ``(rx, ry, rz, tx, ty, tz)``."""
    p = _as_finite_array(params, "params", (6,))
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = Rotation.from_rotvec(p[:3]).as_matrix()
    mat[:3, 3] = p[3:]
    return mat


def params_from_transform_matrix(transform: Array) -> Array:
    """Extract ``(rx, ry, rz, tx, ty, tz)`` from a 4x4 SE(3) matrix."""
    t = _require_se3_stack(
        np.asarray(transform, dtype=np.float64)[None, :, :], "transform"
    )[0]
    rotvec = Rotation.from_matrix(t[:3, :3]).as_rotvec()
    return np.concatenate([rotvec, t[:3, 3]]).astype(np.float64)


@dataclass(frozen=True)
class GripPosteriorPrior:
    """Gaussian prior over the 6-DOF lead-parented hand-to-club transform.

    Translation priors default to tight 5 mm std so the hand stays seated on
    the grip. No injected wrist bow is supported, and any optional face-angle
    prior must be weak (``std >= 5 deg``) so face squaring is never forced.
    """

    mean_rotvec_rad: Array = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    std_rotvec_rad: Array = field(
        default_factory=lambda: np.full(
            3, DEFAULT_ROTATION_PRIOR_STD_RAD, dtype=np.float64
        )
    )
    mean_translation_m: Array = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    std_translation_m: Array = field(
        default_factory=lambda: np.full(
            3, DEFAULT_TRANSLATION_PRIOR_STD_M, dtype=np.float64
        )
    )
    face_prior_mean_rad: float | None = None
    face_prior_std_rad: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "mean_rotvec_rad",
            _as_finite_array(self.mean_rotvec_rad, "mean_rotvec_rad", (3,)),
        )
        std_r = _as_finite_array(self.std_rotvec_rad, "std_rotvec_rad", (3,))
        if np.any(std_r <= 0.0):
            raise ValueError("std_rotvec_rad must be strictly positive")
        object.__setattr__(self, "std_rotvec_rad", std_r)
        object.__setattr__(
            self,
            "mean_translation_m",
            _as_finite_array(self.mean_translation_m, "mean_translation_m", (3,)),
        )
        std_t = _as_finite_array(self.std_translation_m, "std_translation_m", (3,))
        if np.any(std_t <= 0.0):
            raise ValueError("std_translation_m must be strictly positive")
        object.__setattr__(self, "std_translation_m", std_t)

        has_mean = self.face_prior_mean_rad is not None
        has_std = self.face_prior_std_rad is not None
        if has_mean != has_std:
            raise ValueError(
                "face_prior_mean_rad and face_prior_std_rad must both be set or both None"
            )
        if has_std:
            assert self.face_prior_mean_rad is not None
            assert self.face_prior_std_rad is not None
            if not math.isfinite(self.face_prior_mean_rad):
                raise ValueError("face_prior_mean_rad must be finite")
            std_face = _require_positive_finite(
                self.face_prior_std_rad, "face_prior_std_rad"
            )
            if std_face < MIN_WEAK_FACE_PRIOR_STD_RAD:
                raise ValueError(
                    "face_prior_std_rad must be weak (>= 5 deg); "
                    "forced face squaring is disallowed"
                )
            object.__setattr__(self, "face_prior_std_rad", std_face)

    @property
    def mean_params(self) -> Array:
        """6-vector prior mean ``(rx, ry, rz, tx, ty, tz)``."""
        return np.concatenate([self.mean_rotvec_rad, self.mean_translation_m])

    @property
    def std_params(self) -> Array:
        """6-vector prior std ``(rx, ry, rz, tx, ty, tz)``."""
        return np.concatenate([self.std_rotvec_rad, self.std_translation_m])


@dataclass(frozen=True)
class SwingGripObservation:
    """One swing's lead-hand and club world-pose trajectory for grip fitting."""

    swing_id: str
    route: str
    hand_poses_world: Array
    club_poses_world: Array
    address_frame: int
    sigma_rot_rad: float
    sigma_trans_m: float
    forearm_to_hand: Array | None = None
    wrist_base: Array | None = None
    marked_reference: bool = True
    provenance: str = "synthetic_marked_reference"

    def __post_init__(self) -> None:
        if not self.swing_id:
            raise ValueError("swing_id must be non-empty")
        if self.route not in MATCHING_ROUTES:
            raise ValueError(
                f"route must be one of {MATCHING_ROUTES}, got {self.route!r}"
            )
        hand = _require_se3_stack(self.hand_poses_world, "hand_poses_world")
        club = _require_se3_stack(self.club_poses_world, "club_poses_world")
        if hand.shape[0] != club.shape[0]:
            raise ValueError("hand_poses_world and club_poses_world must align")
        if (
            isinstance(self.address_frame, bool)
            or not isinstance(self.address_frame, (int, np.integer))
            or not (0 <= self.address_frame < hand.shape[0])
        ):
            raise ValueError(
                f"address_frame must be in [0, {hand.shape[0] - 1}], got {self.address_frame!r}"
            )
        object.__setattr__(self, "hand_poses_world", hand)
        object.__setattr__(self, "club_poses_world", club)
        object.__setattr__(self, "address_frame", int(self.address_frame))
        object.__setattr__(
            self,
            "sigma_rot_rad",
            _require_positive_finite(self.sigma_rot_rad, "sigma_rot_rad"),
        )
        object.__setattr__(
            self,
            "sigma_trans_m",
            _require_positive_finite(self.sigma_trans_m, "sigma_trans_m"),
        )


@dataclass(frozen=True)
class AddressCheckResult:
    """Residual check at one swing's address frame."""

    swing_id: str
    address_frame: int
    rot_residual_deg: float
    trans_residual_mm: float
    rot_tol_deg: float
    trans_tol_mm: float
    passed: bool
    nominal_rot_deg: float
    nominal_trans_mm: float
    nominal_rot_limit_deg: float


@dataclass(frozen=True)
class RouteGripView:
    """Route-tagged view of the shared per-golfer :class:`GripPosterior`."""

    route: str
    hand_to_club: Array
    params: Array
    covariance: Array
    channel_labels: dict[str, str]
    validation_source: str
    overall_passed: bool
    verification_status: str


@dataclass(frozen=True)
class HeldOutEvaluation:
    """Held-out swing agreement compared against the un-fitted prior baseline."""

    checks: tuple[AddressCheckResult, ...]
    rms_rot_deg: float
    rms_trans_mm: float
    baseline_rms_rot_deg: float
    baseline_rms_trans_mm: float
    all_passed: bool
    rot_margin_deg: float = 0.0
    trans_margin_mm: float = 0.0


@dataclass(frozen=True)
class GripPosterior:
    """Per-golfer 6-DOF lead-parented hand-to-club posterior."""

    params: Array
    hand_to_club: Array
    covariance: Array
    std_params: Array
    credible_interval_95: dict[str, tuple[float, float]]
    channel_labels: dict[str, str]
    address_checks: tuple[AddressCheckResult, ...]
    wrist_channel_summary: dict[str, dict[str, object]]
    prior: GripPosteriorPrior
    validation_source: str
    overall_passed: bool
    reference_verified: bool = False
    verification_status: str = "unverified_no_reference"


def _data_residuals(params: Array, swings: Sequence[SwingGripObservation]) -> Array:
    """Normalized pose residuals across all swings and frames."""
    t_hc = transform_matrix_from_params(params)
    r_hc = t_hc[:3, :3]
    p_hc = t_hc[:3, 3]
    parts: list[Array] = []
    for obs in swings:
        r_hand = obs.hand_poses_world[:, :3, :3]
        p_hand = obs.hand_poses_world[:, :3, 3]
        r_pred = r_hand @ r_hc
        p_pred = np.einsum("nij,j->ni", r_hand, p_hc) + p_hand

        r_obs = obs.club_poses_world[:, :3, :3]
        p_obs = obs.club_poses_world[:, :3, 3]
        r_err = np.swapaxes(r_obs, -1, -2) @ r_pred
        rotvec_err = Rotation.from_matrix(r_err).as_rotvec() / obs.sigma_rot_rad
        trans_err = (p_pred - p_obs) / obs.sigma_trans_m
        parts.append(rotvec_err.ravel())
        parts.append(trans_err.ravel())
    return np.concatenate(parts)


def _full_residuals(
    params: Array,
    swings: Sequence[SwingGripObservation],
    prior: GripPosteriorPrior,
) -> Array:
    """Data residuals concatenated with Gaussian prior and optional weak face prior."""
    parts = [_data_residuals(params, swings)]
    parts.append((params - prior.mean_params) / prior.std_params)
    if prior.face_prior_mean_rad is not None and prior.face_prior_std_rad is not None:
        # Face-angle channel is the swing-twist angle about the club shaft (local Y).
        twist_rad = shaft_twist_angle_rad(params[:3])
        face_delta = _wrap_angle_rad(twist_rad - prior.face_prior_mean_rad)
        face_res = np.array(
            [face_delta / prior.face_prior_std_rad],
            dtype=np.float64,
        )
        parts.append(face_res)
    return np.concatenate(parts)


def _wrist_summary(
    swings: Sequence[SwingGripObservation],
) -> dict[str, dict[str, object]]:
    """Summarize forearm/wrist channels with explicit ``forearm_roll`` label (#18304)."""
    pronation_deg: list[float] = []
    cock_deg: list[float] = []
    flexion_deg: list[float] = []
    all_marked = True
    for obs in swings:
        if obs.forearm_to_hand is None or obs.wrist_base is None:
            continue
        all_marked = all_marked and obs.marked_reference
        ang_deg = np.rad2deg(wrist_angles(obs.forearm_to_hand, obs.wrist_base))
        pronation_deg.extend(float(v) for v in ang_deg[:, 0])
        cock_deg.extend(float(v) for v in ang_deg[:, 1])
        flexion_deg.extend(float(v) for v in ang_deg[:, 2])
    if not pronation_deg:
        return {}
    obs_label = "measured" if all_marked else "prior-dominated"
    return {
        "forearm_roll": {
            "axis_label": "forearm_roll",
            "min_deg": min(pronation_deg),
            "max_deg": max(pronation_deg),
            "observability": obs_label,
        },
        "wrist_cock": {
            "axis_label": "WInputX",
            "min_deg": min(cock_deg),
            "max_deg": max(cock_deg),
            "observability": obs_label,
        },
        "wrist_flexion": {
            "axis_label": "WInputY",
            "min_deg": min(flexion_deg),
            "max_deg": max(flexion_deg),
            "observability": obs_label,
        },
    }


def _classify_channels(
    swings: Sequence[SwingGripObservation],
    params: Array,
    prior: GripPosteriorPrior,
) -> dict[str, str]:
    """Label each of the 6 grip DOFs as ``measured`` or ``prior-dominated``."""
    marked = [s for s in swings if s.marked_reference]
    if not marked:
        return dict.fromkeys(DOF_NAMES, "prior-dominated")
    eps = 1e-6
    r0 = _data_residuals(params, marked)
    jac = np.zeros((r0.size, 6), dtype=np.float64)
    for i in range(6):
        step = np.zeros(6, dtype=np.float64)
        step[i] = eps
        jac[:, i] = (_data_residuals(params + step, marked) - r0) / eps
    data_info = np.diag(jac.T @ jac)
    prior_info = 1.0 / (prior.std_params**2)
    if prior.face_prior_std_rad is not None:
        twist0 = shaft_twist_angle_rad(params[:3])
        face_var = prior.face_prior_std_rad**2
        for i in range(3):
            step = np.zeros(3, dtype=np.float64)
            step[i] = eps
            d_twist = _wrap_angle_rad(shaft_twist_angle_rad(params[:3] + step) - twist0)
            grad_i = d_twist / eps
            prior_info[i] += (grad_i * grad_i) / face_var
    return {
        name: "measured" if data_info[i] > prior_info[i] else "prior-dominated"
        for i, name in enumerate(DOF_NAMES)
    }


def check_swing_address(
    posterior: GripPosterior,
    observation: SwingGripObservation,
    *,
    rot_tol_deg: float = DEFAULT_ADDRESS_ROT_TOL_DEG,
    trans_tol_m: float = DEFAULT_ADDRESS_TRANS_TOL_M,
) -> AddressCheckResult:
    """Check one swing's address frame against ``posterior``."""
    rot_tol = _require_positive_finite(rot_tol_deg, "rot_tol_deg")
    trans_tol = _require_positive_finite(trans_tol_m, "trans_tol_m")
    k = observation.address_frame
    hand = observation.hand_poses_world[k]
    obs = observation.club_poses_world[k]

    def residual(transform: Array) -> tuple[float, float]:
        pred = hand @ transform
        angle = Rotation.from_matrix(obs[:3, :3].T @ pred[:3, :3]).magnitude()
        return math.degrees(float(angle)), float(
            np.linalg.norm(pred[:3, 3] - obs[:3, 3])
        )

    rot_deg, trans_m = residual(posterior.hand_to_club)
    # An optimizer can reproduce a constant frame error exactly. Independently
    # check grip seating and gross axis errors against the pre-fit transform
    # using a fixed limit that never widens with prior.std_rotvec_rad.
    prior = posterior.prior
    nominal_rot, nominal_trans = residual(
        transform_matrix_from_params(prior.mean_params)
    )
    nominal_limit = DEFAULT_GROSS_FRAME_ROT_LIMIT_DEG
    passed = (
        rot_deg <= rot_tol
        and trans_m <= trans_tol
        and nominal_trans <= trans_tol
        and nominal_rot <= nominal_limit
    )
    return AddressCheckResult(
        swing_id=observation.swing_id,
        address_frame=k,
        rot_residual_deg=rot_deg,
        trans_residual_mm=1000.0 * trans_m,
        rot_tol_deg=rot_tol,
        trans_tol_mm=1000.0 * trans_tol,
        passed=passed,
        nominal_rot_deg=nominal_rot,
        nominal_trans_mm=1000.0 * nominal_trans,
        nominal_rot_limit_deg=nominal_limit,
    )


def fit_grip_posterior(
    swings: Sequence[SwingGripObservation],
    *,
    prior: GripPosteriorPrior | None = None,
    address_rot_tol_deg: float = DEFAULT_ADDRESS_ROT_TOL_DEG,
    address_trans_tol_m: float = DEFAULT_ADDRESS_TRANS_TOL_M,
    reference_transform: Array | None = None,
    reference_rot_tol_deg: float = DEFAULT_REFERENCE_ROT_TOL_DEG,
    reference_trans_tol_m: float = DEFAULT_REFERENCE_TRANS_TOL_M,
) -> GripPosterior:
    """Fit a per-golfer 6-DOF grip posterior across one or more swings.

    When ``reference_transform`` is supplied, the fitted hand-to-club transform
    must agree with it within ``(reference_rot_tol_deg, reference_trans_tol_m)``
    to achieve ``overall_passed=True`` and
    ``verification_status="reference_verified"``. Without it, sign flips or
    frame offsets inside the gross-frame envelope cannot be distinguished from
    real grip geometry, and ``verification_status`` is
    ``"unverified_no_reference"``.
    """
    if not swings:
        raise ValueError("swings must be non-empty")
    ref_t: Array | None = None
    ref_rot_tol = _require_positive_finite(
        reference_rot_tol_deg, "reference_rot_tol_deg"
    )
    ref_trans_tol = _require_positive_finite(
        reference_trans_tol_m, "reference_trans_tol_m"
    )
    if reference_transform is not None:
        ref_t = _require_se3_stack(
            np.asarray(reference_transform, dtype=np.float64)[None, :, :],
            "reference_transform",
        )[0]
    active_prior = GripPosteriorPrior() if prior is None else prior
    x0 = active_prior.mean_params.copy()

    result = least_squares(
        _full_residuals,
        x0,
        args=(swings, active_prior),
        method="trf",
    )
    params = np.asarray(result.x, dtype=np.float64)
    jac = np.asarray(result.jac, dtype=np.float64)
    cov = np.asarray(np.linalg.pinv(jac.T @ jac), dtype=np.float64)
    std = np.sqrt(np.maximum(np.diag(cov), 0.0))
    intervals = {
        name: (float(params[i] - _Z_95 * std[i]), float(params[i] + _Z_95 * std[i]))
        for i, name in enumerate(DOF_NAMES)
    }

    t_hc = transform_matrix_from_params(params)
    provs = {s.provenance for s in swings}
    validation_source = next(iter(provs)) if len(provs) == 1 else "mixed"
    labels = _classify_channels(swings, params, active_prior)

    dummy = GripPosterior(
        params=params,
        hand_to_club=t_hc,
        covariance=cov,
        std_params=std,
        credible_interval_95=intervals,
        channel_labels=labels,
        address_checks=(),
        wrist_channel_summary=_wrist_summary(swings),
        prior=active_prior,
        validation_source=validation_source,
        overall_passed=True,
    )
    checks = tuple(
        check_swing_address(
            dummy,
            obs,
            rot_tol_deg=address_rot_tol_deg,
            trans_tol_m=address_trans_tol_m,
        )
        for obs in swings
    )
    checks_passed = all(c.passed for c in checks)
    if ref_t is None:
        reference_verified = False
        verification_status = "unverified_no_reference"
        overall_passed = checks_passed
    else:
        ref_rot_deg = math.degrees(
            float(Rotation.from_matrix(ref_t[:3, :3].T @ t_hc[:3, :3]).magnitude())
        )
        ref_trans_m = float(np.linalg.norm(t_hc[:3, 3] - ref_t[:3, 3]))
        ref_ok = ref_rot_deg <= ref_rot_tol and ref_trans_m <= ref_trans_tol
        reference_verified = ref_ok
        verification_status = "reference_verified" if ref_ok else "reference_failed"
        overall_passed = checks_passed and ref_ok
    return replace(
        dummy,
        address_checks=checks,
        overall_passed=overall_passed,
        reference_verified=reference_verified,
        verification_status=verification_status,
    )


def posterior_for_route(posterior: GripPosterior, route: str) -> RouteGripView:
    """Return a route-tagged view of the shared per-golfer grip posterior."""
    if route not in MATCHING_ROUTES:
        raise ValueError(f"route must be one of {MATCHING_ROUTES}, got {route!r}")
    return RouteGripView(
        route=route,
        hand_to_club=posterior.hand_to_club.copy(),
        params=posterior.params.copy(),
        covariance=posterior.covariance.copy(),
        channel_labels=dict(posterior.channel_labels),
        validation_source=posterior.validation_source,
        overall_passed=posterior.overall_passed,
        verification_status=posterior.verification_status,
    )


def _rms_errors(
    transform: Array, swings: Sequence[SwingGripObservation]
) -> tuple[float, float]:
    rot_sq: list[float] = []
    trans_sq: list[float] = []
    for obs in swings:
        pred = obs.hand_poses_world @ transform
        r_err = np.swapaxes(obs.club_poses_world[:, :3, :3], -1, -2) @ pred[:, :3, :3]
        rot_deg = np.rad2deg(
            np.linalg.norm(Rotation.from_matrix(r_err).as_rotvec(), axis=1)
        )
        trans_mm = 1000.0 * np.linalg.norm(
            pred[:, :3, 3] - obs.club_poses_world[:, :3, 3], axis=1
        )
        rot_sq.extend(float(v * v) for v in rot_deg)
        trans_sq.extend(float(v * v) for v in trans_mm)
    return math.sqrt(sum(rot_sq) / len(rot_sq)), math.sqrt(
        sum(trans_sq) / len(trans_sq)
    )


def _pooled_sigma(swings: Sequence[SwingGripObservation]) -> tuple[float, float]:
    """Pooled per-axis RMS observation noise (deg, mm) across all frames."""
    total_frames = sum(obs.hand_poses_world.shape[0] for obs in swings)
    rot_var = sum(
        obs.hand_poses_world.shape[0] * (math.degrees(obs.sigma_rot_rad) ** 2)
        for obs in swings
    )
    trans_var = sum(
        obs.hand_poses_world.shape[0] * ((1000.0 * obs.sigma_trans_m) ** 2)
        for obs in swings
    )
    return math.sqrt(rot_var / total_frames), math.sqrt(trans_var / total_frames)


def evaluate_held_out_swings(
    posterior: GripPosterior,
    held_out: Sequence[SwingGripObservation],
    *,
    rot_tol_deg: float = DEFAULT_ADDRESS_ROT_TOL_DEG,
    trans_tol_m: float = DEFAULT_ADDRESS_TRANS_TOL_M,
    noise_margin_factor: float = DEFAULT_HELD_OUT_NOISE_MARGIN_FACTOR,
) -> HeldOutEvaluation:
    """Evaluate held-out swings against the fitted posterior and prior baseline.

    Degradation is defined as exceeding the prior-mean baseline RMS by more
    than ``noise_margin_factor * pooled_sigma`` (per-axis RMS observation
    noise across the held-out frames).
    """
    if not held_out:
        raise ValueError("held_out must be non-empty")
    factor = _require_non_negative_finite(noise_margin_factor, "noise_margin_factor")
    checks = tuple(
        check_swing_address(
            posterior,
            obs,
            rot_tol_deg=rot_tol_deg,
            trans_tol_m=trans_tol_m,
        )
        for obs in held_out
    )
    rms_rot, rms_trans = _rms_errors(posterior.hand_to_club, held_out)
    baseline_t = transform_matrix_from_params(posterior.prior.mean_params)
    base_rot, base_trans = _rms_errors(baseline_t, held_out)
    sigma_rot_deg, sigma_trans_mm = _pooled_sigma(held_out)
    rot_margin_deg = factor * sigma_rot_deg
    trans_margin_mm = factor * sigma_trans_mm
    return HeldOutEvaluation(
        checks=checks,
        rms_rot_deg=rms_rot,
        rms_trans_mm=rms_trans,
        baseline_rms_rot_deg=base_rot,
        baseline_rms_trans_mm=base_trans,
        all_passed=(
            posterior.overall_passed
            and all(c.passed for c in checks)
            and rms_rot <= base_rot + rot_margin_deg
            and rms_trans <= base_trans + trans_margin_mm
        ),
        rot_margin_deg=rot_margin_deg,
        trans_margin_mm=trans_margin_mm,
    )


def _envelope_usage(angles_deg: Array, limits_deg: Array) -> Array:
    """Usage of (roll stops, cock/flexion ellipse); above 1 is outside.

    The coupled ellipse is a modelling hypothesis, not a measured wrist limit.
    """
    stops = np.where(angles_deg < 0, -limits_deg[:, 0], limits_deg[:, 1])
    scaled = angles_deg / stops
    return np.column_stack(
        (np.abs(scaled[:, 0]), np.linalg.norm(scaled[:, 1:], axis=1))
    )


def select_trail_pivot(
    posterior: GripPosterior,
    held_out: Sequence[tuple[SwingGripObservation, Array]],
    *,
    ranges_deg: Array,
    bound_deg: float,
    point_budget_m: float,
) -> bool:
    """Gate a predeclared trail-hand pivot about the shaft on unseen swings.

    ``posterior`` is the rigid grip fitted from trail-hand observations on
    other swings. Each held-out item is a marked observation and its proposed
    pivot in degrees per frame. The club frames of those observations must have
    their origin on the shaft axis with ``+y`` down the shaft, so the pivot
    carries the off-axis wrist point as well as the hand orientation.
    ``ranges_deg`` holds the (3, 2) signed stops in roll, cock, flexion order.

    Raises ``ValueError`` for unmarked swings, missing forearm data or a
    mis-sized pivot. Postcondition: True only if the posterior passed, there
    is held-out evidence, and every swing stays within ``bound_deg``,
    ``point_budget_m`` and the wrist envelope while its marked hand rotation
    error strictly falls against the rigid grip.
    """
    bound = _require_positive_finite(bound_deg, "bound_deg")
    budget = _require_positive_finite(point_budget_m, "point_budget_m")
    limits = _as_finite_array(ranges_deg, "ranges_deg", (3, 2))
    if np.any(limits[:, 0] >= 0.0) or np.any(limits[:, 1] <= 0.0):
        raise ValueError("ranges_deg must straddle neutral")
    rigid = np.linalg.inv(posterior.hand_to_club)
    for obs, proposal in held_out:
        if not obs.marked_reference:
            raise ValueError("pivot evidence must be marked swings")
        if obs.forearm_to_hand is None or obs.wrist_base is None:
            raise ValueError("pivot evidence needs forearm_to_hand and wrist_base")
        frames = len(obs.hand_poses_world)
        pivot = _as_finite_array(proposal, "pivot", (frames,))
        turn = np.tile(np.eye(4), (frames, 1, 1))
        turn[:, :3, :3] = Rotation.from_euler(
            "y", pivot[:, None], degrees=True
        ).as_matrix()
        candidate = turn @ rigid
        observed = np.linalg.inv(obs.club_poses_world) @ obs.hand_poses_world
        miss = np.linalg.norm(observed[:, :3, 3] - candidate[:, :3, 3], axis=1)
        # Forearm-to-hand rotation the pivoted grip implies on the marked arm.
        correction = np.swapaxes(observed[:, :3, :3], -1, -2) @ candidate[:, :3, :3]
        angles = np.rad2deg(
            wrist_angles(obs.forearm_to_hand @ correction, obs.wrist_base)
        )
        pivoted = np.linalg.norm(observed[:, :3, :3] - candidate[:, :3, :3])
        unpivoted = np.linalg.norm(observed[:, :3, :3] - rigid[:3, :3])
        if (
            np.any(np.abs(pivot) > bound)
            or np.any(miss > budget)
            or np.any(_envelope_usage(angles, limits) > 1.0)
            or pivoted >= unpivoted
        ):
            return False
    return bool(held_out) and posterior.overall_passed
