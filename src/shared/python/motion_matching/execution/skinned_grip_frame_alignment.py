"""Skinned-hand clubface-squared grip frame and forearm-cut alignment validator.

Implements offline Design-by-Contract (DbC) validation for the skinned-human
hand visual backend in Z-up right-handed SI coordinates (Refs #15251).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


class GripFrameAlignmentError(ValueError):
    """Raised when skinned grip frame alignment preconditions are violated."""


# Fail-closed ceilings: a caller may tighten, never widen, a tolerance past
# these bounds, or the gate becomes vacuous (audit band2-2941 P1-1).
_POLICY_FACE_ORTHO_TOL_MAX_DEG = 5.0
_POLICY_WRIST_CUT_GAP_MAX_M = 0.010
_POLICY_CUT_NORMAL_TILT_MAX_DEG = 15.0
_POLICY_PHYSICS_ATOL_MAX = 1e-6

# Metric backing each named check; visual_geom_isolation has no metric.
_CHECK_METRIC_LABELS = {
    "clubface_dorsal_orthogonality": "face_ortho_error_deg",
    "forearm_wrist_cut_gap": "max_wrist_cut_gap_m",
    "forearm_wrist_cut_normal": "max_cut_normal_tilt_deg",
    "grip_contact_physics_invariance": "max_physics_delta",
}

# A skinned-hand visual geom must not be a capsule proxy for the deformable
# hand, so its name may not advertise the retired capsule backend
# (audit band2-2941 P2-1).
_CAPSULED_HAND_NAME_TOKENS = ("capsule", "hand_mobility")


@dataclass(frozen=True, slots=True)
class GripFrameAlignmentPolicy:
    """Tolerance policy for skinned grip frame and forearm-cut alignment."""

    face_ortho_tol_deg: float = 0.5
    max_wrist_cut_gap_m: float = 0.002
    max_cut_normal_tilt_deg: float = 5.0
    physics_atol: float = 1e-12


@dataclass(frozen=True, slots=True)
class WristCutPair:
    """Forearm and skinned wrist cut-plane positions (m) and unit normals."""

    forearm_wrist_m: np.ndarray
    skinned_wrist_m: np.ndarray
    forearm_cut_normal: np.ndarray
    wrist_cut_normal: np.ndarray


@dataclass(frozen=True, slots=True)
class VisualGeomSpec:
    """Visual-only geom record that must remain massless and non-colliding."""

    name: str
    contype: int
    conaffinity: int
    mass_kg: float


@dataclass(frozen=True, slots=True)
class PhysicsParityBundle:
    """Baseline vs. candidate physics arrays and grip contact parameters."""

    baseline_grip_contact: Mapping[str, float]
    candidate_grip_contact: Mapping[str, float]
    baseline_body_mass_kg: np.ndarray
    candidate_body_mass_kg: np.ndarray
    baseline_body_inertia_kgm2: np.ndarray
    candidate_body_inertia_kgm2: np.ndarray
    baseline_jnt_range_rad: np.ndarray
    candidate_jnt_range_rad: np.ndarray
    baseline_qfrc_inverse: np.ndarray
    candidate_qfrc_inverse: np.ndarray


@dataclass(frozen=True, slots=True)
class GripFrameAlignmentObservation:
    """Read-only observation bundle for skinned-hand grip frame alignment.

    ``address_square_face_roll_deg`` and ``grasp_rotation`` are carried, not
    re-applied. The club's address square-face roll is already baked into
    ``clubface_normal_unit`` upstream (``model_appearance.club_head_mesh.
    club_face_normal`` -> ``face_roll_rotation``, read by
    ``grip_hands.face_square_axes``), so rotating the expected frame by the
    roll again here would double-count it; the scalar is validated for domain
    and forwarded so a caller can attribute a failure to the address pose.
    ``grasp_rotation`` is the hand-to-club SO(3) pose, validated for SO(3)
    membership only because this gate models no wrist-follower axis mapping.
    """

    coordinate_frame: str
    units: str
    handedness: str
    hand_visual_backend: str
    nq: int
    address_square_face_roll_deg: float
    shaft_axis_unit: np.ndarray
    clubface_normal_unit: np.ndarray
    hand_dorsal_axis_unit: np.ndarray
    grasp_rotation: np.ndarray
    lead_wrist: WristCutPair
    trail_wrist: WristCutPair
    visual_geoms: tuple[VisualGeomSpec, ...]
    physics: PhysicsParityBundle


@dataclass(frozen=True, slots=True)
class GripFrameAlignmentReport:
    """Immutable validation report for skinned grip frame alignment."""

    passed: bool
    failed_checks: tuple[str, ...]
    face_ortho_error_deg: float
    max_wrist_cut_gap_m: float
    max_cut_normal_tilt_deg: float
    max_physics_delta: float

    def __post_init__(self) -> None:
        # The verdict and the failing-check list are one bijection: a report
        # claiming a pass while naming failed checks (or vice versa) would let
        # a caller read a green flag out of a red gate (audit band2-2941 P2-2).
        if not isinstance(self.passed, bool):
            raise GripFrameAlignmentError(
                f"passed must be a bool, got {type(self.passed).__name__}"
            )
        checks = self.failed_checks
        if not isinstance(checks, tuple):
            raise GripFrameAlignmentError(
                f"failed_checks must be a tuple of str, got {type(checks).__name__}"
            )
        for idx, name in enumerate(checks):
            if not isinstance(name, str) or not name.strip():
                raise GripFrameAlignmentError(
                    f"failed_checks[{idx}] must be a non-empty str, got {name!r}"
                )
            if name not in _CHECK_METRIC_LABELS and name != "visual_geom_isolation":
                raise GripFrameAlignmentError(
                    f"failed_checks[{idx}] names an unknown check, got {name!r}"
                )
        if len(set(checks)) != len(checks):
            raise GripFrameAlignmentError(
                f"failed_checks must not repeat a check, got {checks!r}"
            )
        if self.passed is not (len(checks) == 0):
            raise GripFrameAlignmentError(
                "passed must be True exactly when failed_checks is empty, "
                f"got passed={self.passed} with {checks!r}"
            )
        metrics = {
            label: _require_finite_float(getattr(self, label), label, min_val=0.0)
            for label in (
                "face_ortho_error_deg",
                "max_wrist_cut_gap_m",
                "max_cut_normal_tilt_deg",
                "max_physics_delta",
            )
        }
        # Recompute the verdict's plausibility from the metrics: a pass needs
        # every metric within the widest legal policy ceiling, and a named
        # metric-backed failure needs its metric above zero.
        ceilings = {
            "face_ortho_error_deg": _POLICY_FACE_ORTHO_TOL_MAX_DEG,
            "max_wrist_cut_gap_m": _POLICY_WRIST_CUT_GAP_MAX_M,
            "max_cut_normal_tilt_deg": _POLICY_CUT_NORMAL_TILT_MAX_DEG,
            "max_physics_delta": _POLICY_PHYSICS_ATOL_MAX,
        }
        if self.passed:
            for label, ceiling in ceilings.items():
                if metrics[label] > ceiling:
                    raise GripFrameAlignmentError(
                        f"passed report {label}={metrics[label]} exceeds the "
                        f"widest legal policy ceiling {ceiling}"
                    )
        else:
            for name in checks:
                metric_label = _CHECK_METRIC_LABELS.get(name)
                if metric_label is not None and metrics[metric_label] <= 0.0:
                    raise GripFrameAlignmentError(
                        f"failed check {name!r} requires {metric_label} > 0, "
                        f"got {metrics[metric_label]}"
                    )


def _require_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise GripFrameAlignmentError(
            f"{name} must be a str, got {type(value).__name__}"
        )
    return value


def _require_strict_int(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise GripFrameAlignmentError(
            f"{name} must be a non-bool integer, got {type(value).__name__}"
        )
    return int(value)


def _require_finite_float(
    value: object,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise GripFrameAlignmentError(
            f"{name} must be a real number, got {type(value).__name__}"
        )
    try:
        val = float(value)
    except OverflowError as exc:
        raise GripFrameAlignmentError(
            f"{name} is not representable as a finite float, got {value!r}"
        ) from exc
    if not np.isfinite(val):
        raise GripFrameAlignmentError(f"{name} must be finite, got {val}")
    if min_val is not None and val < min_val:
        raise GripFrameAlignmentError(f"{name} must be >= {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise GripFrameAlignmentError(f"{name} must be <= {max_val}, got {val}")
    return val


def _require_numeric_array(
    arr: object, name: str, *, shape: tuple[int, ...] | None = None
) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise GripFrameAlignmentError(
            f"{name} must be a numpy.ndarray, got {type(arr).__name__}"
        )
    if (
        arr.dtype == np.bool_
        or arr.dtype == object
        or not np.issubdtype(arr.dtype, np.number)
        or np.issubdtype(arr.dtype, np.complexfloating)
    ):
        raise GripFrameAlignmentError(f"{name} has invalid dtype {arr.dtype}")
    if shape is not None and arr.shape != shape:
        raise GripFrameAlignmentError(
            f"{name} must have shape {shape}, got {arr.shape}"
        )
    out = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(out)):
        raise GripFrameAlignmentError(f"{name} contains non-finite values")
    return out


def _require_unit_vec3(arr: object, name: str) -> np.ndarray:
    vec = _require_numeric_array(arr, name, shape=(3,))
    norm = float(np.linalg.norm(vec))
    if abs(norm - 1.0) > 1e-6:
        raise GripFrameAlignmentError(f"{name} must be unit-length (norm={norm})")
    return vec


def _check_wrist_pair(pair: object, name: str) -> tuple[float, float]:
    if not isinstance(pair, WristCutPair):
        raise GripFrameAlignmentError(f"{name} must be a WristCutPair")
    p_forearm = _require_numeric_array(
        pair.forearm_wrist_m, f"{name}.forearm_wrist_m", shape=(3,)
    )
    p_skinned = _require_numeric_array(
        pair.skinned_wrist_m, f"{name}.skinned_wrist_m", shape=(3,)
    )
    n_forearm = _require_unit_vec3(
        pair.forearm_cut_normal, f"{name}.forearm_cut_normal"
    )
    n_skinned = _require_unit_vec3(pair.wrist_cut_normal, f"{name}.wrist_cut_normal")
    gap_m = float(np.linalg.norm(p_forearm - p_skinned))
    dot_n = float(np.clip(np.dot(n_forearm, n_skinned), -1.0, 1.0))
    tilt_deg = float(np.rad2deg(np.arccos(dot_n)))
    return gap_m, tilt_deg


def _compute_physics_delta(physics: object, nq: int) -> float:
    if not isinstance(physics, PhysicsParityBundle):
        raise GripFrameAlignmentError("physics must be a PhysicsParityBundle")
    if not isinstance(physics.baseline_grip_contact, Mapping) or not isinstance(
        physics.candidate_grip_contact, Mapping
    ):
        raise GripFrameAlignmentError("grip_contact parameters must be mappings")
    for key in physics.baseline_grip_contact.keys():
        _require_str(key, "baseline_grip_contact key")
    for key in physics.candidate_grip_contact.keys():
        _require_str(key, "candidate_grip_contact key")
    if set(physics.baseline_grip_contact.keys()) != set(
        physics.candidate_grip_contact.keys()
    ):
        raise GripFrameAlignmentError(
            "baseline and candidate grip_contact keys must match"
        )
    if not physics.baseline_grip_contact:
        raise GripFrameAlignmentError("grip_contact must be non-empty")

    max_delta = 0.0
    for key, b_raw in physics.baseline_grip_contact.items():
        b_val = _require_finite_float(b_raw, f"baseline_grip_contact[{key}]")
        c_val = _require_finite_float(
            physics.candidate_grip_contact[key], f"candidate_grip_contact[{key}]"
        )
        max_delta = max(max_delta, abs(b_val - c_val))

    def _require_canonical_shape(arr: np.ndarray, label: str) -> None:
        if label == "body_mass_kg":
            canonical = arr.ndim == 1
        elif label == "body_inertia_kgm2":
            canonical = arr.ndim in (2, 3) and arr.shape[1:] in ((3,), (3, 3))
        elif label == "jnt_range_rad":
            canonical = arr.ndim == 2 and arr.shape[1] == 2
        else:
            canonical = arr.shape == (nq,)
        if not canonical or arr.size == 0:
            raise GripFrameAlignmentError(
                f"baseline_{label} must be non-empty with canonical shape, "
                f"got {arr.shape}"
            )

    array_pairs = (
        ("body_mass_kg", physics.baseline_body_mass_kg, physics.candidate_body_mass_kg),
        (
            "body_inertia_kgm2",
            physics.baseline_body_inertia_kgm2,
            physics.candidate_body_inertia_kgm2,
        ),
        (
            "jnt_range_rad",
            physics.baseline_jnt_range_rad,
            physics.candidate_jnt_range_rad,
        ),
        ("qfrc_inverse", physics.baseline_qfrc_inverse, physics.candidate_qfrc_inverse),
    )
    for label, b_arr_raw, c_arr_raw in array_pairs:
        b_arr = _require_numeric_array(b_arr_raw, f"baseline_{label}")
        c_arr = _require_numeric_array(
            c_arr_raw, f"candidate_{label}", shape=b_arr.shape
        )
        _require_canonical_shape(b_arr, label)
        max_delta = max(max_delta, float(np.max(np.abs(b_arr - c_arr))))
    return max_delta


def _validate_preconditions(
    obs: GripFrameAlignmentObservation,
    policy: GripFrameAlignmentPolicy,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(obs, GripFrameAlignmentObservation):
        raise GripFrameAlignmentError("obs must be a GripFrameAlignmentObservation")
    if not isinstance(policy, GripFrameAlignmentPolicy):
        raise GripFrameAlignmentError("policy must be a GripFrameAlignmentPolicy")

    _require_finite_float(
        policy.face_ortho_tol_deg,
        "policy.face_ortho_tol_deg",
        min_val=0.0,
        max_val=_POLICY_FACE_ORTHO_TOL_MAX_DEG,
    )
    _require_finite_float(
        policy.max_wrist_cut_gap_m,
        "policy.max_wrist_cut_gap_m",
        min_val=0.0,
        max_val=_POLICY_WRIST_CUT_GAP_MAX_M,
    )
    _require_finite_float(
        policy.max_cut_normal_tilt_deg,
        "policy.max_cut_normal_tilt_deg",
        min_val=0.0,
        max_val=_POLICY_CUT_NORMAL_TILT_MAX_DEG,
    )
    _require_finite_float(
        policy.physics_atol,
        "policy.physics_atol",
        min_val=0.0,
        max_val=_POLICY_PHYSICS_ATOL_MAX,
    )

    if _require_str(obs.coordinate_frame, "coordinate_frame") != "z_up_rh":
        raise GripFrameAlignmentError(
            f"coordinate_frame must be 'z_up_rh', got {obs.coordinate_frame!r}"
        )
    if _require_str(obs.units, "units") != "SI_meters":
        raise GripFrameAlignmentError(f"units must be 'SI_meters', got {obs.units!r}")
    if _require_str(obs.handedness, "handedness") not in ("right", "left"):
        raise GripFrameAlignmentError(
            f"handedness must be 'right' or 'left', got {obs.handedness!r}"
        )
    if _require_str(obs.hand_visual_backend, "hand_visual_backend") != "skinned_human":
        raise GripFrameAlignmentError(
            f"hand_visual_backend must be 'skinned_human', got {obs.hand_visual_backend!r}"
        )
    if _require_strict_int(obs.nq, "nq") != 52:
        raise GripFrameAlignmentError(f"nq must be 52, got {obs.nq!r}")
    _require_finite_float(
        obs.address_square_face_roll_deg,
        "address_square_face_roll_deg",
        min_val=-180.0,
        max_val=180.0,
    )

    shaft = _require_unit_vec3(obs.shaft_axis_unit, "shaft_axis_unit")
    face = _require_unit_vec3(obs.clubface_normal_unit, "clubface_normal_unit")
    dorsal = _require_unit_vec3(obs.hand_dorsal_axis_unit, "hand_dorsal_axis_unit")
    if float(np.linalg.norm(np.cross(shaft, face))) <= 1e-6:
        raise GripFrameAlignmentError(
            "shaft_axis_unit and clubface_normal_unit must not be collinear"
        )

    rot = _require_numeric_array(obs.grasp_rotation, "grasp_rotation", shape=(3, 3))
    ortho_err = float(np.max(np.abs(rot.T @ rot - np.eye(3, dtype=np.float64))))
    det_err = abs(float(np.linalg.det(rot)) - 1.0)
    if ortho_err > 1e-12 or det_err > 1e-12:
        raise GripFrameAlignmentError(
            f"grasp_rotation must be in SO(3) within 1e-12 (ortho_err={ortho_err}, det_err={det_err})"
        )
    return shaft, face, dorsal


def validate_skinned_grip_frame_alignment(
    obs: GripFrameAlignmentObservation,
    policy: GripFrameAlignmentPolicy = GripFrameAlignmentPolicy(),
) -> GripFrameAlignmentReport:
    """Validate skinned-hand clubface-squared grip frame and forearm-cut alignment."""
    shaft, face, dorsal = _validate_preconditions(obs, policy)

    proj = face - float(np.dot(face, shaft)) * shaft
    e_target = proj / float(np.linalg.norm(proj))
    # The dorsal axis must coincide with the frame pole (shaft x e_target),
    # not merely any direction orthogonal to e_target: without pinning both
    # shaft-orthogonality and polarity, a shaft-parallel or 180-degree flipped
    # dorsal axis scores zero error. A sagittal mirror flips the pole's
    # orientation (det(M) = -1), so a left-handed observation expects it negated.
    e_pole = np.cross(shaft, e_target)
    expected_dorsal = e_pole if obs.handedness == "right" else -e_pole
    dot_dorsal = float(np.clip(np.dot(dorsal, expected_dorsal), -1.0, 1.0))
    face_ortho_error_deg = float(np.rad2deg(np.arccos(dot_dorsal)))

    lead_gap, lead_tilt = _check_wrist_pair(obs.lead_wrist, "lead_wrist")
    trail_gap, trail_tilt = _check_wrist_pair(obs.trail_wrist, "trail_wrist")
    max_wrist_cut_gap_m = max(lead_gap, trail_gap)
    max_cut_normal_tilt_deg = max(lead_tilt, trail_tilt)

    if not isinstance(obs.visual_geoms, tuple):
        raise GripFrameAlignmentError(
            f"visual_geoms must be an immutable tuple, got {type(obs.visual_geoms).__name__}"
        )
    if not obs.visual_geoms:
        raise GripFrameAlignmentError("visual_geoms must be non-empty")
    geom_isolated = True
    seen_names: set[str] = set()
    for idx, geom in enumerate(obs.visual_geoms):
        if not isinstance(geom, VisualGeomSpec):
            raise GripFrameAlignmentError(
                f"visual_geoms[{idx}] must be a VisualGeomSpec"
            )
        name = _require_str(geom.name, f"visual_geoms[{idx}].name")
        if not name.strip():
            raise GripFrameAlignmentError(
                f"visual_geoms[{idx}].name must be a non-empty str"
            )
        lowered = name.lower()
        banned = [tok for tok in _CAPSULED_HAND_NAME_TOKENS if tok in lowered]
        if banned:
            raise GripFrameAlignmentError(
                f"visual_geoms[{idx}].name {name!r} names a capsuled-hand geom "
                f"({', '.join(banned)})"
            )
        if name in seen_names:
            raise GripFrameAlignmentError(
                f"visual_geoms[{idx}].name {name!r} is duplicated"
            )
        seen_names.add(name)
        contype = _require_strict_int(geom.contype, f"visual_geoms[{idx}].contype")
        conaffinity = _require_strict_int(
            geom.conaffinity, f"visual_geoms[{idx}].conaffinity"
        )
        mass_kg = _require_finite_float(
            geom.mass_kg, f"visual_geoms[{idx}].mass_kg", min_val=0.0
        )
        if contype != 0 or conaffinity != 0 or mass_kg != 0.0:
            geom_isolated = False

    max_physics_delta = _compute_physics_delta(obs.physics, obs.nq)

    failed: list[str] = []
    if face_ortho_error_deg > policy.face_ortho_tol_deg:
        failed.append("clubface_dorsal_orthogonality")
    if max_wrist_cut_gap_m > policy.max_wrist_cut_gap_m:
        failed.append("forearm_wrist_cut_gap")
    if max_cut_normal_tilt_deg > policy.max_cut_normal_tilt_deg:
        failed.append("forearm_wrist_cut_normal")
    if not geom_isolated:
        failed.append("visual_geom_isolation")
    if max_physics_delta > policy.physics_atol:
        failed.append("grip_contact_physics_invariance")

    return GripFrameAlignmentReport(
        passed=len(failed) == 0,
        failed_checks=tuple(failed),
        face_ortho_error_deg=face_ortho_error_deg,
        max_wrist_cut_gap_m=max_wrist_cut_gap_m,
        max_cut_normal_tilt_deg=max_cut_normal_tilt_deg,
        max_physics_delta=max_physics_delta,
    )
