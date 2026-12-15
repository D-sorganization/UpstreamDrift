"""Single-force-plate GRF inference by Newton-Euler subtraction (#15776).

With one force plate under one foot, the other foot's ground wrench is the
whole-body Newton-Euler residual. About a fixed origin ``O`` (world frame,
Z-up, SI units, ground-on-golfer wrenches):

    F_u = m (a_G - g) - F_p - F_b
    M_u = (r_G - O) x m (a_G - g) + dH_G/dt - M_p - M_b

``F_p, M_p`` is the plate wrench, ``F_b, M_b`` any load crossing the system
boundary (for example a club outside the body model), ``r_G`` the whole-body
centre of mass and ``H_G`` the angular momentum about it.

Mocap noise in ``r_G`` reaches ``F_u`` through a double derivative, so the
kinematics (``r_G`` and ``H_G``) and the plate and boundary wrenches all pass
the *same* dual-pass zero-phase Butterworth filter of
``grf_cop_filtering`` (18 Hz effective cutoff by default) before the
subtraction. Filtering kinetics and kinematics alike keeps the residual free
of the artefacts a cutoff mismatch creates, and zero phase keeps it in time
with the plate. :func:`position_noise_force_gain` states the exact linear
noise gain of that pipeline.

What one plate can and cannot identify comes from
``bilateral_wrench_identifiability``; how far the inferred GRF and CoP rest on
external evidence comes from the fail-closed ``grf_source_reconciliation``
register. The inferred wrench is always model-internal: it inherits every
modelling error of ``m``, ``r_G`` and ``H_G``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.shared.python.biomechanics.grf_cop_filtering import (
    FilterProvenance,
    GrfHysteresisConfig,
    compute_raw_fz_hysteresis,
    zero_phase_filter_wrench_6d,
)
from src.shared.python.biomechanics.ground_reaction import center_of_pressure

from .bilateral_wrench_identifiability import (
    LinearMapAudit,
    audit_linear_map,
    full_hand_wrench_map,
    point_force_wrench_map,
)
from .grf_source_reconciliation import REGISTRY_REL, load_and_validate_registry

__all__ = [
    "CONFIGURATIONS",
    "CONTACT_MODELS",
    "CopTrace",
    "SinglePlateInference",
    "cop_pressure_trace",
    "external_evidence_boundary",
    "infer_unmeasured_foot_wrench",
    "plate_identifiability",
    "position_noise_force_gain",
]

FloatArray = NDArray[np.float64]
Vec3 = tuple[float, float, float]

STANDARD_GRAVITY = (0.0, 0.0, -9.80665)
CONFIGURATIONS = ("both_feet_on_plate", "one_foot_on_plate")
CONTACT_MODELS = ("full_wrench", "point_force")
EVIDENCE_TOPICS = ("center_of_pressure", "ground_reaction_force")


@dataclass(frozen=True)
class CopTrace:
    """Gated centre-of-pressure trace of one foot on the support plane."""

    cop_m: tuple[Vec3 | None, ...]
    in_contact: tuple[bool, ...]
    cop_segment_id: tuple[int, ...]
    gate_alpha: tuple[float, ...]


@dataclass(frozen=True)
class SinglePlateInference:
    """Measured and Newton-Euler-inferred foot wrenches with their provenance.

    ``unmeasured_wrench_o`` and ``plate_wrench_filtered_o`` are ``(N, 6)``
    ``[F, M_O]`` arrays about ``origin``; ``evidence`` is always
    ``model_internal`` for the inferred foot.
    """

    times_s: FloatArray
    origin: Vec3
    com_filtered_m: FloatArray
    com_acceleration_m_s2: FloatArray
    plate_wrench_filtered_o: FloatArray
    unmeasured_wrench_o: FloatArray
    measured_cop: CopTrace
    unmeasured_cop: CopTrace
    filter_provenance: FilterProvenance
    plate_filter_provenance: FilterProvenance
    evidence: str = "model_internal"


def _times(times_s: ArrayLike) -> FloatArray:
    t = np.asarray(times_s, dtype=np.float64)
    if t.ndim != 1 or t.size < 3 or not np.all(np.isfinite(t)):
        raise ValueError("times_s must be a finite 1D array of at least 3 samples")
    if np.any(np.diff(t) <= 0.0):
        raise ValueError("times_s must be strictly increasing")
    return t


def _series(value: ArrayLike, rows: int, cols: int, name: str) -> FloatArray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (rows, cols):
        raise ValueError(f"{name} must have shape ({rows}, {cols}), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _positive(value: float, name: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return float(value)


def _vec3(value: ArrayLike, name: str) -> FloatArray:
    return _series(np.asarray(value, dtype=np.float64)[None, :], 1, 3, name)[0]


def _zero_phase(
    t: FloatArray, data: FloatArray, cutoff_hz: float
) -> tuple[FloatArray, FilterProvenance]:
    """Shared zero-phase filter applied to the residual of a per-column line.

    ``sosfiltfilt`` pads only a few samples, so a channel with a large offset
    or slope rings at the ends. Removing the least-squares line first (it has
    zero second derivative and passes a low-pass filter unchanged) and adding
    it back keeps the operator linear and identical for every channel.
    """
    basis = np.column_stack((np.ones_like(t), t - t.mean()))
    coeffs, *_ = np.linalg.lstsq(basis, data, rcond=None)
    trend = basis @ coeffs
    filtered, prov = zero_phase_filter_wrench_6d(
        t, data - trend, effective_cutoff_hz=cutoff_hz
    )
    return filtered + trend, prov


def cop_pressure_trace(
    times_s: ArrayLike,
    wrench_o: ArrayLike,
    *,
    origin: ArrayLike = (0.0, 0.0, 0.0),
    ground_z: float = 0.0,
    config: GrfHysteresisConfig | None = None,
    raw_fz_n: ArrayLike | None = None,
) -> CopTrace:
    """Gate a ``(N, 6)`` wrench about ``origin`` and derive its CoP trace.

    The hysteresis runs on ``raw_fz_n`` when given, else on the wrench's own
    ``F_z``. Postcondition: a sample out of contact, or below the release
    floor, carries ``None`` (never a clamped point) and the segment id steps
    up at every break.
    """
    t = _times(times_s)
    w = _series(wrench_o, t.size, 6, "wrench_o")
    o = _vec3(origin, "origin")
    cfg = config or GrfHysteresisConfig()
    gate_fz = w[:, 2] if raw_fz_n is None else raw_fz_n
    gate = compute_raw_fz_hysteresis(t, gate_fz, cfg, filtered_fz_n=w[:, 2])
    cops: list[Vec3 | None] = []
    for idx in range(t.size):
        point = None
        if gate.in_contact[idx]:
            force = w[idx, :3]
            point = center_of_pressure(
                force,
                w[idx, 3:] + np.cross(o, force),
                ground_height_m=ground_z,
                min_fz=cfg.release_n,
            )
        cops.append(
            None
            if point is None
            else (float(point[0]), float(point[1]), float(point[2]))
        )
    return CopTrace(tuple(cops), gate.in_contact, gate.cop_segment_id, gate.gate_alpha)


def infer_unmeasured_foot_wrench(
    times_s: ArrayLike,
    com_position_m: ArrayLike,
    plate_wrench_o: ArrayLike,
    total_mass_kg: float,
    *,
    angular_momentum_com: ArrayLike | None = None,
    boundary_wrench_o: ArrayLike | None = None,
    origin: ArrayLike = (0.0, 0.0, 0.0),
    gravity: ArrayLike = STANDARD_GRAVITY,
    ground_z: float = 0.0,
    cutoff_hz: float = 18.0,
    config: GrfHysteresisConfig | None = None,
) -> SinglePlateInference:
    """Infer the unmeasured foot's ground wrench by Newton-Euler subtraction.

    Preconditions: finite, strictly increasing ``times_s``; finite
    ``(N, 3)`` CoM positions and optional ``H_G``; finite ``(N, 6)`` plate and
    boundary wrenches about ``origin``; positive finite mass.
    Postcondition: the sum of the filtered plate, boundary and inferred
    wrenches equals the filtered whole-body Newton-Euler wrench exactly.
    """
    t = _times(times_s)
    n = t.size
    mass = _positive(total_mass_kg, "total_mass_kg")
    com = _series(com_position_m, n, 3, "com_position_m")
    plate = _series(plate_wrench_o, n, 6, "plate_wrench_o")
    h_g = (
        np.zeros((n, 3))
        if angular_momentum_com is None
        else _series(angular_momentum_com, n, 3, "angular_momentum_com")
    )
    boundary = (
        np.zeros((n, 6))
        if boundary_wrench_o is None
        else _series(boundary_wrench_o, n, 6, "boundary_wrench_o")
    )
    o, g = _vec3(origin, "origin"), _vec3(gravity, "gravity")

    kin, kin_prov = _zero_phase(t, np.hstack((com, h_g)), cutoff_hz)
    plate_f, plate_prov = _zero_phase(t, plate, cutoff_hz)
    boundary_f, _ = _zero_phase(t, boundary, cutoff_hz)
    com_f = kin[:, :3]
    acc = np.gradient(np.gradient(com_f, t, axis=0, edge_order=2), t, axis=0)
    dh_g = np.gradient(kin[:, 3:], t, axis=0, edge_order=2)
    net_force = mass * (acc - g)
    net_moment = np.cross(com_f - o, net_force) + dh_g
    unmeasured = np.hstack((net_force, net_moment)) - plate_f - boundary_f

    cfg = config or GrfHysteresisConfig(body_weight_n=mass * float(np.linalg.norm(g)))
    measured_cop = cop_pressure_trace(
        t, plate_f, origin=o, ground_z=ground_z, config=cfg, raw_fz_n=plate[:, 2]
    )
    unmeasured_cop = cop_pressure_trace(
        t, unmeasured, origin=o, ground_z=ground_z, config=cfg
    )
    return SinglePlateInference(
        t,
        (float(o[0]), float(o[1]), float(o[2])),
        com_f,
        acc,
        plate_f,
        unmeasured,
        measured_cop,
        unmeasured_cop,
        kin_prov,
        plate_prov,
    )


def _filter_operator(t: FloatArray, cutoff_hz: float) -> FloatArray:
    """Exact ``(N, N)`` matrix of the zero-phase filter applied per column."""
    n = t.size
    identity = np.eye(n)
    columns = []
    for start in range(0, n, 6):
        block = np.zeros((n, 6))
        width = min(6, n - start)
        block[:, :width] = identity[:, start : start + width]
        filtered, _ = _zero_phase(t, block, cutoff_hz)
        columns.append(filtered[:, :width])
    return np.hstack(columns)


def position_noise_force_gain(
    times_s: ArrayLike, total_mass_kg: float, *, cutoff_hz: float = 18.0
) -> FloatArray:
    """Inferred-force noise per metre of independent CoM position noise.

    The filter, the double derivative and the mass scaling are linear, so for
    white position noise of standard deviation ``sigma`` on one axis the
    inferred force on that axis has standard deviation ``gain[i] * sigma`` at
    sample ``i``. Postcondition: ``gain`` is finite, positive and ``(N,)``.
    """
    t = _times(times_s)
    mass = _positive(total_mass_kg, "total_mass_kg")
    _positive(cutoff_hz, "cutoff_hz")
    operator = _filter_operator(t, cutoff_hz)
    second = np.gradient(
        np.gradient(operator, t, axis=0, edge_order=2), t, axis=0, edge_order=2
    )
    gain = mass * np.linalg.norm(second, axis=1)
    if not np.all(np.isfinite(gain)) or np.any(gain <= 0.0):
        raise ValueError("noise gain is degenerate for this sampling")
    return gain


def plate_identifiability(
    configuration: str,
    foot_positions_m: ArrayLike,
    *,
    contact_model: str = "full_wrench",
    reference_position_m: ArrayLike = (0.0, 0.0, 0.0),
) -> LinearMapAudit:
    """Audit which per-foot wrench components a single plate identifies.

    ``foot_positions_m`` is ``(2, 3)``, measured foot first. With
    ``both_feet_on_plate`` the plate observes only the net wrench; with
    ``one_foot_on_plate`` it observes the first foot and Newton-Euler supplies
    the net, so the unknowns are ``[foot_1, foot_2]`` in the column order of
    ``bilateral_wrench_identifiability``.
    """
    if configuration not in CONFIGURATIONS:
        raise ValueError(f"configuration must be one of {CONFIGURATIONS}")
    if contact_model not in CONTACT_MODELS:
        raise ValueError(f"contact_model must be one of {CONTACT_MODELS}")
    build = (
        full_hand_wrench_map
        if contact_model == "full_wrench"
        else point_force_wrench_map
    )
    net = build(foot_positions_m, reference_position_m)
    if configuration == "one_foot_on_plate":
        per_foot = net.shape[1] // 2
        first = np.hstack((np.eye(per_foot), np.zeros((per_foot, per_foot))))
        net = np.vstack((first, net))
    return audit_linear_map(net)


def external_evidence_boundary(repository_root: str | Path) -> dict[str, Any]:
    """Return the validated external evidence status of inferred GRF and CoP.

    Raises ``ValueError`` when the reconciliation register fails validation,
    so an inferred trace never ships with an unchecked evidence claim.
    """
    root = Path(repository_root)
    load_and_validate_registry(root / REGISTRY_REL, repository_root=root)
    record = json.loads((root / REGISTRY_REL).read_text(encoding="utf-8"))
    topics = {topic["topic_id"]: topic for topic in record["topics"]}
    return {
        "inferred_wrench_evidence": "model_internal",
        "topics": {
            topic_id: {
                "resolution": topics[topic_id]["resolution"],
                "gaps": list(topics[topic_id]["gaps"]),
            }
            for topic_id in EVIDENCE_TOPICS
        },
    }
