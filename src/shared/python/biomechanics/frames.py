"""Grip-hub reference-frame engine (#16082 PR-B2, panel th_f5086f9eb4f5).

One orthonormal frame engine expresses every force, torque and kinematic
series about a single grip-hub moment origin ``O_h`` in two frames:

* ``ISP_FRAME`` -- MacKenzie & Nesbit "in, out, and about" instantaneous swing
  plane (the osculating plane of the clubhead path).  Axes are
  ``in_path_tangent`` (``v/|v|``), ``in_plane_inward`` (toward the centre of
  curvature) and ``out_of_plane`` (``(v x a)/|v x a|``); a torque component
  on ``out_of_plane`` is the moment "about" the plane normal.
* ``CLUB_FRAME`` -- club-based frame: ``shaft_axis`` (grip to head),
  ``toe_heel`` (``face_normal x shaft_axis``) and ``face_normal``
  (orthogonalised against the shaft).

Conventions (shared interface freeze): SI units, world-frame inputs,
``dt <= 1/60 s``, rotation matrices whose columns are the frame axes in world
coordinates with ``R^T R = I`` and ``det R = +1`` to ``1e-10``.

The global functional swing plane (FSP, a single best-fit plane of the
clubhead trace) is kept strictly separate from the per-sample ISP.  Where the
ISP is undefined -- stationary address or near-zero curvature
``||v x a|| < eps`` -- ``isp_valid`` is ``False`` and every ISP quantity is
NaN; no vector is fabricated.  The club frame, FSP and world clubhead trace
are unaffected.

Wrench transport to ``O_h`` is delegated to
:func:`force_overlay.conversions.move_wrench_point` (``tau_h = tau_P +
(p_P - O_h) x F``); no second transport routine lives here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.shared.python.biomechanics.swing_plane_analysis import fit_plane
from src.shared.python.force_overlay.contracts import OverlayWrench, WrenchKind
from src.shared.python.force_overlay.conversions import move_wrench_point

Arr = NDArray[np.float64]

ISP_FRAME = "mackenzie_nesbit_isp"
CLUB_FRAME = "club"
QUANTITIES: tuple[str, ...] = (
    "force_n",
    "torque_nm",
    "velocity_m_s",
    "acceleration_m_s2",
)
MAX_DT_S = 1.0 / 60.0
ORTHONORMAL_TOL = 1e-10
_DT_SLACK_S = 1e-12

__all__ = [
    "CLUB_FRAME",
    "ClubKinematics",
    "ClubWrench",
    "ISP_FRAME",
    "MAX_DT_S",
    "QUANTITIES",
    "FrameSeries",
    "ReferenceFrameDTO",
    "build_club_frame",
    "build_isp_frame",
    "compute_reference_frames",
]


def _frozen(arr: Arr) -> Arr:
    arr.flags.writeable = False
    return arr


def _as_series(value: ArrayLike, name: str, n: int | None = None) -> Arr:
    """Return ``value`` as a finite float64 ``(n, 3)`` array (precondition)."""
    arr = np.array(value, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or (n is not None and arr.shape[0] != n):
        want = f"({n}, 3)" if n is not None else "(N, 3)"
        raise ValueError(f"{name} must have shape {want}, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _unit_rows(vec: Arr) -> tuple[Arr, Arr]:
    """Return row-wise unit vectors and norms (rows with zero norm become NaN)."""
    norm = np.linalg.norm(vec, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return vec / norm[:, None], norm


@dataclass(frozen=True)
class FrameSeries:
    """Per-sample orthonormal frame; ``rotations[i]`` columns are axes in world.

    Invariant: valid samples satisfy ``R^T R = I`` and ``det R = +1`` within
    :data:`ORTHONORMAL_TOL`; invalid samples are entirely NaN.
    """

    name: str
    axis_labels: tuple[str, str, str]
    rotations: Arr
    valid: NDArray[np.bool_]

    def __post_init__(self) -> None:
        rot = np.array(self.rotations, dtype=np.float64)
        valid = np.array(self.valid, dtype=bool)
        if rot.ndim != 3 or rot.shape[1:] != (3, 3) or valid.shape != rot.shape[:1]:
            raise ValueError("rotations must be (N, 3, 3) with a matching (N,) mask")
        if not np.isnan(rot[~valid]).all():
            raise ValueError("invalid samples must be NaN, never fabricated")
        good = rot[valid]
        if not np.all(np.isfinite(good)):
            raise ValueError("valid rotations must be finite")
        gram = np.einsum("nji,njk->nik", good, good) - np.eye(3)
        if good.size and float(np.max(np.abs(gram))) > ORTHONORMAL_TOL:
            raise ValueError("rotations are not orthonormal (R^T R != I)")
        if good.size and float(np.max(np.abs(np.linalg.det(good) - 1.0))) > (
            ORTHONORMAL_TOL
        ):
            raise ValueError("rotations must be right-handed (det R = +1)")
        object.__setattr__(self, "rotations", _frozen(rot))
        object.__setattr__(self, "valid", _frozen(valid))

    def express(self, vectors_world: ArrayLike) -> Arr:
        """World vectors -> frame components ``R^T v`` (NaN where invalid)."""
        vec = np.asarray(vectors_world, dtype=np.float64)
        return _frozen(np.einsum("nji,nj->ni", self.rotations, vec))

    def to_world(self, vectors_local: ArrayLike) -> Arr:
        """Frame components -> world vectors ``R v`` (NaN where invalid)."""
        vec = np.asarray(vectors_local, dtype=np.float64)
        return _frozen(np.einsum("nij,nj->ni", self.rotations, vec))


def _stack_frame(name: str, labels: tuple[str, str, str], axes: tuple) -> FrameSeries:
    rot = np.stack(axes, axis=2)
    valid = np.all(np.isfinite(rot), axis=(1, 2))
    rot[~valid] = np.nan
    return FrameSeries(name, labels, rot, valid)


def build_club_frame(shaft_axis: ArrayLike, face_normal: ArrayLike) -> FrameSeries:
    """Club frame from the shaft axis and a (possibly lofted) face normal.

    Precondition: the face normal is never parallel to the shaft.
    Postcondition: every sample is valid and orthonormal.
    """
    shaft = _as_series(shaft_axis, "shaft_axis")
    face = _as_series(face_normal, "face_normal", shaft.shape[0])
    e1, shaft_norm = _unit_rows(shaft)
    if np.any(shaft_norm <= 0.0):
        raise ValueError("shaft_axis rows must be non-zero")
    e3, face_norm = _unit_rows(face - np.sum(face * e1, axis=1)[:, None] * e1)
    if np.any(face_norm <= 1e-9 * np.linalg.norm(face, axis=1)):
        raise ValueError("face_normal must not be parallel to shaft_axis")
    e2 = np.cross(e3, e1)
    return _stack_frame(
        CLUB_FRAME, ("shaft_axis", "toe_heel", "face_normal"), (e1, e2, e3)
    )


def build_isp_frame(
    velocity_m_s: ArrayLike, acceleration_m_s2: ArrayLike, *, eps: float = 1e-6
) -> FrameSeries:
    """MacKenzie & Nesbit ISP (osculating-plane) frame of the clubhead path.

    A sample is valid only when ``||v x a|| >= eps`` (m^2/s^3); otherwise the
    frame is NaN (address, straight-line or reversal singularities).
    """
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps!r}")
    vel = _as_series(velocity_m_s, "velocity_m_s")
    acc = _as_series(acceleration_m_s2, "acceleration_m_s2", vel.shape[0])
    binormal = np.cross(vel, acc)
    n_hat, curvature = _unit_rows(binormal)
    t_hat, _ = _unit_rows(vel)
    ok = curvature >= eps
    n_hat[~ok] = np.nan
    t_hat[~ok] = np.nan
    inward = np.cross(n_hat, t_hat)
    return _stack_frame(
        ISP_FRAME,
        ("in_path_tangent", "in_plane_inward", "out_of_plane"),
        (t_hat, inward, n_hat),
    )


@dataclass(frozen=True)
class ReferenceFrameDTO:
    """Frame-keyed, read-only results; consumers do no physics math.

    ``series(frame, quantity)`` returns ``(N, 3)`` components in that frame,
    with NaN rows wherever the frame is invalid (``isp_valid`` for the ISP).
    """

    times_s: Arr
    isp_valid: NDArray[np.bool_]
    origin_m: Arr
    origin_torque_world_nm: Arr
    clubhead_world_m: Arr
    fsp_normal: Arr
    fsp_centroid_m: Arr
    _labels: Mapping[str, tuple[str, str, str]]
    _series: Mapping[str, Mapping[str, Arr]]

    @property
    def frame_names(self) -> tuple[str, ...]:
        """Frames available, ISP first."""
        return tuple(self._series)

    def axis_labels(self, frame: str) -> tuple[str, str, str]:
        """Axis labels of ``frame``; raises ``KeyError`` if unknown."""
        if frame not in self._labels:
            raise KeyError(f"unknown frame {frame!r}; have {self.frame_names}")
        return self._labels[frame]

    def series(self, frame: str, quantity: str) -> Arr:
        """``(N, 3)`` components of ``quantity`` in ``frame`` (read-only)."""
        per_frame = self._series.get(frame)
        if per_frame is None:
            raise KeyError(f"unknown frame {frame!r}; have {self.frame_names}")
        if quantity not in per_frame:
            raise KeyError(f"unknown quantity {quantity!r}; have {QUANTITIES}")
        return per_frame[quantity]


def _check_times(times_s: ArrayLike) -> Arr:
    times = np.array(times_s, dtype=np.float64)
    if times.ndim != 1 or times.size < 3 or not np.all(np.isfinite(times)):
        raise ValueError("times_s must be a finite 1-D array with >= 3 samples")
    dt = np.diff(times)
    if np.any(dt <= 0.0):
        raise ValueError("times_s must be strictly increasing")
    if float(np.max(dt)) > MAX_DT_S + _DT_SLACK_S:
        raise ValueError(f"max dt {float(np.max(dt)):.6g} s exceeds 1/60 s (60 fps)")
    return times


def _torque_about_hub(force: Arr, torque: Arr, point: Arr, hub: Arr) -> Arr:
    """Transport each sample's wrench to ``O_h`` via the shared mover."""
    out = np.empty_like(torque)
    for i in range(force.shape[0]):
        wrench = OverlayWrench(
            kind=WrenchKind.GRIP,
            label="grip:net",
            body="club",
            point_m=tuple(point[i]),
            force_n=tuple(force[i]),
            torque_nm=tuple(torque[i]),
            source="biomechanics.frames",
        )
        out[i] = move_wrench_point(wrench, tuple(hub[i])).torque_nm
    return out


@dataclass(frozen=True)
class ClubKinematics:
    """World-frame club kinematics sampled on one timestamp grid (SI units)."""

    times_s: ArrayLike
    grip_hub_m: ArrayLike
    clubhead_m: ArrayLike
    clubhead_velocity_m_s: ArrayLike
    clubhead_acceleration_m_s2: ArrayLike
    shaft_axis: ArrayLike
    face_normal: ArrayLike


@dataclass(frozen=True)
class ClubWrench:
    """Net wrench on the club: force and free torque about ``point_m`` (world)."""

    force_n: ArrayLike
    torque_nm: ArrayLike
    point_m: ArrayLike


def compute_reference_frames(
    kinematics: ClubKinematics,
    wrench: ClubWrench,
    *,
    fsp_mask: ArrayLike | None = None,
    isp_eps: float = 1e-6,
) -> ReferenceFrameDTO:
    """Express the club wrench (about ``O_h``) and clubhead kinematics in both frames.

    ``wrench.torque_nm`` is the free torque about ``wrench.point_m``; it is
    moved exactly to the grip hub ``kinematics.grip_hub_m``.  ``fsp_mask``
    selects the downswing samples for the global FSP fit (default: all).
    """
    times = _check_times(kinematics.times_s)
    n = times.size
    s: dict[str, Any] = {
        key: _as_series(val, key, n)
        for key, val in (
            ("grip_hub_m", kinematics.grip_hub_m),
            ("clubhead_m", kinematics.clubhead_m),
            ("velocity_m_s", kinematics.clubhead_velocity_m_s),
            ("acceleration_m_s2", kinematics.clubhead_acceleration_m_s2),
            ("force_n", wrench.force_n),
            ("torque_nm", wrench.torque_nm),
            ("wrench_point_m", wrench.point_m),
        )
    }
    mask = np.ones(n, bool) if fsp_mask is None else np.asarray(fsp_mask, bool)
    if mask.shape != (n,) or mask.sum() < 3:
        raise ValueError("fsp_mask must be shape (N,) selecting >= 3 samples")
    centroid, normal = fit_plane(s["clubhead_m"][mask])
    s["torque_nm"] = _torque_about_hub(
        s["force_n"], s["torque_nm"], s["wrench_point_m"], s["grip_hub_m"]
    )
    frames = (
        build_isp_frame(s["velocity_m_s"], s["acceleration_m_s2"], eps=isp_eps),
        build_club_frame(kinematics.shaft_axis, kinematics.face_normal),
    )
    if frames[1].rotations.shape[0] != n:
        raise ValueError(f"shaft_axis/face_normal must have shape ({n}, 3)")
    series = {
        f.name: MappingProxyType({q: f.express(s[q]) for q in QUANTITIES})
        for f in frames
    }
    return ReferenceFrameDTO(
        times_s=_frozen(times),
        isp_valid=frames[0].valid,
        origin_m=_frozen(s["grip_hub_m"]),
        origin_torque_world_nm=_frozen(s["torque_nm"]),
        clubhead_world_m=_frozen(s["clubhead_m"]),
        fsp_normal=_frozen(np.asarray(normal, dtype=np.float64)),
        fsp_centroid_m=_frozen(np.asarray(centroid, dtype=np.float64)),
        _labels=MappingProxyType({f.name: f.axis_labels for f in frames}),
        _series=MappingProxyType(series),
    )
