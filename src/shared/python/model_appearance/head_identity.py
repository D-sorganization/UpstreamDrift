"""Bounded face-identity deltas on the canonical head mesh (#16719 NecroMatcher Phase 1).

Phase 1 fits a photograph onto UpstreamDrift's own head topology instead of
importing a third-party face model: vertex order, UVs and skinning weights stay
exactly as published, and identity is carried only by per-vertex bind-position
deltas, in head lengths, in the canonical frame of :mod:`head` (x forward, y
left, z up, neck plane at z = 0, skin vertex at z = 1). This slice is that
representation plus its QC metric; the multi-view least-squares solver, the
MediaPipe/SFace adapters and the out-of-process Blender albedo bake are the next
steps of the phase, and nothing here reads a photograph, a checkpoint or any
GPL/AGPL MakeHuman or MPFB2 code.

Two contracts make the representation safe to fit permissively.
:func:`face_weights` seals the hairline, both ears and the neck ring, so a fit
cannot tear the neck seam, lift the scalp off the hair shell or move cartilage no
photo shows squarely, and :class:`HeadIdentity` caps every vertex offset, so an
ill-conditioned fit degrades into a reported residual instead of a spiked mesh.

Boundary defaults are measured on the pinned asset (4307 skin vertices, 8610
faces): the hair shell's lowest vertex sits at z = 0.5245 and the pinna is the
only skin at |y| >= 0.30 (206 vertices, z in 0.422..0.560, x in 0.106..0.195).

The neck seal is not the asset's z = 0 floor. The exported head model's base is
held inside the skin's neck by ``body_skin_export.narrow_head_base``, which acts
on every vertex under its height plane and under its sloped jaw line, a band that
reaches about 0.45 head lengths up the back of the skull. A fit that moved those
vertices, or carried a face vertex into that band, would change what the hold
produces and void the measured head-turn margins (#16719 option A). So the seal
is the region under ``neck_ring_z - neck_slope * x`` or under ``neck_floor_z``,
the face fit has no authority there, and :class:`HeadIdentity` rejects any delta
that carries a vertex into it. The defaults cover the hold of the shipped export
settings for every head at least ``DEFAULT_HEAD_LENGTH_M`` (0.2429 m) long; a
shorter head needs :meth:`IdentityBoundary.sealing_hold`, and then keeps less
authority over the chin. With the defaults the menton keeps a weight of 0.94 and
the mouth band keeps full authority.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from src.shared.python.model_appearance.geometry import Array, Mesh

DEFAULT_HAIRLINE_Z_HEAD_LENGTHS = 0.62
DEFAULT_EAR_ABS_Y_HEAD_LENGTHS = 0.30
DEFAULT_FALLOFF_HEAD_LENGTHS = 0.08
# The neck seal covers narrow_head_base's hold for heads of at least 0.2429 m
# (head.DEFAULT_HEAD_LENGTH_M) under the shipped export settings: jaw line 0.06 m
# at a slope of 0.5, base height 0.02 m, so 0.06 / 0.2429 = 0.2470 and
# 0.02 / 0.2429 = 0.0823 head lengths, each raised by about 0.003 head lengths
# (0.7 mm) of margin. The seal tests pin these against the settings file.
DEFAULT_NECK_RING_Z_HEAD_LENGTHS = 0.25
DEFAULT_NECK_SLOPE = 0.5
DEFAULT_NECK_FLOOR_Z_HEAD_LENGTHS = 0.085
# The neck ramp is short so the menton, 0.017 head lengths over the floor, keeps
# its authority; no vertex can be carried into the seal whatever the ramp.
DEFAULT_NECK_FALLOFF_HEAD_LENGTHS = 0.02
SEAL_MARGIN_HEAD_LENGTHS = 0.003
# head_morph.py's largest single-control gain is 0.16 head lengths at a control
# limit of 0.2, about 0.032 per axis; three axes plus a permissive margin give the
# bound below, so a fitted face cannot displace the skin further than the artistic
# head the renderer already accepts.
DEFAULT_MAX_SHIFT_HEAD_LENGTHS = 0.08


class HeadBaseHold(Protocol):
    """The export settings ``narrow_head_base`` reads, in metres."""

    @property
    def head_base_height_m(self) -> float:
        """Height above the neck joint below which the base is held, in metres."""

    @property
    def head_base_jaw_height_m(self) -> float:
        """Height of the jaw line above the neck joint on the neck axis, in metres."""

    @property
    def head_base_jaw_slope(self) -> float:
        """Drop of the jaw line per metre forward (+x), dimensionless."""

    @property
    def head_base_flare_m(self) -> float:
        """Band below the jaw line over which the hold lets go, in metres."""


_BOUNDARY_FIELDS = (
    "hairline_z",
    "ear_abs_y",
    "neck_ring_z",
    "falloff",
    "neck_slope",
    "neck_floor_z",
    "neck_falloff",
)


@dataclass(frozen=True)
class IdentityBoundary:
    """Canonical-frame bands a photo fit may not move, in head lengths.

    The neck seal is the region on or under the plane ``neck_ring_z - neck_slope
    * x`` or on or under the floor ``neck_floor_z``. Preconditions: every field is
    finite, the ear band and both falloffs are positive, the slope is not negative
    and the hairline clears the seal on the axis by more than both falloffs, so a
    non-empty face keeps full authority.
    """

    hairline_z: float = DEFAULT_HAIRLINE_Z_HEAD_LENGTHS
    ear_abs_y: float = DEFAULT_EAR_ABS_Y_HEAD_LENGTHS
    neck_ring_z: float = DEFAULT_NECK_RING_Z_HEAD_LENGTHS
    falloff: float = DEFAULT_FALLOFF_HEAD_LENGTHS
    neck_slope: float = DEFAULT_NECK_SLOPE
    neck_floor_z: float = DEFAULT_NECK_FLOOR_Z_HEAD_LENGTHS
    neck_falloff: float = DEFAULT_NECK_FALLOFF_HEAD_LENGTHS

    def __post_init__(self) -> None:
        for name in _BOUNDARY_FIELDS:
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"head identity boundary {name} must be finite")
        if min(self.falloff, self.neck_falloff, self.ear_abs_y) <= 0.0:
            raise ValueError("boundary needs a positive ear band and falloffs")
        if self.neck_slope < 0.0:
            raise ValueError("boundary neck slope must not be negative")
        seal = max(self.neck_ring_z, self.neck_floor_z)
        if self.hairline_z - seal <= self.falloff + self.neck_falloff:
            raise ValueError("boundary leaves no face between hairline and neck seal")

    @classmethod
    def sealing_hold(
        cls,
        head_length_m: float,
        hold: HeadBaseHold,
        margin: float = SEAL_MARGIN_HEAD_LENGTHS,
    ) -> IdentityBoundary:
        """The default boundary with its neck seal over ``hold`` at this length.

        Preconditions: a positive finite head length and a finite non-negative
        margin. Postcondition: :meth:`seals_hold` is true for ``head_length_m``.
        """
        _check_length(head_length_m)
        if not math.isfinite(margin) or margin < 0.0:
            raise ValueError("seal margin must be finite and not negative")
        return cls(
            neck_ring_z=hold.head_base_jaw_height_m / head_length_m + margin,
            neck_slope=hold.head_base_jaw_slope,
            neck_floor_z=hold.head_base_height_m / head_length_m + margin,
        )

    def seals_hold(self, head_length_m: float, hold: HeadBaseHold) -> bool:
        """Whether every vertex ``hold`` acts on at this length lies in the seal.

        The hold acts under its height plane and, with a positive flare, under its
        jaw line; both scale to head lengths by ``1 / head_length_m``, so a seal
        that covers one head covers every longer head too.
        """
        _check_length(head_length_m)
        floor_ok = self.neck_floor_z >= hold.head_base_height_m / head_length_m
        if hold.head_base_flare_m <= 0.0:
            return bool(floor_ok)
        jaw = hold.head_base_jaw_height_m / head_length_m
        line_ok = self.neck_ring_z >= jaw and self.neck_slope == float(
            hold.head_base_jaw_slope
        )
        return bool(floor_ok and line_ok)

    def seal_z(self, points: Array) -> Array:
        """Height of the neck seal under each ``(N, 3)`` point, in head lengths."""
        ring = self.neck_ring_z - self.neck_slope * points[:, 0]
        return np.maximum(ring, self.neck_floor_z)


def _check_length(head_length_m: float) -> None:
    """Reject a head length the seal cannot be scaled by."""
    if not math.isfinite(head_length_m) or head_length_m <= 0.0:
        raise ValueError("head length must be positive and finite")


def _smoothstep(low: float, high: float, value: Array) -> Array:
    """Hermite ramp from 0.0 at ``low`` to 1.0 at ``high``, flat beyond both."""
    t = np.clip((value - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _vectors(name: str, value: object, ndim: int, finite: bool = True) -> Array:
    """An array of 3-vectors; ``finite`` False admits the NaN rows of occlusion."""
    out = np.asarray(value, dtype=float)
    usable = np.isfinite(out).all() if finite else True
    if out.ndim != ndim or out.shape[-1] != 3 or not usable:
        raise ValueError(f"{name} must be an array of 3-vectors")
    return out


def face_weights(
    bind: object, boundary: IdentityBoundary = IdentityBoundary()
) -> NDArray[np.float64]:
    """Per-vertex authority of a photo fit over the canonical bind positions.

    1.0 on the face, 0.0 on the hairline, both ears and the neck seal, falling off
    smoothly in between so the permitted region carries no hard ridge.
    Postcondition: one finite weight in [0, 1] per vertex.
    """
    points = _vectors("head bind positions", bind, 2)
    z = points[:, 2]
    scalp = 1.0 - _smoothstep(
        boundary.hairline_z - boundary.falloff, boundary.hairline_z, z
    )
    throat = _smoothstep(0.0, boundary.neck_falloff, z - boundary.seal_z(points))
    pinna = 1.0 - _smoothstep(
        boundary.ear_abs_y - boundary.falloff, boundary.ear_abs_y, np.abs(points[:, 1])
    )
    return scalp * throat * pinna


@dataclass(frozen=True)
class HeadIdentity:
    """Masked per-vertex bind-position deltas of one fitted face.

    Preconditions: ``deltas`` holds one finite vector per ``bind`` vertex, no vertex
    moves further than ``max_shift`` head lengths, the sealed boundary vertices do
    not move at all and no moved vertex lands inside the neck seal. Postcondition: applying the identity preserves vertex count and
    order, so UVs and skinning weights still index the same vertices.
    """

    bind: Array
    deltas: NDArray[np.float64]
    boundary: IdentityBoundary = IdentityBoundary()
    max_shift: float = DEFAULT_MAX_SHIFT_HEAD_LENGTHS

    def __post_init__(self) -> None:
        bind = _vectors("head bind positions", self.bind, 2)
        deltas = np.asarray(self.deltas, dtype=float)
        if deltas.shape != bind.shape:
            raise ValueError(
                f"head identity deltas must be {bind.shape}, got {deltas.shape}"
            )
        if not np.isfinite(deltas).all():
            raise ValueError("head identity deltas must be finite")
        if not math.isfinite(self.max_shift) or self.max_shift <= 0.0:
            raise ValueError("head identity shift bound must be positive and finite")
        reach = float(np.linalg.norm(deltas, axis=1).max(initial=0.0))
        if reach > self.max_shift:
            raise ValueError(
                f"head identity moves a vertex past its {self.max_shift} bound "
                f"(worst {reach:.4f} head lengths)"
            )
        sealed = face_weights(bind, self.boundary) == 0.0
        if np.any(deltas[sealed] != 0.0):
            raise ValueError(
                "head identity moves hairline, ear or neck vertices: "
                f"{int(sealed.sum())} sealed vertices must hold their bind position"
            )
        if largest_safe_scale(bind, deltas, self.boundary) < 1.0:
            raise ValueError(
                "head identity carries a vertex into the neck seal, where the "
                "exported head base is held"
            )

    @classmethod
    def flat(
        cls,
        bind: object,
        boundary: IdentityBoundary = IdentityBoundary(),
        max_shift: float = DEFAULT_MAX_SHIFT_HEAD_LENGTHS,
    ) -> HeadIdentity:
        """The identity that leaves the canonical head exactly as published."""
        points = _vectors("head bind positions", bind, 2)
        return cls(points, np.zeros_like(points), boundary, max_shift)


# Halvings bound the safe-scale search: 64 resolve t to 2**-64 of its bracket.
_SAFE_SCALE_BISECTIONS = 64


def largest_safe_scale(
    bind: object, deltas: object, boundary: IdentityBoundary = IdentityBoundary()
) -> float:
    """The largest ``t`` in [0, 1] keeping every ``bind + t * deltas`` off the seal.

    The permitted region, on or over both the sloped neck plane and the floor, is
    an intersection of two half-spaces, so it is convex and each straight push
    leaves it at most once; ``t`` is the first exit over all rows, or 1.0 when
    none exits. A bind vertex already inside the seal must not move at all.
    Preconditions: matching ``(N, 3)`` finite arrays. Postcondition: a float in
    [0, 1] for which ``bind + t * deltas`` is on or over the seal for moved rows.
    """
    points = _vectors("head bind positions", bind, 2)
    push = _vectors("head identity deltas", deltas, 2)
    if push.shape != points.shape:
        raise ValueError("bind and deltas must have the same shape")
    moving = np.any(push != 0.0, axis=1)
    if not moving.any():
        return 1.0
    p, d = points[moving], push[moving]
    slope = boundary.neck_slope
    clear = np.stack(
        [
            p[:, 2] - boundary.neck_ring_z + slope * p[:, 0],
            p[:, 2] - boundary.neck_floor_z,
        ]
    )
    rate = np.stack([d[:, 2] + slope * d[:, 0], d[:, 2]])
    if np.any(clear < 0.0) or _crosses_seal(p, d, 0.0, boundary):
        return 0.0
    if not _crosses_seal(p, d, 1.0, boundary):
        return 1.0
    leaving = rate < 0.0
    exits = np.full(clear.shape, np.inf)
    np.divide(clear, -rate, out=exits, where=leaving)
    scale = min(1.0, float(exits.min()))
    if not _crosses_seal(p, d, scale, boundary):
        return scale
    return _bisect_safe_scale(p, d, scale, boundary)


def _bisect_safe_scale(
    points: Array, deltas: Array, crossing: float, boundary: IdentityBoundary
) -> float:
    """Largest safe ``t`` in ``[0, crossing)`` found in at most 64 halvings.

    Rounding can leave the analytic exit still reading as a crossing, and a slow
    or exactly zero exit rate makes the first safe float lie millions of ULPs
    lower (#16719 review), so a one-ULP backoff does not terminate in practice.
    Precondition: ``t = 0`` is safe and ``crossing`` is not. Postcondition: the
    returned ``t`` is safe; the search stops once no float lies strictly between
    the bracket ends or after ``_SAFE_SCALE_BISECTIONS`` halvings.
    """
    safe = 0.0
    for _ in range(_SAFE_SCALE_BISECTIONS):
        mid = 0.5 * (safe + crossing)
        if not safe < mid < crossing:
            break
        if _crosses_seal(points, deltas, mid, boundary):
            crossing = mid
        else:
            safe = mid
    return safe


def _crosses_seal(
    points: Array, deltas: Array, scale: float, boundary: IdentityBoundary
) -> bool:
    """Whether any ``points + scale * deltas`` lands strictly under the seal."""
    moved = points + scale * deltas
    return bool(np.any(moved[:, 2] < boundary.seal_z(moved)))


def apply_identity(identity: HeadIdentity) -> Array:
    """Bind positions with the masked identity applied, vertex order kept."""
    return identity.bind + identity.deltas


def apply_identity_to_mesh(mesh: Mesh, identity: HeadIdentity) -> Mesh:
    """The canonical mesh carrying a fitted face; its topology is untouched.

    Precondition: ``mesh`` is the mesh the identity was fitted on. Postcondition:
    vertex count, vertex order and face indices are unchanged, so UVs and skinning
    weights written against the canonical mesh stay valid.
    """
    if not np.array_equal(mesh.vertices, identity.bind):
        raise ValueError("head identity was not fitted on this mesh's bind positions")
    return Mesh(apply_identity(identity), mesh.faces.copy())


def landmark_rms(predicted: object, observed: object, norm: float = 1.0) -> float:
    """Root-mean-square landmark error, normalised by a face-box length.

    Occluded landmarks (a non-finite row either side) are skipped rather than fitted
    to, which is what a pose-matched held-out side view needs. Preconditions: matching
    ``(L, 3)`` shapes, at least one visible pair and a positive finite ``norm``.
    Postcondition: a finite non-negative float.
    """
    pred = _vectors("predicted landmarks", predicted, 2, finite=False)
    obs = _vectors("observed landmarks", observed, 2, finite=False)
    if pred.shape != obs.shape:
        raise ValueError(
            f"landmark sets disagree in shape: {pred.shape} against {obs.shape}"
        )
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError("landmark norm must be a positive finite face-box length")
    visible = np.isfinite(pred).all(axis=1) & np.isfinite(obs).all(axis=1)
    if not visible.any():
        raise ValueError("no visible landmark pair to score")
    error = pred[visible] - obs[visible]
    return float(np.sqrt(np.mean(np.sum(error * error, axis=1))) / norm)
