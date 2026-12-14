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
faces): the hair shell's lowest vertex sits at z = 0.5245, the pinna is the only
skin at |y| >= 0.30 (206 vertices, z in 0.422..0.560, x in 0.106..0.195), and the
neck plane is the asset's own z = 0 floor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.shared.python.model_appearance.geometry import Array, Mesh

DEFAULT_HAIRLINE_Z_HEAD_LENGTHS = 0.62
DEFAULT_EAR_ABS_Y_HEAD_LENGTHS = 0.30
DEFAULT_NECK_RING_Z_HEAD_LENGTHS = 0.0
DEFAULT_FALLOFF_HEAD_LENGTHS = 0.08
# head_morph.py's largest single-control gain is 0.16 head lengths at a control
# limit of 0.2, about 0.032 per axis; three axes plus a permissive margin give the
# bound below, so a fitted face cannot displace the skin further than the artistic
# head the renderer already accepts.
DEFAULT_MAX_SHIFT_HEAD_LENGTHS = 0.08


@dataclass(frozen=True)
class IdentityBoundary:
    """Canonical-frame bands a photo fit may not move, in head lengths.

    Preconditions: every band is finite, the ear band and falloff are positive and
    the hairline clears the neck ring by more than the falloff, so a non-empty face
    keeps full authority.
    """

    hairline_z: float = DEFAULT_HAIRLINE_Z_HEAD_LENGTHS
    ear_abs_y: float = DEFAULT_EAR_ABS_Y_HEAD_LENGTHS
    neck_ring_z: float = DEFAULT_NECK_RING_Z_HEAD_LENGTHS
    falloff: float = DEFAULT_FALLOFF_HEAD_LENGTHS

    def __post_init__(self) -> None:
        for name in ("hairline_z", "ear_abs_y", "neck_ring_z", "falloff"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"head identity boundary {name} must be finite")
        if self.falloff <= 0.0 or self.ear_abs_y <= 0.0:
            raise ValueError("boundary needs a positive ear band and falloff")
        if self.hairline_z - self.neck_ring_z <= self.falloff:
            raise ValueError("boundary leaves no face between hairline and neck ring")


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

    1.0 on the face, 0.0 on the hairline, both ears and the neck ring, falling off
    smoothly in between so the permitted region carries no hard ridge.
    Postcondition: one finite weight in [0, 1] per vertex.
    """
    points = _vectors("head bind positions", bind, 2)
    z = points[:, 2]
    scalp = 1.0 - _smoothstep(
        boundary.hairline_z - boundary.falloff, boundary.hairline_z, z
    )
    throat = _smoothstep(
        boundary.neck_ring_z, boundary.neck_ring_z + boundary.falloff, z
    )
    pinna = 1.0 - _smoothstep(
        boundary.ear_abs_y - boundary.falloff, boundary.ear_abs_y, np.abs(points[:, 1])
    )
    return scalp * throat * pinna


@dataclass(frozen=True)
class HeadIdentity:
    """Masked per-vertex bind-position deltas of one fitted face.

    Preconditions: ``deltas`` holds one finite vector per ``bind`` vertex, no vertex
    moves further than ``max_shift`` head lengths, and the sealed boundary vertices do
    not move at all. Postcondition: applying the identity preserves vertex count and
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
