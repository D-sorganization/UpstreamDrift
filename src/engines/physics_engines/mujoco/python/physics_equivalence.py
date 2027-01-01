"""Compiled-model physics fingerprint and appearance-only equivalence gate (#15259).

Guardrail 3.1 of the full-body fitting epic (panel th_0f1bc04c2198): a visual-only
change must leave the compiled MuJoCo plant untouched. This module reduces a
compiled ``MjModel`` to per-field SHA-256 digests of the physics arrays
(``qpos0``, body masses and inertias, joint ranges and the rest of
``model_fields``) plus a contact-pair signature, so two models built from a
legacy and an updated spec can be compared field by field. Visual geoms with
``contype == conaffinity == 0``, meshes and skins do not enter the fingerprint.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np

#: Compiled-model arrays that define the plant (kinematic tree, mass, joints).
_DEFAULT_MODEL_FIELDS: tuple[str, ...] = (
    "qpos0",
    "body_parentid",
    "body_pos",
    "body_quat",
    "body_mass",
    "body_inertia",
    "body_ipos",
    "body_iquat",
    "jnt_type",
    "jnt_bodyid",
    "jnt_axis",
    "jnt_pos",
    "jnt_limited",
    "jnt_range",
    "dof_damping",
    "dof_armature",
    "actuator_trnid",
    "actuator_gear",
    "actuator_ctrlrange",
)

CONTACT_PAIRS_FIELD = "contact_pairs"


@dataclass(frozen=True)
class PhysicsFingerprintSettings:
    """What the fingerprint hashes and at what float resolution."""

    model_fields: tuple[str, ...] = _DEFAULT_MODEL_FIELDS
    #: Decimal places floats are rounded to before hashing (absorbs last-bit noise).
    decimals: int = 12

    def __post_init__(self) -> None:
        """Reject settings under which the gate could not discriminate."""
        if not self.model_fields:
            raise ValueError("model_fields must name at least one compiled-model array")
        if isinstance(self.decimals, bool) or not isinstance(self.decimals, int):
            raise TypeError("decimals must be an int")
        if self.decimals < 0:
            raise ValueError("decimals must be non-negative")


DEFAULT_FINGERPRINT_SETTINGS = PhysicsFingerprintSettings()


@dataclass(frozen=True)
class PhysicsFingerprint:
    """Per-field digests and one combined digest of a compiled model's physics."""

    components: dict[str, str]
    digest: str


class AppearanceEquivalenceError(ValueError):
    """Raised when a change meant to be visual-only altered the compiled physics."""

    def __init__(self, fields: tuple[str, ...]) -> None:
        """Keep the differing field names for callers and list them in the message."""
        self.fields = fields
        super().__init__(
            "appearance-only change altered compiled physics in: " + ", ".join(fields)
        )


def _require_model(model: Any) -> None:
    import mujoco

    if not isinstance(model, mujoco.MjModel):
        raise TypeError(
            f"expected a compiled mujoco.MjModel, got {type(model).__name__}"
        )


def _array_digest(values: Any, decimals: int) -> str:
    array = np.asarray(values, dtype=np.float64)
    rounded = np.round(array, decimals) + 0.0
    hasher = hashlib.sha256(repr(rounded.shape).encode())
    hasher.update(np.ascontiguousarray(rounded).tobytes())
    return hasher.hexdigest()


def _geom_key(model: Any, geom: int, decimals: int) -> tuple[Any, ...]:
    import mujoco

    body = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom])
    )
    size = tuple(float(v) + 0.0 for v in np.round(model.geom_size[geom], decimals))
    return (body or "", int(model.geom_type[geom]), size)


def contact_pair_signature(
    model: Any, settings: PhysicsFingerprintSettings = DEFAULT_FINGERPRINT_SETTINGS
) -> tuple[tuple[Any, ...], ...]:
    """Return the sorted geom pairs that can collide, keyed by body, type and size.

    Covers bitmask-compatible collision geoms on different bodies plus explicit
    ``<pair>`` entries; visual geoms (``contype == conaffinity == 0``) never appear.
    """
    _require_model(model)
    contype, conaff = model.geom_contype, model.geom_conaffinity
    colliders = [g for g in range(model.ngeom) if contype[g] or conaff[g]]
    pairs: set[tuple[Any, ...]] = set()
    for index, first in enumerate(colliders):
        for second in colliders[index + 1 :]:
            same_body = model.geom_bodyid[first] == model.geom_bodyid[second]
            compatible = (contype[first] & conaff[second]) or (
                contype[second] & conaff[first]
            )
            if compatible and not same_body:
                keys = sorted((_geom_key(model, first, settings.decimals),
                               _geom_key(model, second, settings.decimals)))  # fmt: skip
                pairs.add(("bitmask", *keys))
    for first, second in zip(model.pair_geom1, model.pair_geom2, strict=True):
        keys = sorted((_geom_key(model, first, settings.decimals),
                       _geom_key(model, second, settings.decimals)))  # fmt: skip
        pairs.add(("explicit", *keys))
    return tuple(sorted(pairs))


def physics_fingerprint(
    model: Any, settings: PhysicsFingerprintSettings = DEFAULT_FINGERPRINT_SETTINGS
) -> PhysicsFingerprint:
    """Fingerprint a compiled model's physics; postcondition: digest is 64 hex chars."""
    _require_model(model)
    components = {
        name: _array_digest(getattr(model, name), settings.decimals)
        for name in settings.model_fields
    }
    signature = repr(contact_pair_signature(model, settings)).encode()
    components[CONTACT_PAIRS_FIELD] = hashlib.sha256(signature).hexdigest()
    combined = hashlib.sha256()
    for name in sorted(components):
        combined.update(f"{name}={components[name]};".encode())
    return PhysicsFingerprint(components=components, digest=combined.hexdigest())


def compare_physics(
    reference: Any,
    candidate: Any,
    settings: PhysicsFingerprintSettings = DEFAULT_FINGERPRINT_SETTINGS,
) -> tuple[str, ...]:
    """Return the fingerprint fields that differ between two compiled models, sorted."""
    ref = physics_fingerprint(reference, settings).components
    cand = physics_fingerprint(candidate, settings).components
    return tuple(sorted(name for name in ref if ref[name] != cand[name]))


def require_appearance_only_equivalence(
    reference: Any,
    candidate: Any,
    settings: PhysicsFingerprintSettings = DEFAULT_FINGERPRINT_SETTINGS,
) -> PhysicsFingerprint:
    """Raise AppearanceEquivalenceError unless both models share every physics field.

    Postcondition: the returned fingerprint is shared by ``reference`` and ``candidate``.
    """
    differing = compare_physics(reference, candidate, settings)
    if differing:
        raise AppearanceEquivalenceError(differing)
    return physics_fingerprint(reference, settings)
