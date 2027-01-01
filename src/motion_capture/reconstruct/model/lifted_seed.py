"""WP-2 monocular lifted-3D IK seed (#16390).

A clean-weight 2-D-to-3-D lifter (MotionBERT-style, fine-tuned on synthetic
MuJoCo or consented data) returns root-relative 3-D joints in its own units:
monocular lifting has no metric scale and no world translation. This adapter
turns that output into fail-closed inputs for :func:`fit.fit_trajectory`:

* the lifter weight must re-pass :func:`audit_weight_provenance`, so a
  hand-built record naming H36M, AMASS, SMPL, GVHMR or WHAM is refused;
* joints are root-relative to ``mid_hip``; a frame with observed joints but no
  observed root is refused rather than guessed;
* metric scale is one scalar, the median of reference-to-lifted bone-length
  ratios, refused when too few bones are seen or any bone's ratio strays
  more than :data:`MAX_SCALE_SPREAD` from it;
* unobserved joints and unmapped landmarks stay ``NaN`` with weight 0;
* every seed is badged ``model_scenario`` / ``ik_seed_pose`` under ADR 0041.

Checks raise explicitly, so ``python -O`` keeps them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import numpy.typing as npt

from ...markerless_output_contract import (
    MODEL_SCENARIO,
    WP2_COACHING,
    ModelScenarioClaim,
)
from ...weight_provenance import WeightProvenance, audit_weight_provenance

Array = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]

SCOPE = "ik_seed_pose"
ROOT_JOINT = "mid_hip"
ROOT_TOLERANCE = 1.0e-6  # lifter units; lifters emit the root at the origin
MIN_SCALE_BONES = 3
MAX_SCALE_SPREAD = 0.15  # largest bone-ratio deviation from the median scale


class LiftedSeedError(ValueError):
    """A lifted-3D seed broke its precondition or scale contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise LiftedSeedError(message)


def _real_array(value: Any, name: str, ndim: int) -> Array:
    _require(
        isinstance(value, np.ndarray)
        and value.dtype.kind in "fiu"
        and value.ndim == ndim,
        f"{name} must be a real {ndim}-D ndarray",
    )
    return np.array(value, dtype=np.float64, copy=True)


def _positive_real(value: Any, name: str) -> float:
    _require(
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_)),
        f"{name} must be a real number",
    )
    out = float(value)
    _require(
        bool(np.isfinite(out)) and out > 0.0, f"{name} must be finite and positive"
    )
    return out


@dataclass(frozen=True)
class LiftedSeed:
    """Root-relative lifted joints for one clip, badged non-authoritative."""

    fps: float
    joint_names: tuple[str, ...]
    joints_rel: Array  # (T, J, 3) lifter units; NaN where unobserved
    confidence: Array  # (T, J) in [0, 1]; 0 where unobserved
    lifter: WeightProvenance
    provenance_tag: str = MODEL_SCENARIO
    authoritative: bool = False

    def __post_init__(self) -> None:
        """Validate badge, lifter provenance and arrays; store read-only copies."""
        ModelScenarioClaim(WP2_COACHING, SCOPE, self.provenance_tag, self.authoritative)
        _require(
            isinstance(self.lifter, WeightProvenance), "lifter must be WeightProvenance"
        )
        audit_weight_provenance(
            **{f.name: getattr(self.lifter, f.name) for f in fields(self.lifter)}
        )
        fps = _positive_real(self.fps, "fps")
        names = tuple(self.joint_names)
        _require(
            all(isinstance(n, str) and n for n in names)
            and len(set(names)) == len(names),
            "joint_names must be unique non-empty strings",
        )
        _require(
            ROOT_JOINT in names, f"joint_names must include the root {ROOT_JOINT!r}"
        )
        joints = _real_array(self.joints_rel, "joints_rel", 3)
        conf = _real_array(self.confidence, "confidence", 2)
        _require(
            joints.shape[0] >= 1 and joints.shape[1:] == (len(names), 3),
            "joints_rel must be (frames, joints, 3)",
        )
        _require(conf.shape == joints.shape[:2], "confidence must be (frames, joints)")
        _require(
            bool(np.all(np.isfinite(conf)) and np.all((conf >= 0) & (conf <= 1))),
            "confidence must be finite and in [0, 1]",
        )
        seen = conf > 0
        _require(
            bool(np.all(np.isfinite(joints[seen]))), "observed joints must be finite"
        )
        joints[~seen] = np.nan
        root = seen[:, names.index(ROOT_JOINT)]
        _require(
            bool(np.all(root | ~seen.any(axis=1))), "a frame with joints needs its root"
        )
        offset = np.abs(joints[root, names.index(ROOT_JOINT)])
        _require(
            bool(np.all(offset <= ROOT_TOLERANCE)), "joints_rel must be root-relative"
        )
        joints.flags.writeable = conf.flags.writeable = False
        for name, value in (("fps", fps), ("joint_names", names)):
            object.__setattr__(self, name, value)
        object.__setattr__(self, "joints_rel", joints)
        object.__setattr__(self, "confidence", conf)

    @property
    def observed(self) -> Mask:
        """``(T, J)`` mask of joints the lifter supports."""
        return self.confidence > 0

    def metric_scale(self, bone_lengths_m: Mapping[tuple[str, str], float]) -> float:
        """Metres per lifter unit from reference bone lengths, fail-closed.

        Precondition: every reference length is a finite positive number.
        Postcondition: at least :data:`MIN_SCALE_BONES` observed bones agree on
        the scale within :data:`MAX_SCALE_SPREAD`.
        """
        index = {n: i for i, n in enumerate(self.joint_names)}
        ratios = []
        for (a, b), ref in bone_lengths_m.items():
            ref_m = _positive_real(ref, f"reference length {a}-{b}")
            if a not in index or b not in index:
                continue
            both = self.observed[:, index[a]] & self.observed[:, index[b]]
            if not both.any():
                continue
            seg = self.joints_rel[both, index[a]] - self.joints_rel[both, index[b]]
            lifted = float(np.median(np.linalg.norm(seg, axis=1)))
            _require(lifted > 0.0, f"lifted bone {a}-{b} is degenerate")
            ratios.append(ref_m / lifted)
        _require(
            len(ratios) >= MIN_SCALE_BONES, f"need >= {MIN_SCALE_BONES} observed bones"
        )
        r = np.asarray(ratios)
        scale = float(np.median(r))
        spread = float(np.max(np.abs(r - scale))) / scale
        _require(
            spread <= MAX_SCALE_SPREAD,
            f"bone proportions disagree (spread {spread:.3f})",
        )
        return scale

    def to_metres(self, bone_lengths_m: Mapping[tuple[str, str], float]) -> Array:
        """Root-relative joints in metres; ``NaN`` where unobserved."""
        return self.joints_rel * self.metric_scale(bone_lengths_m)

    def fit_inputs(
        self,
        landmark_names: Sequence[str],
        bone_lengths_m: Mapping[tuple[str, str], float],
        landmark_to_joint: Mapping[str, str] | None = None,
    ) -> tuple[Array, Array]:
        """``(T, L, 3)`` metres and ``(T, L)`` weights for ``fit_trajectory``.

        A landmark maps to a joint by ``landmark_to_joint`` (identity when
        omitted); an unmapped or unobserved landmark is ``NaN`` with weight 0.
        """
        mapping = dict(landmark_to_joint) if landmark_to_joint is not None else {}
        metres = self.to_metres(bone_lengths_m)
        index = {n: i for i, n in enumerate(self.joint_names)}
        frames = metres.shape[0]
        obs = np.full((frames, len(landmark_names), 3), np.nan)
        weights = np.zeros((frames, len(landmark_names)))
        for k, landmark in enumerate(landmark_names):
            joint = mapping.get(
                landmark, landmark if landmark_to_joint is None else None
            )
            if joint not in index:
                continue
            j = index[joint]
            seen = self.observed[:, j]
            obs[seen, k] = metres[seen, j]
            weights[seen, k] = self.confidence[seen, j]
        return obs, weights
