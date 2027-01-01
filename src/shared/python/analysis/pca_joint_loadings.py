"""Which named joints make up each principal component of a swing (#18319).

Principal component analysis finds the few joint-angle patterns that account
for most of the change in posture through one swing. A component is a unit
vector over joint coordinates; its score says how far the posture is along
that pattern at one instant. Angles are in degrees.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.shared.python.analysis.pca_analysis import PCAAnalysisMixin

#: What a viewer needs to know, one sentence per line.
PLAIN_EXPLANATION = (
    "PCA finds joint-angle patterns that change together during the swing.",
    "A score says how far the body is along a pattern at that instant.",
    "This is one swing, so it does not describe golfers in general.",
    "A large share of variance is not importance for ball speed.",
)
UNITS = "degrees per +1 standard deviation of the component score"

_EXACT = {"HipInput": "Pelvis", "NeckInput": "Neck", "lumbar": "Lower back"}
_ARM = {
    "Scap": "shoulder blade",
    "S": "shoulder",
    "E": "elbow",
    "F": "forearm",
    "W": "wrist",
}
_LEG = {
    "hip": "hip",
    "knee": "knee",
    "ankle": "ankle",
    "subtalar": "foot",
    "mtp": "foot",
}
_SIDES = {"L": "Lead", "R": "Trail", "l": "Lead", "r": "Trail"}


def plain_joint_name(coordinate: str) -> str:
    """Everyday name of the joint a model coordinate moves (right-handed golfer).

    Raises ``ValueError`` for a coordinate this model does not have.
    """
    for prefix, name in {**_EXACT, "thoracic": "Mid back"}.items():
        if coordinate.startswith(prefix):
            return name
    for code, part in _ARM.items():
        if coordinate[1:].startswith(f"{code}Input") and coordinate[0] in "LR":
            return f"{_SIDES[coordinate[0]]} {part}"
    stem, side = coordinate.split("_")[0], coordinate.rsplit("_", 1)[-1]
    if stem in _LEG and side in _SIDES:
        return f"{_SIDES[side]} {_LEG[stem]}"
    raise ValueError(f"no plain name for coordinate {coordinate!r}")


@dataclass(frozen=True)
class JointShare:
    """One joint in one component: its share and its signed coordinate motion."""

    joint: str
    share: float
    motion_deg: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class ComponentLoadings:
    """One component; ``joints`` ranked by share, which sums to one."""

    index: int
    variance_ratio: float
    score_sd_deg: float
    scores: NDArray[np.float64]
    joints: tuple[JointShare, ...]


def joint_loadings(
    angles_deg: ArrayLike,
    coordinates: Sequence[str],
    joint_of: Mapping[str, str],
    count: int,
) -> list[ComponentLoadings]:
    """The first ``count`` components of ``angles_deg`` ``(samples, coordinates)``.

    A joint's share is the sum of its squared loadings. A component's arbitrary
    sign is fixed so that its largest loading is positive. Raises
    ``ValueError`` for a count outside the data or an unnamed coordinate.
    """
    data = np.asarray(angles_deg, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != len(coordinates):
        raise ValueError("angles_deg must be (samples, coordinates)")
    if not 1 <= count <= min(data.shape[1], len(data) - 1):
        raise ValueError(f"count {count} is outside the data")
    if missing := [c for c in coordinates if c not in joint_of]:
        raise ValueError(f"no joint name for {missing[0]!r}")
    pca = PCAAnalysisMixin()
    pca.joint_positions = data
    result = pca.compute_principal_component_analysis(n_components=count)
    if result is None:
        raise ValueError("principal component analysis failed")
    out = []
    for k in range(count):
        vector = result.components[k]
        sign = float(np.sign(vector[np.abs(vector).argmax()])) or 1.0
        vector = sign * vector
        sd = float(np.sqrt(result.explained_variance[k]))
        joints = []
        for joint in dict.fromkeys(joint_of[c] for c in coordinates):
            ids = [i for i, c in enumerate(coordinates) if joint_of[c] == joint]
            motion = tuple((coordinates[i], float(vector[i] * sd)) for i in ids)
            joints.append(JointShare(joint, float(np.sum(vector[ids] ** 2)), motion))
        joints.sort(key=lambda j: -j.share)
        out.append(
            ComponentLoadings(
                k + 1,
                float(result.explained_variance_ratio[k]),
                sd,
                sign * result.projected_data[:, k],
                tuple(joints),
            )
        )
    return out


def export_loadings(components: Sequence[ComponentLoadings]) -> dict:
    """JSON-ready table of joint names, shares and signed motions with units."""
    return {
        "units": UNITS,
        "components": [
            {
                "component": part.index,
                "variance_ratio": part.variance_ratio,
                "score_sd_deg": part.score_sd_deg,
                "joints": [
                    {
                        "joint": j.joint,
                        "share": j.share,
                        "motion_deg": dict(j.motion_deg),
                    }
                    for j in part.joints
                ],
            }
            for part in components
        ],
    }


def project(
    camera: Mapping[str, ArrayLike], points: ArrayLike, size: tuple[int, int]
) -> NDArray[np.float64]:
    """World points to pixels through the pinhole that rendered the frame.

    ``camera`` holds ``eye``, ``at`` and the vertical ``fov`` in degrees; world
    up is +z. Raises ``ValueError`` for a point behind the camera.
    """
    eye = np.asarray(camera["eye"], float)
    forward = np.asarray(camera["at"], float) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    rel = np.atleast_2d(np.asarray(points, float)) - eye
    depth = rel @ forward
    if (depth <= 0.05).any():
        raise ValueError("point behind the camera")
    width, height = size
    k = height / 2 / np.tan(np.radians(float(np.asarray(camera["fov"])) / 2))
    up = np.cross(right, forward)
    x = width / 2 + k * (rel @ right) / depth
    y = height / 2 - k * (rel @ up) / depth
    return np.stack([x, y], axis=1)
