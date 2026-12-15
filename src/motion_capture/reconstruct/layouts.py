"""Map detector layouts onto the 15-joint reconstruct skeleton.

MediaPipe reports 33 landmarks and BODY_25 reports 25; the fit works on the
15 joints both share plus ``mid_hip`` and ``neck``, which are derived as the
midpoints of the hips and of the shoulders. A derived joint carries the
*minimum* confidence of its parents and is unobserved when either parent is,
so no midpoint is invented from one side. RTMPose layouts (#9648) map the
same way: COCO-17 needs both derivations, while Halpe-26 reports its own
mid-hip (named ``hip``) and ``neck``, which are recognised through
:data:`ALIASES`. Everything else in the payload is copied; the layout name
records the source so provenance survives.

``permissive=True`` is for markerless detectors that simply do not report
every joint: a joint the source layout does not name is left unobserved
(zero confidence, zero pixels) instead of rejecting the whole payload, and a
derived midpoint is produced only when *both* parents are named. The default
stays strict, so existing ingest paths keep their fail-closed behaviour.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from src.shared.python.core.contracts import ensure, require

from .skeleton import JOINT_NAMES

DERIVED: dict[str, tuple[str, str]] = {
    "mid_hip": ("left_hip", "right_hip"),
    "neck": ("left_shoulder", "right_shoulder"),
}

# A detector's own name for a reconstruct joint (Halpe-26 calls the mid-hip
# ``hip``); the model's keypoint is preferred over deriving it (#9648).
ALIASES: dict[str, str] = {"mid_hip": "hip"}


def resolve_joint(name: str, index: Mapping[str, int]) -> int | None:
    """Source index of a reconstruct joint, through its alias if it has one."""
    if name in index:
        return index[name]
    alias = ALIASES.get(name)
    return index[alias] if alias is not None and alias in index else None


def _missing_joints(
    resolved: Mapping[str, int | None], index: Mapping[str, int]
) -> list[str]:
    """Reconstruct joints (or needed parents) the source layout does not name."""
    needed = [n for n in JOINT_NAMES if resolved[n] is None and n not in DERIVED] + [
        p for name, pair in DERIVED.items() if resolved[name] is None for p in pair
    ]
    return sorted({n for n in needed if n not in index})


def to_reconstruct_layout(
    payload: Mapping[str, Any], *, permissive: bool = False
) -> dict[str, Any]:
    """A copy of a ``view-observations`` payload on the reconstruct joint set.

    Precondition: the source layout names at least one keypoint, and in strict
    mode (``permissive=False``) every non-derived reconstruct joint plus both
    parents of every derived joint it does not name (directly or through
    :data:`ALIASES`). Postcondition: every row has 15 keypoints in
    :data:`JOINT_NAMES` order, a joint left unobserved because its source is
    missing keeps zero confidence and zero pixels, and a midpoint is derived
    only when both parents are named. Provenance records the joints left
    unobserved and whether the payload was mapped permissively.
    """
    layout = payload["detector_layout"]
    source = list(layout["keypoint_names"])
    require(bool(source), "source layout names no keypoints")
    index = {name: i for i, name in enumerate(source)}
    resolved = {name: resolve_joint(name, index) for name in JOINT_NAMES}
    missing = _missing_joints(resolved, index)
    require(permissive or not missing, "source layout lacks joints", missing)
    frames: list[dict[str, Any]] = []
    for row in payload["frames"]:
        px = np.asarray(row["keypoints_px"], dtype=float)
        conf = np.asarray(row["confidence"], dtype=float)
        out_px = np.zeros((len(JOINT_NAMES), 2))
        out_conf = np.zeros(len(JOINT_NAMES))
        for j, name in enumerate(JOINT_NAMES):
            src = resolved[name]
            if (
                src is not None
            ):  # BODY_25 reports mid_hip/neck itself; Halpe-26 names it
                out_px[j] = px[src]
                out_conf[j] = conf[src]
            elif name in DERIVED:
                if all(p in index for p in DERIVED[name]):
                    a, b = (index[p] for p in DERIVED[name])
                    c = float(min(conf[a], conf[b]))
                    out_conf[j] = c
                    out_px[j] = 0.5 * (px[a] + px[b]) if c > 0 else 0.0
                else:  # permissive: one parent missing -> stay unobserved
                    ensure(
                        out_conf[j] == 0.0 and not out_px[j].any(),
                        "derived joint without both parents must stay unobserved",
                        name,
                    )
            elif name in index:  # permissive: unnamed joints stay unobserved
                out_px[j] = px[index[name]]
                out_conf[j] = conf[index[name]]
        for name in missing:
            j = JOINT_NAMES.index(name)
            ensure(
                out_conf[j] == 0.0 and not out_px[j].any(),
                "missing joint must stay unobserved",
                name,
            )
        ensure(
            len(out_px) == len(JOINT_NAMES) and len(out_conf) == len(JOINT_NAMES),
            "row must carry the reconstruct joint set",
        )
        new = dict(row)
        new["keypoints_px"] = out_px.tolist()
        new["confidence"] = out_conf.tolist()
        frames.append(new)
    out = dict(payload)
    out["frames"] = frames
    out["detector_layout"] = {
        "name": "reconstruct_15",
        "keypoint_names": list(JOINT_NAMES),
    }
    out["provenance"] = {
        **dict(payload.get("provenance", {})),
        "source_layout": layout.get("name"),
        "derived_joints": {
            k: list(v)
            for k, v in DERIVED.items()
            if resolved[k] is None and all(p in index for p in v)
        },
        "missing_joints": missing,
        "permissive": permissive,
    }
    return out
