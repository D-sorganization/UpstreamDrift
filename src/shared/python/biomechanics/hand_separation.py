"""Opt-in pure spec transform moving the trail (right) hand off the club body."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

import numpy as np

_SOLID_REF_PREFIX = "solid_reference:"
_TRAIL_HAND_SUFFIX = "/RHand"


def _clone_tree(value: Any, _depth: int = 0) -> Any:
    """Deep-copy JSON-compatible mappings and lists into mutable containers."""
    if _depth > 32:
        raise ValueError("spec exceeds maximum nesting depth")
    if isinstance(value, Mapping):
        return {str(k): _clone_tree(v, _depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone_tree(item, _depth + 1) for item in value]
    return copy.deepcopy(value)


def _as_matrix4(value: object, label: str) -> np.ndarray:
    """Validate and convert a 4x4 transform sequence to a finite float64 array."""
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{label} must be a 4x4 matrix")
    rows: list[list[float]] = []
    for row in value:
        if not isinstance(row, (list, tuple)) or len(row) != 4:
            raise ValueError(f"{label} must be a 4x4 matrix")
        parsed: list[float] = []
        for entry in row:
            if isinstance(entry, (bool, np.bool_)) or not isinstance(
                entry, (int, float, np.number)
            ):
                raise ValueError(f"{label} entries must be numeric and not bool")
            parsed.append(float(entry))
        rows.append(parsed)
    mat = np.asarray(rows, dtype=np.float64)
    if not np.all(np.isfinite(mat)):
        raise ValueError(f"{label} entries must be finite")
    return mat


def _resolve_body(bodies: list[Any], ref: object, role: str) -> dict[str, Any]:
    """Find the single body matching a closure reference string."""
    if not isinstance(ref, str) or not ref:
        raise ValueError(f"closure.{role} must be a non-empty string")
    bare = ref.removeprefix(_SOLID_REF_PREFIX)
    matches = [
        b for b in bodies if isinstance(b, dict) and b.get("name") in (ref, bare)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected 1 body for closure.{role}={ref!r}, found {len(matches)}"
        )
    if not isinstance(matches[0].get("solids"), list):
        raise ValueError(f"Body {ref!r} is missing a solids list")
    return matches[0]


def separate_trail_hand(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep-copied spec with the trail (/RHand) solid moved to closure body_a.

    Convention: R is the trail hand (right-handed golfer). Under the weld closure,
    frame ``placement_a`` on ``body_a`` coincides with ``placement_b`` on ``body_b``,
    so moving ``/RHand`` from ``body_b`` to ``body_a`` transforms its placement via
    ``placement_a @ inv(placement_b) @ old_placement``.
    """
    if not isinstance(spec, Mapping):
        raise ValueError("spec must be a Mapping")
    out: dict[str, Any] = _clone_tree(spec)

    closure = out.get("closure")
    if not isinstance(closure, dict):
        raise ValueError("spec['closure'] is missing or invalid")
    bodies = out.get("bodies")
    if not isinstance(bodies, list):
        raise ValueError("spec['bodies'] is missing or invalid")

    placement_a = _as_matrix4(closure.get("placement_a"), "closure.placement_a")
    placement_b = _as_matrix4(closure.get("placement_b"), "closure.placement_b")
    if abs(float(np.linalg.det(placement_b))) < 1e-12:
        raise ValueError("closure.placement_b is singular")

    body_a = _resolve_body(bodies, closure.get("body_a"), "body_a")
    body_b = _resolve_body(bodies, closure.get("body_b"), "body_b")
    if body_a is body_b:
        raise ValueError("closure body_a and body_b must be distinct")

    hits = [
        idx
        for idx, solid in enumerate(body_b["solids"])
        if isinstance(solid, dict)
        and isinstance(solid.get("name"), str)
        and solid["name"].endswith(_TRAIL_HAND_SUFFIX)
    ]
    if len(hits) != 1:
        raise ValueError(
            f"Club body must carry 1 {_TRAIL_HAND_SUFFIX} solid, found {len(hits)}"
        )

    rhand = body_b["solids"].pop(hits[0])
    old_placement = _as_matrix4(rhand.get("placement"), "rhand.placement")
    new_placement = placement_a @ np.linalg.inv(placement_b) @ old_placement
    if not np.all(np.isfinite(new_placement)):
        raise ValueError("Transformed trail-hand placement is non-finite")
    rhand["placement"] = new_placement.tolist()
    body_a["solids"].append(rhand)
    return out
