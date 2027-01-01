"""Split a swing at one body and recompose it from two clocks (#18140).

The proximal layer (pelvis, legs, trunk, head) is read at the pivot time and the
distal layer (shoulder girdles, arms, club) at the arm time. No joint is locked
or solved: the distal layer keeps its own motion relative to the cut body.

A cut is allowed only when no constraint joins the two layers. Both hands hold
one club, so a cut at a shoulder, elbow or wrist is refused, never broken.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

Poses = Mapping[str, np.ndarray]


class CutError(ValueError):
    """The requested cut cannot separate the swing into two layers."""


@dataclass(frozen=True, slots=True)
class Constraint:
    """A weld, equality or modelled contact joining two bodies."""

    name: str
    kind: str
    bodies: tuple[str, str]


@dataclass(frozen=True)
class BodyTree:
    """Body parents (parents listed first), coordinate owners and constraints."""

    parents: Mapping[str, str | None]
    coordinates: Mapping[str, str]
    constraints: tuple[Constraint, ...] = ()

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for body, parent in self.parents.items():
            if parent is not None and parent not in seen:
                raise ValueError(f"parent of {body!r} must be listed before it")
            seen.add(body)
        used = {
            *self.coordinates.values(),
            *(b for c in self.constraints for b in c.bodies),
        }
        if used - seen:
            raise ValueError(f"unknown bodies {sorted(used - seen)}")


@dataclass(frozen=True, slots=True)
class LayerSplit:
    """The distal layer beyond ``cut_body``; everything else is proximal.

    ``carried`` bodies are rooted in the world (a free club welded to the
    hands), so their coordinates are world-frame and only poses can move them.
    """

    cut_body: str
    distal_bodies: frozenset[str]
    distal_coordinates: frozenset[str]
    carried: frozenset[str] = frozenset()


def split_at(
    tree: BodyTree,
    cut_body: str,
    *,
    keep_proximal: tuple[str, ...] = (),
    carried: tuple[str, ...] = (),
) -> LayerSplit:
    """Split ``tree`` at ``cut_body``, keeping the ``keep_proximal`` branches.

    Raises :class:`CutError` for an unknown body, an empty distal layer, or a
    constraint that joins the two layers.
    """
    if missing := {cut_body, *keep_proximal, *carried} - set(tree.parents):
        raise CutError(f"unknown bodies {sorted(missing)}")
    distal: set[str] = set()
    for body, parent in tree.parents.items():
        follows = parent == cut_body or parent in distal or body in carried
        if follows and body not in keep_proximal:
            distal.add(body)
    if not distal:
        raise CutError(f"nothing moves beyond {cut_body!r}")
    for link in tree.constraints:
        if len({body in distal for body in link.bodies}) == 2:
            raise CutError(
                f"{link.kind} {link.name!r} joins {link.bodies[0]!r} and "
                f"{link.bodies[1]!r} across the cut at {cut_body!r}"
            )
    coordinates = frozenset(c for c, b in tree.coordinates.items() if b in distal)
    return LayerSplit(cut_body, frozenset(distal), coordinates, frozenset(carried))


@dataclass(frozen=True)
class SourceSwing:
    """Recorded scalar joint coordinates ``q`` (frames, joints) at ``times_s``."""

    times_s: np.ndarray
    q: np.ndarray
    coordinate_order: tuple[str, ...]

    def __post_init__(self) -> None:
        times, q = np.asarray(self.times_s, float), np.asarray(self.q, float)
        if times.ndim != 1 or times.size < 2 or not np.all(np.diff(times) > 0):
            raise ValueError("times_s must be strictly increasing")
        if q.shape != (times.size, len(self.coordinate_order)):
            raise ValueError("q must be (frames, coordinates)")
        if not (np.isfinite(times).all() and np.isfinite(q).all()):
            raise ValueError("times_s and q must be finite")
        object.__setattr__(self, "times_s", times)
        object.__setattr__(self, "q", q)

    @property
    def recording_sha256(self) -> str:
        """Hex SHA-256 of the recording: coordinate order, clock, coordinates.

        This identifies the recorded swing, not a fit, render or physical
        acceptance. Two captures with the same order, clock and coordinates
        share it, because the replay cannot tell them apart.
        """
        digest = hashlib.sha256(b"motion-layers-recording/v1\0")
        digest.update(json.dumps(list(self.coordinate_order)).encode("utf-8"))
        digest.update(np.asarray(self.q.shape, dtype="<i8").tobytes())
        digest.update(np.asarray(self.times_s, dtype="<f8").tobytes())
        digest.update(np.asarray(self.q, dtype="<f8").tobytes())
        return digest.hexdigest()

    def at(self, time_s: float) -> np.ndarray:
        """Coordinates at ``time_s``: exact at a frame, linear between frames."""
        if not self.times_s[0] <= time_s <= self.times_s[-1]:
            raise ValueError(f"time {time_s} s is outside the recorded swing")
        return np.array(
            [np.interp(time_s, self.times_s, column) for column in self.q.T]
        )


def recompose(
    swing: SourceSwing, split: LayerSplit, pivot_time_s: float, arm_time_s: float
) -> np.ndarray:
    """Coordinates with the pivot at one time and the arms and club at another."""
    if split.carried:
        raise CutError(
            "carried bodies have world-frame coordinates; use recompose_poses"
        )
    if missing := split.distal_coordinates - set(swing.coordinate_order):
        raise CutError(f"the swing lacks coordinates {sorted(missing)}")
    distal = [name in split.distal_coordinates for name in swing.coordinate_order]
    return np.where(distal, swing.at(arm_time_s), swing.at(pivot_time_s))


def recompose_poses(
    pivot: Poses, arms: Poses, split: LayerSplit
) -> dict[str, np.ndarray]:
    """The same replay from 4x4 world poses: ``H(tp) inv(H(td)) G(td)``.

    ``H`` is the cut body's pose. This needs no joints, so it checks the joint
    route and also moves carried bodies.
    """
    carry = pivot[split.cut_body] @ np.linalg.inv(arms[split.cut_body])
    return {
        body: carry @ arms[body] if body in split.distal_bodies else np.array(pose)
        for body, pose in pivot.items()
    }
