"""Split a swing at one body and recompose it from two clocks (#18140).

The proximal layer (pelvis, legs, trunk, head) is read at the pivot time and the
distal layer (shoulder girdles, arms, club) at the arm time. No joint is locked
or solved: the distal layer keeps its own motion relative to the cut body.

Generic cuts require closure. The golfer replay can explicitly release the
identified grip weld for a single arm, never a coupling or a contact.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from src.shared.python.biomechanics.conventions import finite_scalar

Poses = Mapping[str, np.ndarray]


class CutError(ValueError):
    """The requested cut cannot separate the swing into two layers."""

    def __init__(self, message: str, crossings: tuple[Constraint, ...] = ()) -> None:
        super().__init__(message)
        self.crossings = crossings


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
    split = _partition(tree, cut_body, keep_proximal, carried)
    _require_closure(tree, split)
    return split


def _partition(
    tree: BodyTree,
    cut_body: str,
    keep_proximal: tuple[str, ...],
    carried: tuple[str, ...],
) -> LayerSplit:
    if missing := {cut_body, *keep_proximal, *carried} - set(tree.parents):
        raise CutError(f"unknown bodies {sorted(missing)}")
    distal: set[str] = set()
    for body, parent in tree.parents.items():
        follows = parent == cut_body or parent in distal or body in carried
        if follows and body not in keep_proximal:
            distal.add(body)
    if not distal:
        raise CutError(f"nothing moves beyond {cut_body!r}")
    coordinates = frozenset(c for c, b in tree.coordinates.items() if b in distal)
    return LayerSplit(cut_body, frozenset(distal), coordinates, frozenset(carried))


def _require_closure(
    tree: BodyTree, split: LayerSplit, released: Constraint | None = None
) -> None:
    crossing = tuple(
        link
        for link in tree.constraints
        if link is not released
        and len({body in split.distal_bodies for body in link.bodies}) == 2
    )
    if crossing:
        details = ", ".join(
            f"{link.kind} {link.name!r} joins {link.bodies[0]!r} and {link.bodies[1]!r}"
            for link in crossing
        )
        raise CutError(f"{details} across the cut at {split.cut_body!r}", crossing)


def _branch(tree: BodyTree, child: str) -> LayerSplit:
    """Select the incoming joint of one body without moving its siblings."""
    parent = tree.parents[child]
    if parent is None:
        raise CutError(f"cannot cut above root {child!r}")
    siblings = tuple(b for b, p in tree.parents.items() if p == parent and b != child)
    return _partition(tree, parent, siblings, ())


# The named v2 coordinate identifies the child body, including its other axes.
ARM_CUTS = {
    "left_shoulder": "LSInputX",
    "left_elbow": "LEInput",
    "left_wrist": "LWInputX",
    "right_shoulder": "RSInputX",
    "right_elbow": "REInput",
    "right_wrist": "RWInputX",
}


def _golfer_partition(tree: BodyTree, cut: str) -> LayerSplit:
    owners = tree.coordinates
    if cut == "thorax":
        chest, head = owners["thoracic_flexion"], owners["NeckInputX"]
        if tree.parents[head] != chest:
            raise CutError("head must attach to the thorax")
        return _partition(tree, chest, (head,), ())
    if cut == "lumbar":
        lumbar = owners["lumbar_flexion"]
        if tree.parents[owners["thoracic_flexion"]] != lumbar:
            raise CutError("expected a lumbar to thorax joint")
        return _partition(tree, lumbar, (), ())
    if cut not in ARM_CUTS:
        raise CutError(f"unsupported cut {cut!r}")
    return _branch(tree, owners[ARM_CUTS[cut]])


def golfer_split(
    tree: BodyTree, cut: str, *, release_grip: bool
) -> tuple[LayerSplit, Constraint | None]:
    """Resolve a named golfer cut and identify any explicitly released weld."""
    if not isinstance(release_grip, bool):
        raise TypeError("release_grip must be a boolean")
    if release_grip and cut not in ARM_CUTS:
        raise CutError("only a single arm cut can release the grip")
    try:
        split = _golfer_partition(tree, cut)
        if not release_grip:
            _require_closure(tree, split)
        left, right = tree.coordinates["LWInputX"], tree.coordinates["RWInputX"]
    except KeyError as exc:
        raise CutError(f"{cut} requires coordinate {exc.args[0]!r}") from exc
    grips = [c for c in tree.constraints if c.name == "native_grip"]
    wrists = {left, right}
    if (
        len(grips) != 1
        or grips[0].kind != "weld"
        or len(wrists) != 2
        or set(grips[0].bodies) != wrists
    ):
        raise CutError("expected one native_grip weld joining the wrist branches")
    expected = (
        {left if cut.startswith("left_") else right} if cut in ARM_CUTS else wrists
    )
    if wrists & split.distal_bodies != expected:
        raise CutError(f"unexpected wrist membership for {cut!r}")
    if release_grip:
        _require_closure(tree, split, grips[0])
        return split, grips[0]
    return split, None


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


_XYZ = ("TranslationInputX", "TranslationInputY", "TranslationInputZ")


def _translation_branch(tree: BodyTree, chest: str) -> LayerSplit:
    roots = {tree.coordinates.get(axis) for axis in _XYZ}
    if len(roots) != 1 or None in roots:
        raise CutError("thorax hold requires the three world translation coordinates")
    root = tree.coordinates[_XYZ[0]]
    branch = _branch(tree, root)
    if tree.parents[branch.cut_body] is not None or chest not in branch.distal_bodies:
        raise CutError("translation must move the golfer from the world root")
    _require_closure(tree, branch)
    # BodyTree only knows the joint owners, not which root axis is coupled.
    for link in tree.constraints:
        if link.kind == "joint" and root in link.bodies:
            raise CutError(f"root translation may affect joint {link.name!r}", (link,))
    return branch


@dataclass(frozen=True, slots=True)
class ThoraxHold:
    """Keep a declared point (metres in the thorax frame) at its freeze-time position."""

    freeze_s: float
    origin_local_m: tuple[float, float, float]

    def __post_init__(self) -> None:
        if not isinstance(self.origin_local_m, tuple) or len(self.origin_local_m) != 3:
            raise ValueError("origin_local_m must be a three-component thorax point")
        try:
            time = finite_scalar(self.freeze_s, "freeze_s")
            origin = tuple(
                finite_scalar(x, "origin_local_m") for x in self.origin_local_m
            )
        except OverflowError as exc:
            raise ValueError("freeze_s and origin_local_m must be finite") from exc
        object.__setattr__(self, "freeze_s", time)
        object.__setattr__(self, "origin_local_m", origin)

    def _point(self, pose: np.ndarray) -> np.ndarray:
        from src.shared.python.pose_interchange.se3 import is_valid_se3

        if not is_valid_se3(pose):
            raise CutError("thorax hold requires a rigid thorax pose")
        with np.errstate(over="ignore", invalid="ignore"):
            point = pose[:3, 3] + pose[:3, :3] @ self.origin_local_m
        if not np.isfinite(point).all():
            raise CutError("thorax point must be finite in world coordinates")
        return point

    def _apply(
        self,
        tree: BodyTree,
        chest: str,
        swing: SourceSwing,
        body_poses: Callable[[np.ndarray], Poses],
        rows: np.ndarray,
    ) -> np.ndarray:
        """Translate newly recomposed rows in place and return the fixed world point."""
        branch = _translation_branch(tree, chest)
        indices = [swing.coordinate_order.index(name) for name in _XYZ]
        target = self._point(body_poses(swing.at(self.freeze_s))[chest])
        moved = np.array([b in branch.distal_bodies for b in tree.parents])
        for index, row in enumerate(rows):
            poses = body_poses(row)
            expected = np.stack([poses[b] for b in tree.parents])
            try:
                with np.errstate(over="raise", invalid="raise"):
                    delta = target - self._point(poses[chest])
                    expected[moved, :3, 3] += delta
                    row[indices] += delta
            except FloatingPointError as exc:
                raise CutError(
                    f"frame {index}: translation exceeds finite range"
                ) from exc
            updated = body_poses(row)
            actual = np.stack([updated[b] for b in tree.parents])
            if not np.allclose(actual, expected, rtol=0, atol=1e-10):
                raise CutError(
                    f"frame {index}: root motion was not a rigid translation"
                )
        return target
