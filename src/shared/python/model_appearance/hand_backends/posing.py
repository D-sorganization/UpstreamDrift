"""Shared curl-to-contact hand posing (epic #15150).

Every visual hand backend can pose itself with this module; none of it knows
about a particular mesh. It follows Dieter's grip spec:

1. **Flat hand beside the club.** The club axis crosses the base of the
   fingers at a slight angle: it runs under the first segment of the index
   finger and, on the other side, just below the base of the little finger in
   the palm (:func:`club_axis_in_hand`, :func:`flat_hand_rotation`,
   :func:`seat_on_obstacle`).
2. **Curl.** Each digit flexes proximal to distal (MCP, then PIP, then DIP).
   A joint closes until the skin of its own segment touches the grip, or until
   anything it moves would go deeper than the penetration allowance, or until
   its limit (:func:`curl_to_contact`). Joints may drive coupled joints, which
   is how the metacarpal arch follows the knuckle so the palm cups.

A hand is posed **only by joint angles**. The backend supplies skin points for
a set of hinge angles through the :class:`PosableHand` protocol; this module
only chooses angles and one rigid transform. Contact physics is not modelled
here: this is the visual model, and the obstacle is any signed distance field
(the grip cylinder by default, optionally with the other hand added).
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from .tapered_grip import (
    TaperedGripProfile,
    hand_frame_anchor,
    tapered_grip_distance,
)

Array = NDArray[np.float64]
IntArray = NDArray[np.int64]
#: Signed distance (metres) from points ``(N, 3)`` to the obstacle; > 0 outside.
ObstacleDistance = Callable[[Array], Array]


def _finite(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _unit(vector: Array, name: str) -> Array:
    v = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(v))
    if v.shape != (3,) or not np.isfinite(v).all() or norm < 1e-12:
        raise ValueError(f"{name} must be a finite non-zero 3-vector")
    return v / norm


@dataclass(frozen=True)
class CoupledJoint:
    """A joint that follows its driver: ``angle = min(limit, gain * driver)``."""

    bone: str
    gain: float
    limit_rad: float

    def __post_init__(self) -> None:
        if _finite(self.gain, "gain") < 0.0 or _finite(self.limit_rad, "limit") < 0.0:
            raise ValueError("coupled joint gain and limit must be non-negative")

    def angle(self, driver_rad: float) -> float:
        """Compute the coupled angle from ``driver_rad``."""
        return min(self.limit_rad, max(0.0, self.gain * driver_rad))


@dataclass(frozen=True)
class CurlJoint:
    """One hinge of a digit. Angles are flexion in radians, positive = curl."""

    bone: str
    lower_rad: float
    upper_rad: float
    start_rad: float
    coupled: tuple[CoupledJoint, ...] = ()

    def __post_init__(self) -> None:
        for name in ("lower_rad", "upper_rad", "start_rad"):
            _finite(getattr(self, name), name)
        if self.lower_rad > self.upper_rad:
            raise ValueError(f"{self.bone}: lower limit above upper limit")
        if not self.lower_rad <= self.start_rad <= self.upper_rad:
            raise ValueError(f"{self.bone}: start angle outside its limits")


@dataclass(frozen=True)
class CurlChain:
    """The joints of one digit, proximal first."""

    name: str
    joints: tuple[CurlJoint, ...]
    #: Segments that should end up touching (empty = every joint's segment).
    must_touch: tuple[str, ...] = ()
    #: Segments whose gap is minimized as a tie-breaker among equally touching
    #: wraps before minimizing joint-range share (empty = joint-range only).
    prefer_close: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.joints:
            raise ValueError(f"chain {self.name!r} has no joints")
        bones = {joint.bone for joint in self.joints}
        if not set(self.must_touch) <= bones:
            raise ValueError(f"chain {self.name!r}: must_touch names an unknown joint")
        if not set(self.prefer_close) <= bones:
            raise ValueError(
                f"chain {self.name!r}: prefer_close names an unknown joint"
            )


@dataclass(frozen=True)
class CurlSettings:
    """Numerical settings of the curl search (all from configuration)."""

    step_rad: float
    bisection_steps: int
    contact_tolerance_m: float
    penetration_allowance_m: float

    def __post_init__(self) -> None:
        if not 0.0 < _finite(self.step_rad, "step_rad") <= math.pi / 4:
            raise ValueError("step_rad must be in (0, pi/4]")
        if self.bisection_steps < 1:
            raise ValueError("bisection_steps must be at least 1")
        if _finite(self.contact_tolerance_m, "contact_tolerance_m") <= 0.0:
            raise ValueError("contact_tolerance_m must be positive")
        if _finite(self.penetration_allowance_m, "penetration_allowance_m") < 0.0:
            raise ValueError("penetration_allowance_m must be non-negative")


class PosableHand(Protocol):
    """What a backend offers so that this module can pose it."""

    def points(self, angles: Mapping[str, float], ids: IntArray | None = None) -> Array:
        """Skin points ``(N, 3)`` in the obstacle frame for these hinge angles;
        only the points ``ids`` (in that order) when given."""

    def segment_ids(self, bone: str) -> IntArray:
        """Indices of the skin points that belong to ``bone``'s own segment."""

    def moved_ids(self, bone: str) -> IntArray:
        """Indices of every skin point that moves when ``bone`` rotates."""


class ManyPosesHand(ABC):
    """Base of a :class:`PosableHand` that also poses its skin many times at
    once. (A base class, not a protocol: it is asked for in the inner loop.)"""

    @abstractmethod
    def points_of(
        self, poses: Sequence[Mapping[str, float]], ids: IntArray | None = None
    ) -> Array:
        """``(K, N, 3)``: ``points(pose, ids)`` of each of the ``K`` poses."""


@dataclass(frozen=True)
class CurlResult:
    """Solved hinge angles, the gap left under each segment, and solve order."""

    angles: dict[str, float]
    gaps: dict[str, float]
    order: tuple[str, ...]


def cylinder_distance(
    radius_m: float,
    taper: float = 0.0,
    profile: TaperedGripProfile | None = None,
) -> ObstacleDistance:
    """Distance to the grip about ``z``: ``radius_m`` at ``z = 0``, changing
    by ``taper`` per metre of ``z`` (zero: an infinite cylinder; a golf grip
    narrows toward the head by about 0.015). When ``profile`` is provided,
    delegates to :func:`tapered_grip_distance` for the tapered grip with butt cap."""
    if profile is not None:

        def profile_distance(points: Array) -> Array:
            """Signed distance to the tapered grip profile."""
            return tapered_grip_distance(points, profile)

        return profile_distance
    if not math.isfinite(radius_m) or radius_m <= 0.0:
        raise ValueError("cylinder radius must be positive and finite")
    if not math.isfinite(taper):
        raise ValueError("grip taper must be finite")

    slant = math.hypot(1.0, taper)

    def distance(points: Array) -> Array:
        """Signed distance to the linear-tapered infinite cylinder."""
        radius = radius_m + taper * points[:, 2]
        return (np.hypot(points[:, 0], points[:, 1]) - radius) / slant

    return distance


def tapered_grip_obstacle(
    profile: TaperedGripProfile,
    radius_m: float,
    below_butt_m: float,
) -> ObstacleDistance:
    """Distance to the tapered grip with butt cap in a hand's build frame.

    The frame is :func:`cylinder_distance`'s: ``+z`` runs from the butt toward
    the club head, the hand origin sits ``below_butt_m`` below the butt, and the
    grip is ``radius_m`` there. Below the cap edge this is exactly
    ``cylinder_distance(radius_m, taper)`` with the profile's taper; above it
    the cap's flare is added. The profile is anchored to ``radius_m`` so that a
    solver's grip radius keeps the drawn proportions. Preconditions:
    ``radius_m`` positive and finite; ``below_butt_m`` finite and on the grip,
    ``[0, profile.length_m]`` (``ValueError`` otherwise).
    """
    cap_edge_m, radius_offset_m = hand_frame_anchor(profile, radius_m, below_butt_m)

    def distance(points: Array) -> Array:
        """Signed distance to the anchored tapered grip with butt cap."""
        shifted = np.array(points, dtype=np.float64)
        if shifted.ndim != 2 or shifted.shape[1] != 3:
            raise ValueError("points must have shape (N, 3)")
        # The profile runs from the cap edge toward the head in -z; the hand
        # frame runs toward the head in +z.
        shifted[:, 2] = -shifted[:, 2] - cap_edge_m
        return tapered_grip_distance(shifted, profile, radius_offset_m=radius_offset_m)

    return distance


def inset_distance(distance: ObstacleDistance, depth_m: float) -> ObstacleDistance:
    """``distance`` to the obstacle shrunk by ``depth_m`` all round.

    A hand that closes on the shrunk obstacle presses its soft pads
    ``depth_m`` into the real one. ``depth_m == 0`` returns ``distance``.
    """
    depth = _finite(depth_m, "depth_m")
    if depth < 0.0:
        raise ValueError("inset depth must not be negative")
    if depth == 0.0:
        return distance
    return lambda points: distance(points) + depth


def capsule_union_distance(
    base: ObstacleDistance, starts: Array, ends: Array, radii: Array
) -> ObstacleDistance:
    """``base`` united with capsules (segment ``starts[i]``-``ends[i]``, ``radii[i]``).

    Used to pose one hand around the grip *and* the other hand's digits.
    """
    a = np.asarray(starts, dtype=float).reshape(-1, 3)
    b = np.asarray(ends, dtype=float).reshape(-1, 3)
    r = np.asarray(radii, dtype=float).reshape(-1)
    if (
        not (len(a) == len(b) == len(r))
        or not np.isfinite(np.c_[a, b, r[:, None]]).all()
    ):
        raise ValueError("capsules need matching finite starts, ends and radii")
    ab = b - a
    denom = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-18)

    def distance(points: Array) -> Array:
        rel = points[:, None, :] - a[None, :, :]
        t = np.clip(np.einsum("nkj,kj->nk", rel, ab) / denom, 0.0, 1.0)
        off = rel - t[:, :, None] * ab[None, :, :]
        capsules = (np.linalg.norm(off, axis=2) - r).min(axis=1)
        return np.minimum(base(points), capsules)

    return distance


#: The grid that tells far points from near ones: cells per reach, the share
#: by which a cell is widened so that rounding cannot hide a vertex, and the
#: most cells it may have (a larger grid is not built; every point is searched).
_FAR_GRID_CELLS_PER_REACH = 4
_FAR_GRID_SLACK = 1e-6
_FAR_GRID_MAX_CELLS = 4_000_000


def may_reach(vertices: Array, reach_m: float) -> Callable[[Array], NDArray[np.bool_]]:
    """A test that flags the points that may lie within ``reach_m`` of a vertex.

    Postcondition: a point that is not flagged is farther than ``reach_m``
    from every one of ``vertices``, so a search of that reach finds nothing
    for it. Space is cut into cells a little over ``reach_m`` divided by
    ``_FAR_GRID_CELLS_PER_REACH`` wide. A vertex ``d`` cells from a point's
    cell along an axis is at least ``|d| - 1`` cells from the point along it,
    and a point is flagged when those least distances to some vertex's cell
    do not add up, squared, to more than the reach.
    """
    steps = _FAR_GRID_CELLS_PER_REACH
    cell = reach_m * (1.0 + _FAR_GRID_SLACK) / steps
    if not math.isfinite(cell):
        return lambda points: np.ones(len(points), dtype=bool)
    low = vertices.min(axis=0) - (steps + 2) * cell  # a margin of empty cells
    at = ((vertices - low) / cell).astype(np.int64)
    shape = at.max(axis=0) + steps + 3
    if int(np.prod(shape)) > _FAR_GRID_MAX_CELLS:
        return lambda points: np.ones(len(points), dtype=bool)
    strides = np.array([shape[1] * shape[2], shape[2], 1])
    least = np.maximum(np.abs(np.arange(-steps - 1, steps + 2)) - 1, 0) ** 2
    ball = least[:, None, None] + least[:, None] + least <= steps**2
    around = (np.argwhere(ball) - (steps + 1)) @ strides
    flat, top = np.zeros(int(np.prod(shape)), dtype=bool), shape - 1.0
    flat[(np.unique(at @ strides)[:, None] + around).ravel()] = True

    def flagged(points: Array) -> NDArray[np.bool_]:
        # Outside the grid (or not a number) is its outermost, empty, cells.
        where = np.fmin(np.fmax((points - low) / cell, 0.0), top)
        return np.asarray(flat[where.astype(np.int64) @ strides])

    return flagged


class NearObstacle(ABC):
    """Base of an obstacle that can be asked only for what is near.

    To know whether anything is deeper in than is allowed, the distance of a
    point that is well clear does not matter, only that it is.
    """

    @abstractmethod
    def __call__(self, points: Array) -> Array:
        """Signed distance to every point."""

    @abstractmethod
    def nearer(self, points: Array, limit_m: float) -> Array:
        """The distance of every point where that is less than ``limit_m``,
        and elsewhere some value that is not less than ``limit_m``."""


@dataclass(frozen=True)
class JoinedObstacle:
    """Two obstacles as one: the distance to the nearer of them."""

    one: ObstacleDistance
    other: ObstacleDistance

    def __call__(self, points: Array) -> Array:
        """Signed distance to the nearer obstacle."""
        return np.minimum(self.one(points), self.other(points))


@dataclass(frozen=True)
class MovedObstacle(NearObstacle):
    """``still`` made ``margin_m`` thicker, for points of another frame:
    ``points @ turn + shift`` are those points in the frame of ``still``."""

    still: NearObstacle
    turn: Array
    shift: Array
    margin_m: float = 0.0

    def __call__(self, points: Array) -> Array:
        """Signed distance to the moved, thickened obstacle."""
        return self.still(points @ self.turn + self.shift) - self.margin_m

    def nearer(self, points: Array, limit_m: float) -> Array:
        """See :class:`NearObstacle`."""
        # A little more is asked for than is needed, against rounding.
        limit = limit_m + self.margin_m + _ROUNDING_M
        moved = points @ self.turn + self.shift
        return self.still.nearer(moved, limit) - self.margin_m


#: Allowance for rounding in a bound on a distance (metres).
_ROUNDING_M = 1e-9
#: The table of least heights: cells per reach, the vertices looked at for a
#: cell, the fewest vertices worth a table and the most cells it may span.
_HEIGHT_CELLS_PER_REACH = 10
_HEIGHT_NEIGHBOURS = 64
_HEIGHT_MIN_VERTICES = 1000
_HEIGHT_MAX_CELLS = 8_000_000


class _LeastHeights:
    """A bound, by cell of space, on how low over a skin a point can be.

    The height of a point over a skin is that above the tangent plane of its
    nearest vertex. Every point of a cell is within ``half`` (half the cell's
    diagonal) of the cell's centre, so its nearest vertex is at most
    ``2 half`` farther from the centre than the centre's own nearest one is,
    and its height is at least the centre's height over that vertex less
    ``half``. The least of that over all such vertices bounds the cell. A
    cell with too many of them to look at has no bound (minus infinity).
    Cells are filled in when a point first falls in them.
    """

    def __init__(
        self, tree: cKDTree, vertices: Array, normals: Array, reach_m: float
    ) -> None:
        self._tree, self._vertices, self._normals = tree, vertices, normals
        self._cell = cell = reach_m / _HEIGHT_CELLS_PER_REACH
        self._low = vertices.min(axis=0) - reach_m - cell
        self._shape = np.ceil((vertices.max(axis=0) + reach_m - self._low) / cell)
        self._shape += 1.0
        sides = self._shape.astype(np.int64)
        self._strides = np.array([sides[1] * sides[2], sides[2], 1])
        self._least = np.full(int(np.prod(sides)), np.nan)  # not a number: unknown

    @staticmethod
    def worthwhile(vertices: Array, reach_m: float) -> bool:
        """Whether a table for this skin saves more than it costs."""
        if not math.isfinite(reach_m) or len(vertices) < _HEIGHT_MIN_VERTICES:
            return False
        sides = np.ptp(vertices, axis=0) + 2.0 * reach_m
        cells = np.prod(sides * _HEIGHT_CELLS_PER_REACH / reach_m + 3.0)
        return bool(cells <= _HEIGHT_MAX_CELLS)

    def __call__(self, points: Array) -> Array:
        """A height that no point is below, for each of ``points``."""
        at = (points - self._low) / self._cell
        inside = ((at >= 0.0) & (at < self._shape)).all(axis=1)
        cells = np.where(inside[:, None], at, 0.0).astype(np.int64) @ self._strides
        least = self._least[cells]
        unknown = np.isnan(least) & inside
        if unknown.any():
            self._fill(np.unique(cells[unknown]))
            least = self._least[cells]
        return np.where(inside, least, -np.inf)

    def _fill(self, cells: IntArray) -> None:
        sides = tuple(self._shape.astype(np.int64))
        at = np.stack(np.unravel_index(cells, sides), axis=1)
        centres = self._low + (at + 0.5) * self._cell
        half = 0.5 * math.sqrt(3.0) * self._cell + _ROUNDING_M
        found = self._tree.query(centres, k=_HEIGHT_NEIGHBOURS)
        far, near = np.asarray(found[0]), np.asarray(found[1])
        away = centres[:, None, :] - self._vertices[near]
        height = np.einsum("ijk,ijk->ij", away, self._normals[near])
        nearest = far <= far[:, :1] + 2.0 * half  # may be, for a point of the cell
        least = np.where(nearest, height, np.inf).min(axis=1) - half
        least[nearest[:, -1]] = -np.inf  # there may be more than were looked at
        self._least[cells] = least


class _SkinDistance(NearObstacle):
    """The distance :func:`skin_distance` returns."""

    def __init__(self, vertices: Array, normals: Array, reach_m: float) -> None:
        self._vertices, self._normals = vertices, normals
        self._reach_m = reach_m
        self._tree = cKDTree(vertices)
        self._spacing = float(
            np.median(np.asarray(self._tree.query(vertices, k=2)[0])[:, 1])
        )
        self._close = may_reach(vertices, reach_m)
        self._heights: _LeastHeights | None = None
        if _LeastHeights.worthwhile(vertices, reach_m):
            self._heights = _LeastHeights(self._tree, vertices, normals, reach_m)

    def __call__(self, points: Array) -> Array:
        """Signed distance to the skin (see :func:`skin_distance`)."""
        # Only points that may be within reach are searched for: the others
        # would come back unfound, and are reported the reach away as they are.
        return self._searched(points, np.flatnonzero(self._close(points)))

    def nearer(self, points: Array, limit_m: float) -> Array:
        """See :class:`NearObstacle`. A point surely higher over the skin than
        ``limit_m`` is not searched for, but reported the reach away."""
        if self._heights is None or limit_m > self._reach_m:
            return self(points)
        asked = np.flatnonzero(self._close(points))
        # A distance is as large as the height it has the sign of, or larger.
        low = self._heights(points[asked]) <= max(limit_m, 0.0)
        return self._searched(points, asked[low])

    def _searched(self, points: Array, asked: IntArray) -> Array:
        """The distances of the points ``asked``; the reach for the others."""
        out = np.full(len(points), self._reach_m)
        if len(asked) == 0:
            return out
        found = self._tree.query(points[asked], distance_upper_bound=self._reach_m)
        reach, nearest = np.asarray(found[0]), np.asarray(found[1])
        hit = np.isfinite(reach)
        near, nearest = asked[hit], nearest[hit]
        away = points[near] - self._vertices[nearest]
        height = np.einsum("ij,ij->i", away, self._normals[nearest])
        size = np.maximum(np.abs(height), reach[hit] - self._spacing)
        out[near] = np.where(height < 0.0, -size, size)
        return out


def skin_distance(
    vertices: Array, normals: Array, reach_m: float = math.inf
) -> NearObstacle:
    """Signed distance to a closed skin given by ``vertices`` and outward ``normals``.

    Near the skin the distance is the height above the tangent plane of the
    nearest vertex, which is exact to second order in the vertex spacing; far
    from it, the distance to that vertex. The sign is that of the height, so
    points under the skin are negative. Points farther than ``reach_m`` from
    every vertex are simply reported ``reach_m`` away, which keeps the search
    short. Used to pose one hand around the other hand's actual skin.
    """
    v = np.asarray(vertices, dtype=float).reshape(-1, 3)
    n = np.asarray(normals, dtype=float).reshape(-1, 3)
    if len(v) != len(n) or len(v) < 4 or not np.isfinite(np.c_[v, n]).all():
        raise ValueError("a skin needs matching finite vertices and normals")
    if not reach_m > 0.0:
        raise ValueError("skin reach_m must be positive")
    return _SkinDistance(v, n, reach_m)


def _apply(
    joint: CurlJoint, angle: float, angles: dict[str, float]
) -> dict[str, float]:
    out = dict(angles)
    out[joint.bone] = angle
    for coupled in joint.coupled:
        out[coupled.bone] = coupled.angle(angle)
    return out


def _skins(
    hand: PosableHand,
    poses: Sequence[Mapping[str, float]],
    ids: IntArray | None = None,
) -> Array:
    """Skin points ``(K, N, 3)`` of ``hand`` in each of the ``K`` ``poses``."""
    if len(poses) > 1 and isinstance(hand, ManyPosesHand):
        return hand.points_of(poses, ids)
    return np.stack([hand.points(pose, ids) for pose in poses])


def _free(
    obstacle: ObstacleDistance, skins: Array, settings: CurlSettings
) -> NDArray[np.bool_]:
    """Whether each pose's points ``skins[k]``, asked for at once, are no
    deeper in ``obstacle`` than is allowed."""
    if isinstance(obstacle, JoinedObstacle):
        free = _free(obstacle.one, skins, settings)
        if free.any():  # what is in one of the two need not be asked of the other
            free[free] = _free(obstacle.other, skins[free], settings)
        return free
    limit, points = -settings.penetration_allowance_m, skins.reshape(-1, 3)
    if isinstance(obstacle, NearObstacle):
        far = obstacle.nearer(points, limit)
    else:
        far = obstacle(points)
    return np.asarray(far.reshape(skins.shape[:2]).min(axis=1) >= limit)


def _closing(
    joint: CurlJoint, settings: CurlSettings, angle: float
) -> Generator[float, bool, float]:
    """The angle at which ``joint``, starting from ``angle``, is closed.

    Yields each angle it has to try and is sent whether the joint is free
    there: whether nothing it moves is deeper in than is allowed.
    """
    if not (yield angle):
        # Already inside the obstacle: open the joint until it is clear.
        while angle > joint.lower_rad:
            angle = max(joint.lower_rad, angle - settings.step_rad)
            if (yield angle):
                break
        return angle
    low = high = angle
    blocked = False
    while high < joint.upper_rad:
        high = min(joint.upper_rad, low + settings.step_rad)
        if not (yield high):
            blocked = True
            break
        low = high
    if blocked:
        for _ in range(settings.bisection_steps):
            mid = 0.5 * (low + high)
            if (yield mid):
                low = mid
            else:
                high = mid
    return low


def _curl_joint(
    hand: PosableHand,
    joint: CurlJoint,
    obstacle: ObstacleDistance,
    settings: CurlSettings,
    poses: Sequence[dict[str, float]],
) -> list[dict[str, float]]:
    """Close one joint, in each of ``poses`` on its own, until its segment
    touches or something would penetrate.

    The poses do not affect each other. They are closed side by side so that
    the skin and the obstacle are asked about one angle of each at a time,
    which costs far less than asking about each angle by itself.
    """
    moved = hand.moved_ids(joint.bone)  # only this skin can change its clearance
    out = [dict(pose) for pose in poses]
    asked: dict[int, float] = {}
    searches: dict[int, Generator[float, bool, float]] = {}
    for k, pose in enumerate(poses):
        # A joint an earlier coupling has already curled carries on from there.
        start = max(joint.start_rad, pose.get(joint.bone, joint.start_rad))
        searches[k] = _closing(joint, settings, min(joint.upper_rad, start))
        asked[k] = next(searches[k])
    while asked:
        tried = [_apply(joint, angle, poses[k]) for k, angle in asked.items()]
        free = _free(obstacle, _skins(hand, tried, moved), settings)
        for k, clear in zip(tuple(asked), free, strict=True):
            try:
                asked[k] = searches[k].send(bool(clear))
            except StopIteration as closed:
                out[k] = _apply(joint, closed.value, poses[k])
                del asked[k]
    return out


def curl_to_contact(
    hand: PosableHand,
    chains: Sequence[CurlChain],
    obstacle: ObstacleDistance,
    settings: CurlSettings,
    initial_angles: Mapping[str, float],
) -> CurlResult:
    """Curl every chain, proximal joint first, until the skin meets the obstacle.

    Preconditions: ``chains`` non-empty; every joint bone is known to ``hand``.
    Postconditions: every solved angle lies inside its joint limits; no point
    that a solved joint moves is deeper in the obstacle than
    ``penetration_allowance_m`` (unless it already was at the lower limit).
    ``gaps[bone]`` is the clearance left under that bone's own segment.
    """
    if not chains:
        raise ValueError("curl_to_contact needs at least one chain")
    angles = {
        str(k): _finite(v, f"initial angle {k}") for k, v in initial_angles.items()
    }
    gaps: dict[str, float] = {}
    order: list[str] = []
    for chain in chains:
        for joint in chain.joints:
            (angles,) = _curl_joint(hand, joint, obstacle, settings, (angles,))
            order.append(joint.bone)
    # A later, more distal joint moves the skin near the joints before it, so
    # every gap is measured in the final pose.
    final = obstacle(hand.points(angles))
    for bone in order:
        gaps[bone] = float(final[hand.segment_ids(bone)].min())
    for chain in chains:
        for joint in chain.joints:
            if (
                not joint.lower_rad - 1e-12
                <= angles[joint.bone]
                <= joint.upper_rad + 1e-12
            ):
                raise AssertionError(f"{joint.bone} left its joint limits")
    return CurlResult(angles=angles, gaps=gaps, order=tuple(order))


def _chain_cost(
    hand: PosableHand,
    chain: CurlChain,
    obstacle: ObstacleDistance,
    settings: CurlSettings,
    angles: Mapping[str, float],
    skin: Array,
) -> tuple[float, float, float]:
    """(contact shortfall in metres, preferred-close gap in metres, largest
    fraction of a joint's range used) of the pose ``angles``, whose skin
    points are ``skin``."""
    wanted = chain.must_touch or tuple(joint.bone for joint in chain.joints)
    # A point's distance is its own: only the skin that is judged is asked for.
    shortfall = sum(
        max(
            0.0,
            float(obstacle(skin[hand.segment_ids(b)]).min())
            - settings.contact_tolerance_m,
        )
        for b in wanted
    )
    close_gap = sum(
        max(0.0, float(obstacle(skin[hand.segment_ids(b)]).min()))
        for b in chain.prefer_close
    )
    used = max(
        (angles[j.bone] - j.lower_rad) / max(j.upper_rad - j.lower_rad, 1e-12)
        for j in chain.joints
    )
    return shortfall, close_gap, used


def _better_cost(
    cost: tuple[float, float, float], best: tuple[float, float, float]
) -> bool:
    """True when ``cost`` improves on ``best`` lexicographically with 1e-9 m
    ties on contact shortfall and preferred-close gap."""
    if cost[0] < best[0] - 1e-9:
        return True
    if cost[0] > best[0] + 1e-9:
        return False
    if cost[1] < best[1] - 1e-9:
        return True
    if cost[1] > best[1] + 1e-9:
        return False
    return cost[2] < best[2]


def wrap_to_contact(
    hand: PosableHand,
    chains: Sequence[CurlChain],
    obstacle: ObstacleDistance,
    settings: CurlSettings,
    initial_angles: Mapping[str, float],
    *,
    samples: int,
    target: ObstacleDistance | None = None,
) -> CurlResult:
    """Curl each chain, then look for a better wrap than the greedy curl.

    The greedy curl (:func:`curl_to_contact`) closes the first joint as far
    as it goes, so a digit whose tip lands first is left hooked, its middle
    segment off the obstacle. Here the chain's first joint is also tried at
    ``samples`` angles across its range, the joints after it are closed to
    contact in order, and the pose is kept that leaves the chain's
    ``must_touch`` segments closest to the obstacle; among equally good poses
    the one that uses the smallest share of any joint's range wins. Apart from
    the greedy curl, which is what there is to improve on, no pose that
    penetrates beyond the allowance is considered. ``target``, if given,
    is what the ``must_touch`` segments should lie on, when that is only part
    of ``obstacle`` (the grip, with the other hand also in the way).

    Preconditions and postconditions are those of :func:`curl_to_contact`;
    ``samples`` must be at least 2.
    """
    if samples < 2:
        raise ValueError("samples must be at least 2")
    angles = {str(k): float(v) for k, v in initial_angles.items()}
    order: list[str] = []
    wanted = target or obstacle
    for chain in chains:
        first, rest = chain.joints[0], chain.joints[1:]
        moved = hand.moved_ids(first.bone)
        greedy = _curl_joint(hand, first, obstacle, settings, (angles,))
        best_angles, best_cost = greedy[0], (math.inf, math.inf, math.inf)
        span = first.upper_rad - first.lower_rad
        # A coarse pass over the whole range, then a fine pass around the best.
        # The greedy curl is closed with the coarse pass, and judged first.
        for width in (span, 2.0 * span / (samples - 1)):
            centre = best_angles[first.bone] if width < span else first.lower_rad
            low = max(first.lower_rad, centre - 0.5 * width) if width < span else centre
            high = min(first.upper_rad, low + width)
            tries = np.linspace(low, high, samples)
            candidates = [_apply(first, float(angle), angles) for angle in tries]
            if width == span:
                candidates = greedy + candidates
            for joint in rest:
                candidates = _curl_joint(hand, joint, obstacle, settings, candidates)
            skins = _skins(hand, candidates)
            free = _free(obstacle, skins[:, moved], settings)
            if width == span:  # what else there is to choose from is no matter
                free[0] = True
            for k, candidate in enumerate(candidates):
                if not free[k]:
                    continue
                cost = _chain_cost(hand, chain, wanted, settings, candidate, skins[k])
                if _better_cost(cost, best_cost):
                    best_cost, best_angles = cost, candidate
        angles = best_angles
        order.extend(joint.bone for joint in chain.joints)
    final = obstacle(hand.points(angles))
    gaps = {bone: float(final[hand.segment_ids(bone)].min()) for bone in order}
    return CurlResult(angles=angles, gaps=gaps, order=tuple(order))


@dataclass(frozen=True)
class FlatHandLandmarks:
    """Points and axes of a flat hand, in the hand's own rest frame.

    ``radial`` points from the little finger toward the index finger,
    ``distal`` from the wrist toward the fingertips and ``palmar`` out of the
    palm; for a right hand ``radial x distal = palmar``.
    """

    index_mcp: Array
    index_pip: Array
    little_mcp: Array
    radial: Array
    distal: Array
    palmar: Array


def club_axis_in_hand(
    marks: FlatHandLandmarks,
    *,
    cross_angle_deg: float,
    index_station: float,
    pinky_palm_depth_m: float,
) -> tuple[Array, Array]:
    """Club axis (a point and the butt-to-head unit direction) on a flat hand.

    The axis passes under the index finger's first segment at ``index_station``
    (0 = knuckle, 1 = first interphalangeal joint). Its direction is
    ``cross_angle_deg`` from the radial axis toward the fingertips, so that on
    the little-finger side it lies in the palm below the finger base. A
    positive ``pinky_palm_depth_m`` instead pins the axis that far below the
    little-finger knuckle and overrides the cross angle.
    """
    if not 0.0 <= _finite(index_station, "index_station") <= 1.0:
        raise ValueError("index_station must be in [0, 1]")
    if not 0.0 <= _finite(cross_angle_deg, "cross_angle_deg") < 90.0:
        raise ValueError("cross_angle_deg must be in [0, 90)")
    if _finite(pinky_palm_depth_m, "pinky_palm_depth_m") < 0.0:
        raise ValueError("pinky_palm_depth_m must be non-negative")
    radial = _unit(marks.radial, "radial")
    distal = _unit(marks.distal, "distal")
    palmar = _unit(marks.palmar, "palmar")
    point = marks.index_mcp + index_station * (marks.index_pip - marks.index_mcp)
    if pinky_palm_depth_m > 0.0:
        target = marks.little_mcp - pinky_palm_depth_m * distal
        chord = point - target
        direction = _unit(chord - (chord @ palmar) * palmar, "club axis")
    else:
        angle = math.radians(cross_angle_deg)
        direction = math.cos(angle) * radial + math.sin(angle) * distal
    return np.asarray(point, dtype=float), direction


def flat_hand_rotation(
    marks: FlatHandLandmarks, club_direction: Array, palm_azimuth_rad: float
) -> Array:
    """Rotation taking a flat **right** hand into the grip frame.

    The club direction goes to ``+z`` (butt to head) and the palm faces the
    grip axis from azimuth ``palm_azimuth_rad``; the fingers then point toward
    increasing azimuth, the way they will curl.
    """
    shaft = _unit(club_direction, "club_direction")
    palmar = _unit(marks.palmar, "palmar")
    if abs(float(shaft @ palmar)) > 1e-9:
        raise ValueError("club direction must lie in the palm plane")
    across = np.cross(palmar, shaft)  # in-plane, toward the fingertips
    c, s = (
        math.cos(_finite(palm_azimuth_rad, "palm_azimuth_rad")),
        math.sin(palm_azimuth_rad),
    )
    radial_out = np.array([c, s, 0.0])
    tangent = np.array([-s, c, 0.0])
    target = np.stack([np.array([0.0, 0.0, 1.0]), tangent, -radial_out])
    source = np.stack([shaft, across, palmar])
    return target.T @ source


def rigid(rotation: Array, translation: Array) -> Array:
    """4x4 transform from a rotation and a translation."""
    out = np.eye(4)
    out[:3, :3] = rotation
    out[:3, 3] = translation
    return out


@dataclass(frozen=True)
class SeatLimits:
    """Search limits of :func:`seat_on_obstacle` (all from configuration)."""

    max_tilt_rad: float
    max_travel_m: float
    iterations: int

    def __post_init__(self) -> None:
        if _finite(self.max_tilt_rad, "max_tilt_rad") < 0.0:
            raise ValueError("max_tilt_rad must be non-negative")
        if _finite(self.max_travel_m, "max_travel_m") <= 0.0:
            raise ValueError("max_travel_m must be positive")
        if self.iterations < 1:
            raise ValueError("iterations must be at least 1")


def seat_on_obstacle(
    points: Array,
    obstacle: ObstacleDistance,
    *,
    approach: Array,
    tilt_axis: Array,
    tilt_pivot: Array,
    split_coordinate: Array,
    limits: SeatLimits,
) -> tuple[Array, float, float]:
    """Rest rigid ``points`` on the obstacle so that both halves touch it.

    The points are pushed back along ``-approach`` until none is inside the
    obstacle, and tilted about ``tilt_axis`` (through ``tilt_pivot``) until
    the half with ``split_coordinate > 0`` and the half with
    ``split_coordinate <= 0`` are equally close. Returns the 4x4 rigid
    correction and the two remaining gaps (positive halves first).

    This is a rigid seat of the whole hand, not a deformation.
    """
    approach_u = _unit(approach, "approach")
    axis_u = _unit(tilt_axis, "tilt_axis")
    pts = np.asarray(points, dtype=float)
    upper = np.asarray(split_coordinate) > 0.0
    if not upper.any() or upper.all():
        raise ValueError("both halves of the hand need contact points")
    max_tilt_rad, max_travel_m = limits.max_tilt_rad, limits.max_travel_m
    iterations = limits.iterations

    def tilt_matrix(angle: float) -> Array:
        x, y, z = axis_u
        k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
        return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)

    def seated(angle: float) -> tuple[Array, float, float]:
        rot = tilt_matrix(angle)
        tilted = (pts - tilt_pivot) @ rot.T + tilt_pivot
        low, high = -max_travel_m, max_travel_m
        for _ in range(iterations):
            mid = 0.5 * (low + high)
            if float(obstacle(tilted - mid * approach_u).min()) >= 0.0:
                high = mid
            else:
                low = mid
        d = obstacle(tilted - high * approach_u)
        correction = rigid(rot, tilt_pivot - rot @ tilt_pivot - high * approach_u)
        return correction, float(d[upper].min()), float(d[~upper].min())

    low, high = -max_tilt_rad, max_tilt_rad
    sign_low = seated(low)
    balance_low = sign_low[1] - sign_low[2]
    for _ in range(iterations):
        mid = 0.5 * (low + high)
        _, gap_up, gap_down = seated(mid)
        if (gap_up - gap_down) * balance_low > 0.0:
            low = mid
        else:
            high = mid
    return seated(0.5 * (low + high))
