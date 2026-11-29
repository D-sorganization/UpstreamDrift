"""Decorative golf ball placement for native-viewer exports (GCV-13, #11719).

The ball is computed once per swing and handed to every engine backend, so all
viewers draw the same ball at the same place. It is visual only: no backend
adds it to a dynamics model. The ball is visible from the start until impact
(``hide_after_s``); post-impact flight is a later slice.

Placement policy, in order:

1. the address geometry: MuJoCo forward kinematics of the first state, the
   club face centre and normal in world, then
   :func:`model_appearance.ball.address_ball_from_landmarks`. This is the
   only placement that is guaranteed to sit at the *rendered* face and rest
   on the ground for every club (#12955);
2. the bundle's recorded ball impact (``bundle.ball_impact().ball_centre_m``)
   -- only when the address geometry is unavailable. It is the capture's
   physics ball (face-centre height, capture frame), so it can float or sit
   away from the fitted model's face and is never preferred for drawing.

``address_ball`` returns a reason string instead of a placement when neither is
available -- it never invents a zero position.

With the ``strike`` placement of ``model_appearance/ball_strike_settings.json``
(#15150) :func:`strike_ball` then moves that ball to where the face centre
passes nearest it around impact: a display placement, no joint angle changes.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
import math
from typing import Any

import numpy as np

from src.shared.python.model_appearance.ball import (
    BALL_RADIUS_M,
    resolve_ball_visual,
)
from src.shared.python.model_appearance.ball_strike import (
    StrikePlacement,
    load_ball_strike_settings,
    strike_ball_centre,
)
from src.shared.python.model_appearance.club_face import (
    nearest_on_path,
    top_of_backswing_index,
)
from src.tools.native_viewer_export import impact_card, shot_setup
from src.tools.native_viewer_export.club_pose import ClubPoseModel
from src.tools.native_viewer_export.core import (
    ExportSettings,
    SwingInput,
    impact_time_s as resolve_impact_time_s,
)

logger = logging.getLogger(__name__)

SOURCE_BUNDLE = "bundle:ball_impact"
SOURCE_ADDRESS = "address_geometry"
SOURCE_STRIKE = "strike_geometry"
STRIKE_NOTE = (
    "display placement: the ball is drawn where the face centre of the replayed "
    "swing passes; it is not a measured or simulated ball"
)
#: ``strike["fallback"]`` when the strike placement failed and the ball stays
#: at the address ball (``strike["unavailable"]`` says why)
FALLBACK_ADDRESS = "address ball used"
BALL_RGBA = (0.97, 0.97, 0.95, 1.0)
#: A clubhead centre this far above the ground is not an address stance.
MAX_ADDRESS_HEIGHT_M = 0.5


@dataclass(frozen=True)
class BallPlacement:
    """World position of the decorative ball and when it disappears.

    Preconditions (``ValueError``/``TypeError`` on construction): the position
    is a finite 3-vector, the radius is positive and finite, ``hide_after_s``
    is ``None`` or finite. The ball is visible while ``t <= hide_after_s``.
    """

    position_m: tuple[float, float, float]
    radius_m: float
    source: str
    hide_after_s: float | None = None
    #: Ground height under the ball (m); the tee of a lifted ball stands on it.
    ground_height_m: float = 0.0

    def __post_init__(self) -> None:
        try:
            pos = tuple(float(v) for v in self.position_m)
        except TypeError as exc:
            raise TypeError("position_m must be a sequence of three numbers") from exc
        if len(pos) != 3 or not all(math.isfinite(v) for v in pos):
            raise ValueError("position_m must be a finite 3-vector")
        object.__setattr__(self, "position_m", pos)
        radius = float(self.radius_m)
        if not math.isfinite(radius) or radius <= 0.0:
            raise ValueError("radius_m must be positive and finite")
        object.__setattr__(self, "radius_m", radius)
        if not isinstance(self.source, str) or not self.source:
            raise ValueError("source must be a non-empty string")
        if self.hide_after_s is not None:
            hide = float(self.hide_after_s)
            if not math.isfinite(hide):
                raise ValueError("hide_after_s must be finite or None")
            object.__setattr__(self, "hide_after_s", hide)
        ground = float(self.ground_height_m)
        if not math.isfinite(ground):
            raise ValueError("ground_height_m must be finite")
        object.__setattr__(self, "ground_height_m", ground)

    def visible_at(self, t_s: float) -> bool:
        """Whether the ball is drawn at swing time ``t_s`` (until impact)."""
        return self.hide_after_s is None or t_s <= self.hide_after_s

    def to_dict(self) -> dict[str, Any]:
        """Serialize the ball placement to a JSON-compatible dictionary."""
        doc: dict[str, Any] = {
            "position_m": list(self.position_m),
            "radius_m": self.radius_m,
            "source": self.source,
            "hide_after_s": self.hide_after_s,
        }
        if self.ground_height_m:
            doc["ground_height_m"] = self.ground_height_m
        return doc

    @classmethod
    def from_dict(cls, doc: dict[str, Any]) -> BallPlacement:
        """Reconstruct a :class:`BallPlacement` from :meth:`to_dict` output."""
        return cls(
            tuple(doc["position_m"]),  # type: ignore[arg-type]
            doc["radius_m"],
            doc["source"],
            doc.get("hide_after_s"),
            doc.get("ground_height_m", 0.0),
        )


def _bundle_ball_centre(swing: SwingInput) -> np.ndarray | None:
    impact = swing.bundle.ball_impact()
    centre = getattr(impact, "ball_centre_m", None)
    if centre is None:
        return None
    arr = np.asarray(centre, dtype=float)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        return None
    return arr


def _address_face(swing: SwingInput) -> tuple[np.ndarray, np.ndarray, float] | str:
    """World face centre, face normal and ground height at ``swing.q[0]``."""
    try:
        model = ClubPoseModel(swing.bundle.spec_bytes)
    except ImportError as exc:
        return f"mujoco is not available for the address ball: {exc}"
    except ValueError as exc:
        return str(exc)
    names = swing.bundle.coordinate_order
    coords = dict(zip(names, map(float, swing.q[0]), strict=True))
    face = model.face_world(coords)
    return face.centre_m, face.normal, model.ground_height_m


def _address_geometry_ball(swing: SwingInput) -> tuple[np.ndarray, str] | str:
    """Ball resting on the ground at the address face, or why it is unavailable."""
    try:
        face = _address_face(swing)
    except (KeyError, IndexError, ValueError, TypeError, RuntimeError) as exc:
        return f"address geometry unavailable: {exc!r}"
    if isinstance(face, str):
        return face
    centre, normal, ground = face
    height = abs(float(centre[2]) - ground)
    if height > MAX_ADDRESS_HEIGHT_M:
        return (
            f"first state is not an address stance (face centre {height:.3f} m "
            "above ground) and the bundle records no ball impact"
        )
    resolved = resolve_ball_visual(
        enabled=True,
        position_m=None,
        source=SOURCE_ADDRESS,
        face_centre_m=centre,
        face_normal=normal,
        ground_height_m=ground,
    )
    if resolved is None:  # pragma: no cover - enabled=True always resolves
        return "ball placement unavailable"
    return resolved


def address_ball(swing: SwingInput, impact_time_s: float | None) -> BallPlacement | str:
    """The decorative ball for ``swing``, or the reason it is unavailable.

    Postcondition: a returned placement has a finite position resting on the
    ground (address geometry) or at the bundle's recorded ball centre.
    """
    if not isinstance(swing, SwingInput):
        raise TypeError(f"swing must be a SwingInput, got {type(swing).__name__}")
    if impact_time_s is not None and not math.isfinite(impact_time_s):
        raise ValueError("impact_time_s must be finite or None")
    placed = _address_geometry_ball(swing)
    if isinstance(placed, str):
        recorded = _bundle_ball_centre(swing)
        if recorded is None:
            return placed
        pos, source = recorded, SOURCE_BUNDLE
    else:
        pos, source = placed
    ground = float(pos[2]) - BALL_RADIUS_M if source == SOURCE_ADDRESS else 0.0
    return BallPlacement(
        (float(pos[0]), float(pos[1]), float(pos[2])),
        BALL_RADIUS_M,
        source,
        impact_time_s,
        ground,
    )


def _downswing_impact_time_s(swing: SwingInput, nominal: BallPlacement) -> float | None:
    """Closest-approach time of the face centre to ``nominal`` after top of backswing."""
    try:
        model = ClubPoseModel(swing.bundle.spec_bytes)
        times = np.array([swing.time_s(i) for i in range(swing.n_states)], dtype=float)
        if times.size < 2:
            return None
        names = swing.bundle.coordinate_order
        centres = np.array(
            [
                model.face_world(
                    dict(zip(names, map(float, swing.q[i]), strict=True))
                ).centre_m
                for i in range(swing.n_states)
            ],
            dtype=float,
        )
    except (ImportError, ValueError, KeyError, IndexError, TypeError, RuntimeError):
        return None
    try:
        top = top_of_backswing_index(times, centres)
    except ValueError:
        top = 0
    if times.shape[0] - top < 2:
        top = 0
    target = np.asarray(nominal.position_m, dtype=float)
    along, foot = nearest_on_path(centres[top:], target)
    j = int(np.argmin(np.linalg.norm(foot - target, axis=1)))
    k = top + j
    return float(times[k] + along[j] * (times[k + 1] - times[k]))


def _strike_within_face(
    times: np.ndarray,
    centres: np.ndarray,
    normals: np.ndarray,
    nominal: BallPlacement,
    *,
    tee_limit: float,
    max_shift_m: float,
    ground_height_m: float,
) -> StrikePlacement:
    """Strike placement, relaxing the tee clamp only when it would miss the face."""
    try:
        strike = strike_ball_centre(
            times,
            centres,
            normals,
            nominal.position_m,
            max_tee_height_m=tee_limit,
            max_shift_m=max_shift_m,
            ground_height_m=ground_height_m,
            radius_m=nominal.radius_m,
        )
        if abs(strike.height_limited_m) <= impact_card.MAX_FACE_OFFSET_M:
            return strike
        exc_to_raise: ValueError | None = None
    except ValueError as exc:
        strike = None
        exc_to_raise = exc

    if max_shift_m < impact_card.MAX_FACE_OFFSET_M:
        if exc_to_raise is not None:
            raise exc_to_raise
        assert strike is not None
        return strike

    unclamped = strike_ball_centre(
        times,
        centres,
        normals,
        nominal.position_m,
        max_tee_height_m=max(tee_limit, 1.0),
        max_shift_m=max(max_shift_m, 1.0),
        ground_height_m=ground_height_m,
        radius_m=nominal.radius_m,
    )
    horiz_shift = math.hypot(unclamped.shift_m[0], unclamped.shift_m[1])
    if (
        horiz_shift <= max_shift_m
        and unclamped.tee_height_m - tee_limit > impact_card.MAX_FACE_OFFSET_M
    ):
        return unclamped
    if exc_to_raise is not None:
        raise exc_to_raise
    assert strike is not None
    return strike


def strike_ball(
    swing: SwingInput, nominal: BallPlacement, impact_time_s: float
) -> tuple[BallPlacement, dict[str, Any] | None]:
    """``nominal`` moved to where the face centre strikes, plus the record.

    The record is ``None`` under the ``address`` setting and for a recorded
    ball (never moved), ``{"unavailable": reason, "fallback":
    FALLBACK_ADDRESS}`` when the swing does not pass the ball (``nominal`` is
    kept), else the strike record. A moved ball
    has source :data:`SOURCE_STRIKE` and is hidden from its contact time.
    """
    settings = load_ball_strike_settings()
    if settings.placement != "strike" or nominal.source != SOURCE_ADDRESS:
        return nominal, None
    try:
        model = ClubPoseModel(swing.bundle.spec_bytes)
        times = np.array([swing.time_s(i) for i in range(swing.n_states)])
        rows = np.nonzero(np.abs(times - impact_time_s) <= settings.search_window_s)[0]
        names = swing.bundle.coordinate_order
        faces = [
            model.face_world(dict(zip(names, map(float, swing.q[i]), strict=True)))
            for i in rows
        ]
        strike = _strike_within_face(
            times[rows],
            np.array([face.centre_m for face in faces]).reshape(-1, 3),
            np.array([face.normal for face in faces]).reshape(-1, 3),
            nominal,
            tee_limit=settings.tee_limit_m(model.head_alias),
            max_shift_m=settings.max_shift_m,
            ground_height_m=model.ground_height_m,
        )
    except (ImportError, ValueError, KeyError) as exc:
        return nominal, {
            "unavailable": f"strike placement unavailable: {exc}",
            "fallback": FALLBACK_ADDRESS,
        }
    moved = BallPlacement(
        strike.centre_m,
        nominal.radius_m,
        SOURCE_STRIKE,
        strike.contact_time_s,
        nominal.ground_height_m,
    )
    return moved, {**strike.to_dict(), "note": STRIKE_NOTE}


def attach_ball(
    swing: SwingInput, settings: ExportSettings, limitation: str | None = None
) -> tuple[SwingInput, dict[str, Any] | None]:
    """``swing`` carrying its ball placement, plus the manifest record.

    The record is ``None`` when ``settings.ball`` is off, the placement dict
    when available (with a ``limitation`` note when the backend cannot honour
    hide-after-impact), else ``{"unavailable": reason}`` (also logged). A ball
    already on ``swing`` is kept so a caller can supply a measured one; a
    computed one goes through :func:`strike_ball` (record key ``strike``).
    """
    if not settings.ball:
        return replace(swing, ball=None), None
    placed: BallPlacement | str | None = swing.ball
    strike: dict[str, Any] | None = None
    shifted: dict[str, Any] = {}
    if placed is None:
        impact = resolve_impact_time_s(swing, settings)
        placed = address_ball(swing, impact)
        if isinstance(placed, BallPlacement):
            shift = settings.ball_position_shift_m
            if placed.source == SOURCE_ADDRESS and shift:
                placed = shot_setup.shift_ball(swing, placed, shift)
                shifted = {
                    "ball_position_shift_m": shift,
                    "position_note": shot_setup.POSITION_NOTE,
                }
            if (
                settings.impact_time_s is None
                and not swing.has_impact_provenance
                and placed.source == SOURCE_ADDRESS
                and load_ball_strike_settings().placement == "strike"
            ):
                detected = _downswing_impact_time_s(swing, placed)
                if detected is not None:
                    impact = detected
            placed, strike = strike_ball(swing, placed, impact)
    if isinstance(placed, str):
        logger.warning("no golf ball drawn: %s", placed)
        return replace(swing, ball=None), {"unavailable": placed}
    record = {**placed.to_dict(), **shifted}
    if strike is not None:
        record["strike"] = strike
    if limitation:
        record["limitation"] = limitation
    return replace(swing, ball=placed), record
