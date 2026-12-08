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
passes nearest it around impact - from the top of the backswing when the swing
records no impact time (#16055): a display placement, no joint angle changes.
:func:`strike_contact_s` gates that record: only a placement the face really
reached becomes the export's contact instant.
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
    load_ball_strike_settings,
    strike_ball_centre,
)
from src.shared.python.model_appearance.club_face import top_of_backswing_index
from src.tools.native_viewer_export import shot_setup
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
#: Downward tee/floor hold a strike placement may carry and still be a contact
#: instant for the export (#16055). About a tenth of the ball radius: past it
#: the face passed above the tallest legal tee, which is a miss, not a strike.
STRIKE_HOLD_TOL_M = 2e-3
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
        """Manifest record of this placement (ground height only when set)."""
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
        """Placement read back from :meth:`to_dict` (round-trip exact)."""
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


def _sampled_path(
    model: ClubPoseModel, swing: SwingInput, rows: range | np.ndarray
) -> list[Any]:
    names = swing.bundle.coordinate_order
    return [
        model.face_world(dict(zip(names, map(float, swing.q[i]), strict=True)))
        for i in rows
    ]


def _strike_faces(
    model: ClubPoseModel,
    swing: SwingInput,
    times: np.ndarray,
    impact_time_s: float | None,
    window_s: float,
) -> tuple[np.ndarray, list[Any]]:
    """Rows and face path the strike placement searches for the nearest pass.

    A known impact searches its window. Without one (#16055) the whole clip is
    sampled and the search starts at the top of the backswing - the shared rule
    of :func:`model_appearance.club_face` that the impact panel also applies.
    The address hold before the top is where the ball was placed, not a pass;
    the follow-through after it is where the face left. A clip with no
    backswing to separate them raises and keeps the address ball.
    """
    if impact_time_s is not None:
        rows = np.nonzero(np.abs(times - impact_time_s) <= window_s)[0]
        return rows, _sampled_path(model, swing, rows)
    faces = _sampled_path(model, swing, range(swing.n_states))
    top = top_of_backswing_index(
        times, np.array([f.centre_m for f in faces]).reshape(-1, 3)
    )
    return np.arange(top, swing.n_states), faces[top:]


def strike_ball(
    swing: SwingInput, nominal: BallPlacement, impact_time_s: float | None
) -> tuple[BallPlacement, dict[str, Any] | None]:
    """``nominal`` moved to where the face centre strikes, plus the record.

    ``impact_time_s=None`` (no impact known for the swing) searches the face
    path from the top of the backswing (#16055) instead of a window the caller
    cannot know. The record is ``None`` under the ``address`` setting and for a
    recorded ball (never moved), ``{"unavailable": reason, "fallback":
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
        rows, faces = _strike_faces(
            model, swing, times, impact_time_s, settings.search_window_s
        )
        strike = strike_ball_centre(
            times[rows],
            np.array([face.centre_m for face in faces]).reshape(-1, 3),
            np.array([face.normal for face in faces]).reshape(-1, 3),
            nominal.position_m,
            max_tee_height_m=settings.tee_limit_m(model.head_alias),
            min_tee_height_m=settings.tee_min_m(model.head_alias),
            max_shift_m=settings.max_shift_m,
            ground_height_m=model.ground_height_m,
            radius_m=nominal.radius_m,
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


def strike_contact_s(record: dict[str, Any] | None) -> float | None:
    """Contact instant of a delivered strike placement, or ``None``.

    ``None`` without a strike record, for a refused placement
    (``unavailable``) and when the ball was held more than
    :data:`STRIKE_HOLD_TOL_M` below where the face passed: a tee-held ball is
    a miss record, not a contact the export may count from (#16055).
    """
    strike = (record or {}).get("strike") or {}
    contact = strike.get("contact_time_s")
    held = strike.get("height_limited_m")
    if contact is None or held is None or float(held) < -STRIKE_HOLD_TOL_M:
        return None
    return float(contact)


def with_strike_contact(
    settings: ExportSettings, swing: SwingInput, record: dict[str, Any] | None
) -> ExportSettings:
    """``settings`` timed from the strike when no impact time exists (#16055).

    Without an impact time anywhere, a strike placement the face really
    reached becomes the contact instant, so the card, the strip cursor, the
    frame hold and the flight all count from it; a tee-held pass (a miss)
    claims no contact and the panels keep their closest-approach fallback.
    """
    if settings.impact_time_s is not None or swing.has_impact_provenance:
        return settings
    contact = strike_contact_s(record)
    return settings if contact is None else replace(settings, impact_time_s=contact)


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
        known = settings.impact_time_s is not None or swing.has_impact_provenance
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
            placed, strike = strike_ball(swing, placed, impact if known else None)
    if isinstance(placed, str):
        logger.warning("no golf ball drawn: %s", placed)
        return replace(swing, ball=None), {"unavailable": placed}
    record = {**placed.to_dict(), **shifted}
    if strike is not None:
        record["strike"] = strike
    if limitation:
        record["limitation"] = limitation
    return replace(swing, ball=placed), record
