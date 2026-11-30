"""Continuous clubhead trace and stroboscopic frozen-shaft history (#16082 D1).

Lane D of epic #16082 (expert panel ``th_f5086f9eb4f5``). Two world-space
displays built from the club's own forward kinematics, drawn through the
MuJoCo-family render workers:

* a **zero-gap ribbon**: every consecutive ribbon vertex must move no further
  than one physical clubhead maximum speed times the frame interval
  (``step <= v_max * dt``); a series that violates it is refused, not drawn,
  so a jumpy source never renders as a torn ribbon;
* a **stroboscopic frozen-shaft trace**: the shaft (grip midpoint to club
  head) is captured at a configurable frequency and its past poses persist,
  fading out over a configurable hold window, while the live club keeps moving.

Engine-SDK-free: the scene drawing lives in ``backends/_club_history.py``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import functools
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

Vec3 = NDArray[np.float64]
#: Time series inputs accept a Python sequence or an ndarray of seconds.
TimeIn = Sequence[float] | NDArray[np.float64]
#: Driver clubhead peak ~ 58 m/s; 75 m/s is a physical upper bound, so a step
#: beyond ``v_max * dt`` is a sampling gap, not a fast golfer.
DEFAULT_V_MAX_M_S = 75.0


def _finite_positive(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return value


def _rgba(value: Any, name: str) -> tuple[float, float, float, float]:
    try:
        parts = tuple(float(v) for v in value)
    except TypeError as exc:
        raise ValueError(f"{name} must be four numbers in [0, 1]") from exc
    if len(parts) != 4 or not all(0.0 <= v <= 1.0 for v in parts):
        raise ValueError(f"{name} must be four numbers in [0, 1], got {value!r}")
    return parts  # type: ignore[return-value]


@dataclass(frozen=True)
class ClubHistorySettings:
    """One export's club-history display knobs (``ValueError`` when invalid).

    ``v_max_m_s`` bounds the per-frame clubhead travel of the zero-gap
    ribbon; ``gap_tolerance`` is the relative slack of that budget.
    ``strobe_hz`` is the capture frequency of the frozen-shaft history and
    ``strobe_hold_s`` how long a captured shaft pose persists (while the
    live club moves). ``ribbon_max_segments`` windows the ribbon so the
    scene geom budget can always be met.
    """

    ribbon_radius_m: float = 0.006
    ribbon_rgba: tuple[float, float, float, float] = (0.90, 0.10, 0.10, 1.0)
    ribbon_max_segments: int = 1200
    strobe_enabled: bool = True
    strobe_hz: float = 8.0
    strobe_hold_s: float = 0.5
    strobe_radius_m: float = 0.005
    strobe_rgba: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 0.65)
    v_max_m_s: float = DEFAULT_V_MAX_M_S
    gap_tolerance: float = 0.05

    def __post_init__(self) -> None:
        for name in (
            "ribbon_radius_m",
            "strobe_hz",
            "strobe_hold_s",
            "strobe_radius_m",
            "v_max_m_s",
            "gap_tolerance",
        ):
            _finite_positive(getattr(self, name), name)
        object.__setattr__(self, "ribbon_rgba", _rgba(self.ribbon_rgba, "ribbon_rgba"))
        object.__setattr__(self, "strobe_rgba", _rgba(self.strobe_rgba, "strobe_rgba"))
        if (
            not isinstance(self.ribbon_max_segments, int)
            or self.ribbon_max_segments < 1
        ):
            raise ValueError("ribbon_max_segments must be a positive integer")
        if not isinstance(self.strobe_enabled, bool):
            raise TypeError("strobe_enabled must be bool")

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form of every knob (stable under :meth:`from_dict`)."""
        return {
            "ribbon_radius_m": self.ribbon_radius_m,
            "ribbon_rgba": list(self.ribbon_rgba),
            "ribbon_max_segments": self.ribbon_max_segments,
            "strobe_enabled": self.strobe_enabled,
            "strobe_hz": self.strobe_hz,
            "strobe_hold_s": self.strobe_hold_s,
            "strobe_radius_m": self.strobe_radius_m,
            "strobe_rgba": list(self.strobe_rgba),
            "v_max_m_s": self.v_max_m_s,
            "gap_tolerance": self.gap_tolerance,
        }

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> ClubHistorySettings:
        """Rebuild from :meth:`to_dict` output (``ValueError`` when invalid)."""
        kwargs: dict[str, Any] = {
            k: (list(v) if isinstance(v, list) else v) for k, v in doc.items()
        }
        return cls(**kwargs)


@dataclass(frozen=True)
class ClubTrack:
    """Club head and grip-midpoint world positions of one frame series.

    Postcondition: one row per time, times strictly increasing, all finite.
    """

    times_s: NDArray[np.float64]
    head_m: NDArray[np.float64]
    grip_m: NDArray[np.float64]

    def __post_init__(self) -> None:
        t = np.asarray(self.times_s, dtype=float).reshape(-1)
        head = np.asarray(self.head_m, dtype=float)
        grip = np.asarray(self.grip_m, dtype=float)
        if head.ndim != 2 or head.shape[1] != 3 or grip.shape != head.shape:
            raise ValueError("head_m and grip_m must be (N, 3) of equal shape")
        if t.shape != (head.shape[0],) or head.shape[0] < 1:
            raise ValueError("a track needs at least one frame, one time each")
        if not bool(
            np.isfinite(t).all() and np.isfinite(head).all() and np.isfinite(grip).all()
        ):
            raise ValueError("track times and positions must be finite")
        if bool((np.diff(t) <= 0.0).any()):
            raise ValueError("track times must be strictly increasing")
        object.__setattr__(self, "times_s", t)
        object.__setattr__(self, "head_m", head)
        object.__setattr__(self, "grip_m", grip)

    @property
    def peak_speed_m_s(self) -> float:
        """Largest head chord speed between consecutive frames (m/s)."""
        if self.head_m.shape[0] < 2:
            return 0.0
        step = np.linalg.norm(np.diff(self.head_m, axis=0), axis=1)
        return float(np.max(step / np.diff(self.times_s)))

    def checked(self, settings: ClubHistorySettings) -> ClubTrack:
        """This track, verified zero-gap against the physical step budget.

        Every consecutive head step must move no further than
        ``v_max_m_s * dt * (1 + gap_tolerance)``; a violation is a torn
        ribbon (a sampling or timing fault), so it raises ``ValueError``
        instead of rendering the gap.
        """
        budget = settings.v_max_m_s * (1.0 + settings.gap_tolerance)
        step = np.diff(self.head_m, axis=0)
        dist = np.linalg.norm(step, axis=1)
        dt = np.diff(self.times_s)
        violation = np.argmax(dist > budget * dt)
        if bool((dist > budget * dt).any()):
            j = int(violation)
            raise ValueError(
                f"clubhead trace gap at frame {j + 1}: step {dist[j]:.3f} m "
                f"exceeds v_max*dt = {budget * dt[j]:.3f} m "
                f"(v_max {settings.v_max_m_s:g} m/s, dt {dt[j]:.4f} s)"
            )
        return self


def build_track(
    pose_model: Any,
    coordinate_order: Sequence[str],
    q_rows: NDArray[np.float64],
    times_s: TimeIn,
) -> ClubTrack:
    """FK club head and grip midpoint of ``q_rows`` at ``times_s``.

    ``pose_model`` is duck-typed (:class:`ClubPoseModel`): ``body_world`` and
    ``grip_midpoint_world`` of a ``{name: value}`` coordinate mapping.
    """
    rows = np.asarray(q_rows, dtype=float)
    t = np.asarray(list(times_s), dtype=float)
    if rows.ndim != 2 or rows.shape[0] != t.shape[0]:
        raise ValueError("q_rows must be (N, nq) with one time per row")
    heads = np.empty((rows.shape[0], 3))
    grips = np.empty_like(heads)
    for i, row in enumerate(rows):
        coords = dict(zip(coordinate_order, (float(v) for v in row), strict=True))
        heads[i] = np.asarray(pose_model.body_world(coords), dtype=float)[:3, 3]
        grips[i] = np.asarray(pose_model.grip_midpoint_world(coords), dtype=float)[:3]
    return ClubTrack(times_s=t, head_m=heads, grip_m=grips)


def resolve_at(track: ClubTrack, times_s: TimeIn) -> ClubTrack:
    """Linear resolve of ``track``'s head and grip at ``times_s``.

    Precondition: every requested time lies inside the track's time span.
    """
    t = np.asarray(list(times_s), dtype=float)
    lo, hi = float(track.times_s[0]), float(track.times_s[-1])
    if t.size and not bool(((t >= lo - 1e-12) & (t <= hi + 1e-12)).all()):
        raise ValueError(f"requested times outside the captured span {lo:g}..{hi:g} s")
    head = np.stack(
        [np.interp(t, track.times_s, track.head_m[:, i]) for i in range(3)], axis=1
    )
    grip = np.stack(
        [np.interp(t, track.times_s, track.grip_m[:, i]) for i in range(3)], axis=1
    )
    return ClubTrack(times_s=t, head_m=head, grip_m=grip)


def ribbon_segments(
    track: ClubTrack, position: int, settings: ClubHistorySettings
) -> NDArray[np.float64]:
    """The continuous world-space head chain drawn at ``position``.

    Postcondition: consecutive segments share their endpoints (zero gaps)
    and the chain ends exactly at the head position of ``position``.
    """
    if not 0 <= position < track.head_m.shape[0]:
        raise ValueError(f"position {position} outside the track")
    first = max(1, position - settings.ribbon_max_segments + 1)
    chain = track.head_m[first - 1 : position + 1]
    if chain.shape[0] < 2:
        return np.zeros((0, 2, 3))
    return np.stack([chain[:-1], chain[1:]], axis=1)


def strobe_indices(track: ClubTrack, settings: ClubHistorySettings) -> tuple[int, ...]:
    """Frame indices captured by the stroboscope at ``strobe_hz`` (oldest first)."""
    bucket = np.floor(track.times_s * settings.strobe_hz).astype(np.int64)
    fresh = np.concatenate(([True], np.diff(bucket) > 0))
    return tuple(int(i) for i in np.flatnonzero(fresh))


def frozen_shafts(
    track: ClubTrack, position: int, settings: ClubHistorySettings
) -> list[tuple[Vec3, Vec3, float]]:
    """Past shaft poses (grip, head, alpha) persisting at ``position``.

    Captures older than ``strobe_hold_s`` expire; alpha fades linearly to
    zero with age, oldest first. Empty when the strobe is disabled.
    """
    if not settings.strobe_enabled:
        return []
    t_pos = float(track.times_s[position])
    out: list[tuple[Vec3, Vec3, float]] = []
    for i in strobe_indices(track, settings):
        if i > position:
            break
        age = t_pos - float(track.times_s[i])
        if age > settings.strobe_hold_s:
            continue
        alpha = settings.strobe_rgba[3] * (1.0 - age / settings.strobe_hold_s)
        out.append((track.grip_m[i], track.head_m[i], max(0.0, float(alpha))))
    return out


@functools.lru_cache(maxsize=4)
def _pose_model(spec_bytes: bytes) -> Any:
    from src.tools.native_viewer_export.club_pose import ClubPoseModel

    return ClubPoseModel(spec_bytes)


def flight_ball_positions(
    flown: Callable[[float], Any], times_s: Sequence[float]
) -> list[list[float] | None]:
    """World centre of the flying ball per position, ``None`` where it is not.

    ``flown(t)`` is the tracer's point series at swing time ``t`` (its last
    row is the ball); before impact it returns ``None``.
    """
    out: list[list[float] | None] = []
    for t in times_s:
        points = flown(float(t))
        out.append(
            None if points is None else [float(v) for v in np.asarray(points)[-1]]
        )
    return out


def history_arrays(
    swing: Any,
    settings: ClubHistorySettings | None,
    plane_settings: Any = None,
    mocap_path: str | None = None,
    indices: Sequence[int] = (),
    impact_time_s: float | None = None,
) -> tuple[dict[str, NDArray[np.float64]], dict[str, Any]]:
    """Stage the club-history scene inputs for one clip.

    Returns ``(arrays, payload)``: the per-position numpy series (head, grip,
    times, strobe captures, planes, mocap) and the JSON-safe settings payload.
    ``impact_time_s`` centres the functional-plane fit window; ``None`` fits
    the whole series. Precondition: MuJoCo is importable (forward kinematics).
    Raises ``ValueError`` when the trace would be torn (see
    :meth:`ClubTrack.checked`).
    """
    from src.tools.native_viewer_export.mocap_overlay import load_mocap_q, mocap_frames
    from src.tools.native_viewer_export.swing_planes import fsp_frame, isp_frames

    order = tuple(swing.bundle.coordinate_order)
    rows = np.asarray(swing.q, dtype=float)
    idx = list(indices) if indices else list(range(rows.shape[0]))
    times = np.asarray([swing.time_s(k) for k in idx], dtype=float)
    pose = _pose_model(swing.bundle.spec_bytes)
    track = build_track(pose, order, rows[idx], times)
    track.checked(settings or ClubHistorySettings())
    arrays: dict[str, NDArray[np.float64]] = {
        "head": track.head_m,
        "grip": track.grip_m,
        "times": track.times_s,
        "strobe": np.asarray(
            strobe_indices(track, settings or ClubHistorySettings()), dtype=np.int64
        ),
    }
    if plane_settings is not None:
        fsp = fsp_frame(track, impact_time_s, plane_settings)
        arrays["fsp_centre"] = np.zeros(3) if fsp is None else fsp["centre"]
        arrays["fsp_normal"] = np.zeros(3) if fsp is None else fsp["normal"]
        arrays["fsp_valid"] = np.asarray([0.0 if fsp is None else 1.0])
        states = isp_frames(track)
        arrays["isp_centre"] = np.asarray([state["centre"] for state in states])
        arrays["isp_normal"] = np.asarray([state["normal"] for state in states])
        arrays["isp_valid"] = np.asarray(
            [1.0 if state["valid"] else 0.0 for state in states]
        )
    if mocap_path is not None:
        q_rows, q_times = load_mocap_q(mocap_path, swing.bundle.dt_s)
        frames = mocap_frames(pose, order, q_rows, q_times, track.times_s)
        arrays["mocap_head"] = frames["head"]
        arrays["mocap_grip"] = frames["grip"]
    payload: dict[str, Any] = {
        "club": settings.to_dict() if settings is not None else None,
        "planes": plane_settings.to_dict() if plane_settings is not None else None,
    }
    if mocap_path is not None:
        from src.tools.native_viewer_export.mocap_overlay import MocapOverlaySettings

        payload["mocap"] = MocapOverlaySettings().to_dict()
    return arrays, payload
