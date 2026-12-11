"""Early-downswing lead-side weight shift for a replayed swing (#16055).

The best-match driver swing keeps its load on the trail foot through the
downswing; its lead foot is airborne at the pass. The GRF overlay reads a
penetration contact law on the replayed feet, so the motion has to change:
:func:`shift_weight` moves the pelvis toward the target and down from the
top, as in a transition "squat", and re-solves both legs so the feet stay
planted with the lead foot pressed to carry :data:`LEAD_SHARE` of the
swing's own summed vertical load. Arms, trunk, neck and club are untouched.
It is a kinematic retarget toward a measured pattern, not a dynamics solve.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.contracts import ensure
from src.shared.python.model_appearance.club_face import top_of_backswing_index
from src.tools.native_viewer_export.core import SwingInput
from src.tools.native_viewer_export.delivery_alignment import (
    _limits,
    _ranges_rad,
)

logger = logging.getLogger(__name__)

Array = NDArray[np.float64]
#: Pelvis travel toward the target and pelvis drop (m) built in early
#: downswing; drivers move the pelvis about 5-10 cm lead-ward and 3-6 cm down.
LEAD_SHIFT_M = 0.04
PELVIS_DROP_M = 0.03
#: Lead foot share of the vertical load once built: driver GRF studies put the
#: lead foot at about 60-80 % from early downswing to impact.
LEAD_SHARE = 0.70
#: Part of the top-to-pass time the shift builds in; fade (s) after the pass.
BUILD_FRACTION = 0.55
RELEASE_S = 0.06
_ROOT = ("TranslationInputX", "TranslationInputY", "TranslationInputZ")
_FD_EPS, _DAMP, _STEPS, _CONVERGED_M = 1e-4, 1e-3, 12, 3e-4
#: Depth sets the load; horizontal residuals weigh less. The source motion
#: holds the lead hip rotation and subtalar angles at their limits, so a
#: planted foot may slip up to 15 mm (measured worst about 10 mm).
_XY_WEIGHT, _DEPTH_TOL_M, _SLIP_TOL_M = 0.15, 1.5e-3, 0.015


def _coords(names: Any, row: Array) -> dict[str, float]:
    return dict(zip(names, map(float, row), strict=True))


def _min_jerk(u: Array) -> Array:
    s = np.clip(u, 0.0, 1.0)
    return s**3 * (10.0 - 15.0 * s + 6.0 * s**2)


def _load(points: dict[str, tuple[Array, float]], side: str = "") -> float:
    """Summed penetration (m) of the spheres whose name ends in ``side``."""
    return sum(max(d, 0.0) for n, (_, d) in points.items() if n.endswith(side))


def _targets(points: dict, lead: str, share: float) -> dict[str, Array]:
    """Same ground spots, depths giving ``share`` of the summed depth to ``lead``.

    The lead foot is set down flat; the trail foot scales the depths it had,
    so a lifting trail heel keeps lifting.
    """
    total = _load(points)
    out: dict[str, Array] = {}
    for name, (point, depth) in points.items():
        side = name[-2:]
        want = (share if side == lead else 1.0 - share) * total
        had = _load(points, side)
        count = sum(1 for n in points if n.endswith(side))
        new = max(depth, 0.0) * want / had if side != lead and had > 0 else want / count
        out[name] = point.copy()
        if new > 0.0:
            out[name][2] = point[2] + depth - new  # support plane at point + depth
    return out


def _fit_legs(
    source: Any,
    names: list[str],
    ranges: dict,
    row: Array,
    legs: list[int],
    targets: dict[str, Array],
    base: Array,
) -> tuple[Array, Array]:
    """Legs solved onto ``targets`` (Levenberg-Marquardt), worst depth and slip."""
    order, scale = sorted(targets), np.array([_XY_WEIGHT, _XY_WEIGHT, 1.0])
    bounds = np.array([_limits(names[j], base[j], ranges) for j in legs])

    def residual(r: Array) -> Array:
        pts = source.contact_sphere_points(_coords(names, r))
        return np.concatenate([(pts[n][0] - targets[n]) * scale for n in order])

    solved, damp = row.copy(), _DAMP
    solved[legs] = np.clip(solved[legs], bounds[:, 0], bounds[:, 1])
    err = residual(solved)
    for _ in range(_STEPS):
        if float(np.max(np.abs(err))) <= _CONVERGED_M:
            break
        jac = np.empty((err.size, len(legs)))
        for c, j in enumerate(legs):
            probe = solved.copy()
            probe[j] += _FD_EPS
            jac[:, c] = (residual(probe) - err) / _FD_EPS
        normal = jac.T @ jac
        step = np.linalg.solve(
            normal + damp * np.diag(np.diag(normal) + 1e-9), -jac.T @ err
        )
        trial = solved.copy()
        trial[legs] = np.clip(trial[legs] + step, bounds[:, 0], bounds[:, 1])
        trial_err = residual(trial)
        if float(trial_err @ trial_err) < float(err @ err):
            solved, err, damp = trial, trial_err, max(damp / 3.0, 1e-9)
        else:
            damp *= 5.0
    miss = np.abs(err.reshape(-1, 3)) / scale
    return solved, np.array([miss[:, 2].max(), miss[:, :2].max()])


def _profile(swing: SwingInput) -> tuple[Array, Array, Array] | None:
    """Sample times, shift weight per sample and the horizontal target direction.

    The weight is 0 to the top, rises to 1 in early downswing, holds to the
    face's pass nearest its address place and fades out after it.
    """
    from src.tools.native_viewer_export.club_pose import ClubPoseModel

    model = ClubPoseModel(swing.bundle.spec_bytes)
    names = swing.bundle.coordinate_order
    faces = [model.face_world(_coords(names, r)) for r in swing.q]
    centres = np.array([f.centre_m for f in faces], dtype=float)
    times = np.array([swing.time_s(i) for i in range(swing.n_states)])
    try:
        top = top_of_backswing_index(times, centres)
    except ValueError:
        return None
    pass_i = top + int(np.argmin(np.linalg.norm(centres[top:] - centres[0], axis=1)))
    aim = np.asarray(faces[0].normal, dtype=float)[:2]
    if pass_i <= top or float(np.linalg.norm(aim)) < 1e-6:
        return None
    build = BUILD_FRACTION * (times[pass_i] - times[top])
    weight = _min_jerk((times - times[top]) / build)
    weight *= 1.0 - _min_jerk((times - times[pass_i]) / RELEASE_S)
    return times, weight, aim / np.linalg.norm(aim)


def shift_weight(swing: SwingInput) -> SwingInput:
    """``swing`` with the early-downswing lead-side weight shift applied.

    A swing already shifted, without a club, root translation, legs, contact
    spheres or a backswing is returned unchanged, as is one whose feet cannot
    stay planted within the depth and slip tolerances (logged).
    Postconditions: only root translation and leg samples change, only after
    the top of the backswing; ``v`` carries the changed rates.
    """
    if not isinstance(swing, SwingInput):
        raise TypeError(f"swing must be a SwingInput, got {type(swing).__name__}")
    if swing.weight_shifted:
        return swing
    try:
        from src.engines.physics_engines.mujoco.python.overlay_source import (
            MujocoOverlaySource,
        )

        source = MujocoOverlaySource(swing.bundle.spec_bytes)
        ranges = _ranges_rad(json.loads(swing.bundle.spec_bytes))
        profile = _profile(swing)
    except (ImportError, ValueError, KeyError, TypeError) as exc:
        logger.info("weight shift skipped: %s", exc)
        return swing
    names = list(swing.bundle.coordinate_order)
    if profile is None or not set(_ROOT) <= set(names):
        return swing
    times, weight, aim = profile
    q = np.asarray(swing.q, dtype=float)
    legs = [i for i, n in enumerate(names) if n.endswith(("_l", "_r"))]
    root = [names.index(n) for n in _ROOT]
    first = source.contact_sphere_points(_coords(names, q[0]))
    lead = max(
        ("_l", "_r"),
        key=lambda s: sum(
            float(p[:2] @ aim) for n, (p, _) in first.items() if n.endswith(s)
        ),
    )
    move = np.array([LEAD_SHIFT_M * aim[0], LEAD_SHIFT_M * aim[1], -PELVIS_DROP_M])
    out = q.copy()
    worst: Array = np.zeros(2)
    for i in np.nonzero(weight > 0.0)[0]:
        pts = source.contact_sphere_points(_coords(names, q[i]))
        now = _load(pts, lead) / max(_load(pts), 1e-12)
        share = now + weight[i] * max(LEAD_SHARE - now, 0.0)
        row = q[i].copy()
        row[root] += weight[i] * move
        row[legs] += out[i - 1, legs] - q[i - 1, legs]  # warm start
        out[i], fit = _fit_legs(
            source, names, ranges, row, legs, _targets(pts, lead, share), q[i]
        )
        worst = np.maximum(worst, fit)
    if worst[0] > _DEPTH_TOL_M or worst[1] > _SLIP_TOL_M:
        logger.warning(
            "weight shift refused: feet off %.1f mm deep, %.1f mm slip", *(worst * 1e3)
        )
        return swing
    others = [j for j in range(len(names)) if j not in set(legs) | set(root)]
    ensure(
        bool(np.array_equal(out[:, others], q[:, others])), "only root and legs move"
    )
    base_v = swing.v if swing.v is not None else swing.bundle.reference_v
    v = np.asarray(base_v, dtype=float) + np.gradient(out - q, times, axis=0)
    logger.info("weight shift applied: depth %.1f mm, slip %.1f mm", *(worst * 1e3))
    return replace(swing, q=out, v=v, weight_shifted=True)
