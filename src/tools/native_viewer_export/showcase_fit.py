"""Write the showcase fit of a capture from its motion-matching rollout (#17978).

    python3 -m src.tools.native_viewer_export.showcase_fit SWING.c3d ROLLOUT.npz
    MUJOCO_GL=egl python3 -m src.shared.python.showcase.side_by_side_cli SWING.c3d OUT.mp4

``ROLLOUT.npz`` is a same-input bundle that tracked this capture: the output of
``scripts/same_input_bundle.py export``, or of ``kinetic_match --method
feedback_tracked_dynamics`` run on one. Joints are forward kinematics of its
states. Grip loads are the weld solve of its efforts and ground loads the
shared contact law, both through the exporter's overlay feed: model estimates,
never measurements. Nothing is filled in. A quantity the rollout cannot supply
stops the run, or is stored as NaN with the reason in ``withheld``.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import BadZipFile

import numpy as np
from numpy.typing import NDArray

from src.shared.python.showcase.side_by_side_video import (
    FIT_DECLARATIONS,
    read_capture,
)
from src.tools.native_viewer_export.club_pose import ClubPoseModel
from src.tools.native_viewer_export.core import SwingInput, load_swing_input
from src.tools.native_viewer_export.impact_card import address_target_direction
from src.tools.native_viewer_export.overlay import build_overlay_feed

Array = NDArray[np.float64]

#: Model hinge whose anchor is each point; pairs are (lead-named left, right).
JOINT_ANCHORS: dict[str, tuple[str, ...]] = {
    "neck": ("NeckInputX",),
    "shoulder": ("LSInputX", "RSInputX"),
    "elbow": ("LEInput", "REInput"),
    "wrist": ("LWInputX", "RWInputX"),
    "hip": ("hip_flexion_l", "hip_flexion_r"),
    "knee": ("knee_angle_l", "knee_angle_r"),
    "ankle": ("ankle_angle_l", "ankle_angle_r"),
    "toe": ("mtp_angle_l", "mtp_angle_r"),
}
_GRIP, _BALL = 16, 18
_GRF, _FREE_MOMENT = "contact:grf_net", "contact:free_moment_net"
_TRACKED_MODE = "feedback_tracked_dynamics"
LOADS_SOURCE = (
    "rollout model estimates, not measured: ground loads from the shared contact "
    "law, grip loads from the weld solve of the bundle efforts"
)


class ShowcaseFitError(ValueError):
    """The rollout cannot truthfully supply the showcase fit."""


def load_rollout(bundle_path: Path, capture_sha256: str) -> SwingInput:
    """The swing of a bundle that is a dynamic rollout of this capture.

    Raises:
        ShowcaseFitError: for another or an unnamed capture, a bundle whose
            efforts did not produce its states, a rejected kinetic match, a
            lead-in, an unknown capture clock or all-zero efforts.
    """
    swing = load_swing_input(Path(bundle_path), swing="showcase", club="club")
    bundle = swing.bundle
    provenance = bundle.provenance
    recorded = provenance.get("capture_sha256")
    if not recorded:
        raise ShowcaseFitError("the bundle records no capture_sha256")
    if recorded != capture_sha256:
        raise ShowcaseFitError("the bundle tracked a different capture")
    mode = provenance.get("replay_mode")
    if mode not in (None, _TRACKED_MODE):
        raise ShowcaseFitError(
            f"replay_mode {mode!r}: its loads are not the ones that produced the "
            f"states; use a pipeline export or a {_TRACKED_MODE} match"
        )
    match = provenance.get("kinetic_match")
    if match and match.get("verdict") != "plausible":
        raise ShowcaseFitError(
            f"kinetic match verdict {match.get('verdict')}: {match.get('reasons')}"
        )
    if "lead_in" in provenance:
        raise ShowcaseFitError("a lead-in bundle does not start on the capture clock")
    _clock_start(swing)
    if not np.any(bundle.efforts):
        raise ShowcaseFitError("the bundle efforts are all zero: it has no dynamics")
    return swing


def showcase_rotation(swing: SwingInput) -> Array:
    """Rotation about Z taking the address-face target line to +X."""
    x, y, _ = address_target_direction(swing)
    return np.array([[x, y, 0.0], [-y, x, 0.0], [0.0, 0.0, 1.0]])


def _coords(swing: SwingInput, state: int) -> dict[str, float]:
    names = swing.bundle.coordinate_order
    return dict(zip(names, map(float, swing.q[state]), strict=True))


def showcase_origin(swing: SwingInput) -> Array:
    """Native point under the address face centre, on the model ground."""
    model = ClubPoseModel(swing.bundle.spec_bytes)
    face = model.face_world(_coords(swing, 0)).centre_m
    return np.array([face[0], face[1], model.ground_height_m])


def _clock_start(swing: SwingInput) -> float:
    """Capture time (s) of bundle state zero."""
    target = swing.bundle.target_time_s
    if target is None:
        raise ShowcaseFitError("no target_time_s: the capture clock is unknown")
    return float(target[0])


def _state_positions(swing: SwingInput, frames: int, rate_hz: float) -> Array:
    """Fractional rollout state of each capture sample (ends within half a step)."""
    bundle = swing.bundle
    times = np.arange(frames) / rate_hz - _clock_start(swing)
    half = 0.5 * bundle.dt_s + 1e-9
    end = (len(swing.q) - 1) * bundle.dt_s
    if times[0] < -half or times[-1] > end + half:
        raise ShowcaseFitError(
            f"the rollout ({end:.3f} s) does not cover the capture ({times[-1]:.3f} s)"
        )
    return np.clip(times / bundle.dt_s, 0, len(swing.q) - 1)


def _coords_at(swing: SwingInput, position: float) -> dict[str, float]:
    """Coordinates at a fractional state, linear between the 1 ms states."""
    low = int(position)
    high = min(low + 1, len(swing.q) - 1)
    first, second = _coords(swing, low), _coords(swing, high)
    fraction = position - low
    return {k: v + fraction * (second[k] - v) for k, v in first.items()}


def _impact(
    swing: SwingInput, frames: int, rate_hz: float, supplied: int | None
) -> tuple[int, str]:
    """Impact sample and where it came from.

    A rollout that struck the ball gives the last sample at least one step
    before contact, because the load solve omits the ball impulse. Otherwise
    the recorded reference impact is used, and only then an operator value.
    """
    bundle = swing.bundle
    start = _clock_start(swing)
    record = bundle.provenance.get("ball_impact")
    split = bundle.provenance.get("impact_split_time_s")
    found: tuple[int, str] | None = None
    if record and record.get("force_world_n") is not None:
        clean = float(record["t_start_s"]) + start - bundle.dt_s
        found = math.floor(clean * rate_hz + 1e-9), "before rollout ball contact"
    elif split is not None:
        found = round((float(split) + start) * rate_hz), "recorded reference impact"
    if found is not None and supplied is not None:
        raise ShowcaseFitError("the bundle already records impact; drop the override")
    if found is None:
        if supplied is None:
            raise ShowcaseFitError("no impact recorded; pass --impact-frame")
        found = supplied, "supplied by the operator"
    if not 1 <= found[0] < frames:
        raise ShowcaseFitError(f"impact frame {found[0]} is outside 1..{frames - 1}")
    return found


def _head_offset(spec: Mapping[str, Any]) -> Array:
    """Head centre of mass in the ``Head`` frame's body (homogeneous)."""
    try:
        frame = next(f for f in spec["frames"] if f["name"] == "Head")
        body = next(b for b in spec["bodies"] if b["name"] == frame["body"])
    except StopIteration as exc:
        raise ShowcaseFitError("the specification has no Head body") from exc
    masses = [float(s["mass_kg"]) for s in body["solids"]]
    centres = [
        np.asarray(s["placement"], dtype=float) @ np.append(s["com_m"], 1.0)
        for s in body["solids"]
    ]
    centre = np.average(centres, axis=0, weights=masses)
    return np.linalg.solve(np.asarray(frame["placement"], dtype=float), centre)


def _head_point(pose: Array, offset: Array) -> Array:
    return (pose @ offset)[:3]


def _grip_point(model: ClubPoseModel, coords: Mapping[str, float]) -> Array:
    return model.grip_midpoint_world(coords)


def _points(swing: SwingInput, positions: Array) -> Array:
    """Native-world showcase points ``[N, 19, 3]``; the ball is left NaN."""
    from src.engines.physics_engines.mujoco.python.overlay_source import (
        MujocoOverlaySource,
    )

    source = MujocoOverlaySource(swing.bundle.spec_bytes)
    model = ClubPoseModel(swing.bundle.spec_bytes)
    offset = _head_offset(json.loads(swing.bundle.spec_bytes))
    out = np.full((len(positions), 19, 3), np.nan)
    for row, position in enumerate(positions):
        coords = _coords_at(swing, float(position))
        joints = source.joint_frames(coords)
        try:
            anchors = [
                joints[name].anchor_m
                for names in JOINT_ANCHORS.values()
                for name in names
            ]
        except KeyError as exc:
            raise ShowcaseFitError(f"the model has no joint {exc}") from exc
        out[row, 0] = _head_point(source.frame_poses(coords)["Head"], offset)
        out[row, 1:_GRIP] = anchors
        out[row, _GRIP] = _grip_point(model, coords)
        out[row, _GRIP + 1] = model.face_world(coords).centre_m
    return out


def _loads(swing: SwingInput, states: Sequence[int]) -> tuple[Array, Array]:
    """Native-world grip and ground wrenches at the given rollout states.

    Loads are evaluated only at states, where the efforts and kinematics belong
    together; each grip wrench is taken at that state's grip midpoint.
    """
    feed, _ = build_overlay_feed(swing, "mujoco", grip=True)
    analyses_of = feed.grip_analyses
    if analyses_of is None:
        raise ShowcaseFitError("the overlay feed carries no grip analysis")
    model = ClubPoseModel(swing.bundle.spec_bytes)
    grip, ground = np.empty((len(states), 6)), np.empty((len(states), 6))
    for row, state in enumerate(states):
        wrenches = {w.label: w for w in feed.frame_at(state).wrenches}
        force, moment = wrenches.get(_GRF), wrenches.get(_FREE_MOMENT)
        if force is None or moment is None:
            raise ShowcaseFitError(
                f"no loaded ground contact at capture frame {row}: no centre of "
                "pressure or free moment"
            )
        (analysis,) = analyses_of([state])
        if analysis.net_force_n is None or analysis.couple_at_midpoint_nm is None:
            raise ShowcaseFitError(
                f"grip wrench unavailable at capture frame {row}: "
                f"{analysis.unavailable_reason}"
            )
        at_grip = analysis.net_wrench_at(_grip_point(model, _coords(swing, state)))
        grip[row] = (*at_grip.force_n, *at_grip.torque_nm)
        ground[row] = (*force.force_n, *moment.torque_nm)
    return grip, ground


def _ball(swing: SwingInput) -> Array | None:
    record = swing.bundle.provenance.get("ball_impact") or {}
    centre = record.get("ball_centre_m")
    return None if centre is None else np.asarray(centre, dtype=float)


def build_showcase_fit(
    capture: Path, bundle: Path, *, impact_frame: int | None = None
) -> dict[str, Any]:
    """The arrays of ``INPUT.showcase.npz`` for ``capture`` from ``bundle``.

    Postcondition: shown values are finite; grip and ground loads after impact,
    and the ball wherever the rollout does not place it, are NaN.

    Raises:
        ShowcaseFitError: when the rollout cannot supply a required quantity.
    """
    digest, frames, rate_hz = read_capture(Path(capture))
    swing = load_rollout(bundle, digest)
    positions = _state_positions(swing, frames, rate_hz)
    impact, impact_source = _impact(swing, frames, rate_hz, impact_frame)
    rotation, origin = showcase_rotation(swing), showcase_origin(swing)

    native = _points(swing, positions)
    loaded = _loads(swing, [int(i) for i in np.rint(positions[: impact + 1])])
    joints = (native - origin) @ rotation.T
    grip, ground = np.full((frames, 6), np.nan), np.full((frames, 6), np.nan)
    for target, value in zip((grip, ground), loaded, strict=True):
        # Vectors only rotate: moving the origin leaves them unchanged.
        target[: impact + 1, :3] = value[:, :3] @ rotation.T
        target[: impact + 1, 3:] = value[:, 3:] @ rotation.T

    withheld = ["grip and ground loads after impact (ball impulse not in the solve)"]
    ball = _ball(swing)
    if ball is None:
        withheld.append("ball (the rollout places none)")
    else:
        joints[: impact + 1, _BALL] = rotation @ (ball - origin)
        withheld.append("ball after impact (no ball flight in the rollout)")

    shown = (joints[:, :_BALL], grip[: impact + 1], ground[: impact + 1])
    if not all(np.isfinite(a).all() for a in shown):
        raise ShowcaseFitError("the model returned a non-finite value")
    return {
        "source_sha256": np.array(digest),
        "impact_frame": np.array(impact),
        "joints_m": joints,
        "grip_wrench": grip,
        "ground_wrench": ground,
        **{key: np.array(value) for key, value in FIT_DECLARATIONS.items()},
        "impact_source": np.array(impact_source),
        "loads_source": np.array(LOADS_SOURCE),
        "withheld": np.array("; ".join(withheld)),
        "bundle_sha256": np.array(sha256(Path(bundle).read_bytes()).hexdigest()),
    }


def write_showcase_fit(
    capture: Path,
    bundle: Path,
    out: Path | None = None,
    *,
    impact_frame: int | None = None,
) -> Path:
    """Build the fit and publish it atomically (default ``CAPTURE.showcase.npz``)."""
    target = Path(out) if out else Path(f"{capture}.showcase.npz")
    if target.resolve() in (Path(capture).resolve(), Path(bundle).resolve()):
        raise ShowcaseFitError("the output must not overwrite an input")
    fit = build_showcase_fit(capture, bundle, impact_frame=impact_frame)
    with TemporaryDirectory(dir=target.parent) as folder:
        partial = Path(folder) / "fit.npz"
        np.savez(partial, **fit)
        partial.replace(target)
    return target


def main(argv: Sequence[str] | None = None) -> int:
    """Command line; exit 0 on success, 2 on usage and 4 on a refused input."""
    parser = argparse.ArgumentParser(
        prog="python3 -m src.tools.native_viewer_export.showcase_fit",
        description="Write CAPTURE.showcase.npz from a rollout bundle of CAPTURE.",
    )
    parser.add_argument("capture", type=Path, help=".c3d or .rw3 swing")
    parser.add_argument("bundle", type=Path, help="same-input rollout bundle (.npz)")
    parser.add_argument("--out", type=Path, help="default CAPTURE.showcase.npz")
    parser.add_argument(
        "--impact-frame",
        type=int,
        help="zero-based impact sample, only if the bundle records no impact",
    )
    args = parser.parse_args(argv)
    try:
        target = write_showcase_fit(
            args.capture, args.bundle, args.out, impact_frame=args.impact_frame
        )
        with np.load(target, allow_pickle=False) as fit:
            summary = (
                f"impact frame {fit['impact_frame'].item()} "
                f"({fit['impact_source'].item()}); withheld: {fit['withheld'].item()}"
            )
    except (
        ImportError,
        ValueError,
        OSError,
        RuntimeError,
        KeyError,
        BadZipFile,
        EOFError,
    ) as exc:
        sys.stderr.write(f"[showcase-fit] {' '.join(str(exc).split())}\n")
        return 4
    sys.stdout.write(f"{target}\n{summary}\nLoads are {LOADS_SOURCE}.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
