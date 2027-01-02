"""Versioned replay contract and its honesty rules (#18140).

A replay moves recorded poses on separate clocks. It has no valid velocities,
forces or energy, so every record says so and dynamics code refuses it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np

from src.shared.python.biomechanics.conventions import finite_scalar

from .layers import (
    ARM_CUTS,
    BodyTree,
    CutError,
    LayerSplit,
    Poses,
    SourceSwing,
    ThoraxHold,
    golfer_split,
    recompose,
)
from .takes import ReplayFrame

SCHEMA: Final = "motion-layers/v1"
REPLAY_NOTICE: Final = "Kinematic replay - not a dynamic simulation"
GRIP_LIMIT_M: Final = 0.005
_SHA256: Final = re.compile(r"[0-9a-f]{64}")
_ARRAYS: Final = (
    "pivot_time_s",
    "arm_time_s",
    "take",
    "hard_cut",
    "q",
    "grip_residual_m",
)


class GolferRig(Protocol):
    """Kinematics supplied by the recorded golfer's model."""

    coordinate_order: tuple[str, ...]

    def tree(self) -> BodyTree:
        """Return the recorded rig topology and its closure constraints."""

    def body_poses(self, q: np.ndarray) -> Poses:
        """Evaluate world transforms for all bodies at the supplied coordinates."""

    def grip_residual_m(self, q: np.ndarray) -> float:
        """Measure hand-to-grip separation in metres at the supplied coordinates."""


def _rows(
    swing: SourceSwing, split: LayerSplit, frames: Sequence[ReplayFrame]
) -> np.ndarray:
    return np.array(
        [recompose(swing, split, f.pivot_time_s, f.arm_time_s) for f in frames]
    )


def reject_kinematic_replay(record: Mapping[str, Any]) -> None:
    """Raise ``ValueError`` when ``record`` is flagged as a motion-layer replay."""
    if record.get("kinematic_replay"):
        raise ValueError(
            "Kinematic replay: recomposed poses carry no dynamics, so forces, "
            "energy and attribution cannot be computed from them"
        )


def clearance_lines(
    club_low_m: float | None, ball_gap_m: float | None, grip_residual_m: float | None
) -> tuple[str, str, str, str]:
    """Ground, ball, grip and body lines. Missing geometry reads "not checked".

    ``club_low_m`` is the lowest clubhead point above the ground. The lines
    report; they never correct the pose.
    """
    ground = ball = grip = "not checked"
    if club_low_m is not None:
        side = "above" if club_low_m >= 0 else "below"
        ground = f"clubhead {abs(club_low_m) * 100:.1f} cm {side} ground"
        ground = ground if club_low_m >= 0 else f"WARNING {ground}"
    if ball_gap_m is not None:
        ball = f"clubhead {ball_gap_m * 100:.1f} cm from ball"
    if grip_residual_m is not None:
        grip = f"{grip_residual_m * 1000:.1f} mm between hands"
        grip = grip if grip_residual_m <= GRIP_LIMIT_M else f"WARNING {grip}"
    return (f"Ground: {ground}", f"Ball: {ball}", f"Grip: {grip}", "Body: not checked")


@dataclass(frozen=True)
class MotionLayerReplay:
    """Recomposed coordinates, both clocks and the grip residual per frame.

    ``recording_sha256`` identifies the recorded swing the replay came from
    (see ``SourceSwing.recording_sha256``). Archives written before this field
    existed load with ``None``.
    """

    coordinate_order: tuple[str, ...]
    layers: Mapping[str, Any]
    arrays: Mapping[str, np.ndarray]
    recording_sha256: str | None = None

    def __post_init__(self) -> None:
        if set(self.arrays) != set(_ARRAYS):
            raise ValueError(f"arrays must be exactly {_ARRAYS}")
        frames = len(self.arrays["pivot_time_s"])
        if not frames or any(len(a) != frames for a in self.arrays.values()):
            raise ValueError("every array needs one row per frame")
        if self.arrays["q"].shape[1:] != (len(self.coordinate_order),):
            raise ValueError("q must be (frames, coordinates)")
        if self.recording_sha256 is not None and (
            not isinstance(self.recording_sha256, str)
            or not _SHA256.fullmatch(self.recording_sha256)
        ):
            raise ValueError("recording_sha256 must be 64 lowercase hex digits")
        grip = self.arrays["grip_residual_m"]
        if (
            grip.ndim != 1
            or grip.dtype.kind not in "iuf"
            or not np.isfinite(grip).all()
            or (grip < 0).any()
        ):
            raise ValueError(
                "grip_residual_m needs one finite nonnegative gap per frame"
            )
        self._check_release()

    def _check_release(self) -> None:
        cut = self.layers.get("cut")
        arm = isinstance(cut, str) and cut in ARM_CUTS
        label = self.layers.get("grip") == "grip released"
        link = self.layers.get("released_constraint")
        if not arm and not label and link is None:
            return
        if arm and label and isinstance(link, Mapping):
            ends = link.get("bodies")
            distal = self.layers.get("distal", ())
            if (
                link.get("name") == "native_grip"
                and link.get("kind") == "weld"
                and isinstance(ends, list)
                and len(ends) == 2
                and isinstance(distal, list)
                and all(
                    isinstance(name, str) and name.strip() for name in ends + distal
                )
                and (ends[0] in distal) != (ends[1] in distal)
            ):
                return
        raise ValueError("only an arm cut can carry an explicit native_grip release")

    @classmethod
    def build(
        cls,
        swing: SourceSwing,
        split: LayerSplit,
        frames: Sequence[ReplayFrame],
        grip_residual_m: Callable[[np.ndarray], float],
    ) -> MotionLayerReplay:
        """Recompose every scheduled frame and measure its grip."""
        return cls._record(
            swing, split, frames, grip_residual_m, _rows(swing, split, frames)
        )

    @classmethod
    def build_golfer(
        cls,
        swing: SourceSwing,
        frames: Sequence[ReplayFrame],
        rig: GolferRig,
        *,
        cut: str,
        release_grip: bool = False,
        hold: ThoraxHold | None = None,
    ) -> MotionLayerReplay:
        """Replay a named v2 cut, reporting the measured grip gap on every frame.

        Only unilateral shoulder, elbow and wrist cuts may release native_grip.
        A position hold is available only at the thorax. No IK is performed.
        """
        tree = rig.tree()
        split, released = golfer_split(tree, cut, release_grip=release_grip)
        if (
            swing.coordinate_order != rig.coordinate_order
            or len(set(swing.coordinate_order)) != len(swing.coordinate_order)
            or set(swing.coordinate_order) != set(tree.coordinates)
        ):
            raise CutError(
                "source coordinates must match the complete rig coordinate order"
            )
        if hold is not None and cut != "thorax":
            raise CutError("position hold requires a thorax cut")
        rows = _rows(swing, split, frames)
        metadata: dict[str, Any] = {"cut": cut}
        if released is not None:
            metadata["grip"] = "grip released"
            metadata["released_constraint"] = {
                "name": released.name,
                "kind": released.kind,
                "bodies": list(released.bodies),
            }
        if hold is not None:
            target = hold._apply(tree, split.cut_body, swing, rig.body_poses, rows)
            metadata["thorax_hold"] = {
                "freeze_s": float(hold.freeze_s),
                "origin_local_m": list(hold.origin_local_m),
                "target_world_m": target.tolist(),
            }
        return cls._record(swing, split, frames, rig.grip_residual_m, rows, **metadata)

    @classmethod
    def _record(
        cls,
        swing: SourceSwing,
        split: LayerSplit,
        frames: Sequence[ReplayFrame],
        grip_residual_m: Callable[[np.ndarray], float],
        q: np.ndarray,
        **metadata: Any,
    ) -> MotionLayerReplay:
        layers = {
            "cut_body": split.cut_body,
            "distal": sorted(split.distal_bodies),
            **metadata,
        }
        clocks = {
            name: np.array([getattr(f, name) for f in frames]) for name in _ARRAYS[:4]
        }
        grip = np.array(
            [finite_scalar(grip_residual_m(row), "grip_residual_m") for row in q]
        )
        return cls(
            swing.coordinate_order,
            layers,
            {**clocks, "q": q, "grip_residual_m": grip},
            recording_sha256=swing.recording_sha256,
        )

    def require_capture(self, capture: SourceSwing) -> None:
        """Raise ``ValueError`` unless this replay was recorded from ``capture``.

        A record with no recording identity cannot be confirmed against any
        capture, so it is refused rather than assumed to match.
        """
        if self.recording_sha256 is None:
            raise ValueError(
                "Kinematic replay has no recording identity; cannot confirm it "
                "was recorded from this capture"
            )
        if self.recording_sha256 != capture.recording_sha256:
            raise ValueError(
                "Kinematic replay was recorded from a different capture "
                f"({self.recording_sha256} != {capture.recording_sha256})"
            )

    def grip_line(self, frame: int) -> str:
        """Display the observed gap, including an explicit release even at zero gap."""
        gap = float(self.arrays["grip_residual_m"][frame])
        if released := self.layers.get("released_constraint"):
            return f"grip released ({released['name']}), {gap * 1000:.1f} mm gap, IK not run"
        return clearance_lines(None, None, gap)[2]

    def manifest(self) -> dict[str, Any]:
        """Schema, units, frames, layer membership and diagnostics."""
        grip = self.arrays["grip_residual_m"]
        manifest: dict[str, Any] = {
            "schema": SCHEMA,
            "kinematic_replay": True,
            "notice": REPLAY_NOTICE,
            "units": {"time": "s", "length": "m", "angle": "rad"},
            "frame": "right-handed world, Z up; joint coordinates of the source model",
            "coordinate_order": list(self.coordinate_order),
            "layers": deepcopy(dict(self.layers)),
            "diagnostics": {
                "grip_limit_m": GRIP_LIMIT_M,
                "grip_residual_max_m": float(grip.max()),
                "grip_flagged_frames": np.flatnonzero(grip > GRIP_LIMIT_M).tolist(),
            },
        }
        if self.recording_sha256 is not None:
            manifest["recording_sha256"] = self.recording_sha256
        return manifest

    def save(self, path: Path) -> None:
        """Write one compressed ``.npz`` with the manifest beside the arrays."""
        record: dict[str, Any] = dict(self.arrays)
        record["manifest"] = json.dumps(self.manifest())
        np.savez_compressed(path, **record)

    @classmethod
    def load(
        cls, path: Path, *, capture: SourceSwing | None = None
    ) -> MotionLayerReplay:
        """Read a replay; ``ValueError`` for another schema or a different capture.

        ``capture`` is the recorded swing this replay is opened against. When
        given, the record must carry a matching ``recording_sha256``.
        """
        with np.load(path, allow_pickle=False) as data:
            manifest = json.loads(str(data["manifest"]))
            if manifest.get("schema") != SCHEMA:
                raise ValueError(f"unsupported schema {manifest.get('schema')!r}")
            arrays = {name: data[name] for name in _ARRAYS}
        replay = cls(
            tuple(manifest["coordinate_order"]),
            manifest["layers"],
            arrays,
            recording_sha256=manifest.get("recording_sha256"),
        )
        if capture is not None:
            replay.require_capture(capture)
        return replay
