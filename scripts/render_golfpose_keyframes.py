"""Render 5 swing-event keyframes from a ``golfpose_v1`` JSON (#16430 PR2 QC).

Headless (Agg). Frames nearest to address, mid-backswing, top, impact and
finish are drawn as COCO-17 skeletons plus the club line, one PNG per event.
This is a visual QC aid for the GolfPose IK bridge, not a dynamics claim.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.shared.python.motion_datasets.golfpose_adapter import adapt_golfpose
from src.shared.python.motion_datasets.golfpose_contract import GolfPoseSequenceV1

_BONES = (
    ("nose", "left_eye"),
    ("nose", "right_eye"),
    ("left_eye", "left_ear"),
    ("right_eye", "right_ear"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_hip", "right_hip"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
    ("left_wrist", "right_wrist"),
    ("left_hand", "club_grip"),
    ("right_hand", "club_grip"),
    ("club_grip", "club_shaft"),
    ("club_shaft", "club_head"),
)


def _nearest(time_s: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(time_s - target)))


def render_keyframes(sequence: GolfPoseSequenceV1, out_dir: Path) -> list[Path]:
    """Render one PNG per swing event and return the written paths."""
    trajectory = adapt_golfpose(sequence)
    names = list(trajectory.keypoints.names)
    positions = trajectory.keypoints.positions_m
    time_s = trajectory.keypoints.time_s
    events = trajectory.events
    targets = {
        "address": events.address_s,
        "backswing": 0.5 * (events.address_s + events.top_s),
        "top": events.top_s,
        "impact": events.impact_s,
        "finish": events.finish_s,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for label, target_s in targets.items():
        frame = _nearest(time_s, target_s)
        points = {name: positions[frame, i] for i, name in enumerate(names)}
        fig, ax = plt.subplots(figsize=(5, 6), dpi=120)
        for a, b in _BONES:
            ax.plot(
                [points[a][0], points[b][0]],
                [points[a][2], points[b][2]],
                color="#cc3300" if "club" in a or "club" in b else "#1155cc",
                linewidth=2,
            )
        ax.scatter(
            [p[0] for p in points.values()],
            [p[2] for p in points.values()],
            s=14,
            color="#1155cc",
        )
        ax.set_title(f"GolfPose {label} (frame {frame}, t={time_s[frame]:.2f} s)")
        ax.set_xlabel("x (m, Z-up canonical)")
        ax.set_ylabel("z (m)")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        path = out_dir / f"golfpose_{label}.png"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        written.append(path)
    return written


def main() -> int:
    """Run the keyframe-render CLI and return its exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", required=True, help="golfpose_v1 JSON file")
    parser.add_argument("--out-dir", required=True, help="PNG output directory")
    args = parser.parse_args()
    payload = json.loads(Path(args.sequence).read_text(encoding="utf-8"))
    sequence = GolfPoseSequenceV1.from_dict(payload)
    for path in render_keyframes(sequence, Path(args.out_dir)):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
