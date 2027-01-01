"""Convert a motion-layers/v1 NPZ to JSON for the offline SwingLab viewer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from src.shared.python.biomechanics.conventions import finite_scalar
from src.shared.python.motion_layers import MotionLayerReplay
from src.shared.python.motion_layers.replay import SCHEMA


def browser_record(path: Path, fps: float) -> str:
    """Preserve the manifest and arrays. The video rate is external to v1."""
    try:
        fps = finite_scalar(fps, "frame rate")
    except OverflowError as error:
        raise ValueError("Replay frame rate is out of range") from error
    if fps <= 0:
        raise ValueError("Supply the positive frame rate used for the replay")
    with np.load(path, allow_pickle=False) as data:
        try:
            manifest = json.loads(str(data["manifest"]))
        except (KeyError, json.JSONDecodeError, RecursionError) as error:
            raise ValueError("Invalid replay archive manifest") from error
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema") != SCHEMA
        or manifest.get("kinematic_replay") is not True
    ):
        raise ValueError(f"Expected a flagged {SCHEMA} archive")
    replay = MotionLayerReplay.load(path)
    if replay.manifest() != manifest:
        raise ValueError("Replay units, frame, notice or diagnostics disagree")
    arrays = {key: value.tolist() for key, value in replay.arrays.items()}
    return json.dumps(
        {
            # Guard consumers of either the envelope or the original manifest.
            "kinematic_replay": True,
            "notice": manifest["notice"],
            "manifest": manifest,
            "arrays": arrays,
            "fps": fps,
        },
        allow_nan=False,
        separators=(",", ":"),
    )


def main() -> None:
    """Write a new JSON file, leaving any existing file alone."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fps", type=float, required=True)
    args = parser.parse_args()
    text = browser_record(args.archive, args.fps)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(text)


if __name__ == "__main__":
    main()
