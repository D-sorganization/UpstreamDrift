"""Plots, event stills and an optional clip; synthetic pair unless inputs given."""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np

from ..render.context import Context
from ..render.golfer import Golfer
from ..render.payload import load_payload
from ..render.pose import PoseTrack, load_pose, synthetic_pose
from .avatar import Duel
from .plots import wrench_figure
from .series import extract, synthetic_comparison

logger = logging.getLogger(__name__)


def _context(
    wire: Mapping[str, Any], side: str, pose: PoseTrack, scratch: Path
) -> Context:
    path = scratch / f"{side}.json"
    path.write_text(json.dumps(wire[side]), encoding="utf-8")
    return Context.build(pose, load_payload(path))


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, help="local comparison payload")
    parser.add_argument("--subject-pose", type=Path)
    parser.add_argument("--reference-pose", type=Path)
    parser.add_argument("--clip", action="store_true", help="also write the MP4")
    parser.add_argument("--subject-mesh", type=Path, nargs=2, metavar=("NPZ", "JSON"))
    parser.add_argument("--reference-mesh", type=Path, nargs=2, metavar=("NPZ", "JSON"))
    parser.add_argument("--caveat", help="one short line replacing the limits")
    args = parser.parse_args(argv)
    meshes = (args.subject_mesh, args.reference_mesh)
    if any(meshes) and not all(meshes):
        parser.error("give --subject-mesh and --reference-mesh together")
    inputs = (args.comparison, args.subject_pose, args.reference_pose)
    if any(inputs) and not all(inputs):
        parser.error("give --comparison with both poses, or none of them")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.comparison:
        wire = json.loads(args.comparison.read_text(encoding="utf-8"))
        poses = [load_pose(p) for p in inputs[1:]]
    else:
        wire = synthetic_comparison()
        poses = [synthetic_pose(len(wire["subject"]["frames"]))] * 2
    args.out.mkdir(parents=True, exist_ok=True)
    loads = extract(wire)
    for name, load in loads.items():
        wrench_figure(wire, load).save(args.out / f"{name}.png")
    with tempfile.TemporaryDirectory() as scratch:
        subject, reference = (
            _context(wire, side, pose, Path(scratch))
            for side, pose in zip(("subject", "reference"), poses, strict=True)
        )
    golfers = None
    if all(meshes):
        golfers = (Golfer.load(*meshes[0]), Golfer.load(*meshes[1]))
    duel = Duel(wire, loads, subject, reference, golfers, args.caveat)
    phase = np.asarray(wire["phase"])
    for number, event in enumerate(wire["events"]):
        sample = int(np.abs(phase - number).argmin())
        duel.view(sample).save(args.out / f"avatars_{event}.png")
        logger.info("wrote %s", event)
    if args.clip:
        path = args.out / "lower_on_upper.mp4"
        with imageio.get_writer(path, fps=30, quality=8, macro_block_size=8) as writer:
            for sample in range(len(phase)):
                writer.append_data(  # type: ignore[attr-defined]
                    np.asarray(duel.view(sample))
                )


if __name__ == "__main__":
    main()
