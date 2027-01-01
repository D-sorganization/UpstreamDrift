"""Drape an exported posed-mesh archive without changing solver inputs (#18408)."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np

from .torso_drape import drape_frames

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    """Write a fresh archive and appearance receipt; reject invalid inputs with 2."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("static", "mesh", "rest", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.output.exists() or args.output.with_suffix(".json").exists():
            raise ValueError("output and receipt must be new files")
        if args.output.suffix != ".npz":
            raise ValueError("output must end in .npz")
        scene = json.loads(args.static.read_text(encoding="utf-8"))
        with np.load(args.mesh, allow_pickle=False) as stored:
            arrays = dict(stored)
        frames = arrays["V"]
        if (
            frames.ndim != 3
            or frames.shape[-1] != 3
            or not len(frames)
            or frames.dtype.kind != "f"
            or not np.isfinite(frames).all()
        ):
            raise ValueError("V must be finite floating (frames, vertices, 3)")
        occupied: set[int] = set()
        names: set[str] = set()
        for record in scene["skins"]:
            start, count = record["va"], record["vn"]
            if type(start) is not int or type(count) is not int or count < 1:
                raise ValueError("skin offsets/counts must be integers, count positive")
            indices = set(range(start, start + count))
            if (
                start < 0
                or start + count > frames.shape[1]
                or occupied & indices
                or record["name"] in names
            ):
                raise ValueError("skin records overlap, duplicate or exceed V")
            occupied.update(indices)
            names.add(record["name"])
        with np.load(args.rest, allow_pickle=False) as rest:
            moved = drape_frames(
                scene["skins"],
                frames,
                rest["rest_shirt"],
                rest_skin=rest.get("rest_skin"),
            )
        receipt = {
            "status": "appearance-only-unvalidated",
            "source_sha256": hashlib.sha256(args.mesh.read_bytes()).hexdigest(),
            "static_sha256": hashlib.sha256(args.static.read_bytes()).hexdigest(),
            "rest_sha256": hashlib.sha256(args.rest.read_bytes()).hexdigest(),
            "max_shirt_move_m": moved,
            "frames": len(frames),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation prevents accidentally replacing an existing export.
        with args.output.open("xb") as stream:
            np.savez(stream, **arrays)
        receipt["output_sha256"] = hashlib.sha256(args.output.read_bytes()).hexdigest()
        with args.output.with_suffix(".json").open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, indent=2)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        logger.error("Cannot drape export: %s", error)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
