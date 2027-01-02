"""Assemble a two-swing comparison report (needs the #18513 step modules).

python -m src.shared.python.momentum.report SUBJECT.npz REFERENCE.npz
    --subject-height 1.8 --reference-height 1.7 --out DIR [--clips torus] [--limit TEXT]
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from .build import Inputs, build


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("subject", type=Path, help="local dynamics archive (.npz)")
    parser.add_argument("reference", type=Path, help="local dynamics archive (.npz)")
    parser.add_argument("--subject-height", type=float, required=True)
    parser.add_argument("--reference-height", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True, help="outside any git tree")
    parser.add_argument("--clips", nargs="+", default=[], help="views to animate")
    parser.add_argument("--limit", action="append", default=[], help="stated limit")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    inputs = Inputs(
        args.subject, args.reference, args.subject_height, args.reference_height
    )
    path = build(inputs, args.out, clips=args.clips, limits=args.limit)
    logging.getLogger(__name__).info("wrote %s", path)


if __name__ == "__main__":
    main()
