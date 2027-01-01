"""Run a showcase job (#18279).

python3 -m scripts.showcase_render run job.yaml --out DIR [--stage X]

``--profile lightweight`` is opt-in; the default ``full`` never falls back.
Exit codes: 0 success, 1 a stage failed, 2 refused or bad input.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import subprocess
import sys

from scripts.showcase_render import manifest, runner


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="showcase_render", description=__doc__)
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    sub = parser.add_subparsers(dest="verb", required=True)
    run = sub.add_parser("run", help="run a job manifest")
    run.add_argument("job", type=Path)
    run.add_argument("--out", type=Path, required=True, help="outside the repo")
    run.add_argument("--stage", help="run one stage")
    run.add_argument("--profile", choices=manifest.PROFILES, default="full")
    run.add_argument("--blender", help="Blender executable")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; see the module docstring for exit codes."""
    args = _parser().parse_args(argv)
    try:
        repo = Path(__file__).resolve().parents[2]
        lock = runner.run(
            args.job,
            args.out,
            repo=repo,
            profile=args.profile,
            stage=args.stage,
            blender=args.blender,
        )
    except (
        runner.RefusedError,
        ValueError,
        OSError,
        subprocess.CalledProcessError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"lock: {lock}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
