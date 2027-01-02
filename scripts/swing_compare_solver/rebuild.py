"""Rebuild the comparison payload, kinetics videos and view renders.

usage: python3 -m scripts.swing_compare_solver.rebuild CONFIG.json [--stage S] [--dry-run]

CONFIG.json stays on the local machine: it holds every path, label and height.
"""

import argparse
import json
import logging
import math
import os
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

REPO = Path(__file__).resolve().parents[2]
PACKAGE = Path(__file__).resolve().parent
STAGES = ("residual", "dynamics", "checks", "payload", "kinetics", "views", "interface")
EVENTS = ["address", "top", "transition", "delivery", "impact", "finish"]
VIEW_SETS = (
    ("comparison_b.json", ["torus", "tornado", "gears"]),
    (
        "comparison.json",
        ["linear", "shoulder_plane", "wrist_wheel", "connectors", "highlight"],
    ),
)
logger = logging.getLogger(__name__)


class Step(NamedTuple):
    """One subprocess of the rebuild."""

    stage: str
    argv: list[str]
    cwd: str
    pythonpath: list[str]


def validate(config: dict[str, Any]) -> None:
    """Raise ValueError naming the first missing or malformed setting."""
    for name in ("out", "scene_dir", "fit_dir", "reference_npz"):
        if not isinstance(config.get(name), str) or not config[name]:
            raise ValueError(f"{name} must be a non-empty path")
    if not re.fullmatch(r"[A-Za-z0-9_]+", str(config.get("subject_key", ""))):
        raise ValueError("subject_key must be letters, digits and underscores")
    for name in ("subject_height", "reference_height"):
        value = config.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{name} must be a positive number of metres")
    for name in ("toolkit", "labels", "limits"):
        if not isinstance(config.get(name), list):
            raise ValueError(f"{name} must be a list")
    if len(config["labels"]) != 2:
        raise ValueError("labels must name the subject and the reference")


def plan(config: dict[str, Any], stages: Sequence[str] = STAGES) -> list[Step]:
    """Return the subprocesses for the requested stages, in dependency order."""
    validate(config)
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise ValueError(f"unknown stage: {sorted(unknown)}")
    out, key = Path(config["out"]).resolve(), config["subject_key"]
    reference = str(Path(config["reference_npz"]).resolve())
    data, payload = out / "data", out / "payload"
    subject = str(data / f"{key}_dynamics.npz")
    toolkit = [*config["toolkit"], str(REPO)]
    # Solver stages may need the toolkit's own source tree as working directory.
    solver_cwd = config.get("toolkit_cwd") or str(REPO)

    def solver(stage: str, *args: str) -> Step:
        script = str(PACKAGE / f"{stage}.py")
        return Step(stage, [sys.executable, script, *args], solver_cwd, toolkit)

    def module(stage: str, name: str, *args: str) -> Step:
        argv = [sys.executable, "-m", name, *args]
        return Step(stage, argv, str(REPO), [str(REPO)])

    dirs = [str(Path(config[name]).resolve()) for name in ("scene_dir", "fit_dir")]
    heights = [str(config["subject_height"]), str(config["reference_height"])]
    limits = [part for text in config["limits"] for part in ("--limit", text)]
    poses = ["--subject-pose", subject, "--reference-pose", reference]
    steps = [
        solver("residual", str(data), key),
        solver("dynamics", str(data), key, *dirs),
        solver("checks", subject),
        module(
            "payload",
            "src.shared.python.momentum.core.dynamics",
            subject,
            reference,
            *("--out", str(payload), "--subject-height", heights[0]),
            *("--reference-height", heights[1], *limits),
        ),
        module(
            "kinetics",
            "scripts.swing_compare_kinetics",
            subject,
            reference,
            *("--out", str(out / "kinetics"), "--heights", *heights),
            *("--labels", *config["labels"], *limits),
        ),
        *(
            module(
                "views",
                "src.shared.python.momentum.compare_views.capture",
                *("--out", str(out / "views")),
                *("--comparison", str(payload / name), *poses),
                *("--views", *views, "--events", *EVENTS, "--clips", *views),
            )
            for name, views in VIEW_SETS
        ),
        module(
            "interface",
            "src.shared.python.momentum.interface_compare",
            *("--out", str(out / "interface"), "--clip"),
            *("--comparison", str(payload / "comparison_b.json"), *poses),
        ),
    ]
    return [step for step in steps if step.stage in stages]


def main(argv: Sequence[str] | None = None) -> None:
    """Run the planned steps, stopping at the first failure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--stage", action="append", choices=STAGES)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    steps = plan(config, args.stage or STAGES)
    if not args.dry_run:
        (Path(config["out"]) / "data").mkdir(parents=True, exist_ok=True)
    for step in steps:
        logger.info("%s: %s", step.stage, subprocess.list2cmdline(step.argv))
        if not args.dry_run:
            path = os.pathsep.join(step.pythonpath)
            env = os.environ | {"PYTHONPATH": path, "MPLBACKEND": "Agg"}
            subprocess.run(step.argv, cwd=step.cwd, env=env, check=True)


if __name__ == "__main__":
    main()
