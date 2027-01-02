"""Run every render step for two swings, then assemble the offline report."""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from .page import write_page
from .summary import rank

logger = logging.getLogger(__name__)

_PACKAGE = "src.shared.python.momentum"
_REPO_ROOT = Path(__file__).resolve().parents[5]
_FOLDERS = ("compare", "subject", "reference")
_CLIP_VIEWS = {  # compare_views.scenes.SCENES keys on #18513
    "torus",
    "tornado",
    "gears",
    "linear",
    "shoulder_plane",
    "wrist_wheel",
    "connectors",
    "highlight",
}
STEP_TIMEOUT_S = 4 * 3600
Runner = Callable[[list[str]], None]


def _is_height(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value) and value > 0


@dataclass(frozen=True)
class Inputs:
    """Two local dynamics archives and the golfers' heights in metres."""

    subject: Path
    reference: Path
    subject_height_m: float
    reference_height_m: float

    def __post_init__(self) -> None:
        """Validate, and make paths absolute because steps run elsewhere."""
        for name in ("subject", "reference"):
            path = getattr(self, name).resolve()
            if not path.is_file():
                raise ValueError(f"input not found: {path}")
            object.__setattr__(self, name, path)
        for height in (self.subject_height_m, self.reference_height_m):
            if not _is_height(height):
                raise ValueError(f"height must be a positive finite number: {height!r}")


def available(module: str) -> bool:
    """Whether ``module`` and its parent packages are installed."""
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


def run_module(args: list[str]) -> None:
    """Run ``python -m args...`` from the repo root; RuntimeError if it fails."""
    done = subprocess.run(
        [sys.executable, "-m", *args],
        cwd=_REPO_ROOT,
        timeout=STEP_TIMEOUT_S,
        check=False,
    )
    if done.returncode:
        raise RuntimeError(f"step failed ({done.returncode}): {args[0]}")


def _steps(inputs: Inputs, out: Path, clips: Sequence[str]) -> list[list[str]]:
    subject, reference = str(inputs.subject), str(inputs.reference)
    compare = [
        f"{_PACKAGE}.compare_views.capture",
        *("--out", str(out / "compare"), "--comparison", str(out / "comparison.json")),
        *("--subject-pose", subject, "--reference-pose", reference),
        *(("--clips", *clips) if clips else ()),
    ]
    stills = [
        [
            f"{_PACKAGE}.render.capture",
            *("--out", str(out / role), "--pose", pose),
            *("--payload", str(out / f"{role}_payload.json")),
        ]
        for role, pose in (("subject", subject), ("reference", reference))
    ]
    dynamics = [
        f"{_PACKAGE}.core.dynamics",
        *(subject, reference, "--out", str(out)),
        *("--subject-height", str(inputs.subject_height_m)),
        *("--reference-height", str(inputs.reference_height_m)),
    ]
    return [dynamics, compare, *stills]


def build(
    inputs: Inputs,
    out: Path,
    *,
    runner: Runner = run_module,
    clips: Sequence[str] = (),
    limits: Sequence[str] = (),
    available: Callable[[str], bool] = available,
) -> Path:
    """Render media, write ``summary.json``, return ``report.html`` (``out`` empty/outside git)."""
    out = out.resolve()
    if any((folder / ".git").exists() for folder in (out, *out.parents)):
        raise ValueError(f"output must be outside any git work tree: {out}")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"output folder must be empty: {out}")
    if unknown := sorted(set(clips) - _CLIP_VIEWS):
        raise ValueError(f"unknown clip(s): {unknown}")
    dynamics, *renders = steps = _steps(inputs, out, clips)
    dynamics += [f"--limit={limit}" for limit in limits]
    if missing := sorted({step[0] for step in steps if not available(step[0])}):
        raise RuntimeError(f"step modules not installed: {', '.join(missing)}")
    out.mkdir(parents=True, exist_ok=True)
    runner(dynamics)
    wire = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
    for role in ("subject", "reference"):
        (out / f"{role}_payload.json").write_text(json.dumps(wire[role]), "utf-8")
    for step in renders:
        logger.info("running %s", step[0])
        runner(step)
    rows = rank(wire)
    ranked = json.dumps([asdict(row) for row in rows], indent=2)
    (out / "summary.json").write_text(ranked, encoding="utf-8")
    return write_page(out, rows, wire["limits"], _FOLDERS)
