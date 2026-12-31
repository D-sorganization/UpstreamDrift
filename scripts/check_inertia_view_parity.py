"""Reproduce the inertia-view parity report from public specifications (#18146).

PYTHONPATH=.:vendor/ud-tools/src python -m scripts.check_inertia_view_parity
    [--case NAME ...] [--samples N] [--out REPORT.md]

(use ``;`` between the paths on Windows)

Poses are synthetic. No capture data or fit is read. The exit code is 1 when any
drawn segment or the reconstructed mass matrix differs from the compiled model.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from scripts.showcase_inertia_view import ellipsoid_matrix
from src.engines.physics_engines.mujoco.python.inertia_view_parity import (
    check_inertia_view,
    markdown_table,
)
from src.shared.python.body_part_viz.inertia_export import InertiaView

_MODELS = Path(__file__).resolve().parents[1] / "docs/development/full_body_models"


def _legacy(club: str) -> bytes:
    return (_MODELS / f"full_body_spec_anthro_{club}.json").read_bytes()


def _current(club: str) -> bytes:
    from src.shared.python.motion_matching.execution.golfer_reference_specs import (
        reference_spec,
    )

    return json.dumps(reference_spec(club)).encode()


def _club_975d() -> bytes:
    """The public driver spec carrying the sourced Titleist 975D and X100 shaft."""
    from src.shared.python.motion_matching.club_models import (
        TIGER_2000_975D_X100,
        apply_club,
    )

    document = apply_club(json.loads(_legacy("driver")), TIGER_2000_975D_X100)
    return json.dumps(document).encode()


CASES: dict[str, Callable[[], bytes]] = {
    "anthro-driver": lambda: _legacy("driver"),
    "anthro-iron7": lambda: _legacy("iron7"),
    "current-driver": lambda: _current("driver"),
    "current-iron7": lambda: _current("iron7"),
    "club-975d": _club_975d,
}


def spec_bytes(case: str) -> bytes:
    """Specification bytes of a named public case.

    Raises:
        KeyError: If the case is unknown.
    """
    return CASES[case]()


def drawn_matrices(view: InertiaView, sample: int) -> list[np.ndarray | None]:
    """The transforms the showcase renderer gives its spheres at one sample.

    ``None`` marks a solid the renderer draws as a cross instead of an ellipsoid.
    """
    matrices: list[np.ndarray | None] = []
    for j, axes in enumerate(view.semi_axes_m):
        if not np.all(axes > 0):
            matrices.append(None)
            continue
        position, turn = view.positions_m[sample, j], view.rotations[sample, j]
        matrices.append(ellipsoid_matrix(position, turn, axes))
    return matrices


def main(argv: Sequence[str] | None = None) -> int:
    """Print or write the per-segment table of every requested case."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--out", type=Path)
    options: Any = parser.parse_args(argv)
    sections, passed = [], True
    for case in options.case or CASES:
        result = check_inertia_view(
            spec_bytes(case), drawn_matrices, samples=options.samples
        )
        passed &= result.passed
        verdict = "pass" if result.passed else "FAIL"
        sections.append(f"### {case}: {verdict}\n\n{markdown_table(result)}")
    report = "\n\n".join(sections)
    if options.out is None:
        print(report)
    else:
        options.out.write_text(report + "\n", encoding="utf-8")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
