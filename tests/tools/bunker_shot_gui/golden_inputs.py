"""Deterministic workbench cases shared by the B4 parity tests."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.tools.bunker_shot_gui.design import (
    SandCondition,
    SolverSetup,
    SwingSetup,
    WedgeDesign,
)
from src.tools.bunker_shot_gui.field import LoadComponent, LoadScale
from src.tools.bunker_shot_gui.model import (
    DesignEvaluation,
    WorkbenchComparison,
    WorkbenchModel,
)
from src.tools.bunker_shot_gui.render3d import SceneScale

GOLDEN = Path(__file__).with_name("workbench_display.json")


def solve() -> tuple[WorkbenchComparison, DesignEvaluation]:
    """Compute a real two-design comparison and a refused nominal shot."""
    model = WorkbenchModel(
        SolverSetup(
            n_profile_points=12, n_stations=5, playability_points=2, target_carry_m=12.0
        )
    )
    left = WedgeDesign("A", grind_preset="sm9_58_m")
    right = WedgeDesign("B", grind_preset="sm9_58_m", marketed_bounce_deg=13.0)
    sand = SandCondition()
    pair = model.compare(left, right, sand, SwingSetup())
    refused = model.evaluate(left, sand, SwingSetup(dynamic_terms_active=False))
    return pair, refused


def snapshot(
    report: str,
    verdict: str,
    density: tuple[float, float] | None,
    loads: dict[LoadComponent, LoadScale] | None,
    scene: SceneScale | None,
) -> dict[str, Any]:
    """Record exact visible text and shared limits in physical units."""

    def limits(values: tuple[float, float]) -> list[str]:
        return [format(value, ".10g") for value in values]

    return {
        "report": report.split("\n"),
        "verdict": verdict,
        "density": limits(density) if density else None,
        "loads": {
            key.name: limits((value.floor_pa, value.peak_pa))
            for key, value in loads.items()
        }
        if loads
        else None,
        "scene": {key: limits(value) for key, value in asdict(scene).items()}
        if scene
        else None,
    }
