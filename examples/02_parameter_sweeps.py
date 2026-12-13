"""
Example 02: Parameter Sweeps

This example demonstrates how to:
1. Access and modify physics parameters
2. Run a parameter sweep simulation
3. Export detailed analysis results

The sweep is an ``analytical_toy`` model: it uses the vacuum projectile range
scaled by a fixed drag factor. It is not a validated aerodynamic simulation;
see ``examples/basic_flight_simulation.py`` for the real ball-flight solver.
"""

import sys
from pathlib import Path

# Allow running from repo root without installing the package
_project_root = Path(__file__).resolve().parents[1]
for _p in (
    _project_root,
    _project_root / "src",
    _project_root / "src" / "shared" / "python",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
from src.shared.python.core.contracts import postcondition, precondition
from src.shared.python.data_io.output_manager import OutputManager
from src.shared.python.data_io.path_utils import get_repo_root
from src.shared.python.logging_pkg.logging_config import get_logger, setup_logging
from src.shared.python.physics.physics_parameters import (
    ParameterCategory,
    get_registry,
)

setup_logging()
logger = get_logger(__name__)

ANALYTICAL_TOY_ENGINE = "analytical_toy"
# Fixed multiplicative range reduction. Real drag and Magnus lift depend on
# speed, spin and launch angle; this constant only illustrates the effect.
TOY_DRAG_FACTOR = 0.8
ANALYTICAL_TOY_BANNER = (
    "analytical_toy: this sweep is a toy model, not a validated aerodynamic "
    "simulation. Ranges use the vacuum projectile formula R = v^2*sin(2*theta)/g "
    f"scaled by a fixed drag factor of {TOY_DRAG_FACTOR}. For speed- and "
    "spin-dependent drag and Magnus lift, use examples/basic_flight_simulation.py "
    "(BallFlightSimulator)."
)


@precondition(
    lambda velocity, launch_angle_rad, gravity: velocity >= 0,
    "Launch velocity must be non-negative",
)
@precondition(
    lambda velocity, launch_angle_rad, gravity: gravity > 0,
    "Gravity must be positive",
)
@postcondition(lambda result: result >= 0, "Projectile range must be non-negative")
def projectile_range(velocity: float, launch_angle_rad: float, gravity: float) -> float:
    """Return the vacuum projectile range ``R = v**2 * sin(2*theta) / g``."""
    return float((velocity**2 * np.sin(2 * launch_angle_rad)) / gravity)


@postcondition(lambda result: result >= 0, "Toy range must be non-negative")
def toy_drag_range(velocity: float, launch_angle_rad: float, gravity: float) -> float:
    """Return the toy range: vacuum range scaled by :data:`TOY_DRAG_FACTOR`."""
    return projectile_range(velocity, launch_angle_rad, gravity) * TOY_DRAG_FACTOR


def main(output_root: Path | None = None) -> tuple[Path, Path]:
    """Run parameter sweep example and return the results and report paths.

    Args:
        output_root: Optional output directory. Defaults to ``<repo>/output``.

    Returns:
        ``(results_path, report_path)`` for the saved sweep and its report.
    """
    logger.info("Starting Example 02: Parameter Sweeps")
    logger.warning(ANALYTICAL_TOY_BANNER)

    base_path = output_root if output_root is not None else get_repo_root() / "output"

    # 1. Access Registry
    registry = get_registry()
    output_manager = OutputManager(base_path)
    output_manager.create_output_structure()

    # View available parameters
    logger.info("Available Ball Parameters:")
    ball_params = registry.get_by_category(ParameterCategory.BALL)
    for p in ball_params:
        logger.info(f" - {p.name}: {p.value} {p.unit}")

    # 2. Define Sweep
    # We will sweep Launch Velocity (not in registry, but simulating effect)
    # and use GRAVITY from registry

    gravity_param = registry.get("GRAVITY")
    if gravity_param is None:
        raise ValueError("GRAVITY parameter not found in registry")
    gravity = gravity_param.value  # type: ignore[union-attr]
    launch_angles = [30, 45, 60]
    velocities = np.linspace(20, 50, 4)  # 20, 30, 40, 50 m/s

    results = []

    logger.info("Running sweep...")
    for angle in launch_angles:
        theta = np.radians(angle)
        for v in velocities:
            r_ideal = projectile_range(v, theta, gravity)
            r_actual = toy_drag_range(v, theta, gravity)

            results.append(
                {
                    "launch_angle_deg": angle,
                    "velocity_ms": v,
                    "range_ideal_m": round(r_ideal, 2),
                    "range_drag_m": round(r_actual, 2),
                }
            )

    # 3. Save Analysis
    df_results = output_manager.save_simulation_results(
        results,
        "example_02_sweep_results",
        engine=ANALYTICAL_TOY_ENGINE,
        metadata={"model": ANALYTICAL_TOY_ENGINE, "drag_factor": TOY_DRAG_FACTOR},
    )

    # 4. Generate Report
    summary = {
        "model": ANALYTICAL_TOY_ENGINE,
        "drag_factor": TOY_DRAG_FACTOR,
        "total_simulations": len(results),
        "max_range": max(r["range_drag_m"] for r in results),
        "best_angle": max(results, key=lambda x: x["range_drag_m"])["launch_angle_deg"],
    }

    report_path = output_manager.export_analysis_report(
        summary, "example_02_report", format_type="json"
    )

    logger.info(f"Sweep complete. Results at {df_results}, Report at {report_path}")
    return df_results, report_path


if __name__ == "__main__":
    main()
