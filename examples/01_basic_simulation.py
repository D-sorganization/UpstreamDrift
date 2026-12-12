"""
Example 01: Basic Simulation

This example demonstrates how to:
1. Initialize the Engine Manager
2. Load the MuJoCo engine when it is installed
3. Run a basic simulation loop (real MuJoCo steps, analytic fallback otherwise)
4. Save results

Results are labelled with the engine that actually produced them: ``mujoco``
only when a real MuJoCo model was stepped, ``analytic`` for the closed-form
ballistic fallback used when MuJoCo is unavailable.
"""

import sys
import time
from pathlib import Path
from typing import Any

# Allow running from repo root without installing the package
_project_root = Path(__file__).resolve().parents[1]
for _p in (
    _project_root,
    _project_root / "src",
    _project_root / "src" / "shared" / "python",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.shared.python.core.constants import GRAVITY_M_S2
from src.shared.python.data_io.output_manager import OutputManager
from src.shared.python.data_io.path_utils import get_repo_root
from src.shared.python.engine_core.engine_manager import EngineManager
from src.shared.python.engine_core.engine_registry import EngineType
from src.shared.python.logging_pkg.logging_config import get_logger, setup_logging

# Configure logging using centralized module
setup_logging()
logger = get_logger(__name__)

project_root = get_repo_root()

DURATION_S = 3.0
DT_S = 0.01
INITIAL_HEIGHT_M = 20.0
INITIAL_VELOCITY_M_S = 20.0
GRAVITY = float(GRAVITY_M_S2)

ANALYTIC_ENGINE = "analytic"
MUJOCO_ENGINE = "mujoco"

# Minimal free-falling ball. Gravity is injected from the shared constant so
# the MuJoCo trajectory and the analytic fallback use identical physics.
BALL_XML = f"""
<mujoco model="basic_ball">
  <option timestep="{DT_S}" gravity="0 0 -{GRAVITY}"/>
  <worldbody>
    <body name="ball" pos="0 0 {INITIAL_HEIGHT_M}">
      <freejoint name="ball_free"/>
      <geom name="ball_geom" type="sphere" size="0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""


def _run_mujoco(engine: Any, duration: float, dt: float) -> dict[str, list[float]]:
    """Step a real MuJoCo model and record the ball trajectory."""
    engine.load_from_string(BALL_XML, extension="xml")
    engine.reset()

    qpos, qvel = engine.get_state()
    qvel[2] = INITIAL_VELOCITY_M_S
    engine.set_state(qpos, qvel)

    times: list[float] = []
    heights: list[float] = []
    velocities: list[float] = []

    steps = int(duration / dt)
    for i in range(steps):
        qpos, qvel = engine.get_state()
        times.append(i * dt)
        heights.append(float(qpos[2]))
        velocities.append(float(qvel[2]))
        engine.step(dt)

    return {"time": times, "height": heights, "velocity": velocities}


def _run_analytic(duration: float, dt: float) -> dict[str, list[float]]:
    """Compute the closed-form ballistic trajectory without a physics engine."""
    times: list[float] = []
    heights: list[float] = []
    velocities: list[float] = []

    steps = int(duration / dt)
    for i in range(steps):
        t = i * dt
        times.append(t)
        heights.append(
            INITIAL_HEIGHT_M + INITIAL_VELOCITY_M_S * t - 0.5 * GRAVITY * t * t
        )
        velocities.append(INITIAL_VELOCITY_M_S - GRAVITY * t)

    return {"time": times, "height": heights, "velocity": velocities}


def main() -> Path:
    """Run basic simulation example."""
    logger.info("Starting Example 01: Basic Simulation")

    # 1. Initialize Managers
    engine_manager = EngineManager(project_root)
    output_manager = OutputManager(project_root / "output")
    output_manager.create_output_structure()

    # 2. Load Engine (real MuJoCo when installed, analytic fallback otherwise)
    engine_name = ANALYTIC_ENGINE
    results = _run_analytic(DURATION_S, DT_S)

    logger.info("Initializing MuJoCo engine...")
    if engine_manager.switch_engine(EngineType.MUJOCO):
        engine = engine_manager.active_physics_engine
        if engine is None:
            raise RuntimeError("MuJoCo reported ready but no engine instance is active")
        logger.info("Stepping real MuJoCo simulation...")
        results = _run_mujoco(engine, DURATION_S, DT_S)
        engine_name = MUJOCO_ENGINE
    else:
        logger.warning(
            "MuJoCo is not available; running the analytic ballistic fallback. "
            "Install it with: pip install mujoco"
        )

    logger.info("Simulation complete. %d steps computed.", len(results["time"]))

    # 3. Save Results
    metadata = {
        "example": "01_basic_simulation",
        "engine": (
            "MuJoCo" if engine_name == MUJOCO_ENGINE else "Analytic ballistic fallback"
        ),
        "date": time.strftime("%Y-%m-%d"),
    }

    save_path = output_manager.save_simulation_results(
        results, "example_01_trajectory", engine=engine_name, metadata=metadata
    )

    logger.info(f"Results saved to: {save_path}")
    return save_path


if __name__ == "__main__":
    main()
