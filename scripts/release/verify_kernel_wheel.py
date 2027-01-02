"""Run one shot through the simulator on the installed ``upstream_physics`` wheel.

Release gate for #18565: the kernel must come from an installed wheel, carry the
required ``PHYSICS_REVISION`` and reproduce the reference carry. Run from the
repository root: ``python -m scripts.release.verify_kernel_wheel``.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
#: Launch and carry recorded from the kernel at the named physics revision.
REFERENCE = Path(__file__).with_name("kernel_wheel_reference.json")
#: Relative tolerance, the documented ball-flight parity bound.
CARRY_RELATIVE_TOLERANCE = 1e-6


def check_carry(actual_m: float, reference_m: float) -> None:
    """Raise ``ValueError`` unless ``actual_m`` matches ``reference_m``."""
    if not math.isclose(actual_m, reference_m, rel_tol=CARRY_RELATIVE_TOLERANCE):
        raise ValueError(
            f"carry {actual_m!r} m differs from reference {reference_m!r} m "
            f"(relative tolerance {CARRY_RELATIVE_TOLERANCE})"
        )


def require_no_rust_toolchain() -> None:
    """Raise ``RuntimeError`` if a Rust toolchain is reachable on ``PATH``."""
    found = [tool for tool in ("cargo", "rustc", "rustup") if shutil.which(tool)]
    if found:
        raise RuntimeError(f"Rust toolchain on PATH: {', '.join(found)}")


def require_installed_kernel() -> str:
    """Return the kernel's path; raise unless it is an installed, current wheel."""
    import upstream_physics

    from src.shared.python.physics.rust_kernel import require_rust_kernel

    require_rust_kernel()
    location = Path(upstream_physics.__file__).resolve()
    if "site-packages" not in location.parts:
        raise RuntimeError(f"upstream_physics is not from a wheel: {location}")
    return str(location)


def simulate_carry(reference: dict) -> float:
    """Fly the reference launch through ``BallFlightSimulator``; return carry [m]."""
    from src.shared.python.physics.ball_flight_physics import (
        BallFlightSimulator,
        LaunchConditions,
    )

    launch = reference["launch"]
    simulator = BallFlightSimulator()
    trajectory = simulator.simulate_trajectory(
        LaunchConditions.from_user_units(
            launch["velocity_m_s"],
            launch["launch_angle_deg"],
            spin_rate_rpm=launch["spin_rate_rpm"],
        ),
        max_time=reference["max_time_s"],
        dt=reference["dt_s"],
    )
    return float(simulator.analyze_trajectory(trajectory)["carry_distance"])


def main(argv: list[str] | None = None) -> int:
    """Verify the installed wheel; return 0 on success and raise otherwise."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-no-rust", action="store_true")
    args = parser.parse_args(argv)
    if args.require_no_rust:
        require_no_rust_toolchain()
    location = require_installed_kernel()
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    carry = simulate_carry(reference)
    expected = float(reference["carry_distance_m"])
    check_carry(carry, expected)
    sys.stdout.write(
        f"Python {sys.version.split()[0]}: {location}\n"
        f"carry {carry:.6f} m, reference {expected:.6f} m\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
