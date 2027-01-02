"""Rust-backed physics kernel interface for UpstreamDrift.

This module provides a clean Python facade over the ``upstream_physics``
Rust binary (built via PyO3/Maturin). Legacy Python physics code should
import from here instead of re-implementing the math.

There is no pure-Python fallback (#16535): public entry points fail
cleanly with ``RuntimeError`` when the Rust wheel is absent or stale.

Principles:
- **DRY**: All physics calculations route through the same Rust binary
  that the WASM frontend uses.
- **DbC**: Each function validates inputs before forwarding to Rust.
- **TDD**: See ``tests/rust_bindings/test_physics_bindings.py``.
"""

from __future__ import annotations

from typing import Any

from src.shared.python.core.physics_constants import (
    GOLF_BALL_POST_CRISIS_DRAG_COEFFICIENT,
    GOLF_BALL_MASS_KG,
    GOLF_BALL_RADIUS_M,
    SPIN_DECAY_RATE_S,
)
from src.shared.python.logging_pkg.logging_config import get_logger

logger = get_logger(__name__)

# ── Try importing the Rust wheel ──────────────────────────────────────────────

#: Minimum ``PHYSICS_REVISION`` this module accepts.  It must equal the
#: ``PHYSICS_REVISION`` const in ``rust_core/upstream-physics/src/lib.rs``
#: (enforced by ``tests/unit/physics/test_rust_kernel_version_guard.py``).
#: A wheel built before the attribute existed reads as revision 0.
#: 2: spin-dependent drag (#15460).
#: 3: drag crisis refitted to Choi et al. 2006 (#15443).
MIN_PHYSICS_REVISION = 3

#: The one install step quoted by every missing or stale kernel report (#18564).
#: Run from the repository root; ``;`` keeps it valid in PowerShell and bash.
INSTALL_STEP = (
    "from the repository root, in the activated virtual environment, run: "
    "python -m pip install maturin; "
    "python -m maturin develop --release --features python "
    "-m rust_core/upstream-physics/Cargo.toml"
)


def describe_kernel_problem(module: Any) -> str | None:
    """Explain why ``module`` cannot serve as the physics kernel.

    Args:
        module: The imported ``upstream_physics`` module, or None when the
            import failed.

    Returns:
        None for a current kernel, otherwise a message naming the reason, the
        required revision and :data:`INSTALL_STEP`.  Never raises.
    """
    if module is None:
        reason = "the wheel is not installed"
    else:
        installed = getattr(module, "PHYSICS_REVISION", 0)
        if isinstance(installed, int) and installed >= MIN_PHYSICS_REVISION:
            return None
        reason = f"the installed wheel is stale (physics revision {installed})"
    return (
        f"upstream_physics Rust kernel not available: {reason}; "
        f"PHYSICS_REVISION >= {MIN_PHYSICS_REVISION} is required and there is "
        f"no pure-Python fallback. To install, {INSTALL_STEP}"
    )


def kernel_is_usable(module: Any) -> bool:
    """Return True when ``module`` has ``PHYSICS_REVISION >= MIN_PHYSICS_REVISION``.

    Shared by every facade that imports ``upstream_physics``.  Postcondition:
    never raises; when the kernel is stale it logs one warning naming the
    installed and required revisions and the rebuild command, and returns False.
    """
    installed = getattr(module, "PHYSICS_REVISION", 0)
    if isinstance(installed, int) and installed >= MIN_PHYSICS_REVISION:
        return True
    logger.warning(
        "upstream_physics physics revision %s is older than the required %s "
        "(it lacks recent physics such as spin-dependent drag). "
        "To rebuild, %s",
        installed,
        MIN_PHYSICS_REVISION,
        INSTALL_STEP,
    )
    return False


_RUST_AVAILABLE = False
_KERNEL_PROBLEM = describe_kernel_problem(None)

try:
    import upstream_physics as _rust  # type: ignore[import-untyped]

    if kernel_is_usable(_rust):
        _RUST_AVAILABLE = True
        _KERNEL_PROBLEM = None
        logger.info("upstream_physics Rust kernel loaded successfully")
    else:
        _KERNEL_PROBLEM = describe_kernel_problem(_rust)
        _rust = None  # type: ignore[assignment]
except ImportError:
    _rust = None  # type: ignore[assignment]
    logger.warning(
        "upstream_physics Rust wheel not installed — "
        "rust_kernel entry points will raise RuntimeError. "
        "To install, %s",
        INSTALL_STEP,
    )


def is_rust_available() -> bool:
    """Return True if a current Rust physics kernel is available.

    Postcondition: never raises.  False when the wheel is missing or older
    than ``MIN_PHYSICS_REVISION``; entry points then fail via
    :func:`require_rust_kernel`.
    """
    return _RUST_AVAILABLE


def kernel_problem() -> str | None:
    """Return the actionable report for this process's kernel, or None if usable."""
    if is_rust_available():
        return None
    return _KERNEL_PROBLEM or describe_kernel_problem(None)


def require_rust_kernel() -> None:
    """Fail cleanly at entry when the Rust wheel is absent or stale (#16535).

    Raises:
        RuntimeError: the :func:`kernel_problem` report, including the exact
            install step.  There is no pure-Python fallback.
    """
    problem = kernel_problem()
    if problem is not None:
        raise RuntimeError(problem)


# ── Integrator Config ─────────────────────────────────────────────────────────


def create_integrator_config(dt: float = 0.001, max_steps: int = 10000) -> Any:
    """Create an RK4 integrator configuration.

    Args:
        dt: Fixed time step in seconds.
        max_steps: Maximum number of integration steps.

    Returns:
        IntegratorConfig (Rust).

    Raises:
        RuntimeError: if the Rust wheel is absent or stale (#16535).
    """
    if dt is None:
        raise ValueError("dt must be provided")
    if dt <= 0:
        raise ValueError("dt must be positive")
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")
    require_rust_kernel()
    return _rust.IntegratorConfig(dt=dt, max_steps=max_steps)


# ── Contact Parameters ────────────────────────────────────────────────────────


def create_contact_parameters(cor: float = 0.82, friction: float = 0.4) -> Any:
    """Create contact model parameters.

    Args:
        cor: Coefficient of restitution [0, 1].
        friction: Coefficient of friction.

    Returns:
        ContactParameters (Rust).

    Raises:
        RuntimeError: if the Rust wheel is absent or stale (#16535).
    """
    if cor is None:
        raise ValueError("cor must be provided")
    if cor < 0 or cor > 1:
        raise ValueError("cor must be between 0 and 1")
    if friction < 0:
        raise ValueError("friction must be non-negative")
    require_rust_kernel()
    return _rust.ContactParameters(cor=cor, friction=friction)


# ── Vector Math (delegates to Rust Vector3 when available) ────────────────────


def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp a value between min and max via Rust tools_core::clamp.

    Raises:
        RuntimeError: if the Rust wheel is absent/stale or lacks ``clamp``.
    """
    if value is None:
        raise ValueError("value must be provided")
    require_rust_kernel()
    if not hasattr(_rust, "clamp"):
        raise RuntimeError(
            f"upstream_physics Rust kernel lacks clamp; to rebuild, {INSTALL_STEP}"
        )
    return float(_rust.clamp(value, min_val, max_val))


def lerp(a: float, b: float, t: float) -> float:
    """Linear interpolation between a and b via Rust tools_core::lerp.

    Raises:
        RuntimeError: if the Rust wheel is absent/stale or lacks ``lerp``.
    """
    if a is None:
        raise ValueError("a must be provided")
    require_rust_kernel()
    if not hasattr(_rust, "lerp"):
        raise RuntimeError(
            f"upstream_physics Rust kernel lacks lerp; to rebuild, {INSTALL_STEP}"
        )
    return float(_rust.lerp(a, b, t))


# ── Aerodynamics ──────────────────────────────────────────────────────────────


def create_air_properties(
    density: float = 1.225,
    viscosity: float = 1.81e-5,
    temperature: float = 288.15,
    pressure: float = 101325.0,
) -> Any:
    """Create air properties for aerodynamics calculations.

    Design by Contract:
        Preconditions:
            - density must be positive
            - viscosity must be positive
            - temperature must be positive (Kelvin)

    Args:
        density: Air density [kg/m³].
        viscosity: Dynamic viscosity [Pa·s].
        temperature: Temperature [K].
        pressure: Atmospheric pressure [Pa].

    Returns:
        AirProperties (Rust).

    Raises:
        RuntimeError: if the Rust wheel is absent or stale (#16535).
    """
    if density is None:
        raise ValueError("density must be provided")
    if density <= 0:
        raise ValueError("density must be positive")
    if viscosity <= 0:
        raise ValueError("viscosity must be positive")
    if temperature <= 0:
        raise ValueError("temperature must be positive (Kelvin)")
    if pressure <= 0:
        raise ValueError("pressure must be positive")
    require_rust_kernel()
    return _rust.AirProperties(
        density=density,
        viscosity=viscosity,
        temperature=temperature,
        pressure=pressure,
    )


def create_ball_properties(
    mass: float = float(GOLF_BALL_MASS_KG),
    radius: float = float(GOLF_BALL_RADIUS_M),
    drag_coefficient: float = float(GOLF_BALL_POST_CRISIS_DRAG_COEFFICIENT),
    spin_decay_rate: float = float(SPIN_DECAY_RATE_S),
) -> Any:
    """Create golf ball properties for aerodynamics calculations.

    Design by Contract:
        Preconditions:
            - mass must be positive
            - radius must be positive

    Args:
        mass: Ball mass [kg].
        radius: Ball radius [m].
        drag_coefficient: Baseline drag coefficient.
        spin_decay_rate: Spin decay time constant [1/s].

    Returns:
        BallProperties (Rust).

    Raises:
        RuntimeError: if the Rust wheel is absent or stale (#16535).
    """
    if mass is None:
        raise ValueError("mass must be provided")
    if mass <= 0:
        raise ValueError("mass must be positive")
    if radius <= 0:
        raise ValueError("radius must be positive")
    if drag_coefficient < 0:
        raise ValueError("drag_coefficient must be non-negative")
    if spin_decay_rate < 0:
        raise ValueError("spin_decay_rate must be non-negative")
    require_rust_kernel()
    return _rust.BallProperties(
        mass=mass,
        radius=radius,
        drag_coefficient=drag_coefficient,
        spin_decay_rate=spin_decay_rate,
    )


# ── Deprecation Helpers ───────────────────────────────────────────────────────

_DEPRECATION_EMITTED: set[str] = set()


def mark_legacy(func_name: str, module: str) -> None:
    """Emit a one-time deprecation warning for legacy physics functions.

    Call this at the top of legacy functions that have Rust replacements.
    """
    if func_name is None:
        raise ValueError("func_name must be provided")
    import warnings

    key = f"{module}.{func_name}"
    if key not in _DEPRECATION_EMITTED:
        _DEPRECATION_EMITTED.add(key)
        warnings.warn(
            f"{key} has a Rust kernel replacement. "
            f"Migrate to src.shared.python.physics.rust_kernel. "
            f"Rust available: {_RUST_AVAILABLE}",
            DeprecationWarning,
            stacklevel=2,
        )


# ── Module Diagnostics ────────────────────────────────────────────────────────


def get_kernel_info() -> dict[str, Any]:
    """Return diagnostic information about the physics kernel."""
    info: dict[str, Any] = {
        "available": _RUST_AVAILABLE,
        "rust_available": _RUST_AVAILABLE,
        "backend": "rust" if _RUST_AVAILABLE else "unavailable",
    }
    if _RUST_AVAILABLE:
        info["types"] = {
            "IntegratorConfig": hasattr(_rust, "IntegratorConfig"),
            "IntegrationResult": hasattr(_rust, "IntegrationResult"),
            "ContactParameters": hasattr(_rust, "ContactParameters"),
            "ContactResult": hasattr(_rust, "ContactResult"),
            "SwingPlaneResult": hasattr(_rust, "SwingPlaneResult"),
            "AirProperties": hasattr(_rust, "AirProperties"),
            "BallProperties": hasattr(_rust, "BallProperties"),
            "AeroForces": hasattr(_rust, "AeroForces"),
        }
    return info
