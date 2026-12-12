"""Issue #16535: no fake pure-Python fallback in rust_kernel / ball_simulator.

When the ``upstream_physics`` Rust wheel is absent or stale, the public
entry points must fail cleanly with ``RuntimeError`` naming the rebuild
step instead of silently returning Python fallback objects/math.
"""

from __future__ import annotations

import pytest
from src.shared.python.physics import rust_kernel
from src.shared.python.physics.ball_simulator import BallFlightSimulator
from src.shared.python.physics.ball_launch_conditions import LaunchConditions
from src.shared.python.physics.rust_kernel import (
    clamp,
    create_air_properties,
    create_ball_properties,
    create_contact_parameters,
    create_integrator_config,
    get_kernel_info,
    kernel_is_usable,
    lerp,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def force_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rust_kernel, "_RUST_AVAILABLE", False)
    monkeypatch.setattr(rust_kernel, "_rust", None)


class TestRustKernelEntryPointsFailCleanly:
    def test_create_integrator_config_raises(self, force_unavailable: None) -> None:
        with pytest.raises(RuntimeError, match="maturin"):
            create_integrator_config()

    def test_create_contact_parameters_raises(self, force_unavailable: None) -> None:
        with pytest.raises(RuntimeError, match="maturin"):
            create_contact_parameters()

    def test_create_air_properties_raises(self, force_unavailable: None) -> None:
        with pytest.raises(RuntimeError, match="maturin"):
            create_air_properties()

    def test_create_ball_properties_raises(self, force_unavailable: None) -> None:
        with pytest.raises(RuntimeError, match="maturin"):
            create_ball_properties()

    def test_clamp_raises(self, force_unavailable: None) -> None:
        with pytest.raises(RuntimeError, match="maturin"):
            clamp(1.0, 0.0, 2.0)

    def test_lerp_raises(self, force_unavailable: None) -> None:
        with pytest.raises(RuntimeError, match="maturin"):
            lerp(0.0, 1.0, 0.5)

    def test_require_rust_kernel_raises(self, force_unavailable: None) -> None:
        with pytest.raises(RuntimeError, match="maturin"):
            rust_kernel.require_rust_kernel()

    def test_no_fallback_dataclasses(self) -> None:
        for name in (
            "IntegratorConfigFallback",
            "ContactParametersFallback",
            "AirPropertiesFallback",
            "BallPropertiesFallback",
        ):
            assert not hasattr(rust_kernel, name), name

    def test_kernel_info_backend_unavailable(self, force_unavailable: None) -> None:
        info = get_kernel_info()
        assert info["rust_available"] is False
        assert info["backend"] == "unavailable"

    def test_stale_kernel_warning_has_no_fallback_claim(self, caplog) -> None:
        import types

        stale = types.SimpleNamespace(PHYSICS_REVISION=1)
        with caplog.at_level("WARNING"):
            assert kernel_is_usable(stale) is False
        messages = " ".join(r.getMessage() for r in caplog.records)
        assert "pure-Python fallback" not in messages
        assert "falling back" not in messages
        assert "maturin develop" in messages


class TestBallSimulatorFailsAtEntry:
    def test_simulate_trajectory_raises(self, force_unavailable: None) -> None:
        launch = LaunchConditions(velocity=10.0, launch_angle=0.2, spin_rate=100.0)
        with pytest.raises(RuntimeError, match="maturin"):
            BallFlightSimulator().simulate_trajectory(launch)

    def test_simulate_landing_raises(self, force_unavailable: None) -> None:
        launch = LaunchConditions(velocity=10.0, launch_angle=0.2, spin_rate=100.0)
        with pytest.raises(RuntimeError, match="maturin"):
            BallFlightSimulator().simulate_landing(launch)
