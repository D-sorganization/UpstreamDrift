"""GUI Component Tests - MuJoCo Simulation Widget and Launchers.

This module tests GUI components with appropriate mocking for headless environments.
Tests verify actual behavior, not just code execution.

Note: These tests require mujoco and PyQt6 to be installed. Tests are skipped
if dependencies are missing rather than using extensive mocking.
"""

import os

# Ensure offscreen platform BEFORE any Qt imports so that a QApplication can be
# created even when no X server / Wayland display is available (headless CI).
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MUJOCO_GL", "osmesa")

from collections.abc import Generator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

# sympy is needed by some transitive imports; skip module if unavailable
pytest.importorskip("sympy", reason="sympy not installed")

from src.shared.python.engine_core.engine_availability import (
    PYQT6_AVAILABLE,
    skip_if_unavailable,
)
from src.shared.python.gui_pkg.gui_utils import get_qapp

if PYQT6_AVAILABLE:
    pass


def _load_model_or_skip(widget, xml_string: str) -> None:
    """Call *widget.load_model_from_xml* and skip the test on GL errors.

    In headless CI environments without EGL / OSMesa the MuJoCo renderer
    cannot create an OpenGL context, raising ``mujoco.FatalError``.
    """
    try:
        widget.load_model_from_xml(xml_string)
    except Exception as exc:  # noqa: BLE001
        # mujoco.FatalError (gladLoadGL) or RuntimeError from renderer init
        if "gladLoadGL" in str(exc) or "OpenGL" in str(exc):
            pytest.skip(f"MuJoCo GL unavailable (headless environment): {exc}")
        raise


@pytest.fixture(scope="module")
def qapp() -> Generator[Any, None, None]:
    """Create a QApplication instance for tests that need it."""
    if not PYQT6_AVAILABLE:
        pytest.skip("PyQt6 not available")
    try:
        app = get_qapp()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Qt initialisation failed (headless environment?): {exc}")
    yield app


@skip_if_unavailable("mujoco")
@skip_if_unavailable("pyqt6")
class TestMuJoCoSimWidget:
    """Tests for the MuJoCoSimWidget class.

    These tests verify that the widget properly manages MuJoCo simulation state
    and correctly transforms between simulation and visualization coordinates.
    """

    def test_widget_initialization(self, qapp) -> None:
        """Test that widget initializes with correct default parameters."""
        from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.sim_widget import (
            MuJoCoSimWidget,
        )

        widget = MuJoCoSimWidget(width=640, height=480, fps=30)

        # Verify initialization parameters - check minimum size constraints
        # Note: Qt widgets may not have exact size until shown; verify minimum constraints are set
        assert widget.minimumWidth() == 640, (
            f"Minimum width should be 640, got {widget.minimumWidth()}"
        )
        assert widget.minimumHeight() == 480, (
            f"Minimum height should be 480, got {widget.minimumHeight()}"
        )
        assert hasattr(widget, "model"), "Assertion failed: hasattr(widget, model)"
        assert hasattr(widget, "data"), "Assertion failed: hasattr(widget, data)"

        widget.close()

    def test_load_simple_model(self, qapp, tmp_path) -> None:
        """Test loading a minimal MuJoCo model."""
        from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.sim_widget import (
            MuJoCoSimWidget,
        )

        widget = MuJoCoSimWidget(width=100, height=100, fps=60)

        # Create a minimal valid MuJoCo XML
        model_xml = """
        <mujoco>
            <worldbody>
                <body name="test_body" pos="0 0 1">
                    <joint type="hinge" axis="0 0 1"/>
                    <geom type="sphere" size="0.1"/>
                </body>
            </worldbody>
        </mujoco>
        """

        # Load model
        _load_model_or_skip(widget, model_xml)

        # Verify model loaded correctly
        assert widget.model is not None, "Assertion failed: widget.model is not None"
        assert widget.model.nq >= 1, "Model should have at least one DOF"
        assert widget.data is not None, "Assertion failed: widget.data is not None"

        widget.close()

    def test_reset_state_returns_to_initial(self, qapp) -> None:
        """Test that reset_state returns simulation to initial configuration."""
        from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.sim_widget import (
            MuJoCoSimWidget,
        )

        widget = MuJoCoSimWidget(width=100, height=100, fps=60)

        model_xml = """
        <mujoco>
            <worldbody>
                <body name="pendulum" pos="0 0 1">
                    <joint type="hinge" axis="0 1 0"/>
                    <geom type="capsule" size="0.05" fromto="0 0 0 0 0 -0.5"/>
                </body>
            </worldbody>
        </mujoco>
        """
        _load_model_or_skip(widget, model_xml)

        # Verify model and data are loaded
        assert widget.data is not None, (
            "Model data should be loaded after load_model_from_xml"
        )

        # First call reset_state to get the widget's canonical initial state
        # (reset_state sets qpos[0] = 0.2 for 1-DOF models)
        widget.reset_state()
        assert widget.data is not None, "Model data should exist after reset"
        initial_qpos = widget.data.qpos.copy()

        # Modify state to something different
        widget.data.qpos[0] = 1.5  # Set joint angle to 1.5 rad

        # Reset and verify it returns to the canonical initial state
        widget.reset_state()
        assert widget.data is not None, "Model data should exist after reset"
        np.testing.assert_array_almost_equal(
            widget.data.qpos,
            initial_qpos,
            err_msg="State should return to initial after reset",
        )

        widget.close()

    def test_camera_setting(self, qapp) -> None:
        """Test that camera views can be set correctly."""
        from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.sim_widget import (
            MuJoCoSimWidget,
        )

        widget = MuJoCoSimWidget(width=100, height=100, fps=60)

        model_xml = """
        <mujoco>
            <worldbody>
                <body pos="0 0 0">
                    <geom type="box" size="1 1 1"/>
                </body>
            </worldbody>
        </mujoco>
        """
        _load_model_or_skip(widget, model_xml)

        # Test various camera views - track which succeed and fail
        successful_views = []
        failed_views = []
        for view in ["front", "side", "top", "perspective"]:
            try:
                widget.set_camera(view)
                successful_views.append(view)
            except ValueError:
                # Some views may not be implemented - record these explicitly
                failed_views.append(view)

        assert successful_views, (
            "At least one camera view should be set successfully; "
            f"failed views: {failed_views}"
        )

        widget.close()

    def test_get_dof_info_returns_list(self, qapp) -> None:
        """Test that get_dof_info returns meaningful DOF information."""
        from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.sim_widget import (
            MuJoCoSimWidget,
        )

        widget = MuJoCoSimWidget(width=100, height=100, fps=60)

        model_xml = """
        <mujoco>
            <worldbody>
                <body name="link1" pos="0 0 1">
                    <joint name="joint1" type="hinge" axis="0 0 1"/>
                    <geom type="sphere" size="0.1"/>
                </body>
            </worldbody>
        </mujoco>
        """
        _load_model_or_skip(widget, model_xml)

        dof_info = widget.get_dof_info()

        # Verify DOF info structure - returns list of (name, (min, max), value) tuples
        assert isinstance(dof_info, list), "DOF info should be a list"
        assert len(dof_info) >= 1, "Should have at least one DOF"
        # Verify tuple structure for first DOF
        first_dof = dof_info[0]
        assert len(first_dof) == 3, "Each DOF should be (name, (min, max), value)"
        assert isinstance(first_dof[0], str), "DOF name should be a string"

        widget.close()


@pytest.mark.unit
@skip_if_unavailable("mujoco")
@skip_if_unavailable("pyqt6")
class TestHumanoidLauncher:
    """Tests for the HumanoidLauncher application.

    These tests verify that the launcher can be instantiated and basic
    operations work correctly.
    """

    def test_launcher_preserves_host_style(
        self, qapp: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Neither repeated nor embedded review should repolish the host UI."""
        from PyQt6.QtWidgets import QApplication

        from src.engines.physics_engines.mujoco.python.humanoid_launcher import (
            HumanoidLauncher,
            get_dockable_ui,
        )

        # Intercept the native setter before it can invalidate other windows.
        replacements: list[object] = []
        monkeypatch.setattr(QApplication, "setStyle", staticmethod(replacements.append))
        original = qapp.style()
        for create in (HumanoidLauncher, get_dockable_ui, HumanoidLauncher):
            view = create(config_path=tmp_path / "review.json")
            try:
                assert not replacements
                assert qapp.style() is original
            finally:
                view.close()
                view.deleteLater()

    def test_launcher_instantiation(self, qapp) -> None:
        """Test that HumanoidLauncher can be instantiated."""
        from src.engines.physics_engines.mujoco.python.humanoid_launcher import (
            HumanoidLauncher,
        )

        launcher = HumanoidLauncher()

        # Verify basic attributes exist
        assert hasattr(launcher, "show"), "Assertion failed: hasattr(launcher, show)"
        assert hasattr(launcher, "close"), "Assertion failed: hasattr(launcher, close)"

        # Clean up
        launcher.close()

    def test_launcher_has_required_components(self, qapp) -> None:
        """Test that launcher has expected UI components."""
        from src.engines.physics_engines.mujoco.python.humanoid_launcher import (
            HumanoidLauncher,
        )

        launcher = HumanoidLauncher()

        # Check for typical launcher attributes - all should be present for a proper Qt app
        expected_attrs = ["centralWidget", "menuBar", "statusBar"]
        missing_attrs = [attr for attr in expected_attrs if not hasattr(launcher, attr)]

        assert not missing_attrs, (
            f"Launcher is missing expected widget attributes: {missing_attrs}"
        )

        launcher.close()

    def test_launcher_does_not_mutate_committed_config(self, qapp) -> None:
        """Instantiating HumanoidLauncher must never rewrite committed simulation_config.json (#10750)."""
        from src.engines.physics_engines.mujoco.python.humanoid_launcher import (
            HumanoidLauncher,
        )

        committed_path = (
            Path(__file__).resolve().parents[2]
            / "src"
            / "engines"
            / "physics_engines"
            / "mujoco"
            / "docker"
            / "src"
            / "simulation_config.json"
        )
        assert committed_path.exists(), (
            f"Committed config must exist at {committed_path}"
        )
        committed_bytes_before = committed_path.read_bytes()

        launcher = HumanoidLauncher()
        try:
            assert launcher.config.engine_root
            assert launcher.config.model_root
        finally:
            launcher.close()

        committed_bytes_after = committed_path.read_bytes()
        assert committed_bytes_before == committed_bytes_after, (
            "Committed simulation_config.json must not be mutated on instantiation"
        )

    def test_launcher_custom_config_path(self, qapp, tmp_path: Path) -> None:
        """HumanoidLauncher respects custom config_path parameter (#10750)."""
        from src.engines.physics_engines.mujoco.python.humanoid_launcher import (
            HumanoidLauncher,
        )

        custom_cfg = tmp_path / "custom_config.json"
        launcher = HumanoidLauncher(config_path=custom_cfg)
        try:
            assert launcher.config_path == custom_cfg
            assert not custom_cfg.exists(), "Should not save to disk on init"
            launcher.save_config()
            assert custom_cfg.exists(), (
                "save_config() should write to custom config_path"
            )
        finally:
            launcher.close()


@skip_if_unavailable("mujoco")
@skip_if_unavailable("pyqt6")
class TestControlsTab:
    """Tests for the ControlsTab widget."""

    def test_controls_tab_instantiation(self, qapp) -> None:
        """Test that ControlsTab can be instantiated with mock dependencies."""
        from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.gui.tabs.controls_tab import (
            ControlsTab,
        )

        # ControlsTab signature: (sim_widget, main_window, parent=None)
        mock_sim_widget = MagicMock()
        mock_main_window = MagicMock()

        tab = ControlsTab(mock_sim_widget, mock_main_window)

        # Verify tab was created
        assert tab is not None, "Assertion failed: tab is not None"

        # Clean up
        if hasattr(tab, "close"):
            tab.close()
