"""Unified Dashboard Window for Physics Engine Analysis.

Provides a unified interface for:
- Simulation control (Start/Stop/Reset)
- Real-time visualization (Live Plots)
- Post-hoc Analysis (ZTCF, Induced Acceleration, Energies)
- Data Export
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from PyQt6 import QtCore, QtGui, QtWidgets

from src.shared.python.analysis.orchestrator import AnalysisOrchestrator
from src.shared.python.dashboard.recorder import GenericPhysicsRecorder
from src.shared.python.dashboard.runner import SimulationRunner
from src.shared.python.dashboard.widgets import ControlPanel, LivePlotWidget
from src.shared.python.dashboard.biomechanics_widget import BiomechanicsWidget

# Updated import to use generic export module
from src.shared.python.data_io.export import (
    export_recording_all_formats,
    get_available_export_formats,
)
from src.shared.python.engine_core.interfaces import PhysicsEngine
from src.shared.python.logging_pkg.logging_config import get_logger
from src.shared.python.plotting import GolfSwingPlotter, MplCanvas

logger = get_logger(__name__)


@dataclass(frozen=True)
class ModelLoadStatus:
    """Describes whether an engine-specific dashboard's model loaded.

    The window title is not a reliable place to communicate this: it is
    the ONLY place the engine name previously appeared, and it is stripped
    when the dashboard is embedded as a tab (issue #8829). Callers such as
    ``MuJoCoDashboard``/``PinocchioDashboard``/``DrakeDashboard`` build one
    of these after attempting to load a starting model and pass it to
    :class:`UnifiedDashboardWindow` so the in-body identity strip can show
    the engine name, the model that loaded (if any), and a visible warning
    when a load silently failed instead of just swallowing the exception.
    """

    engine_name: str
    model_name: str | None = None
    loaded: bool = True
    error: str | None = None


class UnifiedDashboardWindow(QtWidgets.QMainWindow):
    """Main window for the unified physics dashboard."""

    def __init__(
        self,
        engine: PhysicsEngine,
        title: str = "Physics Dashboard",
        model_status: ModelLoadStatus | None = None,
    ) -> None:
        """Initialize the dashboard.

        Args:
            engine: The physics engine instance to control and analyze.
            title: Window title.
            model_status: Optional engine/model identity and load outcome,
                rendered as an in-body strip (and warning banner on
                failure) that stays visible even when this window is
                embedded and its title bar is hidden. See
                :class:`ModelLoadStatus`.
        """
        if engine is None:
            raise ValueError("engine must be provided")
        super().__init__()
        self.setWindowTitle(title)
        self.setAccessibleName("Physics Dashboard Main Window")
        self.setAccessibleDescription(
            "Main application window containing simulation controls, live plots, and analysis tools."
        )
        self.resize(1200, 800)

        self.model_status = model_status
        self.engine = engine
        self.recorder = GenericPhysicsRecorder(self.engine)
        self.runner = SimulationRunner(self.engine, self.recorder)
        # Resolve joint names from engine if available
        joint_names = self._resolve_joint_names()

        self.plotter = GolfSwingPlotter(self.recorder, joint_names=joint_names)
        # Headless analysis/plot-data service shared with the web API
        # (issue #7446): analysis computations live there, not in widgets.
        self.orchestrator = AnalysisOrchestrator(self.recorder, joint_names=joint_names)

        # Status bar
        self.status_label = QtWidgets.QLabel("Ready")
        status_bar = self.statusBar()
        if status_bar is not None:
            status_bar.addWidget(self.status_label)

        # Setup UI
        self._setup_ui()
        self._connect_signals()

    def _setup_ui(self) -> None:
        """Create and arrange UI components."""
        central_widget = QtWidgets.QWidget()
        self.setCentralWidget(central_widget)

        outer_layout = QtWidgets.QVBoxLayout(central_widget)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        self._build_identity_strip(outer_layout)

        body = QtWidgets.QWidget()
        outer_layout.addWidget(body, stretch=1)
        main_layout = QtWidgets.QHBoxLayout(body)

        # --- Left Panel: Live View & Controls ---
        left_panel = QtWidgets.QWidget()
        left_layout = QtWidgets.QVBoxLayout(left_panel)

        # Control Panel
        self.control_panel = ControlPanel()
        left_layout.addWidget(self.control_panel)

        # Live Plots
        self.live_plot = LivePlotWidget(self.recorder)
        if hasattr(self, "plotter") and self.plotter.joint_names:
            self.live_plot.set_joint_names(self.plotter.joint_names)

        left_layout.addWidget(self.live_plot)

        main_layout.addWidget(left_panel, stretch=1)

        # --- Right Panel: Analysis Tabs ---
        right_panel = QtWidgets.QTabWidget()
        self.biomechanics_tab = BiomechanicsWidget(
            configure=self.recorder.configure_biomechanics,
            refresh=self.refresh_biomechanics,
        )
        right_panel.addTab(self.biomechanics_tab, "Biomechanics")

        # Tab 1: Detailed Plotting
        self.plotting_tab = QtWidgets.QWidget()
        self._setup_plotting_tab(self.plotting_tab)
        right_panel.addTab(self.plotting_tab, "Plotting")

        # Tab 2: Advanced Analysis (Counterfactuals)
        self.analysis_tab = QtWidgets.QWidget()
        self._setup_analysis_tab(self.analysis_tab)
        right_panel.addTab(self.analysis_tab, "Counterfactuals")

        # Tab 3: Export
        self.export_tab = QtWidgets.QWidget()
        self._setup_export_tab(self.export_tab)
        right_panel.addTab(self.export_tab, "Export")

        main_layout.addWidget(right_panel, stretch=2)

    def _build_identity_strip(self, outer_layout: QtWidgets.QVBoxLayout) -> None:
        """Add an in-body engine/model identity label (and failure banner).

        The window title is stripped when this dashboard is embedded as a
        tab (see ``ExerciseDashboard._on_engine_changed``), so it cannot be
        the only place the engine name is visible. This strip lives inside
        the dashboard's own layout and therefore survives embedding
        (issue #8829).
        """
        status = self.model_status
        if status is None:
            # Backward-compatible default: still identify the engine even
            # when the caller didn't build a ModelLoadStatus.
            engine_label = type(self.engine).__name__
            self.identity_label = QtWidgets.QLabel(f"Engine: {engine_label}")
            self.identity_label.setObjectName("dashboard-identity-strip")
            outer_layout.addWidget(self.identity_label)
            self.status_banner = None
            return

        if status.loaded:
            model_part = f" | Model: {status.model_name}" if status.model_name else ""
        else:
            model_part = " | Model: not loaded"
        self.identity_label = QtWidgets.QLabel(
            f"Engine: {status.engine_name}{model_part}"
        )
        self.identity_label.setObjectName("dashboard-identity-strip")
        self.identity_label.setAccessibleName("Dashboard engine and model identity")
        outer_layout.addWidget(self.identity_label)

        self.status_banner = None
        if not status.loaded:
            banner_text = "Model failed to load"
            if status.error:
                banner_text += f": {status.error}"
            self.status_banner = QtWidgets.QLabel(banner_text)
            self.status_banner.setObjectName("dashboard-status-banner")
            self.status_banner.setWordWrap(True)
            self.status_banner.setStyleSheet(
                "background-color: #7a4a00; color: white; padding: 4px;"
            )
            self.status_banner.setAccessibleName("Model load failure warning")
            outer_layout.addWidget(self.status_banner)

    def _setup_plotting_tab(self, parent: QtWidgets.QWidget) -> None:
        """Setup standard plotting tab."""
        if parent is None:
            raise ValueError("parent must be provided")
        layout = QtWidgets.QVBoxLayout(parent)

        # Plot Selector
        self.plot_type_combo = QtWidgets.QComboBox()
        self.plot_type_combo.setToolTip("Select the type of plot to display")
        # Single source of truth for the plot catalogue lives in the
        # headless orchestrator so the web API exposes the same list.
        self.plot_type_combo.addItems(list(AnalysisOrchestrator.DASHBOARD_PLOT_LABELS))

        lbl_plot_type = QtWidgets.QLabel("Plot Type:")
        lbl_plot_type.setBuddy(self.plot_type_combo)
        layout.addWidget(lbl_plot_type)
        layout.addWidget(self.plot_type_combo)

        btn_refresh = QtWidgets.QPushButton("Refresh Plot")
        btn_refresh.setToolTip("Refresh the plot with the latest data")
        btn_refresh.clicked.connect(self.refresh_static_plot)
        layout.addWidget(btn_refresh)

        # Canvas
        self.static_canvas = MplCanvas(width=5, height=4, dpi=100)
        layout.addWidget(self.static_canvas)

    def _setup_analysis_tab(self, parent: QtWidgets.QWidget) -> None:
        """Setup advanced analysis tab."""
        if parent is None:
            raise ValueError("parent must be provided")
        layout = QtWidgets.QVBoxLayout(parent)

        self.btn_compute = QtWidgets.QPushButton("Compute Analysis (Post-Hoc)")
        self.btn_compute.setToolTip(
            "Run expensive post-hoc analysis algorithms (ZTCF, etc)"
        )
        self.btn_compute.clicked.connect(self.compute_analysis)
        layout.addWidget(self.btn_compute)

        self.analysis_combo = QtWidgets.QComboBox()
        self.analysis_combo.setToolTip("Select the type of analysis to visualize")
        self.analysis_combo.addItems(
            [
                "ZTCF vs ZVCF",
                "Induced Acceleration (Gravity)",
                "Induced Acceleration (Control)",
                "Club Induced Acceleration Breakdown",
                "Stability Metrics",
            ]
        )

        lbl_analysis_type = QtWidgets.QLabel("Analysis Type:")
        lbl_analysis_type.setBuddy(self.analysis_combo)
        layout.addWidget(lbl_analysis_type)
        layout.addWidget(self.analysis_combo)

        btn_show = QtWidgets.QPushButton("Show Analysis")
        btn_show.clicked.connect(self.show_analysis_plot)
        layout.addWidget(btn_show)

        self.analysis_canvas = MplCanvas(width=5, height=4, dpi=100)
        layout.addWidget(self.analysis_canvas)

    def _setup_export_tab(self, parent: QtWidgets.QWidget) -> None:
        """Setup export tab."""
        if parent is None:
            raise ValueError("parent must be provided")
        layout = QtWidgets.QVBoxLayout(parent)

        info_label = QtWidgets.QLabel("Export recorded data to various formats.")
        layout.addWidget(info_label)

        self.export_formats_list = QtWidgets.QListWidget()
        self.export_formats_list.setAccessibleName("Export Formats")
        self.export_formats_list.setAccessibleDescription(
            "List of available formats for exporting simulation data"
        )
        formats = get_available_export_formats()
        for fmt, info in formats.items():
            item = QtWidgets.QListWidgetItem(f"{info['name']} ({info['extension']})")
            item.setCheckState(QtCore.Qt.CheckState.Checked)
            item.setData(QtCore.Qt.ItemDataRole.UserRole, fmt)
            self.export_formats_list.addItem(item)

        layout.addWidget(self.export_formats_list)

        btn_export = QtWidgets.QPushButton("Export Data")
        btn_export.setToolTip("Export recorded data to file")
        btn_export.clicked.connect(self.export_data)
        layout.addWidget(btn_export)

        layout.addStretch()

    def _resolve_joint_names(self) -> list[str]:
        """Try to resolve joint names from the engine."""
        # Check for get_joint_names method (standard interface)
        if hasattr(self.engine, "get_joint_names"):
            try:
                names = self.engine.get_joint_names()  # type: ignore[union-attr]
                if names:
                    return names
            except (ValueError, RuntimeError, AttributeError) as e:
                logger.warning(f"Failed to get joint names from engine: {e}")

        return []

    def _connect_signals(self) -> None:
        """Connect internal signals."""
        # Runner signals
        self.runner.frame_ready.connect(self.live_plot.update_plot)
        self.runner.status_message.connect(self.status_label.setText)

        # Control panel signals
        self.control_panel.start_requested.connect(self.runner.start)
        self.control_panel.stop_requested.connect(self.runner.stop)
        self.control_panel.pause_requested.connect(self.runner.toggle_pause)
        self.control_panel.reset_requested.connect(self._reset_simulation)
        self.control_panel.toggle_playback_requested.connect(self._toggle_playback)

    def _toggle_playback(self) -> None:
        """Handle toggle playback (e.g., from Space key)."""
        if self.runner.isRunning():
            self.runner.toggle_pause()
        else:
            self.runner.start()

    def _reset_simulation(self) -> None:
        """Stop recording and reset the model and pause controls for a fresh run."""
        if self.runner.isRunning():
            self.runner.stop()
            self.runner.wait()

        self.runner.paused = False
        pause_button = self.control_panel.btn_pause
        pause_button.setChecked(False)
        self.engine.reset()
        self.recorder.reset()
        self.live_plot.ax.clear()
        self.live_plot.canvas.draw()
        self.status_label.setText("Reset complete.")

    def closeEvent(self, event: QtGui.QCloseEvent | None) -> None:
        """Join the simulation thread and release embedded canvases.

        A queued matplotlib idle draw that outlives its canvas raises inside
        the timer slot and can take down a shared xdist worker (#14310).
        ``close_canvas`` defuses the queue before Qt deletes the C++ objects.
        """
        self.runner.stop()
        for canvas in self.findChildren(MplCanvas):
            if isinstance(canvas, MplCanvas):
                canvas.close_canvas()
        super().closeEvent(event)

    def refresh_static_plot(self) -> None:
        """Update the static plot based on selection."""
        self.refresh_biomechanics()
        plot_type = self.plot_type_combo.currentText()
        self.static_canvas.fig.clear()

        try:
            self._dispatch_plot(plot_type)
        except (ValueError, TypeError, RuntimeError) as e:
            ax = self.static_canvas.fig.add_subplot(111)
            ax.text(0.5, 0.5, f"Plot Error: {e}", ha="center", va="center")
            logger.error(f"Error generating static plot '{plot_type}': {e}")

        self.static_canvas.draw()

    def refresh_biomechanics(self) -> None:
        """Analyze calibrated recorded samples through the shared metric service."""
        from src.shared.python.biomechanics.golf_trajectory import (
            compute_golf_metrics,
            golf_trajectory_from_dict,
        )

        if self.runner.isRunning():
            self._set_biomechanics_status(
                "Stop the Recording Before Loading Biomechanics."
            )
            return
        try:
            payload = self.recorder.get_biomechanics_payload()
            if payload is None:
                self._set_biomechanics_status(
                    "Import a Model Binding Before Recording at Least Two Samples."
                )
                return
            metrics = compute_golf_metrics(golf_trajectory_from_dict(payload))
            self.biomechanics_tab.set_result(metrics.to_dict())
        except (ValueError, TypeError, KeyError, RuntimeError) as error:
            self._set_biomechanics_status(f"Biomechanics Unavailable: {error}")

    def _set_biomechanics_status(self, message: str) -> None:
        """Delegate status presentation to the biomechanics tab."""
        self.biomechanics_tab.set_status(message)

    def _dispatch_plot(self, plot_type: str) -> None:
        """Dispatch to the appropriate plotter method."""
        if plot_type is None:
            raise ValueError("plot_type must be provided")
        fig = self.static_canvas.fig
        plot_type_id = AnalysisOrchestrator.DASHBOARD_LABEL_TO_PLOT_TYPE.get(plot_type)
        if plot_type_id is not None:
            self.orchestrator.get_plot_data(plot_type_id)

        simple_plots = {
            "Joint Angles": lambda: self.plotter.plot_joint_angles(fig),
            "Joint Velocities": lambda: self.plotter.plot_joint_velocities(fig),
            "Joint Torques": lambda: self.plotter.plot_joint_torques(fig),
            "Energies": lambda: self.plotter.plot_energy_analysis(fig),
            "Club Head Speed": lambda: self.plotter.plot_club_head_speed(fig),
            "Angular Momentum": lambda: self.plotter.plot_angular_momentum(fig),
            "Power Flow": lambda: self.plotter.plot_power_flow(fig),
            "Joint Power Curves": lambda: self.plotter.plot_joint_power_curves(fig),
            "Impulse Accumulation": lambda: self.plotter.plot_impulse_accumulation(fig),
            "Phase Diagram (Joint 0)": lambda: self.plotter.plot_phase_diagram(
                fig, joint_idx=0
            ),
            "Chaos Analysis (Lyapunov)": lambda: self.plotter.plot_lyapunov_exponent(
                fig, joint_idx=0
            ),
            "Stability Diagram (CoM vs CoP)": lambda: (
                self.plotter.plot_stability_diagram(fig)
            ),
            "CoP Trajectory": lambda: self.plotter.plot_cop_trajectory(fig),
            "GRF Butterfly Diagram": lambda: self.plotter.plot_grf_butterfly_diagram(
                fig
            ),
            "Club Head Trajectory (3D)": lambda: self.plotter.plot_club_head_trajectory(
                fig
            ),
            "Summary Dashboard": lambda: self.plotter.plot_summary_dashboard(fig),
        }

        if plot_type in simple_plots:
            simple_plots[plot_type]()
        elif plot_type == "Poincaré Map (3D)":
            self._plot_poincare(fig)
        elif plot_type == "Recurrence Plot":
            self._plot_recurrence(fig)
        elif plot_type == "Kinematic Sequence (Bars)":
            self._plot_kinematic_sequence(fig)
        elif plot_type == "Swing Profile (Radar)":
            self._plot_swing_radar(fig)

    def _plot_poincare(self, fig: Any) -> None:
        """Render Poincare map plot."""
        self.plotter.plot_poincare_map_3d(
            fig,
            dimensions=[("position", 0), ("velocity", 0), ("acceleration", 0)],
            section_condition=("velocity", 0, 0.0),
            title="Poincaré Map (Joint 0)",
        )

    def _plot_recurrence(self, fig: Any) -> None:
        """Render recurrence plot from recorded data."""
        rm = self.orchestrator.compute_recurrence_matrix()
        self.plotter.plot_recurrence_plot(fig, rm)

    def _plot_kinematic_sequence(self, fig: Any) -> None:
        """Render kinematic sequence bar chart."""
        indices = self.orchestrator.derive_kinematic_sequence_indices()
        self.plotter.plot_kinematic_sequence_bars(fig, indices)

    def _plot_swing_radar(self, fig: Any) -> None:
        """Render swing profile radar chart."""
        metrics = self.orchestrator.compute_swing_profile_metrics()
        self.plotter.plot_radar_chart(fig, metrics)

    def compute_analysis(self) -> None:
        """Trigger post-hoc analysis computation."""
        # Safety Check: Stop running simulation
        if self.runner.isRunning():
            self.runner.stop()
            self.runner.wait()
            self.status_label.setText("Simulation stopped for analysis.")
            logger.info("Stopped simulation for analysis safety.")

        self.status_label.setText("Computing analysis... (may take a moment)")
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        self.btn_compute.setEnabled(False)
        QtWidgets.QApplication.processEvents()
        try:
            self.recorder.compute_analysis_post_hoc()
            self.status_label.setText("Analysis complete.")
        except (RuntimeError, ValueError, OSError) as e:
            self.status_label.setText(f"Analysis failed: {e}")
            logger.error("Analysis error: %s", e)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
            self.btn_compute.setEnabled(True)

    def show_analysis_plot(self) -> None:
        """Show selected analysis plot."""
        analysis_type = self.analysis_combo.currentText()
        self.analysis_canvas.fig.clear()

        try:
            if analysis_type == "ZTCF vs ZVCF":
                # Plot for Joint 0 as example, or add selector
                self.plotter.plot_counterfactual_comparison(
                    self.analysis_canvas.fig, "dual", metric_idx=0
                )
            elif analysis_type == "Induced Acceleration (Gravity)":
                self.plotter.plot_induced_acceleration(
                    self.analysis_canvas.fig, "gravity"
                )
            elif analysis_type == "Induced Acceleration (Control)":
                self.plotter.plot_induced_acceleration(
                    self.analysis_canvas.fig, "control"
                )
            elif analysis_type == "Club Induced Acceleration Breakdown":
                self.plotter.plot_club_induced_acceleration(
                    self.analysis_canvas.fig, breakdown_mode=True
                )
            elif analysis_type == "Stability Metrics":
                self.plotter.plot_stability_metrics(self.analysis_canvas.fig)
        except (RuntimeError, ValueError, OSError) as e:
            ax = self.analysis_canvas.fig.add_subplot(111)
            ax.text(0.5, 0.5, f"Error: {e}", ha="center")

        self.analysis_canvas.draw()

    def export_data(self) -> None:
        """Export data to selected formats."""
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Data", "swing_data", "All Files (*)"
        )
        if not filename:
            return

        selected_formats = []
        for i in range(self.export_formats_list.count()):
            item = self.export_formats_list.item(i)
            if item is not None and item.checkState() == QtCore.Qt.CheckState.Checked:
                selected_formats.append(item.data(QtCore.Qt.ItemDataRole.UserRole))

        data = self.recorder.get_data_dict()
        results = export_recording_all_formats(filename, data, selected_formats)

        msg = "Export Results:\n"
        for fmt, success in results.items():
            msg += f"{fmt}: {'Success' if success else 'Failed'}\n"

        QtWidgets.QMessageBox.information(self, "Export Complete", msg)
