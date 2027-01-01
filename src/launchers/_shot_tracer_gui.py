"""Multi-Model Shot Tracer Visualization GUI.

A standalone PyQt6 application for visualizing golf ball trajectories
using multiple physics models for comparison.

Supports:
- Waterloo/Penner model (quadratic Cd/Cl)
- MacDonald-Hanzely model (1991 physics paper)
- Nathan model (libgolf-inspired, Reynolds-dependent)

This serves as both a validation tool for comparing models and a
visualization utility for shot analysis.
"""

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.shared.python.logging_pkg.logging_config import (
    configure_gui_logging,
    get_logger,
)

PYQTGRAPH_AVAILABLE: bool | None = None
pg: Any = None
gl: Any = None

from src.launchers._shot_tracer_trajectory_import import (  # noqa: E402
    ImportedTrajectoryCurve,
    TrajectoryImportError,
    import_trajectory_record,
)
from src.shared.python.physics.flight_models import (  # noqa: E402
    FlightModelRegistry,
    FlightModelType,
    FlightResult,
    UnifiedLaunchConditions,
    compare_models,
)
from src.shared.python.physics.ball_flight_spin_view import (  # noqa: E402
    ball_frame,
    build_spin_readout,
    impact_contract,
    impact_frame_at,
    spin_axis_unit,
)
from src.shared.python.physics.flight_trajectory_export import FLIGHT_FRAME_ID  # noqa: E402

logger = get_logger(__name__)

# Color palette for multiple trajectories
TRAJECTORY_COLORS = [
    (1.0, 0.5, 0.0, 1.0),  # Orange - Waterloo/Penner
    (0.0, 0.7, 1.0, 1.0),  # Cyan - MacDonald-Hanzely
    (0.0, 1.0, 0.5, 1.0),  # Green - Nathan
    (1.0, 0.0, 0.5, 1.0),  # Magenta - future models
    (1.0, 1.0, 0.0, 1.0),  # Yellow - future models
]

# Distinct palette for imported records (ADR-0047 H2, #9351): never reuses
# a native-model color, so an imported curve's provenance label is never
# the only thing distinguishing it on the plot.
IMPORTED_TRAJECTORY_COLORS = [
    (0.6, 0.4, 1.0, 1.0),  # Violet
    (1.0, 1.0, 1.0, 1.0),  # White
    (0.5, 0.5, 0.5, 1.0),  # Grey
]

_PATCHABLE_PUBLIC_NAMES = (
    "FlightModelRegistry",
    "FlightModelType",
    "QApplication",
    "QFileDialog",
    "QMessageBox",
    "MultiModelShotTracerWindow",
    "PYQTGRAPH_AVAILABLE",
    "TrajectoryImportError",
    "UnifiedLaunchConditions",
    "compare_models",
    "gl",
    "import_trajectory_record",
    "sys",
)

_CANONICAL_DEFAULTS = {name: globals().get(name) for name in _PATCHABLE_PUBLIC_NAMES}


def _sync_public_overrides() -> None:
    public_module = sys.modules.get("src.launchers.shot_tracer")
    if public_module is None:
        return

    for name in _PATCHABLE_PUBLIC_NAMES:
        if name in public_module.__dict__:
            value = public_module.__dict__[name]
            if name in {"PYQTGRAPH_AVAILABLE", "gl"} and value is None:
                continue
            globals()[name] = value


def _load_pyqtgraph() -> bool:
    global PYQTGRAPH_AVAILABLE, gl, pg
    _sync_public_overrides()
    if PYQTGRAPH_AVAILABLE is not None:
        return PYQTGRAPH_AVAILABLE

    try:
        import pyqtgraph as loaded_pg
        import pyqtgraph.opengl as loaded_gl
    except ImportError:
        PYQTGRAPH_AVAILABLE = False
        pg = None
        gl = None
    else:
        PYQTGRAPH_AVAILABLE = True
        pg = loaded_pg
        gl = loaded_gl
    return PYQTGRAPH_AVAILABLE


class SpinBallCanvas(QWidget):
    """Draws the ball spinning about its tilted spin axis (shared core geometry)."""

    def __init__(self, parent: "QWidget | None" = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(180, 160)
        self._tilt_deg = 0.0
        self._axis: tuple[float, float, float] = spin_axis_unit(0.0)
        self._rev_per_sec = 0.0
        self._angle_rad = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._advance)
        self._timer.start()

    def set_readout(
        self,
        axis_tilt_deg: float,
        spin_axis_unit_vec: list[float],
        display_rev_per_sec: float,
    ) -> None:
        """Set the spin state from the shared readout payload."""
        self._tilt_deg = float(axis_tilt_deg)
        self._axis = (
            float(spin_axis_unit_vec[0]),
            float(spin_axis_unit_vec[1]),
            float(spin_axis_unit_vec[2]),
        )
        self._rev_per_sec = max(0.0, float(display_rev_per_sec))
        self.update()

    def _advance(self) -> None:
        if self._rev_per_sec > 0.0:
            step = 2.0 * math.pi * self._rev_per_sec * 0.033
            self._angle_rad = (self._angle_rad + step) % (2.0 * math.pi)
            self.update()

    def paintEvent(self, event: Any) -> None:  # noqa: N802 - Qt override
        """Paint the near-hemisphere dimples, logo and spin-axis line."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect()
        cx = rect.width() / 2.0
        cy = rect.height() / 2.0
        radius = max(24.0, min(rect.width(), rect.height()) * 0.3)
        frame = ball_frame(self._tilt_deg, self._angle_rad)
        painter.setBrush(QColor("#f3f4f6"))
        painter.setPen(QPen(QColor("#9ca3af"), 1.5))
        painter.drawEllipse(QPointF(cx, cy), radius, radius)
        painter.setPen(Qt.PenStyle.NoPen)
        for dimple in frame["dimples"]:
            color = QColor("#6b7280")
            color.setAlphaF(max(0.0, min(1.0, float(dimple["opacity"]))))
            painter.setBrush(color)
            size = 4.4 * float(dimple["scale"]) * radius / 64.0
            painter.drawEllipse(
                QPointF(
                    cx + float(dimple["x"]) * radius, cy - float(dimple["y"]) * radius
                ),
                size,
                size,
            )
        logo = frame["logo"]
        if logo is not None:
            color = QColor("#f59e0b")
            color.setAlphaF(max(0.0, min(1.0, float(logo["opacity"]))))
            painter.setBrush(color)
            size = 6.5 * float(logo["scale"]) * radius / 64.0
            painter.drawEllipse(
                QPointF(cx + float(logo["x"]) * radius, cy - float(logo["y"]) * radius),
                size,
                size,
            )
        axis_x, axis_y, axis_z = frame["axis_unit"]
        # Screen: right = -y, up = -z (window y grows down).
        ux, uy = -float(axis_y), -float(axis_z)
        length = radius + 26.0 * radius / 64.0
        painter.setPen(QPen(QColor("#fbbf24"), 2.5))
        painter.drawLine(
            QPointF(cx - ux * length, cy - uy * length),
            QPointF(cx + ux * length, cy + uy * length),
        )
        painter.setBrush(QColor("#fbbf24"))
        painter.drawEllipse(QPointF(cx + ux * length, cy + uy * length), 4.0, 4.0)
        painter.end()


class ImpactCompressionCanvas(QWidget):
    """Draws the illustrative impact compression cycle from the shared core."""

    def __init__(self, parent: "QWidget | None" = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(260, 150)
        self._contract = impact_contract()
        self._cycle_pos = float(self._contract["static_pos"])
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._advance)
        self._timer.start()

    def set_cycle_pos(self, cycle_pos: float) -> None:
        """Pin the schematic cycle position (tests and reduced motion)."""
        self._cycle_pos = float(cycle_pos)
        self.update()

    def frame_at(self, cycle_pos: float) -> dict[str, Any]:
        """Evaluate one illustrative frame at ``cycle_pos``."""
        return impact_frame_at(cycle_pos)

    def current_frame(self) -> dict[str, Any]:
        """Return the frame currently painted."""
        return impact_frame_at(self._cycle_pos)

    def _advance(self) -> None:
        step = 0.033 / float(self._contract["cycle_s"])
        self._cycle_pos = (self._cycle_pos + step) % 1.0
        self.update()

    def paintEvent(self, event: Any) -> None:  # noqa: N802 - Qt override
        """Paint the schematic clubface and compressed ball."""
        frame = self.current_frame()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.scale(self.width() / 300.0, self.height() / 150.0)
        painter.setPen(QPen(QColor("#4b5563"), 2.0))
        painter.drawLine(QPointF(20.0, 122.0), QPointF(280.0, 122.0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#9ca3af"))
        painter.drawRoundedRect(
            QRectF(float(frame["face_x"]), 56.0, 16.0, 76.0), 3.0, 3.0
        )
        opacity = float(frame["ball_opacity"])
        if opacity > 0.0:
            ball_color = QColor("#f9fafb")
            ball_color.setAlphaF(max(0.0, min(1.0, opacity)))
            painter.setBrush(ball_color)
            painter.setPen(QPen(QColor("#9ca3af"), 1.2))
            ball_rx = float(frame["ball_rx"])
            ball_ry = float(frame["ball_ry"])
            ball_cx = float(frame["ball_cx"])
            ball_cy = float(frame["ball_cy"])
            painter.drawEllipse(
                QRectF(
                    ball_cx - ball_rx, ball_cy - ball_ry, 2.0 * ball_rx, 2.0 * ball_ry
                )
            )
        compression = float(frame["compression"])
        if compression > 0.05:
            pen_color = QColor("#f59e0b")
            pen_color.setAlphaF(max(0.0, min(1.0, compression)))
            painter.setPen(QPen(pen_color, 2.0))
            for dx, dy in ((-20.0, 0.0), (4.0, 4.0), (26.0, 6.0)):
                painter.drawLine(
                    QPointF(135.0, 92.0), QPointF(135.0 + 34.0 + dx, 92.0 + dy)
                )
        painter.end()


class MultiModelShotTracerWidget(QWidget):
    """Main widget for multi-model shot tracer visualization."""

    def __init__(self, parent: "QWidget | None" = None) -> None:
        """Initialize the shot tracer widget."""
        _sync_public_overrides()
        if parent is None:
            raise ValueError("parent must be provided")
        super().__init__(parent)
        self.results: dict[str, FlightResult] = {}
        self.trajectory_plots: dict[str, Any] = {}
        self.imported_trajectories: dict[str, ImportedTrajectoryCurve] = {}
        self.spin_readout: dict[str, Any] | None = None

        self._setup_ui()
        self._connect_signals()

    def _setup_ui(self) -> None:
        """Setup the user interface."""
        main_layout = QHBoxLayout(self)

        # Create splitter for resizable panels
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left panel: Controls
        left_panel = self._create_controls_panel()
        splitter.addWidget(left_panel)

        # Right panel: Visualization + Results
        right_panel = self._create_visualization_panel()
        splitter.addWidget(right_panel)

        # Set initial sizes (35% controls, 65% visualization)
        splitter.setSizes([350, 650])

        main_layout.addWidget(splitter)

    def _create_model_selection_group(self) -> QGroupBox:
        model_group = QGroupBox("Physics Models")
        model_layout = QVBoxLayout()

        self.model_checkboxes: dict[str, QCheckBox] = {}
        for model_type in FlightModelType:
            model = FlightModelRegistry.get_model(model_type)
            checkbox = QCheckBox(f"{model.name}")
            checkbox.setToolTip(f"{model.description}\nRef: {model.reference}")
            checkbox.setChecked(True)
            self.model_checkboxes[model_type.value] = checkbox
            model_layout.addWidget(checkbox)

        model_group.setLayout(model_layout)
        return model_group

    def _create_launch_parameters_group(self) -> QGroupBox:
        launch_group = QGroupBox("Launch Parameters")
        form = QFormLayout()

        self.speed_spin = QDoubleSpinBox()
        self.speed_spin.setRange(50.0, 200.0)
        self.speed_spin.setValue(163.0)
        self.speed_spin.setSuffix(" mph")
        self.speed_spin.setDecimals(1)
        form.addRow("Ball Speed:", self.speed_spin)

        self.angle_spin = QDoubleSpinBox()
        self.angle_spin.setRange(-10.0, 45.0)
        self.angle_spin.setValue(11.0)
        self.angle_spin.setSuffix("\u00b0")
        self.angle_spin.setDecimals(1)
        form.addRow("Launch Angle:", self.angle_spin)

        self.spin_spin = QDoubleSpinBox()
        self.spin_spin.setRange(0.0, 12000.0)
        self.spin_spin.setValue(2500.0)
        self.spin_spin.setSuffix(" rpm")
        self.spin_spin.setDecimals(0)
        form.addRow("Backspin:", self.spin_spin)

        self.azimuth_spin = QDoubleSpinBox()
        self.azimuth_spin.setRange(-45.0, 45.0)
        self.azimuth_spin.setValue(0.0)
        self.azimuth_spin.setSuffix("\u00b0")
        self.azimuth_spin.setDecimals(1)
        form.addRow("Direction:", self.azimuth_spin)

        self.spin_axis_spin = QDoubleSpinBox()
        self.spin_axis_spin.setRange(-45.0, 45.0)
        self.spin_axis_spin.setValue(0.0)
        self.spin_axis_spin.setSuffix("\u00b0")
        self.spin_axis_spin.setDecimals(1)
        self.spin_axis_spin.setToolTip(
            "Spin axis tilt: 0\u00b0 = pure backspin, \u00b145\u00b0 = fade/draw"
        )
        form.addRow("Spin Axis Tilt:", self.spin_axis_spin)

        launch_group.setLayout(form)
        return launch_group

    def _create_presets_group(self) -> QGroupBox:
        presets_group = QGroupBox("Club Presets")
        presets_layout = QHBoxLayout()

        driver_btn = QPushButton("Driver")
        driver_btn.clicked.connect(lambda: self._apply_preset("driver"))
        presets_layout.addWidget(driver_btn)

        iron7_btn = QPushButton("7-Iron")
        iron7_btn.clicked.connect(lambda: self._apply_preset("7iron"))
        presets_layout.addWidget(iron7_btn)

        pw_btn = QPushButton("PW")
        pw_btn.clicked.connect(lambda: self._apply_preset("pw"))
        presets_layout.addWidget(pw_btn)

        presets_group.setLayout(presets_layout)
        return presets_group

    def _create_action_buttons(self) -> QHBoxLayout:
        button_layout = QHBoxLayout()

        self.simulate_btn = QPushButton("Compare Models")
        self.simulate_btn.setStyleSheet(
            "background-color: #4CAF50; color: white; font-weight: bold; padding: 10px;"
        )
        button_layout.addWidget(self.simulate_btn)

        self.clear_btn = QPushButton("Clear")
        button_layout.addWidget(self.clear_btn)

        self.import_btn = QPushButton("Import Trajectory Record…")
        self.import_btn.setToolTip(
            "Import a swing_sim.ball_flight_trajectory/1 JSON record "
            "(ADR-0047 H2) and plot it alongside the native models."
        )
        button_layout.addWidget(self.import_btn)

        return button_layout

    def _create_imported_trajectories_group(self) -> QGroupBox:
        """Group listing every imported record, labeled by provenance.

        This list is the source of truth for what has been imported,
        independent of whether OpenGL/pyqtgraph is available to actually
        render it — a record that fails validation never reaches it.
        """
        group = QGroupBox("Imported Trajectories (ADR-0047)")
        layout = QVBoxLayout()

        self.imported_list = QListWidget()
        self.imported_list.setToolTip(
            "Each entry is one imported record, labeled “model_family / model_name”."
        )
        layout.addWidget(self.imported_list)

        group.setLayout(layout)
        return group

    def _create_legend_group(self) -> QGroupBox:
        legend_group = QGroupBox("Legend")
        legend_layout = QVBoxLayout()

        self.legend_labels: list[QLabel] = []
        for i, model_type in enumerate(FlightModelType):
            model = FlightModelRegistry.get_model(model_type)
            color = TRAJECTORY_COLORS[i % len(TRAJECTORY_COLORS)]
            rgb = f"rgb({int(color[0] * 255)},{int(color[1] * 255)},{int(color[2] * 255)})"
            label = QLabel(f"\u25cf {model.name}")
            label.setStyleSheet(f"color: {rgb}; font-weight: bold;")
            legend_layout.addWidget(label)
            self.legend_labels.append(label)

        legend_group.setLayout(legend_layout)
        return legend_group

    def _create_controls_panel(self) -> QWidget:
        """Create the left control panel."""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setSpacing(10)

        title = QLabel("Multi-Model Shot Tracer")
        title.setFont(QFont("Arial", 14, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        layout.addWidget(self._create_model_selection_group())
        layout.addWidget(self._create_launch_parameters_group())
        layout.addWidget(self._create_presets_group())
        layout.addLayout(self._create_action_buttons())
        layout.addWidget(self._create_legend_group())
        layout.addWidget(self._create_imported_trajectories_group())
        layout.addStretch()

        return panel

    def _create_visualization_panel(self) -> QWidget:
        """Create the visualization and results panel."""
        panel = QWidget()
        layout = QVBoxLayout(panel)

        # 3D Visualization (top)
        if _load_pyqtgraph():
            self.gl_widget = gl.GLViewWidget()
            self.gl_widget.setCameraPosition(distance=400, elevation=25, azimuth=45)
            self.gl_widget.setMinimumHeight(400)

            # Add grid
            grid = gl.GLGridItem()
            grid.setSize(300, 100, 1)
            grid.setSpacing(25, 25, 25)
            grid.translate(150, 0, 0)
            self.gl_widget.addItem(grid)

            layout.addWidget(self.gl_widget, stretch=2)
        else:
            label = QLabel(
                "3D Visualization requires pyqtgraph with OpenGL support.\n"
                "Install with: pip install pyqtgraph PyOpenGL"
            )
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(label, stretch=2)

        # Separator
        separator = QFrame()
        separator.setFrameShape(QFrame.Shape.HLine)
        separator.setFrameShadow(QFrame.Shadow.Sunken)
        layout.addWidget(separator)

        # Results Table (bottom)
        results_group = QGroupBox("Model Comparison Results")
        results_layout = QVBoxLayout()

        self.results_table = QTableWidget()
        self.results_table.setColumnCount(5)
        self.results_table.setHorizontalHeaderLabels(
            ["Model", "Carry (yd)", "Max Height (m)", "Time (s)", "Landing (°)"]
        )
        header = self.results_table.horizontalHeader()
        if header is not None:
            header.setStretchLastSection(True)
        self.results_table.setMinimumHeight(120)
        results_layout.addWidget(self.results_table)

        results_group.setLayout(results_layout)
        layout.addWidget(results_group, stretch=1)

        layout.addWidget(self._create_spin_impact_group(), stretch=1)

        return panel

    def _create_spin_impact_group(self) -> QGroupBox:
        """Create the spin-axis readout and illustrative impact panel (#18320)."""
        group = QGroupBox("Ball Spin and Illustrative Impact")
        layout = QVBoxLayout()
        self.spin_readout_label = QLabel(
            "Run a comparison to see the spin-axis readout."
        )
        self.spin_readout_label.setObjectName("spinReadoutLabel")
        self.spin_readout_label.setWordWrap(True)
        layout.addWidget(self.spin_readout_label)
        self.spin_illustrative_badge = QLabel("Illustrative")
        self.spin_illustrative_badge.setObjectName("impactIllustrativeBadge")
        layout.addWidget(self.spin_illustrative_badge)
        canvases = QHBoxLayout()
        self.spin_canvas = SpinBallCanvas(self)
        self.spin_canvas.setObjectName("spinAxisBallCanvas")
        self.compression_canvas = ImpactCompressionCanvas(self)
        self.compression_canvas.setObjectName("impactCompressionCanvas")
        canvases.addWidget(self.spin_canvas)
        canvases.addWidget(self.compression_canvas)
        layout.addLayout(canvases)
        note = QLabel(
            "Illustrative ball compression: schematic deformation and timing, "
            "not from a validated contact model."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        group.setLayout(layout)
        return group

    def _connect_signals(self) -> None:
        """Connect widget signals to handlers."""
        self.simulate_btn.clicked.connect(self._run_comparison)
        self.clear_btn.clicked.connect(self._clear_visualization)
        self.import_btn.clicked.connect(self._import_trajectory_record)

    def _apply_preset(self, club: str) -> None:
        """Apply preset values for a club type."""
        if club is None:
            raise ValueError("club must be provided")
        presets = {
            "driver": (163.0, 11.0, 2500.0),
            "7iron": (118.0, 16.0, 7000.0),
            "pw": (94.0, 23.0, 9000.0),
        }

        if club in presets:
            speed, angle, spin = presets[club]
            self.speed_spin.setValue(speed)
            self.angle_spin.setValue(angle)
            self.spin_spin.setValue(spin)
            self.azimuth_spin.setValue(0.0)
            self.spin_axis_spin.setValue(0.0)

    def _get_selected_models(self) -> list[FlightModelType]:
        """Get list of selected model types."""
        selected = []
        for model_type in FlightModelType:
            checkbox = self.model_checkboxes.get(model_type.value)
            if checkbox and checkbox.isChecked():
                selected.append(model_type)
        return selected

    def _run_comparison(self) -> None:
        """Run all selected models and compare results."""
        _sync_public_overrides()
        # Create launch conditions
        launch = UnifiedLaunchConditions.from_imperial(
            ball_speed_mph=self.speed_spin.value(),
            launch_angle_deg=self.angle_spin.value(),
            spin_rate_rpm=self.spin_spin.value(),
            azimuth_angle_deg=self.azimuth_spin.value(),
            spin_axis_angle_deg=self.spin_axis_spin.value(),
        )

        # Get selected models
        selected_types = self._get_selected_models()
        if not selected_types:
            QMessageBox.warning(self, "No Models", "Please select at least one model.")
            return

        models = [FlightModelRegistry.get_model(t) for t in selected_types]

        try:
            self.results = compare_models(launch, models)
            self._update_visualization()
            self._update_results_table()
            self._update_spin_view()
        except (RuntimeError, ValueError, OSError) as e:
            logger.exception("Comparison failed")
            QMessageBox.warning(self, "Simulation Error", str(e))

    def _import_trajectory_record(self) -> None:
        """Prompt for a trajectory record file and import it (ADR-0047 H2)."""
        path_str, _selected_filter = QFileDialog.getOpenFileName(
            self,
            "Import Trajectory Record",
            "",
            "Trajectory records (*.json);;All files (*)",
        )
        if not path_str:
            return
        self._load_trajectory_record(Path(path_str))

    def _load_trajectory_record(self, path: Path) -> None:
        """Import one trajectory record file and add it to the plot.

        Args:
            path: Path to a ``swing_sim.ball_flight_trajectory/1`` JSON
                file, produced by either flight-model family.

        A refusal (wire violation, unsupported frame, or unavailable
        vendored reader) surfaces to the user as a dialog naming the
        specific reason — the record is never dropped silently.
        """
        try:
            curve = import_trajectory_record(path)
            self.display_imported_trajectory(curve)
        except (TrajectoryImportError, Exception) as e:
            logger.exception("Trajectory import refused")
            QMessageBox.warning(self, "Import Refused", str(e))
            return

    def display_imported_trajectory(self, curve: ImportedTrajectoryCurve) -> None:
        """Display detached validated samples without reading or simulating a record."""
        if not isinstance(curve, ImportedTrajectoryCurve):
            raise TypeError("Display requires an ImportedTrajectoryCurve")
        if any(
            not isinstance(value, str) or not value.strip()
            for value in (
                curve.label,
                curve.source_id,
                curve.model_family,
                curve.model_name,
            )
        ):
            raise ValueError("Imported trajectory provenance must be nonempty")
        positions = curve.positions
        if (
            curve.frame_id != FLIGHT_FRAME_ID
            or not isinstance(positions, np.ndarray)
            or positions.ndim != 2
            or positions.shape[1] != 3
            or positions.shape[0] == 0
            or positions.dtype.kind not in "iuf"
            or not np.isfinite(positions).all()
        ):
            raise ValueError(
                "Imported trajectory requires finite real Nx3 flight samples"
            )
        detached = positions.copy()
        detached.setflags(write=False)
        stored = ImportedTrajectoryCurve(
            curve.label,
            detached,
            curve.source_id,
            curve.model_family,
            curve.model_name,
            curve.frame_id,
        )
        if curve.label not in self.imported_trajectories:
            self.imported_list.addItem(curve.label)
        self.imported_trajectories[curve.label] = stored
        self._update_visualization()

    def _update_visualization(self) -> None:
        """Update the 3D visualization with all trajectories."""
        if not _load_pyqtgraph():
            return

        # Clear old trajectories
        for plot_item in self.trajectory_plots.values():
            if plot_item is not None:
                self.gl_widget.removeItem(plot_item)
        self.trajectory_plots.clear()

        # Plot each native model's trajectory
        for i, (model_name, result) in enumerate(self.results.items()):
            positions = result.to_position_array()
            color = TRAJECTORY_COLORS[i % len(TRAJECTORY_COLORS)]

            line = gl.GLLinePlotItem(
                pos=positions, color=color, width=3, antialias=True
            )
            self.gl_widget.addItem(line)
            self.trajectory_plots[model_name] = line

        # Plot each imported record's trajectory, labeled by provenance
        # and never sharing a color with a native model (ADR-0047 H2).
        for i, curve in enumerate(self.imported_trajectories.values()):
            color = IMPORTED_TRAJECTORY_COLORS[i % len(IMPORTED_TRAJECTORY_COLORS)]

            imported_line = gl.GLLinePlotItem(
                pos=curve.positions, color=color, width=3, antialias=True
            )
            self.gl_widget.addItem(imported_line)
            self.trajectory_plots[f"imported:{curve.label}"] = imported_line

        # Adjust camera to fit all trajectories, native and imported alike
        position_arrays = [r.to_position_array() for r in self.results.values()] + [
            curve.positions for curve in self.imported_trajectories.values()
        ]
        if position_arrays:
            all_positions = np.vstack(position_arrays)
            max_x = np.max(all_positions[:, 0])
            self.gl_widget.setCameraPosition(
                distance=max(200, max_x * 1.2), elevation=20, azimuth=45
            )

    def _update_results_table(self) -> None:
        """Update the results comparison table."""
        self.results_table.setRowCount(len(self.results))

        for row, (model_name, result) in enumerate(self.results.items()):
            carry_yd_str = (
                f"{result.carry_distance * 1.09361:.1f}"
                if result.carry_distance is not None
                else "N/A"
            )
            landing_str = (
                f"{result.landing_angle:.1f}"
                if result.landing_angle is not None
                else "N/A"
            )

            self.results_table.setItem(row, 0, QTableWidgetItem(model_name))
            self.results_table.setItem(row, 1, QTableWidgetItem(carry_yd_str))
            self.results_table.setItem(
                row, 2, QTableWidgetItem(f"{result.max_height:.1f}")
            )
            self.results_table.setItem(
                row, 3, QTableWidgetItem(f"{result.flight_time:.2f}")
            )
            self.results_table.setItem(row, 4, QTableWidgetItem(landing_str))

        self.results_table.resizeColumnsToContents()

    def _update_spin_view(self) -> None:
        """Update spin readout and illustrative impact panels from the core."""
        lateral: float | None = None
        for result in self.results.values():
            candidate = getattr(result, "lateral_deviation", None)
            if (
                isinstance(candidate, (int, float))
                and not isinstance(candidate, bool)
                and math.isfinite(float(candidate))
            ):
                lateral = float(candidate)
            break
        readout = build_spin_readout(
            float(self.spin_spin.value()),
            float(self.spin_axis_spin.value()),
            lateral,
        )
        self.spin_readout = readout
        playback = f"1/{float(readout['slowdown_factor']):.0f} real speed"
        if readout["display_period_s"] is not None:
            playback += (
                f" ({float(readout['display_rev_per_sec']):.2f} rev/s on screen)"
            )
        self.spin_readout_label.setText(
            f"Spin rate: {float(readout['spin_rate_rpm']):.0f} RPM\n"
            f"Axis tilt: {float(readout['axis_tilt_deg']):+.1f}°\n"
            f"Curve: {readout['curve_label']}\n"
            f"Playback: {playback}"
        )
        self.spin_canvas.set_readout(
            float(readout["axis_tilt_deg"]),
            list(readout["spin_axis_unit"]),
            float(readout["display_rev_per_sec"]),
        )

    def _clear_visualization(self) -> None:
        """Clear all trajectories and results, native and imported alike."""
        if _load_pyqtgraph():
            for plot_item in self.trajectory_plots.values():
                if plot_item is not None:
                    self.gl_widget.removeItem(plot_item)
            self.trajectory_plots.clear()

        self.results.clear()
        self.results_table.setRowCount(0)
        self.imported_trajectories.clear()
        self.imported_list.clear()
        self.spin_readout = None
        self.spin_readout_label.setText(
            "Run a comparison to see the spin-axis readout."
        )
        self.spin_canvas.set_readout(0.0, list(spin_axis_unit(0.0)), 0.0)


class MultiModelShotTracerWindow(QMainWindow):
    """Main window for the Multi-Model Shot Tracer application."""

    def __init__(self) -> None:
        """Initialize the main window."""
        super().__init__()
        self.setWindowTitle("Golf Shot Tracer - Multi-Model Comparison")
        self.setMinimumSize(1300, 900)

        # Central widget
        self.central_widget = MultiModelShotTracerWidget(parent=self)
        self.setCentralWidget(self.central_widget)

        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage(
            "Models: Waterloo/Penner, MacDonald-Hanzely, Nathan | "
            "Select models, enter parameters, and click 'Compare Models'"
        )


def get_dockable_ui() -> MultiModelShotTracerWindow:
    """Return the main window instance for docking in the unified launcher."""
    return MultiModelShotTracerWindow()


def main() -> None:
    """Launch the Multi-Model Shot Tracer application."""
    _sync_public_overrides()
    configure_gui_logging()

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
        app.setStyle("Fusion")

    # Apply dark theme
    app.setStyleSheet("""
        QMainWindow, QWidget {
            background-color: #2b2b2b;
            color: #ffffff;
        }
        QGroupBox {
            border: 1px solid #555;
            border-radius: 5px;
            margin-top: 10px;
            padding-top: 10px;
            font-weight: bold;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 5px;
        }
        QDoubleSpinBox, QSpinBox, QComboBox {
            background-color: #3c3c3c;
            border: 1px solid #555;
            border-radius: 3px;
            padding: 5px;
        }
        QPushButton {
            background-color: #3c3c3c;
            border: 1px solid #555;
            border-radius: 5px;
            padding: 8px;
        }
        QPushButton:hover {
            background-color: #4c4c4c;
        }
        QPushButton:pressed {
            background-color: #2c2c2c;
        }
        QLabel {
            color: #ffffff;
        }
        QCheckBox {
            color: #ffffff;
        }
        QTableWidget {
            background-color: #3c3c3c;
            color: #ffffff;
            gridline-color: #555;
        }
        QHeaderView::section {
            background-color: #2b2b2b;
            color: #ffffff;
            padding: 5px;
            border: 1px solid #555;
        }
        """)

    window = MultiModelShotTracerWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
