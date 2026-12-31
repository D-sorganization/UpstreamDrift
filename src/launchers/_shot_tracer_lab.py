"""Shot Lab bindings for the existing desktop Shot Tracer."""

from __future__ import annotations

from base64 import b64decode
from collections.abc import Callable
from functools import partial
from itertools import groupby
from operator import attrgetter
from pathlib import Path

from PyQt6.QtCore import (
    QIODevice,
    QObject,
    QRunnable,
    QSaveFile,
    Qt,
    QThreadPool,
    pyqtSignal,
    pyqtSlot,
)
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from src.shared.python.physics.shot_sampling import Spreads
from src.tools.shot_pattern_analysis.shot_lab_preview import (
    MAX_SD,
    MAX_SEED,
    LabPreview,
    LabRequest,
    controls,
    preview,
)


class _Signals(QObject):
    ready = pyqtSignal(object, str)


class _Compute(QRunnable):
    def __init__(self, work: Callable[[], LabPreview | str]) -> None:
        super().__init__()
        self.work = work
        self.signals = _Signals()

    def run(self) -> None:
        """Send one result or actionable error back to the GUI thread."""
        try:
            result = self.work()
        except (ValueError, RuntimeError, ImportError, ArithmeticError, OSError) as exc:
            self.signals.ready.emit(None, str(exc))
        else:
            self.signals.ready.emit(result, "")


def _save_video(result: LabPreview, path: str) -> str:
    from src.tools.shot_pattern_analysis import shot_lab_video

    movie = shot_lab_video.encode(result)
    if not movie:
        raise ValueError("The encoder returned an empty video.")
    output = QSaveFile(path)
    if not output.open(QIODevice.OpenModeFlag.WriteOnly):
        raise OSError(output.errorString())
    if output.write(movie) != len(movie) or not output.commit():
        raise OSError(output.errorString())
    return path


def _scroll(body: QWidget) -> QScrollArea:
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(body)
    return scroll


def _label(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label


class ShotLab(QObject):
    """Bind the shared catalog to stock controls in the Shot Tracer."""

    finished = pyqtSignal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.catalog = controls()
        self.result: LabPreview | None = None
        self.page = QWidget()
        layout = QHBoxLayout(self.page)
        self.form = QWidget()
        self.status = _label()
        self.hint = _label()
        self.plots = QGridLayout()
        self.values: dict[str, QDoubleSpinBox] = {}
        self.spreads: dict[str, QDoubleSpinBox] = {}
        self._build_controls()
        sidebar = _scroll(self.form)
        sidebar.setMinimumWidth(self.form.sizeHint().width() + 34)
        layout.addWidget(sidebar)
        output = QWidget()
        results = QVBoxLayout(output)
        self.run = QPushButton("Preview Shots")
        self.run.clicked.connect(self._start)
        self.export = QPushButton("Export Video")
        self.export.clicked.connect(self._export)
        actions = QHBoxLayout()
        actions.addWidget(self.run)
        actions.addWidget(self.export)
        results.addLayout(actions)
        results.addWidget(self.status)
        results.addLayout(self.plots)
        results.addStretch()
        layout.addWidget(_scroll(output), 1)
        self._apply_preset()

    def _build_controls(self) -> None:
        layout = QVBoxLayout(self.form)
        self.preset = QComboBox()
        for name in self.catalog.presets:
            prefix = "" if name in ("custom", "neutral") else "Illustrative "
            self.preset.addItem(prefix + name.title(), name)
        self.preset.currentIndexChanged.connect(self._apply_preset)
        self.left = QCheckBox("Left-Handed")
        self.seed = QSpinBox()
        self.seed.setRange(0, MAX_SEED)
        self.seed.setValue(self.catalog.seed)
        self.count = QSpinBox()
        self.count.setRange(1, self.catalog.max_count)
        self.count.setValue(self.catalog.count)
        options = QFormLayout()
        options.addRow("Preset", self.preset)
        options.addRow(self.left)
        options.addRow("Seed", self.seed)
        options.addRow("Attempts per Group", self.count)
        layout.addLayout(options)
        layout.addWidget(self.hint)
        for group, fields in groupby(self.catalog.fields, key=attrgetter("group")):
            box = QGroupBox(group)
            form = QFormLayout(box)
            for f in fields:
                spin = QDoubleSpinBox()
                spin.setRange(f.minimum, f.maximum)
                spin.setSingleStep(f.step)
                self.values[f.key] = spin
                form.addRow(f.label, spin)
            layout.addWidget(box)
        noise = QGroupBox("Assumed Variability")
        form = QFormLayout(noise)
        self.setup = QCheckBox("Setup Noise")
        self.residual = QCheckBox("Residual Noise")
        for switch in (self.setup, self.residual):
            switch.setChecked(True)
            form.addRow(switch)
        labels = {f.key: f.label for f in self.catalog.fields}
        for key, value in self.catalog.spreads.items():
            spin = QDoubleSpinBox()
            spin.setRange(0, MAX_SD)
            spin.setSingleStep(0.1)
            spin.setValue(value)
            self.spreads[key] = spin
            form.addRow("SD · " + labels[key], spin)
        layout.addWidget(noise)
        layout.addStretch()
        for switch in (self.setup, self.residual, self.left):
            switch.toggled.connect(self._invalidate)
        self.seed.valueChanged.connect(self._invalidate)
        self.count.valueChanged.connect(self._invalidate)
        for field in [*self.values.values(), *self.spreads.values()]:
            field.valueChanged.connect(self._invalidate)

    def _apply_preset(self) -> None:
        name = self.preset.currentData()
        for key, value in self.catalog.presets[name].items():
            spin = self.values[key]
            spin.setValue(value)
            if key.endswith("_gain"):
                spin.setEnabled(name not in ("neutral", "custom"))
        self._invalidate()

    def request(self) -> LabRequest:
        """Take one validated snapshot before dispatching work."""
        return LabRequest(
            preset=self.preset.currentData(),
            values={key: box.value() for key, box in self.values.items()},
            spreads=Spreads(**{key: box.value() for key, box in self.spreads.items()}),
            left=self.left.isChecked(),
            seed=self.seed.value(),
            count=self.count.value(),
            setup=self.setup.isChecked(),
            residual=self.residual.isChecked(),
        )

    def _invalidate(self) -> None:
        self.result = None
        self.export.setEnabled(False)
        while self.plots.count():
            item = self.plots.takeAt(0)
            if item is not None and (widget := item.widget()) is not None:
                widget.deleteLater()
        warnings = [
            f"{name} has no effect at zero transfer."
            for name in ("Alignment", "Grip")
            if not self.values[name.lower() + "_gain"].value()
        ]
        self.hint.setText(" ".join(warnings))
        self.hint.setVisible(bool(warnings))
        self.status.setText(
            "Simulated · Assumed variability · Golfer does not adapt · distance unvalidated (#15443)\n\n"
            "Choose an illustrative shape and preview it against neutral. Change one input or turn "
            "off one source of noise, then repeat with the same seed. Compare direction and ordering only."
        )

    def _start(self) -> None:
        self._invalidate()
        task = _Compute(partial(preview, self.request()))
        task.signals.ready.connect(self._show_result)
        self._dispatch(task, "Simulating paired shots…")

    def _export(self) -> None:
        result = self.result
        if result is None or not self.export.isEnabled():
            return
        path, _ = QFileDialog.getSaveFileName(
            self.page,
            "Export Video",
            f"shot-lab-{result.request.preset}.mp4",
            "MP4 Video (*.mp4)",
        )
        if not path:
            return
        if not path.lower().endswith(".mp4"):
            path += ".mp4"
            if Path(path).exists():
                self._status("Select the existing .mp4 file to confirm replacement.")
                return
        task = _Compute(partial(_save_video, result, path))
        task.signals.ready.connect(self._video_done)
        self._dispatch(task, "Exporting video…")

    def _busy(self, busy: bool) -> None:
        self.run.setEnabled(not busy)
        self.form.setEnabled(not busy)
        self.export.setEnabled(
            not busy
            and self.result is not None
            and bool(self.result.groups)
            and any(f is not None for f in self.result.groups[-1].flights)
        )

    def _status(self, message: str = "") -> None:
        lines = [message, ""] if message else []
        if self.result is not None:
            lines.extend([*self.result.notes, ""])
            lines.extend(
                f"{g.label} · {g.summary}\n{g.readout}" for g in self.result.groups
            )
        self.status.setText("\n".join(lines).strip())

    def _dispatch(self, task: _Compute, message: str) -> None:
        self._busy(True)
        self._status(message)
        pool = QThreadPool.globalInstance()
        if pool is None:
            task.signals.ready.emit(None, "Background workers unavailable.")
            return
        pool.start(task)

    @pyqtSlot(object, str)
    def _video_done(self, path: str | None, message: str) -> None:
        self._busy(False)
        self._status(f"Saved video to {path}" if path else f"Export failed. {message}")
        self.finished.emit()

    @pyqtSlot(object, str)
    def _show_result(self, result: LabPreview | None, message: str) -> None:
        self.result = result
        self._busy(False)
        if result is None:
            self.status.setText(f"Preview unavailable. {message}")
        else:
            self._status()
            for i, plot in enumerate(result.plots):
                image = QPixmap()
                image.loadFromData(b64decode(plot.png))
                label = QLabel()
                label.setAccessibleName(plot.title)
                label.setPixmap(
                    image.scaledToWidth(405, Qt.TransformationMode.SmoothTransformation)
                )
                self.plots.addWidget(label, i // 2, i % 2)
        self.finished.emit()
