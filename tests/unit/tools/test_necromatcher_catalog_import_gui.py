"""The desktop catalog import action discovers candidates and imports safely."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.shared.python.model_appearance.player_models import player_profile
from src.shared.python.workspace import NecromatcherLibrary
from tests.unit.workspace.test_necromatcher_catalog_discovery import (
    write_catalog_export,
)

pytestmark = pytest.mark.unit


def _load_gui():
    import PyQt6.QtWidgets  # noqa: F401

    from src.tools.necromatcher import gui

    return gui


def _button(widget, label):
    from PyQt6.QtWidgets import QPushButton

    return any(button.text() == label for button in widget.findChildren(QPushButton))


def _finish(widget, app):
    # Timers from other tests can drain this widget's first worker early; poll
    # until both the discovery and import operations have completed.
    for _ in range(4):
        app.processEvents()
        widget._poll()
        if widget._worker is None:
            return
        assert widget._worker.wait(5)
    raise AssertionError("Catalog import flow did not settle")


def test_catalog_import_button_discovers_then_registers_the_choice(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6.QtWidgets")
    from PyQt6.QtWidgets import QApplication, QFileDialog, QInputDialog

    gui = _load_gui()
    app = QApplication.instance() or QApplication([])
    library = NecromatcherLibrary.create(tmp_path / "library")
    root = tmp_path / "exports"
    directory = write_catalog_export(root, "tiger_woods", "sized_candidate")
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(root))
    monkeypatch.setattr(
        QInputDialog,
        "getItem",
        lambda parent, title, label, items, *a: (items[0], True),
    )
    calls = []

    def fake_import(
        lib, player_id, source, *, reference_baseline=None, reference_baseline_id=None
    ):
        calls.append(
            (player_id, Path(source), reference_baseline, reference_baseline_id)
        )
        lib.add_player(player_id, player_profile(player_id)["display_name"])
        lib.add_swing(f"{player_id}-sized-catalog-fake", player_id, "Catalog Candidate")
        return (
            SimpleNamespace(dataset_id="tiger_woods-sized-mujoco-fake"),
            SimpleNamespace(dataset_id="tiger_woods-sized-mujoco-fake-bundle"),
        )

    monkeypatch.setattr(gui, "import_catalog_model", fake_import)
    widget = gui.NecromatcherWidget(library=library)
    try:
        assert _button(widget, "Import Catalog Model")
        widget._import_catalog()
        _finish(widget, app)
        assert calls == [("tiger_woods", directory, None, None)]
        assert widget.player_list.count() == 1
        assert widget.player_list.item(0).text() == "Tiger Woods"
        assert "tiger_woods-sized-mujoco-fake" in widget.status.text()
    finally:
        widget.cleanup()
        widget.close()


def test_catalog_import_collects_a_trusted_baseline_for_reference_skins(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6.QtWidgets")
    from PyQt6.QtWidgets import QApplication, QFileDialog, QInputDialog

    gui = _load_gui()
    app = QApplication.instance() or QApplication([])
    library = NecromatcherLibrary.create(tmp_path / "library")
    root = tmp_path / "exports"
    write_catalog_export(root, "moe_norman", "appearance_only")
    baseline = tmp_path / "model.json"
    baseline.write_text('{"coordinate_order": ["hip_tx"]}', encoding="utf-8")
    seen_labels = []

    def pick_item(parent, title, label, items, *a):
        seen_labels.append(list(items))
        return (items[0], True)

    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(root))
    monkeypatch.setattr(QInputDialog, "getItem", pick_item)
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", lambda *a, **k: (str(baseline), "")
    )
    monkeypatch.setattr(
        QInputDialog,
        "getText",
        lambda *a, **k: (
            "player-models.zip:reference-skins/tiger_woods/model.json",
            True,
        ),
    )
    calls = []

    def fake_import(
        lib, player_id, source, *, reference_baseline=None, reference_baseline_id=None
    ):
        calls.append((player_id, reference_baseline, reference_baseline_id))
        return (
            SimpleNamespace(dataset_id="moe_norman-reference-skin-mujoco-fake"),
            SimpleNamespace(dataset_id="bundle"),
        )

    monkeypatch.setattr(gui, "import_catalog_model", fake_import)
    widget = gui.NecromatcherWidget(library=library)
    try:
        widget._import_catalog()
        _finish(widget, app)
        assert "baseline" in seen_labels[0][0]
        assert calls == [
            (
                "moe_norman",
                baseline,
                "player-models.zip:reference-skins/tiger_woods/model.json",
            )
        ]
    finally:
        widget.cleanup()
        widget.close()


def test_catalog_import_reports_when_no_export_is_importable(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6.QtWidgets")
    from PyQt6.QtWidgets import QApplication, QFileDialog

    gui = _load_gui()
    app = QApplication.instance() or QApplication([])
    library = NecromatcherLibrary.create(tmp_path / "library")
    root = tmp_path / "exports"
    root.mkdir()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: str(root))
    widget = gui.NecromatcherWidget(library=library)
    try:
        widget._import_catalog()
        _finish(widget, app)
        assert widget._worker is None
        assert "No importable catalog exports" in widget.status.text()
    finally:
        widget.cleanup()
        widget.close()
