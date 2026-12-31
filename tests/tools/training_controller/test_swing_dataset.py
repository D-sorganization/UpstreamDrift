"""Choosing a swing dataset folder for a training job."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.shared.python.training import DatasetRegistry
from src.tools.training_controller.swing_dataset import (
    SWING_DATASET_FILES,
    add_swing_dataset,
)

pytestmark = pytest.mark.unit


def _swing_folder(folder: Path) -> Path:
    folder.mkdir(parents=True)
    for name in SWING_DATASET_FILES:
        (folder / name).write_bytes(b"1234")
    return folder


def test_a_complete_folder_is_registered_once(tmp_path: Path) -> None:
    registry = DatasetRegistry()
    first = add_swing_dataset(registry, _swing_folder(tmp_path / "a" / "swings"))
    again = add_swing_dataset(registry, tmp_path / "a" / ".." / "a" / "swings")
    namesake = add_swing_dataset(registry, _swing_folder(tmp_path / "b" / "swings"))
    assert again == first and first.exists()
    assert (first.name, first.format, first.size_bytes) == ("swings", "parquet", 8)
    assert namesake.dataset_id != first.dataset_id
    assert registry.get(first.dataset_id).path == (tmp_path / "a" / "swings").resolve()
    assert len(registry.list()) == 2


@pytest.mark.parametrize("missing", SWING_DATASET_FILES)
def test_an_incomplete_folder_is_refused(tmp_path: Path, missing: str) -> None:
    registry = DatasetRegistry()
    folder = _swing_folder(tmp_path / "swings")
    (folder / missing).unlink()
    with pytest.raises(ValueError, match=missing):
        add_swing_dataset(registry, folder)
    assert not registry.list()


def test_a_nonexistent_folder_is_refused(tmp_path: Path) -> None:
    registry = DatasetRegistry()
    folder = tmp_path / "does_not_exist"
    assert not folder.exists()
    with pytest.raises(ValueError, match="trials.parquet"):
        add_swing_dataset(registry, folder)
    assert not registry.list()


def test_the_dialog_needs_a_dataset_and_browse_adds_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    widgets = pytest.importorskip("PyQt6.QtWidgets")
    from src.tools.training_controller import gui

    app = widgets.QApplication.instance() or widgets.QApplication([])
    controller = gui.build_default_controller()
    submitted: list[str | None] = []
    monkeypatch.setattr(
        type(controller),
        "submit_job",
        lambda _self, config: submitted.append(config.dataset_id),
    )
    chosen = [""]
    monkeypatch.setattr(
        gui.QFileDialog, "getExistingDirectory", lambda *_args: chosen[0]
    )
    dialog = gui.SubmitDialog(controller)
    try:
        dialog.submit_button.click()
        assert "Dataset is required" in dialog.error_label.text()

        chosen[0] = str(tmp_path)  # no parquet files here
        dialog.browse_button.click()
        assert SWING_DATASET_FILES[0] in dialog.error_label.text()
        assert dialog.dataset_combo.count() == 0

        chosen[0] = str(_swing_folder(tmp_path / "swings"))
        dialog.browse_button.click()
        dialog.browse_button.click()
        assert dialog.dataset_combo.count() == 1
        dialog.submit_button.click()
        assert submitted == [str((tmp_path / "swings").resolve())]
    finally:
        dialog.close()
        controller.close()
    del app
