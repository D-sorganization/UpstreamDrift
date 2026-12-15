"""The Meshcat button opens the adapter's browser instead of crashing (#16743).

``VisualizationTab.on_open_meshcat`` called ``sim_widget.open_meshcat_browser()``,
a method ``MuJoCoSimWidget`` never defined, so pressing the button raised
``AttributeError``. The scheduled full-src mypy baseline flagged it as a new
``attr-defined`` error. The adapter's own ``open_browser()`` is the real entry
point.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("PyQt6.QtWidgets")

from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.gui.tabs import (  # noqa: E402
    visualization_tab as tab_mod,
)

pytestmark = pytest.mark.unit


def test_open_meshcat_delegates_to_adapter_open_browser() -> None:
    adapter = MagicMock(spec=["open_browser"])
    sim_widget = SimpleNamespace(meshcat_adapter=adapter)
    fake_tab = SimpleNamespace(sim_widget=sim_widget)

    tab_mod.VisualizationTab.on_open_meshcat(fake_tab)  # type: ignore[arg-type]

    adapter.open_browser.assert_called_once_with()


def test_open_meshcat_warns_when_adapter_missing() -> None:
    fake_tab = SimpleNamespace(sim_widget=SimpleNamespace(meshcat_adapter=None))

    with patch.object(tab_mod.QtWidgets.QMessageBox, "warning") as warning:
        tab_mod.VisualizationTab.on_open_meshcat(fake_tab)  # type: ignore[arg-type]

    warning.assert_called_once()
