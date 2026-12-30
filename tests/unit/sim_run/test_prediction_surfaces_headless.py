"""The REST and MCP prediction surfaces import no GUI stack (M14, #17189)."""

from __future__ import annotations

import pytest

from tests.support.fresh_imports import modules_loaded_by

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_SURFACES = (
    "src.api.routes.prediction",
    "src.sim_run.agent_capabilities",
    "src.sim_run.agent_capability_tools",
    "src.sim_run.mcp",
)

#: GUI toolkits and viewers. ``vtk`` also covers ``vtkmodules``.
_GUI_PREFIXES = (
    "PyQt5",
    "PyQt6",
    "PySide6",
    "tkinter",
    "matplotlib.backends.backend_qt",
    "matplotlib.backends.backend_tk",
    "mujoco.viewer",
    "glfw",
    "OpenGL",
    "vtk",
    "pyvista",
)


@pytest.mark.parametrize("surface", _SURFACES)
def test_prediction_surface_loads_no_gui_module(surface: str) -> None:
    assert modules_loaded_by(surface, _GUI_PREFIXES) == []
