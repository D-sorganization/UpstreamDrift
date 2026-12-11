"""Closing the unified dashboard releases its embedded matplotlib canvases.

A queued matplotlib idle draw that outlives its Qt widget raises
``RuntimeError`` inside the timer slot and has ejected merge-queue runs
(#14310, #16271). The dashboard owns several canvases, so ``closeEvent``
must defuse their pending draws before Qt destroys the C++ objects.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

pytest.importorskip("PyQt6", reason="dashboard window requires PyQt6")
pytest.importorskip("matplotlib", reason="dashboard window requires matplotlib")
pytest.importorskip("mujoco", reason="dashboard window needs a physics engine")


@pytest.fixture
def window(tmp_path) -> Iterator[tuple[object, object]]:
    """Show the real dashboard on a synthetic hinge and always tear it down."""
    from PyQt6.QtWidgets import QApplication

    from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.physics_engine import (
        MuJoCoPhysicsEngine,
    )
    from src.shared.python.dashboard.window import (
        ModelLoadStatus,
        UnifiedDashboardWindow,
    )

    model = tmp_path / "hinge.xml"
    model.write_text(
        '<mujoco><option timestep="0.002"/><worldbody><body pos="0 0 1">'
        '<joint name="hinge" type="hinge" axis="0 1 0"/>'
        '<geom type="capsule" fromto="0 0 0 0.3 0 -0.5" size="0.04"/>'
        "</body></worldbody></mujoco>",
        encoding="utf-8",
    )
    engine = MuJoCoPhysicsEngine()
    engine.load_from_path(str(model))
    app = QApplication.instance() or QApplication([])
    dashboard = UnifiedDashboardWindow(
        engine, model_status=ModelLoadStatus("MuJoCo", "Synthetic Hinge")
    )
    dashboard.resize(1100, 800)
    dashboard.show()
    app.processEvents()
    try:
        yield dashboard, app
    finally:
        dashboard.runner.stop()
        dashboard.close()
        dashboard.deleteLater()
        app.processEvents()


def test_close_releases_every_embedded_canvas(window) -> None:
    """Every canvas child is closed and its queued draw defused on close."""
    from src.shared.python.plotting.mpl_canvas import MplCanvas

    dashboard, app = window
    canvases = [
        child
        for child in dashboard.findChildren(MplCanvas)
        if isinstance(child, MplCanvas)
    ]
    assert canvases, "precondition: the dashboard embeds matplotlib canvases"
    for canvas in canvases:
        canvas.draw_idle()
        assert canvas._draw_pending is True, "precondition: a draw is queued"

    dashboard.close()
    app.processEvents()

    unclosed = [canvas for canvas in canvases if not canvas._canvas_closed]
    assert not unclosed, f"{len(unclosed)} dashboard canvas(es) survived close unclosed"
    for canvas in canvases:
        assert canvas._draw_pending is False


def test_close_releases_biomechanics_canvas(window) -> None:
    """The biomechanics tab canvas participates in dashboard teardown.

    It previously embedded a raw ``FigureCanvasQTAgg``, so the
    ``findChildren(MplCanvas)`` sweep in ``closeEvent`` missed it and a
    queued idle draw could outlive the deleted widget (#14310).
    """
    from src.shared.python.plotting.mpl_canvas import MplCanvas

    dashboard, app = window
    canvas = dashboard.biomechanics_tab.canvas
    assert isinstance(canvas, MplCanvas), (
        "precondition: biomechanics canvas must be a closable MplCanvas"
    )
    canvas.draw_idle()
    assert canvas._draw_pending is True, "precondition: a draw is queued"

    dashboard.close()
    app.processEvents()

    assert canvas._canvas_closed is True
    assert canvas._draw_pending is False
