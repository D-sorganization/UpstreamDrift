"""Unit tests for :mod:`tests.helpers.headless_gui_teardown`."""

from __future__ import annotations

import gc
import time
import weakref
from typing import Any

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def test_headless_teardown_without_qt_or_matplotlib_does_not_raise() -> None:
    """Teardown is a no-op when neither Qt nor matplotlib was imported."""
    from tests.helpers.headless_gui_teardown import headless_test_teardown

    headless_test_teardown()


def test_defuse_qtagg_canvas_clears_pending_idle_draw() -> None:
    """The QtAgg idle-draw flag must clear without touching a deleted C++ object."""
    pytest.importorskip("PyQt6")
    from src.shared.python.plotting.mpl_canvas import MplCanvas

    from tests.helpers.headless_gui_teardown import _defuse_qtagg_canvas

    canvas = MplCanvas(width=4, height=3, dpi=80)
    canvas.draw_idle()
    assert canvas._draw_pending is True
    _defuse_qtagg_canvas(canvas)
    assert canvas._draw_pending is False
    canvas.close_canvas()


def test_stop_matplotlib_animations_halts_pyplot_funcanimation() -> None:
    """Pyplot figures must stop advancing after ``stop_matplotlib_animations``."""
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    from matplotlib.artist import Artist

    fig, _ax = plt.subplots()
    ticks = {"n": 0}

    def _tick(_frame: int) -> list[Artist]:
        ticks["n"] += 1
        return []

    anim = FuncAnimation(
        fig,
        _tick,
        interval=30,
        save_count=50,
        blit=False,
        cache_frame_data=False,
    )
    try:
        assert isinstance(getattr(fig, "_animated", None), bool), (
            "precondition: _animated is not the anim"
        )
        fig.canvas.draw()
        assert ticks["n"] >= 1, "precondition: timer must be running"

        from tests.helpers.headless_gui_teardown import stop_matplotlib_animations

        stop_matplotlib_animations()
        count_after_stop = ticks["n"]
        time.sleep(0.15)
        stop_matplotlib_animations()
        assert ticks["n"] == count_after_stop
    finally:
        plt.close(fig)


@pytest.mark.parametrize("raw_qtagg", [False, True])
def test_headless_teardown_stops_embedded_mplcanvas_animation(
    raw_qtagg: bool,
) -> None:
    """Embedded canvases are absent from ``Gcf`` but their timers must still halt."""
    pytest.importorskip("PyQt6")
    pytest.importorskip("matplotlib")
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    import matplotlib

    matplotlib.use("QtAgg", force=True)
    from matplotlib._pylab_helpers import Gcf
    from matplotlib.animation import FuncAnimation
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.figure import Figure
    from src.shared.python.plotting.mpl_canvas import MplCanvas

    canvas: Any = (
        FigureCanvasQTAgg(Figure())
        if raw_qtagg
        else MplCanvas(width=4, height=3, dpi=80)
    )
    ticks = {"n": 0}

    from matplotlib.artist import Artist

    def _tick(_frame: int) -> list[Artist]:
        ticks["n"] += 1
        return []

    anim = FuncAnimation(
        canvas.figure,
        _tick,
        interval=30,
        save_count=50,
        blit=False,
        cache_frame_data=False,
    )
    try:
        assert not list(Gcf.get_all_fig_managers()), "precondition: embed is not in Gcf"
        canvas.draw()
        assert ticks["n"] >= 1, "precondition: animation timer is live"

        from tests.helpers.headless_gui_teardown import headless_test_teardown

        headless_test_teardown()
        count_after_teardown = ticks["n"]
        app.processEvents()
        time.sleep(0.15)
        app.processEvents()
        assert ticks["n"] == count_after_teardown
    finally:
        if raw_qtagg:
            canvas.close()
        elif not canvas._canvas_closed:
            canvas.close_canvas()


def test_deleted_qtagg_idle_draw_does_not_touch_freed_cpp() -> None:
    """A deleted QtAgg canvas must not draw, and must survive later GC (#16271).

    ``unit-test-gate`` shard 3/3 runs Qt canvas tests in the same xdist worker
    as ``logo_env``. ``draw_idle`` posts ``_draw_idle`` on a ``QTimer``. When
    that fires after Qt has deleted the C++ object, matplotlib raises
    ``RuntimeError: wrapped C/C++ object of type FigureCanvasQTAgg has been
    deleted``. The Python wrapper then stays in a reference cycle until a
    later allocation (FastAPI ``include_router`` inside ``logo_env``) collects
    it and the worker SIGSEGV's.
    """
    pytest.importorskip("PyQt6")
    pytest.importorskip("matplotlib")
    from PyQt6 import sip
    from PyQt6.QtWidgets import QApplication

    if QApplication.instance() is None:
        QApplication([])
    import matplotlib

    matplotlib.use("QtAgg", force=True)
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.figure import Figure

    canvas = FigureCanvasQTAgg(Figure())
    canvas.draw_idle()
    assert canvas._draw_pending is True
    sip.delete(canvas)
    assert sip.isdeleted(canvas)

    canvas._draw_idle()

    assert canvas._draw_pending is False
    from tests.helpers.headless_gui_teardown import headless_test_teardown

    headless_test_teardown()
    ref = weakref.ref(canvas)
    del canvas
    gc.collect()
    survivor = ref()
    assert survivor is not None
    survivor._draw_idle()


def test_idle_draw_pins_wrapper_when_cpp_dies_during_draw() -> None:
    """Pin the wrapper when C++ dies inside matplotlib's own idle draw.

    ``FigureCanvasQT._draw_idle`` swallows ``RuntimeError`` from ``draw()``.
    The pre-check then still sees a live widget, the wrapper stays in the
    figure cycle, and the next allocation's GC SIGSEGVs the shard 3 worker
    on ``test_absolute_posix_path_blocked[/launcher]``.
    """
    pytest.importorskip("PyQt6")
    pytest.importorskip("matplotlib")
    from PyQt6 import sip
    from PyQt6.QtWidgets import QApplication

    if QApplication.instance() is None:
        QApplication([])
    import matplotlib

    matplotlib.use("QtAgg", force=True)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.figure import Figure

    from tests.helpers.headless_gui_teardown import _PINNED_CANVAS_IDS

    canvas = FigureCanvasQTAgg(Figure())
    canvas._draw_pending = True
    assert not sip.isdeleted(canvas)
    original_draw = FigureCanvasAgg.draw

    def _draw_deletes_cpp(self: FigureCanvasQTAgg) -> None:
        sip.delete(self)
        raise RuntimeError(
            "wrapped C/C++ object of type FigureCanvasQTAgg has been deleted"
        )

    FigureCanvasAgg.draw = _draw_deletes_cpp  # type: ignore[method-assign,assignment]
    try:
        canvas._draw_idle()
    finally:
        FigureCanvasAgg.draw = original_draw  # type: ignore[method-assign,assignment]

    assert sip.isdeleted(canvas)
    assert id(canvas) in _PINNED_CANVAS_IDS


def test_stop_animations_does_not_scan_the_heap() -> None:
    """Stopping a figure's animations must not walk ``gc.get_objects()``.

    That scan runs while deleted Qt wrappers are still reachable. On shard
    3 it hung the hang-watchdog and the following GC segfaulted.
    """
    pytest.importorskip("PyQt6")
    pytest.importorskip("matplotlib")
    from PyQt6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    import matplotlib

    matplotlib.use("QtAgg", force=True)
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.figure import Figure

    from tests.helpers.headless_gui_teardown import (
        _stop_animations_on_figures,
        install_deleted_qtagg_idle_guard,
    )

    install_deleted_qtagg_idle_guard()
    from matplotlib.animation import FuncAnimation

    fig = Figure()
    canvas = FigureCanvasQTAgg(fig)
    ticks = {"n": 0}

    from matplotlib.artist import Artist

    def _tick(_frame: int) -> list[Artist]:
        ticks["n"] += 1
        return []

    anim = FuncAnimation(
        fig,
        _tick,
        interval=30,
        save_count=50,
        blit=False,
        cache_frame_data=False,
    )
    assert anim is not None, "precondition: animation stays referenced"
    canvas.draw()
    assert ticks["n"] >= 1, "precondition: animation timer is live"

    original_get_objects = gc.get_objects

    def _refuse_heap_scan() -> list[object]:
        raise AssertionError("teardown walked gc.get_objects()")

    gc.get_objects = _refuse_heap_scan  # type: ignore[method-assign,assignment]
    try:
        _stop_animations_on_figures([fig])
        count_after_stop = ticks["n"]
        app.processEvents()
        time.sleep(0.15)
        app.processEvents()
        assert ticks["n"] == count_after_stop
    finally:
        gc.get_objects = original_get_objects  # type: ignore[method-assign,assignment]
        canvas.close()


def test_idle_draw_and_paint_survive_mid_draw_cpp_deletion(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Mid-draw C++ deletion must not raise or print ``FigureCanvasQTAgg`` errors."""
    pytest.importorskip("PyQt6")
    pytest.importorskip("matplotlib")
    import matplotlib
    from PyQt6 import sip
    from PyQt6.QtGui import QPaintEvent
    from PyQt6.QtWidgets import QApplication, QVBoxLayout, QWidget

    app = QApplication.instance() or QApplication([])
    matplotlib.use("QtAgg", force=True)
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.figure import Figure
    from tests.helpers.headless_gui_teardown import _PINNED_CANVAS_IDS

    def _hook(fig: Figure, fn: Any) -> None:
        orig = fig.draw

        def _wrapped(renderer: Any) -> None:
            orig(renderer)
            fn()

        fig.draw = _wrapped  # type: ignore[method-assign]

    def _make_cyclic() -> FigureCanvasQTAgg:
        parent, fig = QWidget(), Figure()
        parent._cycle = parent  # type: ignore[attr-defined]
        fig.add_subplot(111).plot([0, 1], [0, 1])
        canvas = FigureCanvasQTAgg(fig)
        QVBoxLayout(parent).addWidget(canvas)
        _hook(fig, gc.collect)
        canvas.draw_idle()
        return canvas

    canvas = _make_cyclic()
    capsys.readouterr()
    app.processEvents()
    stderr = capsys.readouterr().err
    assert sip.isdeleted(canvas) and id(canvas) in _PINNED_CANVAS_IDS
    assert "FigureCanvasQTAgg has been deleted" not in stderr
    assert "RuntimeError" not in stderr

    fig2 = Figure()
    c2 = FigureCanvasQTAgg(fig2)
    c2.draw()
    c2._draw_pending = True
    _hook(fig2, lambda: sip.delete(c2))
    c2.paintEvent(QPaintEvent(c2.rect()))
    assert sip.isdeleted(c2) and id(c2) in _PINNED_CANVAS_IDS
