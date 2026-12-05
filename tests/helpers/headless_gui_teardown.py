"""Headless-safe Qt/matplotlib teardown for the unit-test gate (#14310, #16271).

Pytest-xdist reuses worker processes across GUI and non-GUI tests. A widget
destroyed while a matplotlib ``draw_idle`` callback is still queued, or a
``mujoco.Renderer`` collected without an explicit ``close()``, can raise during
a later test's event processing and destabilize the merge queue.

After the #16263 shard rebalance, shard 3/3 runs those Qt canvases in the same
worker as ``tests/unit/api/test_launcher_logo_path_traversal_12964.py``. The
idle callback then touches a deleted ``FigureCanvasQTAgg`` (``RuntimeError``)
and cyclic GC of the surviving wrapper SIGSEGV's during ``logo_env``.
"""

from __future__ import annotations

import gc
import importlib
import importlib.abc
import importlib.machinery
import logging
import sys
import weakref
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "close_matplotlib_qt_canvases",
    "headless_test_teardown",
    "install_deleted_qtagg_idle_guard",
    "settle_qt_event_loop",
    "stop_matplotlib_animations",
]

_QT_BACKEND_MODULE = "matplotlib.backends.backend_qt"
_GUARD_ATTR = "_ud_deleted_qtagg_guard"
_QT_CANVASES: weakref.WeakSet[Any] = weakref.WeakSet()
_DELETED_CANVAS_PINS: list[Any] = []
_PINNED_CANVAS_IDS: set[int] = set()
_FINDER_INSTALLED = False
_EXISTING_CANVASES_SCANNED = False


def settle_qt_event_loop(*, passes: int = 5) -> None:
    """Pump the Qt event loop while a ``QApplication`` exists."""
    if "PyQt6.QtWidgets" not in sys.modules:
        return
    try:
        from PyQt6.QtWidgets import QApplication
    except (ImportError, OSError):
        return
    instance = QApplication.instance()
    if instance is None:
        return
    for _ in range(max(1, passes)):
        instance.processEvents()


def _defuse_qtagg_canvas(canvas: Any) -> None:
    """Clear matplotlib idle-draw state on a QtAgg canvas without touching C++."""
    for attr in ("_draw_pending", "_is_drawing"):
        with _suppress_all():
            setattr(canvas, attr, False)


def _cpp_deleted(canvas: Any) -> bool:
    """Return whether Qt has already destroyed ``canvas``'s C++ object."""
    qt_compat = sys.modules.get("matplotlib.backends.qt_compat")
    is_deleted = getattr(qt_compat, "_isdeleted", None) if qt_compat else None
    if not callable(is_deleted):
        return False
    try:
        return bool(is_deleted(canvas))
    except (RuntimeError, TypeError, ReferenceError):
        return True


def _retire_deleted_canvas(canvas: Any) -> None:
    """Defuse a deleted canvas and keep its Python wrapper out of cyclic GC.

    The wrapper and its figure form a cycle. Collecting that cycle runs the
    sip destructor of an already-deleted ``QWidget``, which SIGSEGV'd xdist
    workers on Linux (#16271). Pinning the wrapper leaks one canvas per
    destroyed widget for the rest of the worker, which is the safe bound.
    """
    _defuse_qtagg_canvas(canvas)
    identity = id(canvas)
    if identity in _PINNED_CANVAS_IDS:
        return
    _PINNED_CANVAS_IDS.add(identity)
    _DELETED_CANVAS_PINS.append(canvas)


def _prepare_tracked_canvases_for_teardown() -> None:
    """Defuse queued idle draws before ``processEvents`` can deliver them."""
    for canvas in tuple(_QT_CANVASES):
        _defuse_qtagg_canvas(canvas)
        if _cpp_deleted(canvas):
            _retire_deleted_canvas(canvas)


class _BackendQtLoader(importlib.abc.Loader):
    """Run the real backend loader, then install the deleted-canvas guard."""

    def __init__(self, inner: importlib.abc.Loader) -> None:
        self._inner = inner

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> Any:
        create = getattr(self._inner, "create_module", None)
        if not callable(create):
            return None
        return create(spec)

    def exec_module(self, module: Any) -> None:
        global _EXISTING_CANVASES_SCANNED
        self._inner.exec_module(module)
        _patch_figure_canvas_qt(module)
        # Nothing can have constructed a canvas before this import returned.
        _EXISTING_CANVASES_SCANNED = True


class _BackendQtGuardFinder:
    """Patch ``FigureCanvasQT`` when matplotlib first imports the Qt backend."""

    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: Any = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname != _QT_BACKEND_MODULE:
            return None
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass
        try:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        finally:
            if self not in sys.meta_path:
                sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _BackendQtLoader(spec.loader)
        return spec


def _patch_figure_canvas_qt(module: Any) -> None:
    """Wrap idle-draw and construction on ``FigureCanvasQT`` exactly once."""
    cls = module.FigureCanvasQT
    if getattr(cls, _GUARD_ATTR, False):
        return
    original_init = cls.__init__
    original_draw_idle = cls._draw_idle

    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        _QT_CANVASES.add(self)

    def _draw_idle(self: Any) -> None:
        # The queued timer can fire after Qt has deleted the C++ widget.
        # ``height()`` / ``draw()`` then raise, and a later cyclic GC of this
        # wrapper is what killed the shard 3 worker inside ``logo_env``.
        if _cpp_deleted(self):
            _retire_deleted_canvas(self)
            return
        original_draw_idle(self)

    cls.__init__ = __init__
    cls._draw_idle = _draw_idle
    setattr(cls, _GUARD_ATTR, True)


def install_deleted_qtagg_idle_guard() -> None:
    """Install the deleted-canvas idle-draw guard without importing Qt.

    Postcondition: a later import of ``matplotlib.backends.backend_qt`` uses a
    ``FigureCanvasQT._draw_idle`` that returns before touching a deleted C++
    object and pins that wrapper. Idempotent. If the backend is already
    imported, the live class is patched immediately.
    """
    global _EXISTING_CANVASES_SCANNED, _FINDER_INSTALLED
    module = sys.modules.get(_QT_BACKEND_MODULE)
    if not _FINDER_INSTALLED:
        sys.meta_path.insert(0, _BackendQtGuardFinder())
        _FINDER_INSTALLED = True
    if module is None:
        return
    # Already imported: ``__init__`` wrapping cannot see existing instances.
    _patch_figure_canvas_qt(module)
    if _EXISTING_CANVASES_SCANNED:
        return
    _EXISTING_CANVASES_SCANNED = True
    for obj in gc.get_objects():
        try:
            if isinstance(obj, module.FigureCanvasQT):
                _QT_CANVASES.add(obj)
        except (ReferenceError, TypeError):
            continue


def _halt_animation(anim: Any) -> None:
    """Stop one animation's timer and disconnect its canvas callbacks."""
    event_source = getattr(anim, "event_source", None)
    step = getattr(anim, "_step", None)
    if event_source is not None and callable(step):
        with _suppress_all():
            event_source.remove_callback(step)
            event_source.stop()
    for method_name in ("pause", "_stop"):
        method = getattr(anim, method_name, None)
        if callable(method):
            with _suppress_all():
                method()


def _stop_animations_on_figures(figures: list[Any]) -> None:
    """Stop :class:`~matplotlib.animation.Animation` objects tied to ``figures``.

    Embedded :class:`~src.shared.python.plotting.mpl_canvas.MplCanvas` figures are
    not in ``Gcf``, so this uses a narrow ``gc.get_objects()`` scan only when at
    least one live embedded canvas exists — not on every unit test.
    """
    if not figures or "matplotlib.animation" not in sys.modules:
        return
    try:
        from matplotlib.animation import Animation
    except ImportError:
        return
    fig_ids = {id(fig) for fig in figures}

    for obj in gc.get_objects():
        if isinstance(obj, Animation) and id(getattr(obj, "_fig", None)) in fig_ids:
            _halt_animation(obj)


def _close_embedded_mpl_canvases() -> None:
    """Close embedded :class:`~src.shared.python.plotting.mpl_canvas.MplCanvas` widgets.

    These figures are absent from matplotlib's ``Gcf`` registry, but the
    ``WeakSet`` registry tracks them without a per-test ``gc.get_objects()``.
    """
    if "src.shared.python.plotting.mpl_canvas" not in sys.modules:
        return
    try:
        from src.shared.python.plotting.mpl_canvas import iter_live_mpl_canvases
    except (ImportError, OSError):
        return
    live = tuple(iter_live_mpl_canvases())
    if not live:
        return
    for canvas in live:
        _defuse_qtagg_canvas(canvas)
        if _cpp_deleted(canvas):
            _retire_deleted_canvas(canvas)
    figures = [c.fig for c in live if getattr(c, "fig", None) is not None]
    _stop_animations_on_figures(figures)
    settle_qt_event_loop(passes=2)
    for canvas in live:
        close_canvas = getattr(canvas, "close_canvas", None)
        if not callable(close_canvas):
            continue
        try:
            close_canvas()
        except Exception:  # noqa: BLE001 - best-effort teardown
            logger.debug("embedded close_canvas failed", exc_info=True)


def close_matplotlib_qt_canvases() -> None:
    """Defuse idle draws and close every managed matplotlib figure."""
    mpl = sys.modules.get("matplotlib")
    if mpl is None:
        return
    try:
        from matplotlib._pylab_helpers import Gcf
        import matplotlib.pyplot as plt
    except (ImportError, AttributeError):
        return

    for manager in list(Gcf.get_all_fig_managers()):
        canvas = getattr(manager, "canvas", None)
        if canvas is None:
            continue
        close_canvas = getattr(canvas, "close_canvas", None)
        if callable(close_canvas):
            try:
                close_canvas()
            except Exception:  # noqa: BLE001 - best-effort teardown
                logger.debug("close_canvas failed", exc_info=True)
            continue
        _defuse_qtagg_canvas(canvas)

    _close_embedded_mpl_canvases()

    try:
        plt.close("all")
    except Exception:  # noqa: BLE001
        logger.debug("plt.close failed", exc_info=True)


def stop_matplotlib_animations() -> None:
    """Stop timers on figures still registered with pyplot."""
    if "matplotlib.pyplot" not in sys.modules:
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    for num in list(plt.get_fignums()):
        with _suppress_all():
            plt.close(num)


def headless_test_teardown() -> None:
    """Run after each test on xdist workers to drain GUI/GL side effects.

    Deleted Qt canvases are defused and pinned before any ``processEvents``
    call, so a queued ``_draw_idle`` cannot touch freed C++ and cyclic GC
    cannot finalize the wrapper during a later test (#16271).
    """
    install_deleted_qtagg_idle_guard()
    _prepare_tracked_canvases_for_teardown()
    if "matplotlib" not in sys.modules and "PyQt6.QtWidgets" not in sys.modules:
        return
    stop_matplotlib_animations()
    close_matplotlib_qt_canvases()
    settle_qt_event_loop()


class _suppress_all:
    """Context manager that swallows all exceptions."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, *_exc: object) -> bool:
        return True
