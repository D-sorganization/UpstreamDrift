"""The render slot must survive a Qt teardown landing in the middle of ``render()``.

#15964 stopped queued callbacks from touching an already-deleted viewport.
The merge-group builds that ejected #16041 (run 46265745529, job
141355324776) show the remaining window: the pre-render guard passed, the
viewport's C++ object was destroyed while the slow render call was running,
and ``self._viewport.size()`` then raised
``RuntimeError: wrapped C/C++ object of type QLabel has been deleted`` inside
the Qt event loop, poisoning whichever test owned the teardown.
"""

from unittest.mock import Mock

import numpy as np
import pytest
from PyQt6 import sip

from src.tools.model_explorer.mujoco_viewer import MuJoCoViewerWidget

pytestmark = [pytest.mark.unit, pytest.mark.ui]


def _bare_viewer(qtbot, monkeypatch) -> MuJoCoViewerWidget:
    monkeypatch.setattr(MuJoCoViewerWidget, "_setup_renderer", lambda self: None)
    viewer = MuJoCoViewerWidget()
    qtbot.addWidget(viewer)
    return viewer


def test_viewport_destroyed_during_render_is_not_touched(qtbot, monkeypatch):
    """A frame callback already in flight must not use the viewport after it dies."""
    viewer = _bare_viewer(qtbot, monkeypatch)
    renderer = Mock()

    def render_then_teardown():
        sip.delete(viewer._viewport)
        return np.zeros((8, 8, 3), dtype=np.uint8)

    renderer.render.side_effect = render_then_teardown
    viewer._renderer = renderer
    viewer._render_timer.stop()
    viewer._update_render()


def test_parent_destroyed_during_render_is_not_touched(monkeypatch, qapp):
    """Qt cascades child destruction, so the whole widget dying mid-render is the same race.

    The viewer is deliberately not registered with ``qtbot``: it is destroyed
    inside the test, and ``addWidget`` would make teardown close a dead object.
    """
    monkeypatch.setattr(MuJoCoViewerWidget, "_setup_renderer", lambda self: None)
    viewer = MuJoCoViewerWidget()
    renderer = Mock()

    def render_then_delete_parent():
        sip.delete(viewer)
        return np.zeros((8, 8, 3), dtype=np.uint8)

    renderer.render.side_effect = render_then_delete_parent
    viewer._renderer = renderer
    viewer._render_timer.stop()
    viewer._update_render()
    renderer.render.assert_called_once()


def test_viewport_destroyed_during_scaling_drops_frame(qtbot, monkeypatch):
    """Teardown after render but before presentation must not reach a dead label."""
    from PyQt6.QtGui import QPixmap

    from src.tools.model_explorer import mujoco_viewer

    viewer = _bare_viewer(qtbot, monkeypatch)
    viewer._render_timer.stop()
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    viewer._renderer = Mock()
    in_target_render = False
    deleted_during_scaling = False

    def render_target_frame():
        nonlocal in_target_render
        in_target_render = True
        return frame

    viewer._renderer.render.side_effect = render_target_frame
    viewport = viewer._viewport
    from_image = QPixmap.fromImage

    class _TeardownPixmapProxy:
        def __init__(self, pixmap: QPixmap) -> None:
            self._pixmap = pixmap

        def scaled(self, *args):
            nonlocal in_target_render, deleted_during_scaling
            scaled = self._pixmap.scaled(*args)
            if in_target_render and not sip.isdeleted(viewport):
                in_target_render = False
                deleted_during_scaling = True
                sip.delete(viewport)
            return scaled

    class _ScopedQPixmap:
        @staticmethod
        def fromImage(q_image):
            pixmap = from_image(q_image)
            if in_target_render:
                return _TeardownPixmapProxy(pixmap)
            return pixmap

    with monkeypatch.context() as scoped:
        scoped.setattr(mujoco_viewer, "QPixmap", _ScopedQPixmap)
        viewer._update_render()

    assert deleted_during_scaling
    assert sip.isdeleted(viewport)
