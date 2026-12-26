"""Preview renderers fit the model's offscreen framebuffer (#17383).

``mujoco.Renderer`` raises for a size above the framebuffer before it sets its
GL fields, so the abandoned object's ``__del__`` then reports ``'Renderer'
object has no attribute '_gl_context'``. No GL context is needed here: the fake
renderer below keeps only that size check.
"""

from types import SimpleNamespace

import pytest

mujoco = pytest.importorskip("mujoco")

from src.tools.model_explorer import _mujoco_viewer_backend as backend  # noqa: E402

pytestmark = pytest.mark.unit

_MJCF = """<mujoco><visual><global offwidth="320" offheight="200"/></visual>
<worldbody><geom type="sphere" size="0.1"/></worldbody></mujoco>"""
_URDF = '<robot name="r"><link name="base"/></robot>'


@pytest.fixture
def made(monkeypatch):
    """Sizes of the renderers built, as ``(height, width)``."""
    sizes = []

    def renderer(model, height, width):
        """Refuse a size above the framebuffer, as ``mujoco.Renderer`` does."""
        frame = model.vis.global_
        if width > frame.offwidth or height > frame.offheight:
            raise ValueError("Image size > framebuffer size")
        sizes.append((height, width))
        return SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(backend.mujoco, "Renderer", renderer)
    return sizes


@pytest.mark.parametrize(
    ("asked", "expected"),
    [((1280, 960), (200, 320)), ((160, 120), (120, 160))],
)
def test_mjcf_preview_is_clamped_to_the_framebuffer(made, asked, expected):
    """A viewport larger than the framebuffer still loads, at the largest fit."""
    preview = backend.MuJoCoOffscreenRenderer(*asked)
    assert preview.load_mjcf(_MJCF)
    assert made == [expected]
    preview.release()


def test_urdf_preview_keeps_its_clamp(made, tmp_path):
    """The URDF path shares the rule, at any framebuffer."""
    path = tmp_path / "robot.urdf"
    path.write_text(_URDF, encoding="utf-8")
    preview = backend.MuJoCoOffscreenRenderer(4096, 300)
    assert preview.load_urdf_file(str(path))
    assert made == [(300, preview._model_offwidth)]
    preview.release()
