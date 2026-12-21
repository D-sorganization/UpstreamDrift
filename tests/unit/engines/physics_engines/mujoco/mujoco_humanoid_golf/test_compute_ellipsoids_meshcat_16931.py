"""Regression tests for the Meshcat ellipsoid draw path in compute_ellipsoids (#16931).

Covers the shared ``_draw`` fold introduced when ``sim_widget.py`` had to fit the
1200-line changed-file budget: both overlays must still reach the adapter with
their own name, colour, orientation and radii.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

pytestmark = pytest.mark.unit

_MODEL_XML = (
    '<mujoco><worldbody><body name="upper" pos="0 0 1">'
    '<joint name="j1" type="hinge" axis="0 0 1"/>'
    '<geom name="g1" type="capsule" fromto="0 0 0 0 0 -0.4" size="0.03"/>'
    '<body name="fore" pos="0 0 -0.4">'
    '<joint name="j2" type="hinge" axis="0 1 0"/>'
    '<geom name="g2" type="capsule" fromto="0 0 0 0 0 -0.3" size="0.02"/>'
    "</body></body></worldbody></mujoco>"
)


def _load_sim_widget_class() -> type[Any]:
    """Import MuJoCoSimWidget without instantiating Qt widgets."""
    pytest.importorskip("mujoco")
    pytest.importorskip("cv2")
    try:
        from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.sim_widget import (
            MuJoCoSimWidget,
        )
    except (ImportError, OSError) as exc:  # pragma: no cover - optional GUI dependency
        pytest.skip(f"MuJoCoSimWidget not loadable: {exc}")

    return MuJoCoSimWidget


class _RecordingAdapter:
    """Inert Meshcat stand-in that records the overlay commands it receives."""

    def __init__(self) -> None:
        self.draws: list[dict[str, Any]] = []
        self.cleared = 0

    def draw_ellipsoid(
        self,
        name: str,
        position: Any,
        rotation: Any,
        radii: Any,
        color: int = 0x00FF00,
        opacity: float = 0.3,
    ) -> None:
        self.draws.append(
            {
                "name": name,
                "position": position,
                "rotation": rotation,
                "radii": radii,
                "color": color,
                "opacity": opacity,
            }
        )

    def clear_ellipsoids(self) -> None:
        self.cleared += 1


def _widget(
    mobility: bool, force: bool
) -> tuple[type[Any], SimpleNamespace, _RecordingAdapter]:
    """A Qt-free host calling compute_ellipsoids against a real two-hinge model."""
    import mujoco

    sim_widget_cls = _load_sim_widget_class()
    model = mujoco.MjModel.from_xml_string(_MODEL_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    adapter = _RecordingAdapter()
    widget = SimpleNamespace(
        model=model,
        data=data,
        manipulator=None,
        show_mobility_ellipsoid=mobility,
        show_force_ellipsoid=force,
        meshcat_adapter=adapter,
    )
    return sim_widget_cls, widget, adapter


def test_both_ellipsoids_reach_the_adapter_with_their_own_style() -> None:
    """Mobility and force overlays are both drawn, each with its own name and colour."""
    sim_widget_cls, widget, adapter = _widget(mobility=True, force=True)
    import numpy as np

    sim_widget_cls.compute_ellipsoids(widget)

    assert [draw["name"] for draw in adapter.draws] == ["mobility", "force"]
    assert [draw["color"] for draw in adapter.draws] == [0x00FF00, 0xFF0000]
    assert all(draw["opacity"] == 0.3 for draw in adapter.draws)
    assert adapter.cleared == 0

    model = widget.model
    data = widget.data
    body_id = model.nbody - 1
    for draw in adapter.draws:
        np.testing.assert_allclose(draw["position"], data.xpos[body_id])
        assert np.asarray(draw["rotation"]).shape == (3, 3)

    mobility_radii = np.asarray(adapter.draws[0]["radii"])
    force_radii = np.asarray(adapter.draws[1]["radii"])
    assert mobility_radii.shape == (3,)
    assert np.all(mobility_radii > 0.0)
    assert np.all(force_radii >= 0.01) and np.all(force_radii <= 5.0)
    # The force overlay is the clamped reciprocal shell of the mobility overlay.
    np.testing.assert_allclose(
        force_radii, np.clip(1.0 / mobility_radii, 0.01, 5.0), rtol=1e-9
    )


def test_disabled_overlays_clear_without_drawing() -> None:
    """With both toggles off the overlays are cleared and nothing is drawn."""
    sim_widget_cls, widget, adapter = _widget(mobility=False, force=False)

    sim_widget_cls.compute_ellipsoids(widget)

    assert adapter.draws == []
    assert adapter.cleared == 1


def test_single_toggle_draws_only_that_overlay() -> None:
    """Each toggle independently selects exactly one adapter draw."""
    sim_widget_cls, mobility_widget, mobility_adapter = _widget(
        mobility=True, force=False
    )
    sim_widget_cls.compute_ellipsoids(mobility_widget)
    assert [draw["name"] for draw in mobility_adapter.draws] == ["mobility"]

    _, force_widget, force_adapter = _widget(mobility=False, force=True)
    sim_widget_cls.compute_ellipsoids(force_widget)
    assert [draw["name"] for draw in force_adapter.draws] == ["force"]


def test_missing_adapter_is_tolerated() -> None:
    """No adapter means no overlay work and no exception."""
    sim_widget_cls, widget, _ = _widget(mobility=True, force=True)
    widget.meshcat_adapter = None

    sim_widget_cls.compute_ellipsoids(widget)
