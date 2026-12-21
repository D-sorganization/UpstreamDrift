"""The wrist gate read on the real hand mesh, not on synthetic rings (#15329)."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, cast

import numpy as np
import pytest

from src.shared.python.grip_spec.types import GripSpec
from src.shared.python.model_appearance.hand_backends.cuff_sections import (
    CuffSectionSettings,
    measure_cuff_sections,
    sweep_wrist_extension,
)
from src.shared.python.model_appearance.hand_backends.qa import load_hand_visual_quality
from src.shared.python.model_appearance.hand_backends.skinned_human import (
    _blend_wrist,
    _sized_assets,
    default_settings,
)
from src.shared.python.model_appearance.hand_backends.skinning import (
    SkinnedHandAsset,
    rotation_about_axis,
)
from src.shared.python.model_appearance.hand_backends.wrist_blend_gate import (
    WristBlendGateConfig,
    verify_cuff_surface_step,
)

pytestmark = pytest.mark.unit

_Q = cast(dict[str, Any], load_hand_visual_quality())
_GATE = WristBlendGateConfig.from_mapping(_Q["blended_wrist_gate_15329"])
_CUTS = CuffSectionSettings.from_mapping(_Q["cuff_sections_15329"])
_RIGID_M = 0.001  # the skin changes over from forearm to hand in 2 mm: a cuff
_SMOOTH_M = 0.050


@lru_cache(maxsize=4)
def _skin(blend_half_width_m: float) -> SkinnedHandAsset:
    size = GripSpec.legacy().hand_size
    _, skin = _sized_assets(size.length_m, size.breadth_m, default_settings())
    return _blend_wrist(skin, blend_half_width_m)


def test_the_unbent_hand_meets_the_gate() -> None:
    (metric,) = sweep_wrist_extension(_skin(_SMOOTH_M), _CUTS, (0.0,))
    verify_cuff_surface_step(metric, _GATE)
    assert metric.min_edge_stretch == pytest.approx(1.0, abs=1e-9)
    assert metric.max_edge_stretch == pytest.approx(1.0, abs=1e-9)


def test_a_rigid_cuff_fails_at_every_bend() -> None:
    bends = _GATE.wrist_bend_sweep_deg
    metrics = sweep_wrist_extension(_skin(_RIGID_M), _CUTS, bends)
    assert [m.wrist_bend_deg for m in metrics] == list(bends)
    for metric in metrics:
        with pytest.raises(ValueError, match="edge stretch"):
            verify_cuff_surface_step(metric, _GATE)


def test_a_wide_blend_shows_no_cuff_step_at_any_bend() -> None:
    bends = _GATE.wrist_bend_sweep_deg
    for metric in sweep_wrist_extension(_skin(_SMOOTH_M), _CUTS, bends):
        verify_cuff_surface_step(metric, _GATE)


def test_the_measure_does_not_depend_on_where_the_hand_is() -> None:
    skin = _skin(_SMOOTH_M)
    turn = rotation_about_axis(np.array([1.0, 2.0, 3.0]), math.radians(50.0))
    moved = skin.rest_vertices @ turn.T + np.array([0.1, -0.2, 0.3])
    here = measure_cuff_sections(skin, skin.rest_vertices, _CUTS, wrist_bend_deg=0.0)
    there = measure_cuff_sections(skin, moved, _CUTS, wrist_bend_deg=0.0)
    assert there.max_radial_step_m == pytest.approx(here.max_radial_step_m)
    assert there.max_dihedral_step_deg == pytest.approx(here.max_dihedral_step_deg)


@pytest.mark.parametrize(
    ("stations", "points"),
    [
        ((-0.005,), 32),
        ((0.005, -0.005), 32),
        ((0.001, 0.005), 32),
        ((-0.005, math.nan), 32),
        ((-0.005, 0.005), 3),
    ],
)
def test_bad_sections_are_refused(stations: tuple[float, ...], points: int) -> None:
    with pytest.raises(ValueError):
        CuffSectionSettings(stations, points)


def test_a_section_off_the_skin_and_a_foreign_pose_are_refused() -> None:
    skin = _skin(_SMOOTH_M)
    rest = skin.rest_vertices
    beyond = CuffSectionSettings((-1.0, 0.005), 32)
    with pytest.raises(ValueError, match="no section"):
        measure_cuff_sections(skin, rest, beyond, wrist_bend_deg=0.0)
    with pytest.raises(ValueError, match="pose of the asset"):
        measure_cuff_sections(skin, rest[:-1], _CUTS, wrist_bend_deg=0.0)
