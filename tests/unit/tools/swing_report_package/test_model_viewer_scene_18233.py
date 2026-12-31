"""Scene contract of the 3D model viewer, with an invented golfer only (#18233)."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.tools.swing_report_package.model_viewer.scene import (
    LAYERS,
    load_scene,
    segment_shapes,
    validate_scene,
)
from src.tools.swing_report_package.model_viewer.synthetic import synthetic_scene

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def test_a_scene_survives_the_file(tmp_path: Path) -> None:
    scene = synthetic_scene(15)
    arrays: dict[str, Any] = dict(scene)
    np.savez_compressed(tmp_path / "scene.npz", **arrays)
    loaded = load_scene(tmp_path / "scene.npz")
    assert set(loaded) == set(scene)
    for name, array in scene.items():
        np.testing.assert_array_equal(loaded[name], array)


def test_every_layer_may_be_left_out_whole() -> None:
    scene = synthetic_scene(5)
    for names in LAYERS.values():
        rest = {k: v for k, v in scene.items() if k not in names}
        assert set(validate_scene(rest)) == set(rest)


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("t", np.zeros(5), "t must increase"),
        ("t", np.arange(4.0), "body_pos_m has shape"),
        ("body_quat_wxyz", np.ones((5, 12, 4)), "must be unit"),
        ("target_direction", [0.0, 0.0, 1.0], "horizontal"),
        ("handedness", np.array("both"), "handedness"),
        ("event_time_s", [0.0, 0.8, 1.05, 9.0], "within t"),
        ("skeleton_links", [[0, 99]], "out of range"),
        ("skeleton_links", [[0.0, 1.0]], "whole numbers"),
        ("body_pos_m", np.full((5, 12, 3), np.nan), "non-finite"),
        ("load_value", np.full((5, 9, 3), np.inf), "non-finite"),
        ("load_kind", np.array(["push"] * 9), "force or moment"),
        ("segment_mass_kg", np.zeros(12), ""),
        ("extra", [1.0], "unknown scene fields: extra"),
    ],
)
def test_a_broken_field_is_refused(name: str, value: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        validate_scene(synthetic_scene(5) | {name: np.asarray(value)})


def test_half_a_layer_is_refused() -> None:
    scene = synthetic_scene(5)
    del scene["load_value"]
    with pytest.raises(ValueError, match="loads layer lacks load_value"):
        validate_scene(scene)


def test_a_gap_in_a_load_is_kept() -> None:
    scene = synthetic_scene(5)
    scene["load_value"][2, 0] = np.nan
    assert np.isnan(validate_scene(scene)["load_value"][2, 0]).all()


def test_skin_weights_must_sum_to_one() -> None:
    scene = synthetic_scene(5)
    with pytest.raises(ValueError, match="sum to one"):
        validate_scene(scene | {"skin_weight": scene["skin_weight"] / 2})


def test_ellipsoids_carry_the_inertia_of_their_segment() -> None:
    scene = synthetic_scene(5)
    semi_axes, axes = segment_shapes(scene)
    for mass, tensor, size, turned in zip(
        scene["segment_mass_kg"],
        scene["segment_inertia_kg_m2"],
        semi_axes,
        axes,
        strict=True,
    ):
        principal = mass / 5 * (np.sum(size**2) - size**2)
        np.testing.assert_allclose(turned @ np.diag(principal) @ turned.T, tensor)


def test_drift_and_control_add_to_the_total() -> None:
    scene = synthetic_scene(15)
    parts = {
        c: scene["load_value"][:, scene["load_case"] == c]
        for c in ("Total", "ZTCF", "ZVCF")
    }
    np.testing.assert_allclose(parts["Total"], parts["ZTCF"] + parts["ZVCF"])


def test_a_file_that_is_no_scene_is_refused(tmp_path: Path) -> None:
    (tmp_path / "bad.npz").write_text("no")
    for name in ("bad.npz", "absent.npz"):
        with pytest.raises(ValueError):
            load_scene(tmp_path / name)
