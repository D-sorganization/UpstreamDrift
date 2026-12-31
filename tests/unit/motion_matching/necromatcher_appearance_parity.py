"""Appearance parity: a Necromatcher record restyles a golfer, motion held fixed.

``restyled`` applies the looks of an appearance record to a golfer's preset
document. ``club_id`` is equipment rather than looks and is never applied: every
comparison is compiled from one committed body spec and club.
"""

from __future__ import annotations

import copy
import functools
from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

from src.shared.python.model_appearance import library, player_models, schema
from src.shared.python.motion_matching import legend_swing_replay

# Model arrays that decide how a pose or a motion comes out.
_KINEMATIC_FIELDS = (
    "qpos0",
    "body_parentid",
    "body_pos",
    "body_quat",
    "body_ipos",
    "body_iquat",
    "body_mass",
    "body_inertia",
    "jnt_type",
    "jnt_bodyid",
    "jnt_qposadr",
    "jnt_pos",
    "jnt_axis",
    "jnt_range",
    "dof_armature",
    "dof_damping",
)
_FRAMES = 9


def restyled(golfer: str, record: Mapping[str, Any]) -> schema.AppearanceDocument:
    """The golfer's preset appearance wearing the looks named by ``record``.

    ``body_attire`` and ``club_finish`` apply once the library defines them.
    """
    data = schema.document_to_dict(player_models.player_appearance(golfer))
    for key in ("cap_style", "cap_material", "hair_style"):
        data["head"][key] = record[key]
    data["glove"] = record["glove"]
    for name, key in (
        ("polo_white", "shirt_rgb"),
        ("trousers_charcoal", "trousers_rgb"),
    ):
        data["materials"][name] = {
            **data["materials"].get(name, {}),
            "base_color": [*record[key], 1.0],
        }
    if record["body_attire"] in library.CLOTHING:
        data["clothing"] = record["body_attire"]
    if record["club_finish"] in library.CLUB_FINISHES:
        data["club_finish"] = record["club_finish"]
    foot = library.CLOTHING[data["clothing"]]["foot"]
    if record["shoe_material"] != foot:
        shoe = library.library_materials()[record["shoe_material"]]
        data["materials"][foot] = schema.material_to_dict(shoe)
    return schema.document_from_dict(data)


def compile_body(appearance: schema.AppearanceDocument | None = None) -> Any:
    """The shared fixture body; ``appearance=None`` is the plain physics export."""
    mujoco = pytest.importorskip("mujoco")
    from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
        export_full_body_mjcf,
    )

    raw = (legend_swing_replay.REPO / legend_swing_replay.SOURCE_SPEC).read_bytes()
    xml, _ = export_full_body_mjcf(raw, appearance=appearance)
    return mujoco.MjModel.from_xml_string(xml)


@functools.lru_cache(maxsize=1)
def _baselines() -> tuple[Any, Any]:
    """The unstyled and default-styled builds of the body, compiled once."""
    return compile_body(), compile_body(schema.AppearanceDocument())


def fixed_motion(model: Any) -> np.ndarray:
    """A synthetic joint-space motion, the same for any model of equal ``nq``."""
    phase = np.linspace(0.0, 1.0, _FRAMES)[:, None]
    joints = np.arange(model.nq)[None, :]
    return model.qpos0 + 0.3 * np.sin(np.pi * phase + joints) * phase


def _poses(model: Any, motion: np.ndarray) -> dict[str, np.ndarray]:
    mujoco = pytest.importorskip("mujoco")
    data = mujoco.MjData(model)
    names = ("xpos", "xquat", "xipos", "site_xpos", "subtree_com")
    frames: dict[str, list[np.ndarray]] = {name: [] for name in names}
    for qpos in motion:
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        for name in names:
            frames[name].append(getattr(data, name).copy())
    return {name: np.stack(values) for name, values in frames.items()}


def _colliders(model: Any) -> np.ndarray:
    solid = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    return np.column_stack(
        [
            model.geom_bodyid[solid],
            model.geom_type[solid],
            model.geom_size[solid],
            model.geom_pos[solid],
            model.geom_quat[solid],
        ]
    )


def kinematic_differences(first: Any, second: Any) -> list[str]:
    """Names of everything motion-relevant that differs under one fixed motion."""
    if first.nq != second.nq:
        return ["nq"]
    found = [
        name
        for name in _KINEMATIC_FIELDS
        if not np.array_equal(getattr(first, name), getattr(second, name))
    ]
    if not np.array_equal(_colliders(first), _colliders(second)):
        found.append("colliders")
    motion = fixed_motion(first)
    before, after = _poses(first, motion), _poses(second, motion)
    return found + [k for k in before if not np.array_equal(before[k], after[k])]


def drawn_colors(model: Any) -> np.ndarray:
    """Every geom's effective colour (material colour where it has one), sorted."""
    colors = model.geom_rgba.copy()
    styled = model.geom_matid >= 0
    colors[styled] = model.mat_rgba[model.geom_matid[styled]]
    return colors[np.lexsort(colors.T)]


def assert_changes_looks_only(golfer: str, record: Mapping[str, Any]) -> None:
    """The record restyles the golfer and leaves the fixed motion untouched."""
    plain, default = _baselines()
    new = compile_body(restyled(golfer, record))
    assert kinematic_differences(plain, new) == []
    assert kinematic_differences(default, new) == []
    assert not np.array_equal(drawn_colors(default), drawn_colors(new))


def assert_detects_a_moved_body() -> None:
    """Negative control: a 1 mm body offset must be reported."""
    model = _baselines()[0]
    moved = copy.deepcopy(model)
    moved.body_pos[-1, 0] += 0.001
    assert {"body_pos", "xpos"} <= set(kinematic_differences(model, moved))
