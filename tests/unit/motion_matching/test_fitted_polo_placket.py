"""Shirt clearance for the skinned polo on the fitted driver swing (#17211)."""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.engines.physics_engines.mujoco.python import full_body_mjcf
from src.shared.python.model_appearance import body_skin_mesh, document_from_dict
from tests.unit.motion_matching.test_mujoco_body_attire_17211 import _apart, _surface

mujoco = pytest.importorskip("mujoco")
pytestmark = pytest.mark.unit
DRIVER = (
    Path(__file__).resolve().parents[3]
    / "docs/development/full_body_models/evidence/ground_support/anthro_driver_seeds"
)


FRAMES = {"address": 0, "top": 360, "impact": 441, "finish": 605}


@functools.cache
def fitted_model() -> tuple[Any, tuple[str, ...]]:
    """The dressed golfer of the fitted driver swing and its coordinate names."""
    spec = json.loads((DRIVER / "full_body_spec_hipcal_scaled.json").read_text())
    spec["subject"]["body_visual_backend"] = "skinned_cc0"
    xml, meta = full_body_mjcf.export_full_body_mjcf(
        json.dumps(spec).encode(),
        appearance=document_from_dict({"schema_version": "appearance-v1"}),
    )
    return mujoco.MjModel.from_xml_string(xml), tuple(meta["coordinate_order"])


@functools.cache
def fitted_surfaces(row: int) -> dict[str, tuple[Any, Any]]:
    """The drawn skins at frame ``row`` of the fitted driver swing."""
    model, names = fitted_model()
    with np.load(DRIVER / "dynamics_record.npz") as record:
        return _surface(model, dict(zip(names, record["q"][row], strict=True)))


def test_placket_clears_the_moving_shirt_front() -> None:
    """Measure the chest panel separately from the arms crossing it."""
    model, _ = fitted_model()
    shirt = model.skin("body_skin_shirt")
    start = int(shirt.vertadr[0])
    rest = model.skin_vert.reshape(-1, 3)[start : start + int(shirt.vertnum[0])]
    # A 34 cm central panel in bind coordinates excludes crossing sleeves.
    panel = 0.17 - np.abs(rest[:, 1])
    for label, row in FRAMES.items():
        drawn = fitted_surfaces(row)
        chest = body_skin_mesh.clip_mesh(*drawn["body_skin_shirt"], panel)
        strip = drawn["body_skin_placket"]
        gap = _apart(strip[0], chest)
        assert gap.min() >= 0.0 and gap.max() < 0.007, (label, gap.min(), gap.max())
        assert _apart(drawn["body_skin_buttons"][0], strip).min() >= 0.0, label
