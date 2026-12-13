"""Generated MuJoCo boxes are MJCF half-extents, and the golfer stands still (#16538).

The canonical spec and both URDF exports carry URDF-style *full* box extents,
while an MJCF ``box`` geom takes half-extents. ``export_mjcf`` copied the spec
numbers through unchanged, so every box arrived twice as large: a 0.52 m foot,
a 0.20 m-wide foot and a 0.24 m club head. The oversized soles also drove the
zero-control rollout unstable, so the contract pinned here is two-fold:

* geometry - every box geom in both a fresh export and the committed
  ``models/generated/golfer.xml`` equals the canonical full extent / 2, with the
  feet, toes and club head pinned by value;
* dynamics - the assembled model compiles without pre-stressed constraints and
  a one-second zero-control rollout stays finite and bounded.

The stance height moves with the geometry: the checked-in pose was tuned to the
oversized foot box, so the corrected soles only rest on the floor (the contract
of ``test_canonical_pose_floor_contact.py``) once the pelvis drops by the 35 mm
that the halved foot height removed.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

REPO_ROOT = Path(__file__).parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.model_converter.build_models import (  # noqa: E402
    DEFAULT_CANONICAL_YAML,
    DEFAULT_MJCF_OUT,
)
from tools.model_converter.mjcf_exporter import export_mjcf  # noqa: E402
from tools.model_converter.schema_validator import (  # noqa: E402
    validate_canonical_model,
)

#: Full extents declared by the canonical spec for the contact-critical boxes.
#: An MJCF box geom must carry exactly half of each of these.
EXPECTED_FULL_EXTENTS_M: dict[str, tuple[float, float, float]] = {
    "right_foot_geom": (0.26, 0.10, 0.07),
    "left_foot_geom": (0.26, 0.10, 0.07),
    "right_toes_geom": (0.10, 0.08, 0.03),
    "left_toes_geom": (0.10, 0.08, 0.03),
    "club_head_geom": (0.12, 0.08, 0.04),
}

#: Zero-control budgets. A passive human limb under gravity accelerates at
#: order g / limb-length, so a few hundred rad/s^2 already flags a pre-stressed
#: constraint; a golf swing peaks near 25 rad/s, which a standing model must
#: stay far below.
QACC_BUDGET_RAD_S2 = 200.0
QVEL_BUDGET_RAD_S = 25.0
ROLLOUT_SECONDS = 1.0
PELVIS_Z_BAND_M = (0.85, 1.05)
PELVIS_XY_BUDGET_M = 0.10


def _canonical_geoms() -> dict[str, tuple[str, tuple[float, ...]]]:
    """Map ``<segment>_geom`` to its canonical (type, size) from the spec."""
    model = validate_canonical_model(DEFAULT_CANONICAL_YAML)
    return {
        f"{segment.name}_geom": (
            segment.geometry.geom_type,
            tuple(segment.geometry.size),
        )
        for segment in (model.root, *model.segments)
    }


@pytest.fixture(params=["exported", "committed"], ids=["exported", "committed"])
def compiled_model(request) -> tuple:
    """A compiled MuJoCo model from the exporter and from the checked-in file."""
    xml = (
        export_mjcf(validate_canonical_model(DEFAULT_CANONICAL_YAML))
        if request.param == "exported"
        else DEFAULT_MJCF_OUT.read_text(encoding="utf-8")
    )
    model = mujoco.MjModel.from_xml_string(xml)
    return model, mujoco.MjData(model)


def _geom_size(model, name: str) -> tuple[float, ...]:
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert gid >= 0, f"generated model is missing {name}"
    assert model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_BOX, name
    return tuple(float(value) for value in model.geom_size[gid])


def test_every_box_geom_carries_half_the_canonical_extent(compiled_model) -> None:
    """MJCF box size is a half-extent; the canonical spec stores full extents."""
    model, _ = compiled_model
    canonical = _canonical_geoms()
    checked = 0
    for gid in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        entry = canonical.get(name or "")
        if entry is None or entry[0] != "box":
            continue
        _, full_size = entry
        assert tuple(model.geom_size[gid]) == pytest.approx(
            tuple(value / 2.0 for value in full_size)
        ), f"{name} is not the canonical full extent / 2"
        checked += 1
    assert checked == sum(1 for g in canonical.values() if g[0] == "box")
    assert checked >= 5


def test_contact_critical_boxes_are_anatomical_half_extents(compiled_model) -> None:
    """Feet, toes and club head land on their corrected half-extents."""
    model, _ = compiled_model
    for name, full in EXPECTED_FULL_EXTENTS_M.items():
        assert _geom_size(model, name) == pytest.approx(
            tuple(value / 2.0 for value in full)
        ), name


def test_canonical_pose_is_not_pre_stressed(compiled_model) -> None:
    """Zero control at the canonical pose must not start from a constraint slam."""
    model, data = compiled_model
    mujoco.mj_forward(model, data)
    assert float(np.max(np.abs(data.qacc))) < QACC_BUDGET_RAD_S2


def test_zero_control_rollout_stays_finite_and_bounded(compiled_model) -> None:
    """The corrected model holds a stance under gravity with zero control."""
    model, data = compiled_model
    n_steps = int(ROLLOUT_SECONDS / model.opt.timestep)
    peak_qvel = 0.0
    peak_shift = 0.0
    for _ in range(n_steps):
        mujoco.mj_step(model, data)
        assert np.all(np.isfinite(data.qpos)), "qpos became non-finite"
        assert np.all(np.isfinite(data.qvel)), "qvel became non-finite"
        peak_qvel = max(peak_qvel, float(np.max(np.abs(data.qvel))))
        peak_shift = max(peak_shift, float(np.max(np.abs(data.qpos[:2]))))
    assert peak_qvel < QVEL_BUDGET_RAD_S
    assert PELVIS_Z_BAND_M[0] < data.qpos[2] < PELVIS_Z_BAND_M[1]
    assert peak_shift < PELVIS_XY_BUDGET_M
