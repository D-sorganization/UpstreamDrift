"""Appearance-only equivalence gate on the compiled MuJoCo model (#15259 Phase 2)."""

from __future__ import annotations

import dataclasses
import json

import pytest

mujoco = pytest.importorskip("mujoco")

from src.engines.physics_engines.mujoco.python.physics_equivalence import (  # noqa: E402
    DEFAULT_FINGERPRINT_SETTINGS,
    AppearanceEquivalenceError,
    PhysicsFingerprintSettings,
    compare_physics,
    physics_fingerprint,
    require_appearance_only_equivalence,
)

pytestmark = pytest.mark.unit

_BASE = """
<mujoco>
  <worldbody>
    <body name="upper" pos="0 0 1">
      <joint name="shoulder" type="hinge" range="-1 1"/>
      <geom name="arm" type="capsule" size="0.05 0.2" mass="2"/>
      {extra}
      <body name="lower" pos="0 0 -0.4">
        <joint name="elbow" type="hinge" range="{elbow_range}"/>
        <geom name="forearm" type="capsule" size="0.04 0.2" mass="1"/>
      </body>
    </body>
    <geom name="floor" type="plane" size="1 1 0.1"/>
  </worldbody>
</mujoco>
"""


def _model(extra: str = "", elbow_range: str = "0 2.5") -> object:
    xml = _BASE.format(extra=extra, elbow_range=elbow_range)
    return mujoco.MjModel.from_xml_string(xml)


_VISUAL_GEOM = (
    '<geom name="sleeve" type="ellipsoid" size="0.07 0.07 0.25"'
    ' contype="0" conaffinity="0" mass="0" group="1"/>'
)
_COLLISION_GEOM = '<geom name="pad" type="sphere" size="0.06" mass="0"/>'


def test_visual_only_geom_keeps_fingerprint() -> None:
    base, dressed = _model(), _model(_VISUAL_GEOM)
    assert dressed.ngeom == base.ngeom + 1
    assert compare_physics(base, dressed) == ()
    assert physics_fingerprint(base).digest == physics_fingerprint(dressed).digest
    require_appearance_only_equivalence(base, dressed)


def test_joint_range_change_is_reported_by_field() -> None:
    changed = _model(elbow_range="0 2.0")
    assert compare_physics(_model(), changed) == ("jnt_range",)


def test_new_collision_geometry_changes_contact_pairs() -> None:
    diff = compare_physics(_model(), _model(_COLLISION_GEOM))
    assert "contact_pairs" in diff


def test_mass_change_raises_naming_every_field() -> None:
    heavy = _model('<geom name="weight" type="sphere" size="0.01" mass="3"'
                   ' contype="0" conaffinity="0"/>')  # fmt: skip
    with pytest.raises(AppearanceEquivalenceError) as excinfo:
        require_appearance_only_equivalence(_model(), heavy)
    assert "body_mass" in excinfo.value.fields
    assert "body_mass" in str(excinfo.value)


def test_fingerprint_components_cover_the_panel_gate_fields() -> None:
    components = physics_fingerprint(_model()).components
    for name in ("qpos0", "body_mass", "body_inertia", "jnt_range", "contact_pairs"):
        assert name in components
    assert len(physics_fingerprint(_model()).digest) == 64


def test_settings_are_validated() -> None:
    with pytest.raises(ValueError, match="decimals"):
        PhysicsFingerprintSettings(decimals=-1)
    with pytest.raises(ValueError, match="model_fields"):
        PhysicsFingerprintSettings(model_fields=())
    with pytest.raises(TypeError, match="MjModel"):
        physics_fingerprint(object())
    coarse = dataclasses.replace(DEFAULT_FINGERPRINT_SETTINGS, decimals=0)
    assert compare_physics(_model(), _model(elbow_range="0 2.4"), coarse) == ()


@pytest.mark.timeout(300)
def test_skinned_body_backend_is_appearance_only_on_the_golfer() -> None:
    from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
        export_full_body_mjcf,
    )
    from src.shared.python.model_appearance.schema import AppearanceDocument
    from src.shared.python.motion_matching.execution.golfer_reference_specs import (
        reference_spec,
    )

    models = []
    for backend in ("loft", "skinned_cc0"):
        spec = reference_spec("driver")
        spec.setdefault("subject", {})["body_visual_backend"] = backend
        xml = export_full_body_mjcf(
            json.dumps(spec).encode(), appearance=AppearanceDocument()
        )[0]
        models.append(mujoco.MjModel.from_xml_string(xml))
    loft, skinned = models
    # The legacy loft body and the skinned CC0 body differ in every visual array.
    assert loft.nskin == 0 < skinned.nskin
    assert loft.ngeom != skinned.ngeom
    require_appearance_only_equivalence(loft, skinned)
