"""Tests for the visual-only geom separation lint (UpstreamDrift #16692)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from scripts.ci import check_visual_geom_separation as gate

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
CANONICAL_DRIVER = REPO_ROOT / "assets" / "club_heads" / "driver-head-460cc.xml"


def _write_model(tmp_path: Path, worldbody: str, *, defaults: str = "") -> Path:
    path = tmp_path / "fixture.xml"
    path.write_text(
        f"""<mujoco model="fixture">
  <compiler angle="radian" />
  {defaults}
  <worldbody>
    {worldbody}
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )
    return path


def _rules(violations: list[gate.Violation]) -> set[str]:
    return {violation.rule for violation in violations}


def _hinge_arm(visual_attrs: str, *, inertial: str = "") -> str:
    return f"""<body name="arm" pos="0 0 0.5">
      <joint name="hinge" type="hinge" axis="0 1 0" />
      {inertial}
      <geom name="solid" type="capsule" fromto="0 0 0 0 0 0.4" size="0.02" mass="1" />
      <geom name="visual" type="capsule" fromto="0 0 0 0 0 0.4" size="0.021" {visual_attrs} />
    </body>"""


def _mass_properties(
    path: Path,
) -> tuple[tuple[float, ...], tuple[tuple[float, ...], ...]]:
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(path))
    return tuple(model.body_mass), tuple(map(tuple, model.body_inertia))


def _rollout_hash(path: Path, duration: float = 2.0, seed: int = 0) -> str:
    import mujoco
    import numpy

    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    steps = max(1, round(duration / model.opt.timestep))
    forces = numpy.random.default_rng(seed).uniform(-1.0, 1.0, (steps, model.nv))
    digest = hashlib.sha256()
    for force in forces:
        data.qfrc_applied[:] = force
        mujoco.mj_step(model, data)
        digest.update(data.qpos.tobytes())
        digest.update(data.qvel.tobytes())
    return digest.hexdigest()


def test_zero_mass_visual_geom_passes(tmp_path: Path) -> None:
    path = _write_model(
        tmp_path,
        _hinge_arm('group="2" contype="0" conaffinity="0" mass="0"'),
    )

    assert gate.check_document(path) == []


def test_visual_geom_leaking_mass_is_flagged(tmp_path: Path) -> None:
    path = _write_model(
        tmp_path,
        _hinge_arm('group="2" contype="0" conaffinity="0"'),
    )

    violations = gate.check_document(path)

    assert _rules(violations) == {"mass"}
    assert violations[0].geom == "visual"
    assert gate.main([str(path)]) == 1


def test_visual_geom_with_collision_bits_is_flagged(tmp_path: Path) -> None:
    path = _write_model(tmp_path, _hinge_arm('group="2" mass="0"'))

    violations = gate.check_document(path)

    assert _rules(violations) == {"collision"}


def test_explicit_inertial_overrides_visual_mass(tmp_path: Path) -> None:
    path = _write_model(
        tmp_path,
        _hinge_arm(
            'group="2" contype="0" conaffinity="0"',
            inertial='<inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1" />',
        ),
    )

    assert gate.check_document(path) == []


def test_nested_default_class_inheritance_is_resolved(tmp_path: Path) -> None:
    defaults = """<default>
      <geom contype="0" conaffinity="0" group="2" />
      <default class="visual">
        <geom mass="0" />
      </default>
    </default>"""
    path = _write_model(
        tmp_path,
        '<body name="arm"><freejoint /><geom name="visual" type="sphere" size="0.05" class="visual" /></body>',
        defaults=defaults,
    )

    assert gate.check_document(path) == []


def test_body_childclass_is_resolved(tmp_path: Path) -> None:
    defaults = '<default class="visual"><geom group="2" contype="0" conaffinity="0" mass="0" /></default>'
    path = _write_model(
        tmp_path,
        '<body name="arm" childclass="visual"><freejoint /><geom name="visual" type="sphere" size="0.05" /></body>',
        defaults=defaults,
    )

    assert gate.check_document(path) == []


def test_all_registered_assets_are_clean() -> None:
    assert gate.main([]) == 0


@pytest.mark.requires_mujoco
def test_canonical_driver_head_mass_properties_are_invariant(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")

    variant = gate.write_variant(CANONICAL_DRIVER, tmp_path / "variant.xml")

    assert _mass_properties(CANONICAL_DRIVER) == _mass_properties(variant)


@pytest.mark.requires_mujoco
def test_rollout_hash_is_invariant_for_zero_mass_visual_geom(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    path = _write_model(
        tmp_path,
        _hinge_arm('group="2" contype="0" conaffinity="0" mass="0"'),
    )
    variant = gate.write_variant(path, tmp_path / "variant.xml")

    assert _rollout_hash(path) == _rollout_hash(variant)


@pytest.mark.requires_mujoco
def test_rollout_hash_detects_massive_visual_geom(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    path = _write_model(
        tmp_path,
        _hinge_arm('group="2" contype="0" conaffinity="0" mass="0.5"'),
    )
    variant = gate.write_variant(path, tmp_path / "variant.xml")

    assert _mass_properties(path) != _mass_properties(variant)
    assert _rollout_hash(path) != _rollout_hash(variant)
