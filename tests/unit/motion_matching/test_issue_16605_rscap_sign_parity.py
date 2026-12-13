"""#16605: one anatomical sign authority for RScapInputX across four files.

The right scapula frame was mirrored in G1 (#14762), so +RScapInputX now
elevates the right shoulder exactly as +LScapInputX elevates the left. The
measured sign map says so; the wrist/scapula ROM label, the range header and
the address-norm provenance must agree with it. The FK check measures the
compiled model instead of trusting any of the three.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.motion_matching import range_of_motion
from src.shared.python.motion_matching.address_position_audit import (
    load_golf_address_norms,
)
from src.shared.python.motion_matching.coordinate_sign_map import sign_for
from src.shared.python.motion_matching.wrist_scapula_rom import WRIST_SCAPULA_ROM

mujoco = pytest.importorskip("mujoco")

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
SPEC = ROOT / "docs/development/full_body_models/full_body_spec_anthro_driver.json"
STEP_DEG = 10.0


def _normalized(text: str) -> str:
    return " ".join(text.lower().split())


def test_four_files_agree_that_positive_rscap_x_is_elevation() -> None:
    """sign map, ROM label, range header and address norms state one sense."""
    sense = sign_for("RScapInputX")
    assert sense.meaning == "elevation of the right shoulder"
    assert sign_for("LScapInputX").meaning == "elevation of the left shoulder"

    rom_r = WRIST_SCAPULA_ROM["RScapInputX"]
    rom_l = WRIST_SCAPULA_ROM["LScapInputX"]
    # Labels name the lower bound first: with + = elevation, the lower bound
    # is depression. Mirror anatomy gives both scapulae the same label.
    assert rom_r.motion == rom_l.motion == "depression/elevation"

    assert range_of_motion.HUMAN_RANGES_DEG["RScapInputX"] == (
        rom_r.lower_deg,
        rom_r.upper_deg,
    )
    assert range_of_motion.UPPER_RANGES_DEG["RScapInputX"] == (
        rom_r.lower_deg,
        rom_r.upper_deg,
    )
    assert "right scapula elevation negative" not in _normalized(
        range_of_motion.__doc__ or ""
    )

    norms = load_golf_address_norms()
    row = norms.joints["RScapInputX"]
    assert row.positive_is == sense.meaning
    assert row.sign_relation == 1
    assert "recorded_conflict" not in norms.provenance
    resolution = norms.provenance["rscap_sign_resolution"]
    assert "coordinate_sign_map" in resolution
    assert "elevation" in resolution


@pytest.fixture(scope="module")
def compiled() -> tuple[mujoco.MjModel, mujoco.MjData]:
    from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
        export_full_body_mjcf,
    )

    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    xml, _ = export_full_body_mjcf(json.dumps(spec).encode())
    model = mujoco.MjModel.from_xml_string(xml)
    return model, mujoco.MjData(model)


def _arm_body(model: mujoco.MjModel, side: str) -> int:
    """The upper-arm body the scapula carries (``RUpperArm`` or ``LUpperArm``)."""
    short = f"{side}UpperArm"
    for body in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or ""
        if name.rsplit("/", 1)[-1] == short:
            return body
    raise AssertionError(f"no {short} body in the compiled model")


def _shoulder_elevation(
    model: mujoco.MjModel, data: mujoco.MjData, side: str, angle_deg: float
) -> float:
    """Height change of the shoulder joint for ``angle_deg``, in the pelvis frame."""
    coordinate = f"{side}ScapInputX"
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, coordinate)
    assert jid >= 0, coordinate
    arm = _arm_body(model, side)
    data.qpos[:] = 0.0
    mujoco.mj_kinematics(model, data)
    pelvis = data.xmat[1].reshape(3, 3).copy()
    origin = data.xpos[arm].copy()
    data.qpos[model.jnt_qposadr[jid]] = np.radians(angle_deg)
    mujoco.mj_kinematics(model, data)
    return float((pelvis.T @ (data.xpos[arm] - origin))[2])


def test_positive_rscap_x_raises_the_right_shoulder(
    compiled: tuple[mujoco.MjModel, mujoco.MjData],
) -> None:
    """FK direction check: +RScapInputX elevates, -RScapInputX depresses."""
    model, data = compiled
    up_r = _shoulder_elevation(model, data, "R", STEP_DEG)
    down_r = _shoulder_elevation(model, data, "R", -STEP_DEG)
    up_l = _shoulder_elevation(model, data, "L", STEP_DEG)
    down_l = _shoulder_elevation(model, data, "L", -STEP_DEG)

    # The pelvis frame is x forward, y left, z up: elevation is +z.
    assert up_r > 0.0
    assert up_l > 0.0
    assert down_r < 0.0
    assert down_l < 0.0
    # Mirrored anatomy: equal elevation for equal q on both sides.
    assert up_r == pytest.approx(up_l, abs=1e-9)
    assert down_r == pytest.approx(down_l, abs=1e-9)
