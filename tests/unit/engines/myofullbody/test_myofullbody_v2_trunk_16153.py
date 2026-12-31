"""MyoFullBody accepts the V2 trunk and scalar joint equalities (issue #16153).

The render manifest recorded two MyoFullBody blockers: every joint equality was
refused as "not 1-DOF", and the V2 document has no ``TorsoInput`` coordinate.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from src.shared.python.motion_matching import full_body_v2 as v2
from src.shared.python.myofullbody import mapping, mapping_report, redundancy
from src.shared.python.myofullbody.couplings import JointCoupling

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[4]
V1_PATH = ROOT / "docs/development/full_body_models/full_body_spec_anthro_driver.json"
FRAMES = 40
TOP = 15
COUPLED_XML = """
<mujoco><worldbody><body><joint name="hinge" type="hinge"/><geom size=".05"/>
<body pos="0 0 -.2"><joint name="slide" type="slide"/><geom size=".05"/>
</body></body></worldbody>
<equality><joint joint1="slide" joint2="hinge" polycoef="0 2 0 0 0"/></equality>
</mujoco>
"""


@pytest.fixture(scope="module")
def v1_doc() -> dict:
    return json.loads(V1_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def v2_doc(v1_doc) -> dict:
    return v2.derive_full_body_v2_spec(
        v1_doc, v2.segment_boundary_locations(v1_doc), provenance="#16153 fixture"
    )


def _spec_view(doc: dict) -> SimpleNamespace:
    """The spec side of ``MyoMapper``, which needs no MyoFullBody assets."""
    pytest.importorskip("mujoco")
    spec = mapping.SpecKinematics(json.dumps(doc).encode("utf-8"))
    return SimpleNamespace(
        spec=spec,
        spec_nbody=int(spec.model.nbody),
        spec_body_name=lambda i: spec.model.body(i).name or "",
    )


def _turn_swing(order: tuple[str, ...], shares: dict[str, float]) -> np.ndarray:
    """Trunk turn peaking at frame ``TOP``, split over the named coordinates."""
    turn = np.interp(np.arange(FRAMES), [0, TOP, FRAMES - 1], [0.0, -0.9, 0.3])
    q = np.zeros((FRAMES, len(order)))
    for name, share in shares.items():
        q[:, order.index(name)] = share * turn
    return q


def test_hinge_and_slide_equalities_are_accepted_as_one_dof() -> None:
    mujoco = pytest.importorskip("mujoco")
    coupling = JointCoupling.from_model(mujoco.MjModel.from_xml_string(COUPLED_XML))
    assert coupling.dependent == (1,)
    np.testing.assert_allclose(coupling.expand(np.array([0.3, 0.0])), [0.3, 0.6])


def test_key_frames_find_the_top_on_the_v1_trunk(v1_doc) -> None:
    view = _spec_view(v1_doc)
    q = _turn_swing(view.spec.coordinate_order, {"TorsoInput": 1.0})
    assert mapping_report.key_frames(view, q, 0.01).top == TOP


def test_key_frames_find_the_top_on_the_v2_trunk(v2_doc) -> None:
    view = _spec_view(v2_doc)
    order = view.spec.coordinate_order
    assert "TorsoInput" not in order
    q = _turn_swing(
        order, {"lumbar_axial_rotation": 0.25, "thoracic_axial_rotation": 0.75}
    )
    assert mapping_report.key_frames(view, q, 0.01).top == TOP


@pytest.mark.parametrize("order", [("LEInput",), ("lumbar_axial_rotation", "LEInput")])
def test_trunk_turn_refuses_a_missing_or_partial_trunk(order) -> None:
    with pytest.raises(ValueError, match="trunk axial"):
        mapping_report.trunk_turn(order, np.zeros((3, len(order))))


def test_v2_trunk_coordinates_are_grouped_as_trunk_not_legs(v2_doc) -> None:
    order = tuple(v2_doc["coordinate_order"])
    groups = redundancy.coordinate_groups(order)
    assert {order[i] for i in groups["trunk"]} == set(v2.V2_TRUNK.coordinates)
    assert not {order[i] for i in groups["legs"]} & set(v2.V2_TRUNK.coordinates)
