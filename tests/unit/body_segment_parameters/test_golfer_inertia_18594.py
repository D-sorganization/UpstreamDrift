"""The golfer-spec caller of ``map_golfer`` (#18594)."""

import numpy as np
import pytest
from src.shared.python.body_segment_parameters.golfer_inertia import (
    golfer_document,
    with_mapped_inertia,
)
from src.shared.python.motion_matching.execution.golfer_reference_specs import (
    reference_spec,
)

pytestmark = pytest.mark.unit


def _solids(spec):
    return {s["name"]: s for b in spec["bodies"] for s in b["solids"]}


@pytest.mark.parametrize("club", ["driver", "iron7"])
def test_segment_masses_add_up_to_body_mass(club):
    spec = with_mapped_inertia(reference_spec(club))
    total = sum(s["mass_kg"] for s in _solids(spec).values())
    body = total - spec["club"]["total_mass_kg"]
    assert body == pytest.approx(spec["subject"]["mass_kg"], abs=1e-8)


def test_document_reads_foot_landmarks_from_the_model_joints():
    spec = reference_spec("driver")
    joints = {j["child"].rsplit("/", 1)[-1]: j for j in spec["joints"]}
    subtalar = np.array(joints["calcn_l"]["parent_to_base"])[:3, 3]
    mtp = np.array(joints["toes_l"]["parent_to_base"])[0, 3]
    span, heel_to_ankle, heel_to_mtp = golfer_document(spec)["foot_landmarks_m"]["l"]
    assert span == pytest.approx(np.linalg.norm(subtalar))
    assert heel_to_ankle == pytest.approx(-subtalar[0])
    assert heel_to_mtp == pytest.approx(mtp)


def test_document_totals_are_the_subject_mass():
    spec = reference_spec("driver")
    document = golfer_document(spec)
    assert document["body_mass_kg"] == spec["subject"]["mass_kg"]
    tilt = document["segments"]["head"]["head_body_frame"]
    assert tilt["cerv_to_vert_tilt_forward_deg"] == 0.0


def test_the_input_is_not_mutated():
    spec = reference_spec("driver")
    snapshot = {name: s["mass_kg"] for name, s in _solids(spec).items()}
    with_mapped_inertia(spec)
    assert {name: s["mass_kg"] for name, s in _solids(spec).items()} == snapshot


@pytest.mark.parametrize(
    "spec",
    [
        {},
        {"subject": {"stature_m": 1.8}, "joints": []},
        {"subject": {"stature_m": 1.8, "mass_kg": 80.0}, "joints": []},
    ],
)
def test_incomplete_spec_is_rejected(spec):
    with pytest.raises(ValueError, match="golfer spec"):
        golfer_document(spec)
