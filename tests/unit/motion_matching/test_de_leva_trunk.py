"""Regional inertias and inferred motion on a public iron model (#18151)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.body_segment_parameters.de_leva_1996 import table4_row
from src.shared.python.motion_matching import de_leva_trunk as split
from src.shared.python.motion_matching.full_body_spec import (
    canonical_sha256,
    upper_body_slice,
)
from src.shared.python.motion_matching.full_body_v2 import (
    V2_TRUNK,
    neutral_body_poses,
    trunk_bodies,
    validate_full_body_v2_spec,
)
from src.shared.python.motion_matching.full_body_v2_geometry import (
    hjc_midpoint,
    c7t1_landmark,
)
from src.shared.python.motion_matching.same_input import InputBundle
from src.shared.python.motion_matching.trunk_mass_audit import audit_trunk_girdle_mass

pytestmark = pytest.mark.unit
FIXTURE = Path(__file__).resolve().parents[2] / "fixtures/club_face/spec_iron7.json"


@pytest.fixture
def source() -> dict[str, Any]:
    return json.loads(FIXTURE.read_bytes())


def test_three_rows_use_the_original_landmarks_and_regional_body_frames(
    source: dict,
) -> None:
    before = copy.deepcopy(source)
    model = split.derive_de_leva_trunk(source)
    assert source == before
    assert model["source_spec_sha256"] == canonical_sha256(source)
    validate_full_body_v2_spec(model, upper_body_slice(model))
    assert len(model["coordinate_order"]) == 47
    roles = trunk_bodies(model)
    poses = neutral_body_poses(model)
    to_pelvis = np.linalg.inv(poses[roles["pelvis"]])
    for name, pose in neutral_body_poses(source).items():
        if name in poses:
            np.testing.assert_allclose(poses[name], pose, atol=1e-12)
    audit = audit_trunk_girdle_mass(model)
    assert audit.excess_kg == pytest.approx(0.0, abs=1e-12)
    assert audit.double_counted_kg == 0
    total = source["subject"]["mass_kg"]
    start, finish = c7t1_landmark(source), hjc_midpoint(source)
    length = np.linalg.norm(finish - start)
    whole = table4_row("trunk_cerv_midh", "male")
    solids = {b["name"]: b["solids"] for b in model["bodies"]}
    rows = model["trunk_topology"]["locations_evidence"]["segments"]
    point = start
    for role, leaf, name in (
        ("thorax", "upper_trunk", "upt_cerv_xyph"),
        ("lumbar", "middle_trunk", "mpt_xyph_omph"),
        ("pelvis", "pelvis", "lpt_omph_midh"),
    ):
        row = table4_row(name, "male")
        body = roles[role]
        solid = next(s for s in solids[body] if s["name"].endswith("/" + leaf))
        girdle = audit.segment_mass_kg["clavicle"] if role == "thorax" else 0.0
        assert solid["mass_kg"] + girdle == pytest.approx(total * row.mass_fraction)
        step = (finish - start) * row.length_m / whole.length_m
        part = rows[row.segment]
        assert (part["origin"], part["other"]) == (row.origin, row.other)
        np.testing.assert_allclose(part["origin_m"], point, atol=1e-12)
        np.testing.assert_allclose(part["other_m"], point + step, atol=1e-12)
        local = np.asarray(solid["placement"]) @ np.r_[solid["com_m"], 1.0]
        center = (to_pelvis @ poses[body] @ local)[:3]
        np.testing.assert_allclose(center, point + step * row.com_fraction, atol=1e-12)
        expected = solid["mass_kg"] * np.square(
            np.array(row.radii) * length * row.length_m / whole.length_m
        )
        np.testing.assert_allclose(
            np.linalg.eigvalsh(solid["inertia_com_kg_m2"]), sorted(expected)
        )
        point = point + step
    np.testing.assert_allclose(point, finish, atol=1e-12)
    assert model["trunk_motion"]["joint_power"] == "assumed"


def _bundle(source: dict) -> InputBundle:
    order = tuple(source["coordinate_order"])
    q = np.zeros((4, len(order)))
    q[:, order.index("TorsoInput")] = [0, 0.04, 0.08, 0.12]
    q[:, order.index("SpineInputX")] = [0, 0.03, 0.06, 0.09]
    return InputBundle(
        json.dumps(source).encode(),
        order,
        0.01,
        q[0],
        q[0],
        np.ones_like(q[1:]),
        q,
        np.zeros_like(q),
        "synthetic",
    )


def test_bundle_migration_tags_every_result_and_never_transfers_torques(
    source: dict, tmp_path: Path
) -> None:
    old, new = tmp_path / "v1.npz", tmp_path / "v2.npz"
    _bundle(source).save(old)
    assert split.main([str(old), str(new)]) == 0
    migrated = InputBundle.load(new)
    model = json.loads(migrated.spec_bytes)
    assert migrated.coordinate_order == tuple(model["coordinate_order"])
    assert migrated.reference_q.shape == migrated.reference_v.shape == (4, 47)
    assert not migrated.efforts.any()
    for name in ("lumbar_axial_rotation", "thoracic_axial_rotation"):
        assert migrated.reference_q[-1, migrated.coordinate_order.index(name)] != 0.0
    label = model["trunk_motion"]
    assert label["source"].startswith("prior:bruno2015_regional@")
    assert label["regional_motion"] == label["joint_power"] == "assumed"
    assert label["markers_resolve_thorax"] is False
    assert migrated.provenance["trunk_motion"] == label
    report = migrated.provenance["migration"]
    assert report["distribution_source"] == label["source"]
    assert report["all_converged"] and report["max_rotation_residual_rad"] < 1e-8
    assert report["null_space_dimension"] == [3]
    assert report["v2_spec_sha256"] == canonical_sha256(model)
    with pytest.raises(FileExistsError):
        split.main([str(old), str(new)])


@pytest.mark.requires_mujoco
def test_compiled_regional_bodies_match_the_split(source: dict) -> None:
    from src.engines.physics_engines.mujoco.python.full_body_model import (
        NativeMujocoFullBodyModel,
    )

    doc = split.derive_de_leva_trunk(source)
    native = NativeMujocoFullBodyModel(json.dumps(doc).encode())
    assert native.model.nq == 47
    assert set(V2_TRUNK.coordinates) <= set(native.coordinate_order)
    bodies = {b["name"]: b for b in doc["bodies"]}
    for name in trunk_bodies(doc).values():
        total = sum(s["mass_kg"] for s in bodies[name]["solids"])
        assert native.model.body(name).mass[0] == pytest.approx(total)


def test_bad_inputs_are_rejected(source: dict) -> None:
    altered = copy.deepcopy(source)
    altered["subject"]["mass_kg"] = float("nan")
    with pytest.raises(ValueError, match="mass"):
        split.derive_de_leva_trunk(altered)
    del source["subject"]
    with pytest.raises(ValueError, match="subject"):
        split.derive_de_leva_trunk(source)


def test_both_bodies_share_the_xiphion_when_flexed(source: dict) -> None:
    from src.shared.python.model_appearance.skinned_body import spec_body_poses

    model = split.derive_de_leva_trunk(source)
    roles = trunk_bodies(model)
    zero = neutral_body_poses(model)
    posed = spec_body_poses(
        model, {"lumbar_lateral_bending": 0.27, "thoracic_flexion": -0.43}
    )
    locations = model["trunk_topology"]["locations_evidence"]["segments"]
    point = zero[roles["pelvis"]] @ np.r_[locations["upper_trunk"]["other_m"], 1]
    lumbar, thorax = roles["lumbar"], roles["thorax"]
    lumbar_point = posed[lumbar] @ np.linalg.solve(zero[lumbar], point)
    thorax_point = posed[thorax] @ np.linalg.solve(zero[thorax], point)
    np.testing.assert_allclose(lumbar_point, thorax_point, atol=1e-12)
    assert not np.allclose(lumbar_point, point)


def test_large_girdle_and_missing_table_are_rejected(source: dict) -> None:
    altered = copy.deepcopy(source)
    for body in altered["bodies"]:
        for s in body["solids"]:
            if s["name"].endswith("/clavicle"):
                s["mass_kg"] = 9.0
    with pytest.raises(ValueError, match="clavicle"):
        split.derive_de_leva_trunk(altered)
    del source["anthropometry"]
    with pytest.raises(ValueError, match="anthropometry"):
        split.derive_de_leva_trunk(source)
