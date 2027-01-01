"""The inertia view draws the solids the dynamics use, unaltered (#18129)."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.body_part_viz.inertia_export import NOTICE, build_inertia_view
from src.shared.python.body_part_viz.inertia_geometry import inertia_ellipsoid
from tests.fixtures.synthetic_render_build import ASSUMED_TRUNK_MOTION

pytestmark = pytest.mark.unit

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures/club_face/spec_iron7.json"


def box_tensor(mass: float, axes: tuple[float, float, float]) -> np.ndarray:
    a, b, c = np.square(axes)
    return mass / 5 * np.diag([b + c, a + c, a + b])


def pose(rotvec: list[float], position: list[float]) -> np.ndarray:
    result = np.eye(4)
    result[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    result[:3, 3] = position
    return result


def solid(name: str, mass: float, tensor: np.ndarray, **kw: Any) -> dict[str, Any]:
    placement = kw.get("placement", np.eye(4))
    return {
        "name": name,
        "mass_kg": mass,
        "com_m": kw.get("com", [0.0, 0.0, 0.0]),
        "placement": np.asarray(placement).tolist(),
        "inertia_com_kg_m2": np.asarray(tensor).tolist(),
    }


def small_spec() -> dict[str, Any]:
    """Two bodies: one offset, rotated solid pair and one impossible tensor."""
    turned = pose([0.3, -0.5, 0.9], [0.1, 0.2, -0.3])
    return {
        "coordinate_order": ["q"],
        "bodies": [
            {"name": "world", "solids": []},
            {
                "name": "arm",
                "solids": [
                    solid(
                        "arm/long",
                        2.0,
                        box_tensor(2.0, (0.3, 0.1, 0.05)),
                        placement=turned,
                        com=[0.02, 0.0, 0.1],
                    ),
                    solid("arm/tiny", 0.01, box_tensor(0.01, (0.003, 0.003, 0.003))),
                    solid("arm/reference", 0.0, np.zeros((3, 3))),
                ],
            },
            {"name": "bad", "solids": [solid("bad", 1.0, np.diag([1.0, 1.0, 3.0]))]},
        ],
    }


def view_of(spec: dict[str, Any], poses: dict[str, np.ndarray] | None = None) -> Any:
    fixed = poses or {"arm": np.eye(4), "bad": np.eye(4)}
    return build_inertia_view(
        json.dumps(spec).encode(), np.zeros((2, 1)), lambda q: fixed
    )


@pytest.mark.parametrize("rotvec", [[0.0, 0.0, 0.0], [0.4, -1.1, 0.7]])
def test_ellipsoid_reproduces_the_tensor(rotvec: list[float]) -> None:
    turn = Rotation.from_rotvec(rotvec).as_matrix()
    tensor = turn @ box_tensor(3.0, (0.4, 0.2, 0.1)) @ turn.T
    shape = inertia_ellipsoid(3.0, tensor)
    np.testing.assert_allclose(sorted(shape.semi_axes_m), [0.1, 0.2, 0.4])
    assert np.linalg.det(shape.axes) == pytest.approx(1.0)
    second = shape.axes @ np.diag(shape.semi_axes_m**2) @ shape.axes.T * 3.0 / 5
    np.testing.assert_allclose(np.trace(second) * np.eye(3) - second, tensor)


def test_impossible_tensor_is_reported_and_never_repaired() -> None:
    shape = inertia_ellipsoid(1.0, np.diag([1.0, 1.0, 3.0]))
    assert not shape.physical
    assert min(shape.squared_semi_axes_m2) == pytest.approx(-2.5)
    with pytest.raises(ValueError, match="no real equivalent body"):
        _ = shape.semi_axes_m


def test_thin_rod_round_off_is_not_an_impossible_tensor() -> None:
    shape = inertia_ellipsoid(1.0, np.diag([1.0, 1.0, 0.0]))
    assert shape.physical
    assert shape.axes_arbitrary


@pytest.mark.parametrize(
    ("mass", "tensor"),
    [
        (0.0, np.eye(3)),
        (np.nan, np.eye(3)),
        (1.0, np.eye(2)),
        (1.0, np.array([[1.0, 0.5, 0], [0, 1, 0], [0, 0, 1]])),
    ],
)
def test_invalid_input_is_rejected(mass: float, tensor: np.ndarray) -> None:
    with pytest.raises(ValueError):
        inertia_ellipsoid(mass, tensor)


EYE = np.eye(3).tolist()


@pytest.mark.parametrize("mass", [True, np.True_, "2", None, [1.0], np.inf, 10**400])
def test_mass_that_is_not_a_finite_real_number_is_rejected(mass: Any) -> None:
    with pytest.raises(ValueError, match="mass_kg"):
        inertia_ellipsoid(mass, np.eye(3))


@pytest.mark.parametrize(
    "tensor",
    [
        np.eye(3, dtype=bool),
        [[True, 0.0, 0.0], EYE[1], EYE[2]],
        [["1", 0.0, 0.0], EYE[1], EYE[2]],
        [[1.0, 0.0], EYE[1], EYE[2]],
        np.eye(3) * np.nan,
        np.eye(3) * 1j,
        None,
    ],
)
def test_tensor_that_is_not_finite_and_real_is_rejected(tensor: Any) -> None:
    with pytest.raises(ValueError, match="inertia_com_kg_m2"):
        inertia_ellipsoid(1.0, tensor)


@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e6])
def test_physical_verdict_does_not_depend_on_scale(scale: float) -> None:
    assert not inertia_ellipsoid(1.0, scale * np.diag([1.0, 1.0, 3.0])).physical
    assert inertia_ellipsoid(1.0, scale * np.diag([1.0, 1.0, 0.0])).physical


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("mass_kg", True),
        ("mass_kg", False),
        ("mass_kg", "2"),
        ("mass_kg", -1.0),
        ("mass_kg", float("nan")),
        ("com_m", [True, 0.0, 0.0]),
        ("com_m", ["0", 0.0, 0.0]),
        ("inertia_com_kg_m2", [[True, 0.0, 0.0], EYE[1], EYE[2]]),
        ("placement", np.eye(4, dtype=bool).tolist()),
    ],
)
def test_malformed_solid_in_the_spec_is_rejected(field: str, value: Any) -> None:
    spec = small_spec()
    spec["bodies"][1]["solids"][0][field] = value
    with pytest.raises(ValueError, match=field):
        view_of(spec)


@pytest.mark.parametrize(
    ("configurations", "ids"),
    [
        (np.zeros((2, 1), dtype=bool), None),
        ([["0"], ["1"]], None),
        ([[0.0], [np.nan]], None),
        (np.zeros((2, 1)), ["a", "b"]),
        (np.zeros((2, 1)), [True, False]),
        (np.zeros((2, 1)), [True, 2.0]),
        (np.zeros((2, 1)), [0.0, np.inf]),
        (np.zeros((2, 1)), [0.0]),
    ],
)
def test_malformed_samples_are_rejected(configurations: Any, ids: Any) -> None:
    fixed = {"arm": np.eye(4), "bad": np.eye(4)}
    with pytest.raises(ValueError, match="configurations|sample_ids"):
        build_inertia_view(
            json.dumps(small_spec()).encode(), configurations, lambda q: fixed, ids
        )


def test_spec_without_a_massive_solid_is_rejected() -> None:
    spec = small_spec()
    spec["bodies"] = [
        {"name": "arm", "solids": [solid("arm/reference", 0.0, np.zeros((3, 3)))]}
    ]
    with pytest.raises(ValueError, match="no solid with mass"):
        view_of(spec)


def test_records_keep_true_size_and_flag_what_a_viewer_must_know() -> None:
    view = view_of(small_spec())
    rows = {row["solid"]: row for row in view.document["solids"]}
    assert rows["arm/tiny"]["semi_axes_m"] == pytest.approx([0.003] * 3)
    assert "small solid, true size" in rows["arm/tiny"]["flags"]
    assert "near-equal moments, axis directions arbitrary" in rows["arm/tiny"]["flags"]
    assert rows["bad"]["semi_axes_m"] is None
    assert "no real equivalent body" in rows["bad"]["flags"]
    assert rows["bad"]["source"] == "unknown"
    assert view.document["massless_solids"] == ["arm/reference"]


def test_changing_one_tensor_changes_only_that_shape() -> None:
    spec = small_spec()
    base = view_of(spec)
    changed = copy.deepcopy(spec)
    changed["bodies"][1]["solids"][0]["inertia_com_kg_m2"] = box_tensor(
        2.0, (0.2, 0.15, 0.05)
    ).tolist()
    changed["visual_hints"] = {"capsule_radius_m": {"arm": 9.0}}
    other = view_of(changed)
    np.testing.assert_array_equal(base.positions_m, other.positions_m)
    assert not np.allclose(base.semi_axes_m[0], other.semi_axes_m[0])
    np.testing.assert_array_equal(base.semi_axes_m[1:], other.semi_axes_m[1:])


def test_written_files_carry_hashes_notice_and_samples(tmp_path: Path) -> None:
    spec = small_spec()
    view = view_of(spec)
    view.write(tmp_path)
    document = json.loads((tmp_path / "inertia_view.json").read_text(encoding="utf-8"))
    raw = json.dumps(spec).encode()
    assert document["spec_sha256"] == hashlib.sha256(raw).hexdigest()
    assert len(document["trajectory_sha256"]) == 64
    assert document["notice"] == NOTICE
    assert "trunk_motion" not in document
    with (tmp_path / "inertia_solids.csv").open(encoding="utf-8", newline="") as file:
        assert [row["solid"] for row in csv.DictReader(file)] == [
            "arm/long",
            "arm/tiny",
            "bad",
        ]
    with np.load(tmp_path / "inertia_view.npz", allow_pickle=False) as data:
        assert "trunk_motion" not in data.files
        assert data["positions_m"].shape == (2, 3, 3)
        np.testing.assert_array_equal(data["sample_ids"], [0.0, 1.0])
    with pytest.raises(FileExistsError):
        view.write(tmp_path)


def test_assumed_motion_is_declared_in_each_inertia_output(tmp_path: Path) -> None:
    motion = ASSUMED_TRUNK_MOTION
    spec = small_spec()
    spec["trunk_motion"] = {**motion, "notes": "unpublished metadata"}
    view_of(spec).write(tmp_path)
    document = json.loads((tmp_path / "inertia_view.json").read_bytes())
    assert document["trunk_motion"] == motion
    assert "Bruno 2015 prior" in document["notice"]
    assert "joint power assumed" in document["notice"]
    assert NOTICE in document["notice"]
    with np.load(tmp_path / "inertia_view.npz", allow_pickle=False) as data:
        assert json.loads(data["trunk_motion"].item()) == motion
    with (tmp_path / "inertia_solids.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows and all(json.loads(row["trunk_motion"]) == motion for row in rows)


@pytest.mark.parametrize(
    "change",
    [
        {"source": "unknown local path"},
        {"joint_power": "measured"},
        {"regional_motion": "measured"},
        {"markers_resolve_thorax": 0},
    ],
)
def test_conflicting_trunk_motion_is_rejected(change: dict[str, Any]) -> None:
    spec = small_spec()
    spec["trunk_motion"] = {**ASSUMED_TRUNK_MOTION, **change}
    with pytest.raises(ValueError, match="trunk_motion"):
        view_of(spec)


def test_missing_body_pose_and_bad_trajectory_are_rejected() -> None:
    with pytest.raises(ValueError, match="No pose for body"):
        view_of(small_spec(), {"arm": np.eye(4)})
    with pytest.raises(ValueError, match="configurations"):
        build_inertia_view(
            json.dumps(small_spec()).encode(), np.zeros((2, 3)), lambda q: {}
        )


def spec_forward_kinematics(
    spec: dict[str, Any], q: dict[str, float]
) -> dict[str, np.ndarray]:
    """Body poses straight from the joint table, sharing no engine code."""
    poses = {"world": np.eye(4)}
    pending = list(spec["joints"])
    while pending:
        joint = next(j for j in pending if j["parent"] in poses)
        pending.remove(joint)
        current = poses[joint["parent"]] @ np.asarray(joint["parent_to_base"])
        for primitive in joint["primitives"]:
            axis = np.eye(3)["xyz".index(primitive["primitive"][1])]
            step = axis * q[primitive["coordinate"]]
            slides = primitive["primitive"][0] == "P"
            current = current @ (
                pose([0, 0, 0], step) if slides else pose(step, [0] * 3)
            )
        poses[joint["child"]] = current @ np.linalg.inv(joint["child_to_follower"])
    return poses


@pytest.mark.requires_mujoco
def test_drawn_solids_follow_and_reconcile_with_the_compiled_model() -> None:
    mujoco = pytest.importorskip("mujoco")
    from src.engines.physics_engines.mujoco.python.inertia_view_export import (
        MujocoBodyPoses,
    )

    raw = FIXTURE.read_bytes()
    spec = json.loads(raw)
    order = spec["coordinate_order"]
    q = np.random.default_rng(18129).uniform(-0.6, 0.6, (3, len(order)))
    physics = MujocoBodyPoses(raw)
    view = build_inertia_view(raw, q, physics)
    solids = {s["name"]: s for b in spec["bodies"] for s in b["solids"]}
    for i, row in enumerate(q.tolist()):
        expected = spec_forward_kinematics(spec, dict(zip(order, row, strict=True)))
        for j, record in enumerate(view.document["solids"]):
            item = solids[record["solid"]]
            world = expected[record["body"]] @ np.asarray(item["placement"])
            com = world[:3, :3] @ item["com_m"] + world[:3, 3]
            np.testing.assert_allclose(view.positions_m[i, j], com, atol=1e-9)
            turn = view.rotations[i, j]
            drawn = turn @ np.diag(record["principal_moments_kg_m2"]) @ turn.T
            tensor = np.asarray(item["inertia_com_kg_m2"])
            np.testing.assert_allclose(
                drawn, world[:3, :3] @ tensor @ world[:3, :3].T, atol=1e-9
            )
    model, data = physics.model, physics.data
    total = view.document["total_mass_kg"]
    assert total == pytest.approx(float(model.body_mass.sum()))
    mujoco.mj_comPos(model, data)
    np.testing.assert_allclose(
        view.whole_body_com_m[-1], data.subtree_com[0], atol=1e-9
    )
    for record in view.document["bodies"]:
        body = model.body(record["body"])
        assert record["mass_kg"] == pytest.approx(float(body.mass[0]))
        np.testing.assert_allclose(
            sorted(record["principal_moments_kg_m2"]), sorted(body.inertia), rtol=1e-6
        )


def test_iron_mass_ledger_traces_every_body_and_the_subject_excess() -> None:
    """The club body mixes equipment, legacy hands and a standoff."""
    spec = json.loads(FIXTURE.read_bytes())
    document = _static_document(spec)
    ledger = document["mass_ledger"]
    assert ledger["subject_mass_kg"] == 78.0
    assert ledger["untraced_mass_kg"] == 0.0
    assert ledger["excess_kg"] == pytest.approx(1.4734923989728, abs=1e-12)
    rows = ledger["segments"]
    assert rows["equipment"]["mass_kg"] == pytest.approx(0.428)
    assert rows["hand"]["mass_kg"] == pytest.approx(1.0982715706945232)
    assert rows["hand"]["target_kg"] == pytest.approx(0.9516)
    assert rows["placeholder"]["mass_kg"] == pytest.approx(0.32)
    assert rows["shoulder_girdle"]["mass_kg"] == pytest.approx(0.84552)
    assert rows["foot"]["mass_kg"] == pytest.approx(3.301290771334132)
    assert rows["foot"]["target_kg"] == pytest.approx(2.1372)
    assert sum(r["delta_kg"] for r in rows.values()) == pytest.approx(
        ledger["excess_kg"], abs=1e-12
    )
    bodies = {row["body"]: row for row in document["bodies"]}
    for body in spec["bodies"]:
        if not body["solids"]:
            continue
        by_source = bodies[body["name"]]["mass_by_source_kg"]
        assert sum(by_source.values()) == pytest.approx(
            sum(s["mass_kg"] for s in body["solids"]), abs=1e-12
        )
        if body["name"].endswith("/Clubface Vector"):
            assert by_source["equipment"] == pytest.approx(0.428)
            assert by_source["legacy_fixed"] == pytest.approx(1.0982715706945232)
            assert by_source["placeholder"] == pytest.approx(0.01)
            assert len(by_source) == 3
    assert bodies["talus_l"]["mass_by_source_kg"] == pytest.approx(
        {"legacy_scaled": 0.105364827375659}
    )
    assert all(row["source"] != "unknown" for row in document["solids"])


def test_mass_ledger_exposes_unknowns_without_inventing_a_subject() -> None:
    """A generic view has neither anthropometry nor a subject baseline."""
    document = view_of(small_spec()).document
    ledger = document["mass_ledger"]
    assert ledger["untraced_mass_kg"] == pytest.approx(3.01)
    assert ledger["subject_mass_kg"] is None
    assert ledger["excess_kg"] is None
    assert ledger["segments"]["untraced"]["delta_kg"] is None
    assert document["bodies"][0]["mass_by_source_kg"] == {"untraced": 2.01}


@pytest.mark.parametrize("value", [0, -2, True, [78], "78", np.inf])
def test_invalid_subject_mass_is_rejected(value: Any) -> None:
    """The budget must use one positive finite subject mass."""
    spec = small_spec()
    spec["subject"] = {"mass_kg": value}
    with pytest.raises(ValueError, match="mass_kg"):
        view_of(spec)


def test_budget_keeps_missing_segments_and_table_rounding_visible() -> None:
    """Actual mass and target mass come from separate inputs."""
    spec = json.loads(FIXTURE.read_bytes())
    spec["bodies"] = [
        body for body in spec["bodies"] if not body["name"].startswith("tibia_")
    ]
    spec["anthropometry"]["segments"]["hand"]["mass_fraction"] += 0.00005
    ledger = _static_document(spec)["mass_ledger"]
    rows = ledger["segments"]
    assert rows["shank"]["mass_kg"] == 0
    assert rows["shank"]["delta_kg"] == pytest.approx(-6.7548)
    assert ledger["table_minus_subject_kg"] == pytest.approx(0.0078)
    assert sum(row["delta_kg"] for row in rows.values()) + ledger[
        "table_minus_subject_kg"
    ] == pytest.approx(ledger["excess_kg"], abs=1e-12)


def _static_document(spec: dict[str, Any]) -> dict[str, Any]:
    """Inspect the mass budget independently of the trajectory."""
    poses = {body["name"]: np.eye(4) for body in spec["bodies"]}
    q = np.zeros((1, len(spec["coordinate_order"])))
    return build_inertia_view(json.dumps(spec).encode(), q, lambda _: poses).document


def test_lift_body_hands_follow_subject_table() -> None:
    """The full-body-v1 grip can also carry subject-scaled hands."""
    fixture = Path(__file__).resolve().parents[3] / (
        "docs/development/lifting/evidence/lift_body/lift_body_spec.json"
    )
    doc = _static_document(json.loads(fixture.read_bytes()))
    hands = [r for r in doc["solids"] if r["solid"].endswith("Hand")]
    assert len(hands) == 2
    assert all(r["mass_source"] == "table_derived" for r in hands)
    assert doc["mass_ledger"]["segments"]["hand"]["delta_kg"] == pytest.approx(0)
    club = next(b for b in doc["bodies"] if b["body"].endswith("/Clubface Vector"))
    assert club["mass_by_source_kg"]["table_derived"] == pytest.approx(0.976)


@pytest.mark.parametrize(
    ("case", "unknown", "equipment"),
    [
        ("extra", 5.0, 0.428),
        ("duplicate", 0.268, 0.428),
        ("hand", 7.0, 0.428),
        ("shaft", 0.2, 0.318),
        ("total", 0.428, 0.0),
    ],
)
def test_unexplained_grip_assembly_mass_is_untraced(
    case: str, unknown: float, equipment: float
) -> None:
    """Names alone cannot establish provenance or spend the same part twice."""
    spec = json.loads(FIXTURE.read_bytes())
    parts = next(
        b["solids"] for b in spec["bodies"] if b["name"].endswith("/Clubface Vector")
    )
    by_leaf = {s["name"].split("/")[-1]: s for s in parts}
    if case in {"extra", "duplicate"}:
        extra = by_leaf["Clubhead"].copy()
        if case == "extra":
            extra["name"] = extra["name"].replace("Clubhead", "Mystery")
            extra["mass_kg"] = unknown
        parts.append(extra)
    elif case == "total":
        spec["club"]["total_mass_kg"] = 0.1
    else:
        by_leaf["LHand" if case == "hand" else "Rigid Shaft"]["mass_kg"] = unknown
    doc = _static_document(spec)
    assert doc["mass_ledger"]["untraced_mass_kg"] == pytest.approx(unknown)
    club = next(b for b in doc["bodies"] if b["body"].endswith("/Clubface Vector"))
    assert club["mass_by_source_kg"].get("equipment", 0) == pytest.approx(equipment)
    assert sum(club["mass_by_source_kg"].values()) == pytest.approx(club["mass_kg"])


@pytest.mark.parametrize(
    "leaf",
    [
        "upper_trunk",
        "head",
        "clavicle",
        "upper_arm",
        "forearm_distal",
        "joint",
        "toes_l",
    ],
)
@pytest.mark.parametrize("duplicate", [True, False])
def test_body_component_budget(leaf: str, duplicate: bool) -> None:
    """One copy per link, with mass checks wherever the spec supplies a target."""
    spec = json.loads(FIXTURE.read_bytes())
    parts, part = next(
        (b["solids"], s)
        for b in spec["bodies"]
        for s in b["solids"]
        if s["name"].split("/")[-1] == leaf
    )
    if duplicate:
        parts.append(part.copy())
    else:
        part["mass_kg"] = 20.0
    unknown = part["mass_kg"] if duplicate or leaf != "toes_l" else 0
    ledger = _static_document(spec)["mass_ledger"]
    assert ledger["untraced_mass_kg"] == pytest.approx(unknown)


def test_girdle_deducted_from_upper_trunk() -> None:
    spec = json.loads(FIXTURE.read_bytes())
    spec["subject"]["shoulder_girdle_mass"] = "from_upper_trunk"
    trunk = next(
        s
        for b in spec["bodies"]
        for s in b["solids"]
        if s["name"].endswith("/upper_trunk")
    )
    trunk["mass_kg"] -= 0.84552
    assert _static_document(spec)["mass_ledger"]["untraced_mass_kg"] == 0


def test_missing_mass_fraction_is_invalid() -> None:
    spec = json.loads(FIXTURE.read_bytes())
    del spec["anthropometry"]["segments"]["head"]["mass_fraction"]
    with pytest.raises(ValueError, match="mass_fraction"):
        _static_document(spec)


def test_v2_lumbar_solid_retains_table_mass() -> None:
    path = "docs/development/full_body_models/full_body_spec_anthro_driver_v2.json"
    spec = json.loads((FIXTURE.parents[3] / path).read_bytes())
    ledger = _static_document(spec)["mass_ledger"]
    assert ledger["segments"]["middle_trunk"]["delta_kg"] == pytest.approx(0)
    assert ledger["untraced_mass_kg"] == 0


@pytest.mark.parametrize("club", ["driver", "iron7"])
def test_chain_budget_counts_each_link_once(club: str) -> None:
    from src.shared.python.motion_matching.execution.golfer_reference_specs import (
        reference_spec,
    )

    spec = reference_spec(club)
    assert _static_document(spec)["mass_ledger"]["untraced_mass_kg"] == 0
    tip = spec["club"]["shaft"]["tip_link"]
    solids = next(b["solids"] for b in spec["bodies"] if b["name"] == tip)
    link = next(s for s in solids if s["name"] == tip)
    solids.append(link.copy())
    ledger = _static_document(spec)["mass_ledger"]
    assert ledger["untraced_mass_kg"] == pytest.approx(link["mass_kg"])
    solids.pop()
    link["mass_kg"] *= 2
    ledger = _static_document(spec)["mass_ledger"]
    assert ledger["untraced_mass_kg"] == pytest.approx(link["mass_kg"])
