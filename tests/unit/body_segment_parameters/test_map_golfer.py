"""Success and document-contract checks for ``map_golfer`` on synthetic and reference golfers."""

import numpy as np
import pytest
from src.shared.python.body_segment_parameters.segment_mapping import (
    _moments,
    map_golfer,
)
from src.shared.python.motion_matching.execution.golfer_reference_specs import (
    reference_spec,
)

pytestmark = pytest.mark.unit

TENSOR = "inertia_com_kg_m2"
CLUB_KG = 0.4


def pose(xyz=(0.0, 0.0, 0.0)):
    a = np.eye(4)
    a[:3, 3] = xyz
    return a.tolist()


def record(mass, z=0.0, inertia=0.2):
    return {
        "mass_kg": mass,
        "com_m": [0.0, 0.0, z],
        TENSOR: (np.eye(3) * inertia).tolist(),
    }


def partition(parts):
    """Build a parent record that is exactly the sum of its parts."""
    sums = [
        sum(x)
        for x in zip(*[_moments(p, np.eye(4)) for p in parts.values()], strict=True)
    ]
    mass, first, second = sums
    com = first / mass
    central = second - mass * ((com @ com) * np.eye(3) - np.outer(com, com))
    return {
        "mass_kg": float(mass),
        "com_m": com.tolist(),
        TENSOR: central.tolist(),
        "parts": parts,
    }


def document():
    segments = {}
    for name, mass, z in [
        ("pelvis", 8.0, 0.05),
        ("lumbar", 9.0, 0.06),
        ("thorax", 12.0, 0.1),
        ("head", 5.0, 0.1),
    ]:
        volume = {**record(mass, z), "dimensions_m": [0.2]}
        segments[name] = {"volume": volume, "prior": record(mass + 0.5, z)}
    for side in "lr":
        for name, mass, z in [
            ("upper_arm", 2.0, 0.13),
            ("hand", 0.5, 0.07),
            ("thigh", 9.0, 0.17),
            ("shank", 3.0, 0.17),
        ]:
            segments[f"{side}_{name}"] = {
                "volume": record(mass, z),
                "prior": record(mass + 0.1, z),
            }
        halves = {"proximal": record(0.8, 0.07), "distal": record(0.5, 0.19)}
        forearm = partition(halves)
        segments[f"{side}_forearm"] = {"volume": forearm, "prior": forearm}
        foot = partition(
            {
                "talus": record(0.2, 0.05, 0.002),
                "calcn": record(0.6, 0.08, 0.002),
                "toes": record(0.2, 0.2, 0.002),
            }
        )
        prior = {**record(1.1, 0.1), TENSOR: foot[TENSOR]}
        foot["dimensions_m"] = [0.25, 0.1, 0.06]
        segments[f"{side}_foot"] = {"volume": foot, "prior": prior}
    segments["head"]["head_body_frame"] = {"cerv_to_vert_tilt_forward_deg": 10.0}
    totals = {
        v: sum(s[v]["mass_kg"] for s in segments.values()) for v in ("volume", "prior")
    }
    return {
        "segments": segments,
        "foot_landmarks_m": {s: [0.07, 0.05, 0.17] for s in "lr"},
        "volume_total_kg": totals["volume"],
        "body_mass_kg": totals["prior"],
    }


def golfer():
    bodies, joints = [], []

    def body(
        name,
        at=(0.0, 0.0, 0.0),
        follower=(0.0, 0.0, 0.0),
        mass=1.0,
        place=(),
        parent="world",
    ):
        solid = {"name": name, "placement": pose(*place), **record(mass, 0.0, 1e-6)}
        bodies.append({"name": "b:" + name, "solids": [solid]})
        joints.append(
            {
                "child": "b:" + name,
                "parent": "b:" + parent,
                "parent_to_base": pose(at),
                "child_to_follower": pose(follower),
            }
        )

    body("x/pelvis")
    body("UpperTorsoBase/joint", (0, 0, 0.14), mass=0.3, parent="x/pelvis")
    body("x/middle_trunk", parent="UpperTorsoBase/joint")
    bodies[-1]["solids"].append(
        {"name": "x/upper_trunk", "placement": pose(), **record(1)}
    )
    body("x/head", (0, 0, 0.46), parent="x/middle_trunk")
    for s, y in (("l", 0.1), ("r", -0.1)):
        cap = s.upper()
        body(f"Hubto{cap}S/clavicle", (0, y, 0.25), mass=0.2)
        body(f"{cap}UpperArm/upper_arm", (0, 2 * y, 0.25))
        elbow = "Left Elbow Joint/Spherical Solid"
        if s == "r":
            elbow = "Right Elbow Joint/Spherical Solid1"
        body(elbow + "/forearm_proximal", (0, 0, -0.3))
        body(f"{cap}LowerForearm/forearm_distal", (0, 0, -0.13))
        body(f"{cap}Hand", (0, 0, -0.13), place=((0, 0, -0.08),))
        # The trail link sits 2 cm off its follower; the closure must undo it.
        offset = (0, 0, 0.02) if s == "r" else (0, 0, 0)
        body(f"{cap}HandStandoff", follower=offset, mass=0.01, place=(offset,))
        body(f"x/femur_{s}", (0, y, 0))
        body(f"x/tibia_{s}", (0, -0.4, 0))
        body(f"x/talus_{s}", (0, -0.4, 0))
        body(f"x/calcn_{s}", (-0.05, -0.04, 0))
        body(f"x/toes_{s}", (0.18, 0, 0))
    grip = {"name": "club/grip", "placement": pose(), **record(CLUB_KG)}
    bodies.append({"name": "club", "solids": [grip]})
    return {
        "bodies": bodies,
        "joints": joints,
        "club": {"total_mass_kg": CLUB_KG},
        "closure": {"placement_a": pose((0, 0, 0.02)), "placement_b": pose()},
        "contact": {
            "spheres": [
                {"name": f"heel_{s}", "position_m": [0, -0.02, z], "radius_m": 0.01}
                for s, z in (("l", -0.005), ("r", 0.005))
            ]
        },
    }


def by_name(spec):
    return {s["name"]: s for b in spec["bodies"] for s in b["solids"]}


@pytest.mark.parametrize(
    "variant,total", [("volume", "volume_total_kg"), ("prior", "body_mass_kg")]
)
def test_maps_synthetic_golfer(variant, total):
    spec, doc = golfer(), document()
    out = by_name(map_golfer(spec, doc, variant))

    assert out["club/grip"] == by_name(spec)["club/grip"]
    body = sum(s["mass_kg"] for n, s in out.items() if n != "club/grip")
    assert body == pytest.approx(doc[total])
    # Direction of each centre of mass in its receiving solid.
    assert out["x/pelvis"]["com_m"] == pytest.approx([0, 0, 0.15])
    lumbar = doc["segments"]["lumbar"][variant]["mass_kg"]
    assert out["x/middle_trunk"]["com_m"] == pytest.approx(
        [0, 0, 0.20 * lumbar / (lumbar - 0.3)]
    )
    thorax = doc["segments"]["thorax"][variant]["mass_kg"]
    assert out["x/upper_trunk"]["com_m"] == pytest.approx(
        [0, 0, (0.36 * thorax - 0.4 * 0.25) / (thorax - 0.4)]
    )
    assert out["x/head"]["com_m"] == pytest.approx([0.0173648178, 0, 0.0984807753])
    # Leg bodies are y-up, as in the articulated model; arms are z-up.
    for name in ("x/femur_l", "x/tibia_l"):
        assert out[name]["com_m"][1] < 0, name
    for name in ("LUpperArm/upper_arm", "LHand"):
        # com_m is relative to the solid placement; report it in body coordinates.
        assert out[name]["com_m"][2] + out[name]["placement"][2][3] < 0, name
    for left in [n for n in out if n[:2] in {"LU", "LL", "LH"}]:
        right = out["R" + left[1:]]
        assert right["mass_kg"] == pytest.approx(out[left]["mass_kg"]), left
        if "Standoff" not in left:
            np.testing.assert_allclose(right["com_m"], out[left]["com_m"], atol=1e-12)
    for part in ("femur", "tibia", "talus", "calcn", "toes"):
        left, right = out[f"x/{part}_l"], out[f"x/{part}_r"]
        assert right["mass_kg"] == pytest.approx(left["mass_kg"])
        np.testing.assert_allclose(np.abs(right["com_m"]), np.abs(left["com_m"]))


@pytest.mark.parametrize(
    "path",
    [
        "body_mass_kg",
        "foot_landmarks_m",
        "segments.head.head_body_frame",
        "segments.l_foot.volume.dimensions_m",
        "segments.r_forearm.prior.parts",
        "segments.thorax.prior",
        "segments.pelvis.prior.com_m",
        "segments.l_forearm.prior.parts.distal",
        "segments.l_foot.volume.parts.toes",
        "segments.l_foot.volume.mass_kg",
    ],
)
def test_incomplete_document_is_rejected(path):
    doc = document()
    *parents, leaf = path.split(".")
    node = doc
    for key in parents:
        node = node[key]
    # Forearm variants share one record in the fixture; copy before deleting.
    if parents:
        grand = doc
        for key in parents[:-1]:
            grand = grand[key]
        node = grand[parents[-1]] = dict(node)
    del node[leaf]
    with pytest.raises(ValueError, match="document"):
        map_golfer(golfer(), doc, "prior")


def test_missing_articulated_landmarks():
    with pytest.raises(ValueError, match="landmark"):
        map_golfer({"bodies": [], "joints": []}, document(), "prior")


@pytest.mark.parametrize(
    "variant,total", [("volume", "volume_total_kg"), ("prior", "body_mass_kg")]
)
@pytest.mark.parametrize("club", ["driver", "iron7"])
def test_reference_golfer(club: str, variant: str, total: str) -> None:
    spec, doc = reference_spec(club), document()
    out = by_name(map_golfer(spec, doc, variant))
    assert sum(s["mass_kg"] for s in out.values()) == pytest.approx(
        doc[total] + spec["club"]["total_mass_kg"]
    )
    joint = next(k for k in out if k.endswith("UpperTorsoBase/joint"))
    assert out[joint] == by_name(spec)[joint]
    pelvis = next(s for k, s in out.items() if k.endswith("/pelvis"))
    assert pelvis["com_m"][2] == pytest.approx(0.600793423319931 / 3 - 0.05)


@pytest.mark.parametrize(
    "path,value",
    [
        ("segments.l_hand.prior", {}),
        ("segments.l_hand.prior.inertia_com_kg_m2", [1]),
        ("segments.pelvis.volume.dimensions_m", []),
        ("segments.pelvis.volume.dimensions_m", [-0.2]),
        ("foot_landmarks_m.l", [0.07]),
        ("foot_landmarks_m.l", [0.07, -0.5, 0.17]),
        ("segments.head.head_body_frame.cerv_to_vert_tilt_forward_deg", None),
        ("segments.head.head_body_frame.cerv_to_vert_tilt_forward_deg", 180),
    ],
)
def test_invalid_record(path: str, value: object) -> None:
    doc = document()
    *parents, leaf = path.split(".")
    node = doc
    for key in parents:
        node = node[key]
    node[leaf] = value
    with pytest.raises(ValueError, match="document"):
        map_golfer(golfer(), doc, "prior")
