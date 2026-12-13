"""Parameterized assembled-model CI gates (9a/9b/9c, #16539).

One parameterized test per assembly source, all pinning the same assembled
golfer contract:

- 9a mass/inertia: the canonical model (YAML spec, generated MJCF, generated
  URDF) totals 77.95 kg; removing the one club (``club_shaft`` +
  ``club_head``, 0.35 kg) leaves the bare 77.6 kg human. Every segment mass
  is positive and every inertia tensor is positive definite. The named
  club delta is the only difference between variants. These are quarantined
  pre-de-Leva assembly baselines, NOT published anthropometry acceptance;
  ADR-0064 records the migration gates and the bare-hand discrepancy.
- 9b basis/scapula: the canonical world basis (x forward, y left, z up)
  and the Simscape-from-ours world map are right-handed (det == +1), and
  elevating either scapula in the scapula-capable golfer raises only that
  side's shoulder along world up.
- 9c clubhead manifest: every clubhead manifest family (the millimetre
  library heads and the metre CAD pipeline asset) records a normalized
  metre scale and an explicit axis map onto the shared head frame
  (``x=target,y=up,z=toe``), the recorded digests match the files, and the
  ``driver-head-460cc.xml`` hold is preserved (CAD asset stays out of the
  library heads; the 460 cc candidates stay unpromoted).

Panels: th_de13fbba393c / th_c2302e12ade2. Parent epic: #16527.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import defusedxml.ElementTree as ET
import numpy as np
import pytest
import yaml

from src.motion_capture.reconstruct.model.golfer import (
    WORLD_SIMSCAPE_FROM_OURS,
    golfer_model,
)
from src.shared.python.body_segment_parameters.de_leva_1996 import table4_row

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
CANONICAL_YAML = (
    ROOT / "src/engines/physics_engines/pinocchio/models/spec/golfer_canonical.yaml"
)
MJCF_PATH = ROOT / "src/engines/physics_engines/mujoco/models/generated/golfer.xml"
URDF_PATHS = {
    "pinocchio": ROOT
    / "src/engines/physics_engines/pinocchio/models/generated/golfer.urdf",
    "drake": ROOT / "src/engines/physics_engines/drake/models/generated/golfer.urdf",
}
PROVENANCE = ROOT / "assets/club_heads/provenance.json"
STAGING = ROOT / "assets/club_heads/candidates/STAGING.json"
CANONICAL_HEAD_XML = ROOT / "assets/club_heads/driver-head-460cc.xml"
CLUB_BODIES = {"club_shaft", "club_head"}
BASELINE = json.loads(
    (
        ROOT / "shared/models/legacy_simscape_parity/assembled_model_baseline.json"
    ).read_text(encoding="utf-8")
)
BARE_MASS_KG = BASELINE["bare_mass_kg"]
CLUB_MASS_KG = BASELINE["club_mass_kg"]
NORMALIZED_HEAD_FRAME = "x=target,y=up,z=toe"


def _inertia_matrix(values: dict[str, float]) -> np.ndarray:
    return np.array(
        [
            [values["ixx"], values["ixy"], values["ixz"]],
            [values["ixy"], values["iyy"], values["iyz"]],
            [values["ixz"], values["iyz"], values["izz"]],
        ],
        dtype=float,
    )


def _yaml_masses() -> dict[str, tuple[float, np.ndarray]]:
    doc = yaml.safe_load(CANONICAL_YAML.read_text(encoding="utf-8"))
    entries = [(doc["root"]["name"], doc["root"])]
    entries += [(seg["name"], seg) for seg in doc["segments"]]
    return {
        name: (float(spec["mass"]), _inertia_matrix(spec["inertia"]))
        for name, spec in entries
    }


def _urdf_masses(path: Path) -> dict[str, tuple[float, np.ndarray]]:
    root = ET.parse(path).getroot()
    out: dict[str, tuple[float, np.ndarray]] = {}
    for link in root.findall("link"):
        inertial = link.find("inertial")
        if inertial is None:
            continue
        inertia = inertial.find("inertia")
        values = {
            k: float(inertia.get(k, 0.0))
            for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")
        }
        out[link.get("name")] = (
            float(inertial.find("mass").get("value")),
            _inertia_matrix(values),
        )
    return out


def _mjcf_masses() -> dict[str, tuple[float, np.ndarray]]:
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_path(str(MJCF_PATH))
    out: dict[str, tuple[float, np.ndarray]] = {}
    for body_id in range(1, model.nbody):
        name = model.body(body_id).name
        inertia = np.diag(np.asarray(model.body_inertia[body_id], dtype=float))
        quat = np.asarray(model.body_quat[body_id], dtype=float)
        rotation = _quat_matrix(quat)
        out[name] = (
            float(model.body_mass[body_id]),
            rotation @ inertia @ rotation.T,
        )
    return out


def _quat_matrix(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _variants() -> dict[str, dict[str, tuple[float, np.ndarray]]]:
    variants = {"yaml": _yaml_masses(), "mjcf": _mjcf_masses()}
    for engine, path in URDF_PATHS.items():
        variants[f"urdf-{engine}"] = _urdf_masses(path)
    return variants


VARIANTS = _variants()


# URDF totals include 19 intermediate/gimbal links at 0.001 kg each.
EXPECTED_TOTALS = BASELINE["expected_totals_kg"]


@pytest.mark.parametrize("variant", sorted(VARIANTS))
@pytest.mark.parametrize("sex, expected_kg", [("male", 0.47336), ("female", 0.43456)])
def test_9a_historical_hands_are_not_de_leva_acceptance(
    variant: str, sex: str, expected_kg: float
) -> None:
    assert BASELINE["anthropometry_status"] == "migration_pending"
    row = table4_row("hand_wjc_met3", sex)
    target = BARE_MASS_KG * row.mass_fraction
    assert target == pytest.approx(expected_kg, abs=1e-9)
    for name in ("hand_left", "hand_right"):
        mass, _ = VARIANTS[variant][name]
        assert mass == pytest.approx(BASELINE["hand_mass_kg"], abs=1e-9)
        # Pin the known discrepancy instead of blessing rounded historical masses.
        assert mass - target == pytest.approx(0.5 - expected_kg, abs=1e-9)


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_9a_total_mass_is_bare_human_plus_one_club(variant: str) -> None:
    masses = {name: mass for name, (mass, _) in VARIANTS[variant].items()}
    assert set(masses) >= CLUB_BODIES
    assert sum(masses.values()) == pytest.approx(EXPECTED_TOTALS[variant], abs=1e-6)
    club = sum(masses[name] for name in CLUB_BODIES)
    assert club == pytest.approx(CLUB_MASS_KG, abs=1e-6)
    # The canonical segment set (shared by every variant) is the bare
    # 77.6 kg human plus the one club; exporter intermediate links in the
    # URDF variants are not canonical segments.
    canonical = set(VARIANTS["yaml"])
    shared_bare = sum(masses[name] for name in canonical - CLUB_BODIES)
    assert shared_bare == pytest.approx(BARE_MASS_KG, abs=1e-6)


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_9a_segment_mass_and_inertia_are_positive_definite(variant: str) -> None:
    for name, (mass, inertia) in VARIANTS[variant].items():
        assert mass > 0, (variant, name)
        assert np.allclose(inertia, inertia.T, atol=1e-12), (variant, name)
        assert np.linalg.eigvalsh(inertia).min() > 0, (variant, name)


def test_9a_variants_agree_on_every_segment_mass() -> None:
    reference = {name: mass for name, (mass, _) in VARIANTS["yaml"].items()}
    for variant, segments in VARIANTS.items():
        got = {name: mass for name, (mass, _) in segments.items()}
        assert set(got) >= reference.keys(), variant
        for name, mass in reference.items():
            assert got[name] == pytest.approx(mass, abs=1e-9), (variant, name)


def test_9b_canonical_world_basis_is_right_handed() -> None:
    doc = yaml.safe_load(CANONICAL_YAML.read_text(encoding="utf-8"))
    assert doc["coordinate_system"] == {
        "x": "forward (target direction)",
        "y": "left",
        "z": "up",
    }
    # World columns for (forward, left, up): det +1 means right-handed.
    basis = np.eye(3)
    assert np.linalg.det(basis) == pytest.approx(1.0)
    simscape = np.asarray(WORLD_SIMSCAPE_FROM_OURS, dtype=float)
    assert np.linalg.det(simscape) == pytest.approx(1.0)
    np.testing.assert_allclose(simscape @ simscape.T, np.eye(3), atol=1e-12)


@pytest.mark.parametrize(
    ("side", "dof_name", "sign"),
    [
        ("left", "left_scapula.rx", -1.0),
        ("right", "right_scapula.ry", 1.0),
    ],
)
def test_9b_bilateral_scapula_elevation_raises_only_that_shoulder(
    side: str, dof_name: str, sign: float
) -> None:
    """Elevation sign is mirrored by side; world +y is up in this model."""
    model = golfer_model()
    q = np.zeros((1, model.n_dof))
    q[0, 1] = 1.0  # pelvis height, as in the zero-pose geometry test
    base = model.forward(q)[0]
    idx = model.index
    raised = q.copy()
    raised[0, model.dof_names.index(dof_name)] = sign * 0.3
    after = model.forward(raised)[0]
    own = f"{side}_shoulder"
    other = "right_shoulder" if side == "left" else "left_shoulder"
    assert after[idx[own]][1] > base[idx[own]][1] + 0.01  # sole moves up (+y)
    np.testing.assert_allclose(after[idx[other]], base[idx[other]], atol=1e-12)
    np.testing.assert_allclose(after[idx["hub"]], base[idx["hub"]], atol=1e-12)


def _manifest() -> dict:
    return json.loads(PROVENANCE.read_text(encoding="utf-8"))


def _normalized_entries() -> dict[str, dict]:
    manifest = _manifest()
    entries: dict[str, dict] = {
        name: {
            "units": manifest["units"],
            "normalized_units": manifest.get("normalized_units"),
            "unit_scale_to_m": manifest.get("unit_scale_to_m"),
            "normalized_head_frame": manifest.get("normalized_head_frame"),
            "axis_map_to_normalized": manifest.get("axis_map_to_normalized"),
            "path": ROOT / entry["path"],
            "sha256": entry["sha256"],
        }
        for name, entry in manifest["heads"].items()
    }
    for name, entry in manifest["cad_pipeline_assets"].items():
        entries[name] = {
            "units": entry["units"],
            "normalized_units": entry.get("normalized_units"),
            "unit_scale_to_m": entry.get("unit_scale_to_m"),
            "normalized_head_frame": entry.get("normalized_head_frame"),
            "axis_map_to_normalized": entry.get("axis_map_to_normalized"),
            "path": ROOT / entry["files"]["visual"]["path"],
            "sha256": entry["files"]["visual"]["sha256"],
        }
    return entries


_STL = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])


@pytest.mark.parametrize("name", sorted(_normalized_entries()))
def test_9c_manifest_entries_normalize_to_metres_and_head_frame(name: str) -> None:
    entry = _normalized_entries()[name]
    assert entry["normalized_units"] == "m"
    expected_scale = 0.001 if entry["units"] == "mm" else 1.0
    assert entry["units"] in {"mm", "m"}
    assert entry["unit_scale_to_m"] == pytest.approx(expected_scale)
    assert entry["normalized_head_frame"] == NORMALIZED_HEAD_FRAME
    axis_map = entry["axis_map_to_normalized"]
    assert set(axis_map) == {"target", "up", "toe"}
    assert len({value.lstrip("+-") for value in axis_map.values()}) == 3
    raw = entry["path"].read_bytes()
    assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
    triangle_count = int(struct.unpack("<I", raw[80:84])[0])
    verts = np.frombuffer(raw, _STL, triangle_count, 84)["v"].astype(float)
    span_m = np.ptp(verts.reshape(-1, 3), axis=0) * entry["unit_scale_to_m"]
    assert np.all(span_m > 0.01) and np.max(span_m) < 0.3


def test_9c_driver_head_460cc_hold_is_preserved() -> None:
    manifest = _manifest()
    assert "driver-head-460cc" not in manifest["heads"]
    assert "driver-head-460cc" in manifest["cad_pipeline_assets"]
    staging = json.loads(STAGING.read_text(encoding="utf-8"))
    assert staging["promoted_to_canonical"] is False
    assert staging["canonical_assembly_touched"] is False
    for path in (CANONICAL_HEAD_XML, MJCF_PATH):
        text = path.read_text(encoding="utf-8")
        assert "candidates" not in text
        assert "driver_460cc_v" not in text
