"""Characterization of ``attach_visual_layer`` before its budget split (#15029).

Each case pins the whole exported MJCF document and the visual-layer receipt:

* an exact digest of the structure: element order, tags, every non-numeric
  attribute value and the token count of every numeric attribute;
* per ``tag.attribute`` group, the sum and absolute sum of its numeric tokens,
  compared with a tight tolerance.

Grouping keeps integer mesh face indices apart from coordinates, so the
tolerance stays meaningful for both, while last-digit floating-point noise
between runners cannot fail the test and any moved, added or dropped value does.
``<inertial>`` elements are left out: the visual layer never writes them, and
their principal-axis quaternions come from an eigendecomposition whose
eigenvector sign and order depend on the platform's LAPACK.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from defusedxml import ElementTree  # XXE-safe (semgrep use-defused-xml)

from src.engines.physics_engines.mujoco.python import full_body_mjcf as exporter
from src.shared.python.model_appearance.schema import AppearanceDocument

pytestmark = pytest.mark.unit

_SPECS = Path(__file__).resolve().parents[3] / "docs/development/full_body_models"
_GOLDEN_PATH = Path(__file__).with_name("fixtures") / "visual_layer_fingerprints.json"
_FLAGS: dict[str, dict[str, Any]] = {
    "plain": {"visual": True},
    "head": {"with_head": True},
    "contact_spheres": {"visual": True, "show_contact_spheres": True},
    "appearance": {"appearance": AppearanceDocument()},
}
_SPEC_NAMES = ("full_body_spec_anthro_driver.json", "full_body_spec_v2.json")
_CASES = [(spec, flags) for spec in _SPEC_NAMES for flags in _FLAGS]
_MESH_KEYS = ("mesh.face", "mesh.vertex")
# Non-mesh numeric groups from the #16238 golden. The #15141 grip-hand repair
# may change only mesh.face and mesh.vertex.
_BASELINE_NON_MESH_SHA256 = {
    "full_body_spec_anthro_driver.json:plain": (
        "270921d5e4c2ef68b49256c456b7d419f44d0a82274246563a344470586a0324"
    ),
    "full_body_spec_anthro_driver.json:head": (
        "566a47e5bc709ef6262dac955a0f2334d16fc9dd1ccb5bf02fcdc587651ce003"
    ),
    "full_body_spec_anthro_driver.json:contact_spheres": (
        "549c6e735696bcde6665e71f34f342b5ef9e700e6d1458bbee2c979c1ecaac82"
    ),
    "full_body_spec_anthro_driver.json:appearance": (
        "1709575e9fc9ea7ed6c436b10d733458756795dac67325eb4f82fdce119e6c82"
    ),
    "full_body_spec_v2.json:plain": (
        "147ce1ac1b0aecbd26099ba9999bd5f99f6097d2f7b6e9067ab5eda31fe26061"
    ),
    "full_body_spec_v2.json:head": (
        "264940ab0b3f54271c57d7e95335abdcc0aadd2253d0af2f3c4f8e51141c4b9c"
    ),
    "full_body_spec_v2.json:contact_spheres": (
        "66a56e60a188735a117c68522efa92a32e80a15373481cfb29b63a48b9ec2040"
    ),
    "full_body_spec_v2.json:appearance": (
        "1ba6a9834e193c32cb8bf7d9d1fa3729af01f2a74d81f70fd3a3d2eb8bf3d3c2"
    ),
}
# Face-index sums of the repaired grip-hand export. Both the signed sum and
# the absolute sum are this value because face indices are non-negative.
_REPAIRED_FACE_SUM = {
    "full_body_spec_anthro_driver.json:plain": 301608705.0,
    "full_body_spec_anthro_driver.json:head": 657592750.0,
    "full_body_spec_anthro_driver.json:contact_spheres": 301608705.0,
    "full_body_spec_anthro_driver.json:appearance": 840819406.0,
    "full_body_spec_v2.json:plain": 300127841.0,
    "full_body_spec_v2.json:head": 656111886.0,
    "full_body_spec_v2.json:contact_spheres": 300127841.0,
    "full_body_spec_v2.json:appearance": 726160950.0,
}
# Plain-layer club meshes after the repair. Shaft, grip and head are the
# pre-repair cardinalities; the two hands are the repaired shells.
_PLAIN_CLUB_MESH_TOKENS = {
    "full_body_spec_anthro_driver.json": {
        "vmesh_club_shaft": (150, 288),
        "vmesh_club_grip": (150, 288),
        "vmesh_club_head": (5868, 11712),
        "vmesh_club_lead_hand": (23196, 46176),
        "vmesh_club_trail_hand": (18294, 36384),
    },
    "full_body_spec_v2.json": {
        "vmesh_club_shaft": (150, 288),
        "vmesh_club_grip": (150, 288),
        "vmesh_club_head": (5868, 11712),
        "vmesh_club_lead_hand": (23100, 45984),
        "vmesh_club_trail_hand": (18294, 36384),
    },
}


def _numbers(text: str) -> list[float] | None:
    try:
        return [float(token) for token in text.split()]
    except ValueError:
        return None


def _add(groups: dict[str, list[float]], key: str, values: list[float]) -> None:
    row = groups.setdefault(key, [0.0, 0.0])
    row[0] += float(np.sum(values))
    row[1] += float(np.sum(np.abs(values)))


def _flatten(
    value: Any, path: str, out: list[Any], groups: dict[str, list[float]]
) -> None:
    if isinstance(value, dict):
        for key in sorted(value):
            _flatten(value[key], f"{path}.{key}", out, groups)
    elif isinstance(value, (list, tuple)):
        out.append((path, len(value)))
        for item in value:
            _flatten(item, path, out, groups)
    elif isinstance(value, float):
        out.append((path, "float"))
        _add(groups, path, [value])
    else:
        out.append((path, repr(value)))


def _case_key(spec: str, flags: str) -> str:
    """Return the golden key for one characterization case."""
    if spec not in _SPEC_NAMES:
        raise ValueError(f"unknown visual-layer spec {spec!r}")
    if flags not in _FLAGS:
        raise ValueError(f"unknown visual-layer flags {flags!r}")
    return f"{spec}:{flags}"


def _export_case(spec: str, flags: str) -> tuple[str, dict[str, Any]]:
    """Export one case through the production MJCF entry point.

    Postcondition: the receipt carries a visual layer.
    """
    _case_key(spec, flags)
    raw = (_SPECS / spec).read_bytes()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xml, receipt = exporter.export_full_body_mjcf(raw, **_FLAGS[flags])
    if "visual_layer" not in receipt:
        raise RuntimeError(f"{_case_key(spec, flags)} export has no visual layer")
    return xml, receipt


def _non_mesh_sha256(groups: dict[str, list[float]]) -> str:
    """Digest every numeric group except the mesh aggregates."""
    payload = {key: groups[key] for key in sorted(groups) if key not in _MESH_KEYS}
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _golden_case(spec: str, flags: str) -> dict[str, Any]:
    """Load one golden fingerprint. Missing cases fail before comparison."""
    key = _case_key(spec, flags)
    document = json.loads(_GOLDEN_PATH.read_text(encoding="utf-8"))
    if key not in document:
        raise KeyError(f"visual-layer golden missing {key}")
    return document[key]


def _plain_club_mesh_tokens(spec: str) -> dict[str, tuple[int, int]]:
    """Vertex and face token counts of the plain club meshes.

    Postcondition: every face attribute is a sequence of triangles.
    """
    xml, _receipt = _export_case(spec, "plain")
    tokens: dict[str, tuple[int, int]] = {}
    for element in ElementTree.fromstring(xml).iter("mesh"):
        name = element.get("name")
        if name is None or not name.startswith("vmesh_club_"):
            continue
        vertex = element.get("vertex")
        face = element.get("face")
        if vertex is None or face is None:
            raise ValueError(f"{name} mesh is missing vertex or face data")
        face_count = len(face.split())
        if face_count % 3 != 0:
            raise ValueError(f"{name} face tokens are not triangles")
        tokens[name] = (len(vertex.split()), face_count)
    return tokens


def _fingerprint(spec: str, flags: str) -> dict[str, Any]:
    xml, receipt = _export_case(spec, flags)
    structure: list[Any] = []
    groups: dict[str, list[float]] = {}
    for element in ElementTree.fromstring(xml).iter():
        if element.tag == "inertial":
            continue  # physics mass properties; not the visual layer's output
        structure.append(element.tag)
        for key, text in sorted(element.attrib.items()):
            parsed = _numbers(text)
            structure.append((key, text if parsed is None else len(parsed)))
            if parsed:
                _add(groups, f"{element.tag}.{key}", parsed)
    _flatten(receipt["visual_layer"], "visual_layer", structure, groups)
    digest = hashlib.sha256(json.dumps(structure).encode()).hexdigest()
    return {"structure": digest, "groups": groups}


@pytest.mark.parametrize(("spec", "flags"), _CASES)
def test_visual_export_matches_golden_fingerprint(spec: str, flags: str) -> None:
    """The golden records the repaired grip hands and the #16238 non-mesh groups.

    Preconditions: ``spec`` and ``flags`` are a characterization case.
    Postcondition: non-mesh groups stay on the baseline digest, and the golden
    face-index sum and structure digest equal the live repaired export.
    """
    key = _case_key(spec, flags)
    golden = _golden_case(spec, flags)
    actual = _fingerprint(spec, flags)
    assert _non_mesh_sha256(golden["groups"]) == _BASELINE_NON_MESH_SHA256[key]
    repaired_face = _REPAIRED_FACE_SUM[key]
    assert actual["groups"]["mesh.face"] == [repaired_face, repaired_face]
    assert golden["groups"]["mesh.face"] == [repaired_face, repaired_face]
    assert actual["structure"] == golden["structure"]
    assert sorted(actual["groups"]) == sorted(golden["groups"])
    for group, sums in golden["groups"].items():
        np.testing.assert_allclose(
            actual["groups"][group], sums, rtol=1e-7, atol=1e-6, err_msg=group
        )


@pytest.mark.parametrize("spec", _SPEC_NAMES)
def test_plain_visual_club_meshes_keep_repaired_hand_cardinality(spec: str) -> None:
    """Shaft, grip and head keep their sizes; the hands use the repaired shells.

    Postcondition: the plain export's club meshes match the repaired census.
    """
    assert _plain_club_mesh_tokens(spec) == _PLAIN_CLUB_MESH_TOKENS[spec]
