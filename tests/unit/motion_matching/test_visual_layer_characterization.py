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
import xml.etree.ElementTree as ET  # nosec B405 - parses our own exporter output
from pathlib import Path
from typing import Any

import numpy as np
import pytest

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


def _fingerprint(spec: str, flags: str) -> dict[str, Any]:
    raw = (_SPECS / spec).read_bytes()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xml, receipt = exporter.export_full_body_mjcf(raw, **_FLAGS[flags])
    structure: list[Any] = []
    groups: dict[str, list[float]] = {}
    for element in ET.fromstring(xml).iter():  # nosec B314 - our own output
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
    """The exported document and visual receipt are unchanged."""
    golden = json.loads(_GOLDEN_PATH.read_text(encoding="utf-8"))[f"{spec}:{flags}"]
    actual = _fingerprint(spec, flags)
    assert actual["structure"] == golden["structure"]
    assert sorted(actual["groups"]) == sorted(golden["groups"])
    for key, sums in golden["groups"].items():
        np.testing.assert_allclose(
            actual["groups"][key], sums, rtol=1e-7, atol=1e-6, err_msg=key
        )
