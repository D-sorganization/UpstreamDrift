"""Characterization of ``attach_visual_layer`` before its budget split (#15029).

Each case pins the whole exported MJCF document and the visual-layer receipt:
an exact digest of the structure (element order, tags, names and every
non-numeric attribute), the exact integer tokens (mesh face indices), and a
position-weighted fingerprint of the fractional tokens compared with a tight
relative tolerance, so last-digit BLAS noise between runners cannot fail it
while any moved, added or dropped value does.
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
_FLAGS: dict[str, dict[str, Any]] = {
    "plain": {"visual": True},
    "head": {"with_head": True},
    "contact_spheres": {"visual": True, "show_contact_spheres": True},
    "appearance": {"appearance": AppearanceDocument()},
}
_Sums = tuple[float, float, float]
_GOLDEN: dict[tuple[str, str], tuple[str, int, _Sums]] = {
    ("full_body_spec_anthro_driver.json", "plain"): (
        "22024c09316354d4ff97bd7b569ef9131f5493c7adf21709ab99eb690221f022",
        49222,
        (4211.884623411008, 4760.329349654029, 836.8308587327267),
    ),
    ("full_body_spec_anthro_driver.json", "head"): (
        "ead58baae313bc4e2e3b3cd402ed039cb64793ba77c2a8676024221d07d67317",
        97664,
        (7586.006609386318, 9104.97893585394, 3228.523400028406),
    ),
    ("full_body_spec_anthro_driver.json", "contact_spheres"): (
        "998d496811bbb645e0ada3e07a28bccf142ed6f9b22ff2695bf79274e5f53aaa",
        49216,
        (4208.884623411008, 4757.32934965403, 836.4182965072702),
    ),
    ("full_body_spec_anthro_driver.json", "appearance"): (
        "48ecc6b236e96b6ec4e32faff20f0350e311705e8c0d6643123d5ea834fec38b",
        240027,
        (6941.467119634786, 17100.04645331142, 3124.8449217159723),
    ),
    ("full_body_spec_v2.json", "plain"): (
        "9c4fa68976e2c3856803520a32bc9282d0899fa04dc73553c2fc1ad6d66cb230",
        49091,
        (3024.6580125225837, 3670.213106027806, 631.344181644796),
    ),
    ("full_body_spec_v2.json", "head"): (
        "9fb945c4d7da10f8a5394e387cdf228897ba1f3bda4d854300e4ca3027deb2f8",
        97791,
        (-5320.8009642173765, 13652.700729734446, -599.260124194361),
    ),
    ("full_body_spec_v2.json", "contact_spheres"): (
        "4e9b09f51551d49996ddcf6bcd0e51b3e2d6f07193ac0c9e67b9fb374b9f7375",
        49085,
        (3021.6580125225832, 3667.213106027806, 631.0505232382508),
    ),
    ("full_body_spec_v2.json", "appearance"): (
        "f9a3d8ae0c69603d55a55e5bc1866e668da77a7fe78e46c1ccc3c81e1494b2b6",
        188605,
        (-6532.328879256366, 19342.344833326475, -7872.711799221452),
    ),
}


def _numbers(text: str) -> list[float] | None:
    try:
        return [float(token) for token in text.split()]
    except ValueError:
        return None


def _flatten(value: Any, path: str, out: list[Any], numbers: list[float]) -> None:
    if isinstance(value, dict):
        for key in sorted(value):
            _flatten(value[key], f"{path}.{key}", out, numbers)
    elif isinstance(value, (list, tuple)):
        out.append((path, len(value)))
        for item in value:
            _flatten(item, path, out, numbers)
    elif isinstance(value, float):
        out.append((path, "float"))
        numbers.append(value)
    else:
        out.append((path, repr(value)))


def _export(spec: str, flags: str) -> tuple[str, dict[str, Any]]:
    raw = (_SPECS / spec).read_bytes()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return exporter.export_full_body_mjcf(raw, **_FLAGS[flags])


def _breakdown(spec: str, flags: str) -> dict[str, list[float]]:
    """Fractional-token count and sum per ``tag.attribute``, to locate a mismatch."""
    xml, receipt = _export(spec, flags)
    table: dict[str, list[float]] = {}
    for element in ET.fromstring(xml).iter():  # nosec B314 - our own output
        for key, text in element.attrib.items():
            values = np.asarray(_numbers(text) or (), dtype=float)
            fractional = values[values != np.round(values)]
            row = table.setdefault(f"{element.tag}.{key}", [0.0, 0.0])
            row[0] += fractional.size
            row[1] += float(fractional.sum())
    table["receipt"] = [0.0, json.dumps(receipt["visual_layer"], default=str)]  # type: ignore[list-item]
    return table


def _fingerprint(spec: str, flags: str) -> tuple[str, int, _Sums]:
    xml, receipt = _export(spec, flags)
    structure: list[Any] = []
    numbers: list[float] = []
    for element in ET.fromstring(xml).iter():  # nosec B314 - our own output
        structure.append(element.tag)
        for key, text in sorted(element.attrib.items()):
            parsed = _numbers(text)
            structure.append((key, text if parsed is None else len(parsed)))
            numbers.extend(parsed or ())
    _flatten(receipt["visual_layer"], "visual_layer", structure, numbers)
    values = np.asarray(numbers)
    integral = values == np.round(values)
    structure.append(values[integral].astype(np.int64).tolist())
    digest = hashlib.sha256(json.dumps(structure).encode()).hexdigest()
    x = values[~integral]
    weights = np.arange(1, x.size + 1) / x.size
    sums = (float(x.sum()), float(np.abs(x).sum()), float(weights @ x))
    return digest, int(x.size), sums


@pytest.mark.parametrize(("spec", "flags"), sorted(_GOLDEN))
def test_visual_export_matches_golden_fingerprint(spec: str, flags: str) -> None:
    """The exported document and visual receipt are unchanged."""
    digest, count, sums = _fingerprint(spec, flags)
    golden_digest, golden_count, golden_sums = _GOLDEN[spec, flags]
    where = json.dumps(_breakdown(spec, flags), sort_keys=True)
    assert (digest, count) == (golden_digest, golden_count), where
    np.testing.assert_allclose(sums, golden_sums, rtol=1e-7, err_msg=where)
