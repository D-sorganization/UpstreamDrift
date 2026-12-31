"""Source equivalence is independent of historical file identity (#18135)."""

import json
from pathlib import Path

import pytest

from scripts.audit_talus_source import MODELS, audit_talus

pytestmark = pytest.mark.unit


def test_both_tali_reproduce_native_inertias_and_equivalent_size() -> None:
    audit = audit_talus()
    assert audit["matches_packaged_values"]
    assert audit["matches_receipt_bytes"] == (
        audit["current_sha256"] == audit["receipt_sha256"]
    )
    assert set(audit["bodies"]) == {"talus_l", "talus_r"}
    for name, maximum in (("talus_l", 0.31997096), ("talus_r", 0.32038299)):
        row = audit["bodies"][name]
        assert row["mass_kg"] == pytest.approx(0.105364827375659)
        assert max(row["diameters_m"]) == pytest.approx(maximum, abs=1e-8)
        assert min(row["radii_of_gyration_m"]) > 0.095
    json.dumps(audit, allow_nan=False)


@pytest.mark.parametrize(
    "field", ["mass_kg", "com_m", "inertia_com_kg_m2", "placement"]
)
def test_drift_cannot_pass_as_source_equivalent(tmp_path: Path, field: str) -> None:
    spec = json.loads((MODELS / "full_body_spec_v2.json").read_bytes())
    solid = next(b for b in spec["bodies"] if b["name"] == "talus_l")["solids"][0]
    if field == "mass_kg":
        solid[field] += 0.01
    elif field == "com_m":
        solid[field][0] = 0.01
    elif field == "placement":
        solid[field][0][3] = 0.01
    else:
        solid[field][0][1] = solid[field][1][0] = 0.00001
    path = tmp_path / "model.json"
    path.write_text(json.dumps(spec))
    audit = audit_talus(path)
    assert not audit["matches_packaged_values"]
    assert audit["bodies"]["talus_l"]["differences"] == [field]
    assert not audit["bodies"]["talus_r"]["differences"]


@pytest.mark.parametrize("count", [0, 2])
def test_missing_or_ambiguous_body_is_rejected(tmp_path: Path, count: int) -> None:
    spec = json.loads((MODELS / "full_body_spec_v2.json").read_bytes())
    bodies = spec["bodies"]
    left = next(b for b in bodies if b["name"] == "talus_l")
    bodies.remove(left)
    bodies.extend([left] * count)
    path = tmp_path / "model.json"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="talus_l"):
        audit_talus(path)


def test_reformatting_retains_values_but_changes_file_identity(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    path.write_bytes((MODELS / "full_body_spec_v2.json").read_bytes() + b"  ")
    audit = audit_talus(path)
    assert audit["matches_packaged_values"]
    assert not audit["matches_receipt_bytes"]
    assert audit["current_sha256"]["spec"] != audit_talus()["current_sha256"]["spec"]
