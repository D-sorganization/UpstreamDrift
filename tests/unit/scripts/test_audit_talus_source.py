"""Source equivalence is independent of historical file identity (#18135)."""

import json
import runpy
from dataclasses import replace
from pathlib import Path

import pytest

from scripts import audit_talus_source as audit_module
from scripts.audit_talus_source import MODELS, audit_talus
from src.shared.python.core.physics_constants import GRAVITY_M_S2
from src.shared.python.opensim_parity import osim_xml_wellformedness_gate as inspector

pytestmark = pytest.mark.unit


def test_both_tali_reproduce_native_inertias_and_equivalent_size() -> None:
    audit = audit_talus()
    assert audit["matches_packaged_values"]
    assert audit["matches_receipt_spec_content"]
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
    assert not audit["matches_receipt_spec_content"]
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
    assert audit["matches_receipt_spec_content"]
    assert not audit["matches_receipt_bytes"]
    assert audit["current_sha256"]["spec"] != audit_talus()["current_sha256"]["spec"]


@pytest.mark.parametrize("count", [0, 2])
def test_one_solid_per_target(tmp_path: Path, count: int) -> None:
    spec = json.loads((MODELS / "full_body_spec_v2.json").read_bytes())
    right = next(b for b in spec["bodies"] if b["name"] == "talus_r")
    right["solids"] *= count
    path = tmp_path / "model.json"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="talus_r"):
        audit_talus(path)


@pytest.mark.parametrize("copies", [0, 1, 2])
def test_asymmetric_source_in_native_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, copies: int
) -> None:
    """Exercise the XML rotation and its inverse with all products nonzero."""
    monkeypatch.setattr(audit_module, "_ROOT", tmp_path)
    source = tmp_path / audit_module._OSIM
    source.parent.mkdir(parents=True)
    names = ["talus_l"] * copies + ["talus_r"]
    bodies = "".join(
        f'<Body name="{name}"><mass>1</mass><mass_center>1 2 3</mass_center>'
        "<inertia>4 5 6 0.1 0.2 0.3</inertia></Body>"
        for name in names
    )
    source.write_text(
        f"<Model><gravity>0 -{float(GRAVITY_M_S2)} 0</gravity><BodySet><objects>{bodies}"
        "</objects></BodySet></Model>"
    )
    if copies != 1:
        with pytest.raises(ValueError, match="talus_l"):
            audit_talus()
        return
    spec = json.loads((MODELS / "full_body_spec_v2.json").read_bytes())
    for body in spec["bodies"]:
        if body["name"] in names:
            body["solids"][0].update(
                mass_kg=1,
                com_m=[1, 2, 3],
                inertia_com_kg_m2=[[4, 0.1, 0.2], [0.1, 5, 0.3], [0.2, 0.3, 6]],
            )
    path = tmp_path / "model.json"
    path.write_text(json.dumps(spec))
    report = audit_talus(path)
    assert report["matches_packaged_values"]
    assert not report["matches_receipt_spec_content"]


@pytest.mark.parametrize("drift", [False, True])
def test_cli_status_follows_talus_fields(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], drift: bool
) -> None:
    source = inspector.inspect_osim_xml_model(audit_module._ROOT / audit_module._OSIM)
    if drift:
        bodies = tuple(
            replace(b, mass_kg=b.mass_kg + 0.01) if b.name == "talus_l" else b
            for b in source.bodies
        )
        source = replace(source, bodies=bodies)
    monkeypatch.setattr(inspector, "inspect_osim_xml_model", lambda _: source)
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(audit_module.__file__), run_name="__main__")
    assert error.value.code == int(drift)
    assert json.loads(capsys.readouterr().out)["matches_packaged_values"] is not drift
