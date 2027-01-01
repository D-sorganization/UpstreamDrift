"""Capability registry schema, validator and CI check (issue #18333, epic #18332)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jsonschema
import pytest
import yaml

from scripts.capability_registry import validator
from scripts.capability_registry.validator import (
    AREAS,
    SURFACES,
    Finding,
    validate_document,
    validate_registry,
)
from scripts.check_capability_registry import main

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_REL = Path("docs/tracking/capabilities")
WORKFLOW = REPO_ROOT / ".github/workflows/ci-standard.yml"
SCHEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"


def _row(cap_id: str = "CAP-capture-001", **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": cap_id,
        "outcome": "Compare two swings",
        "area": cap_id.split("-")[1].lower(),
        "owner": "unassigned",
        "tier": "unset",
        "milestone": "unset",
        "surfaces": {"api": [], "mcp": [], "pyqt": [], "react": []},
        "tests": [],
        "science_refs": [],
        "waivers": [],
        "issues": [],
    }
    row.update(overrides)
    return row


def _internal(
    surface: str = "api",
    entry: str = "GET /api/v1/health",
    reason: str = "Operational health probe",
) -> dict[str, str]:
    return {"surface": surface, "entry": entry, "reason": reason}


def _write_area(root: Path, area: str, document: dict[str, Any]) -> Path:
    registry_dir = root / REGISTRY_REL
    registry_dir.mkdir(parents=True, exist_ok=True)
    path = registry_dir / f"{area}.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return path


def _write_registry(
    root: Path,
    *,
    capabilities: list[dict[str, Any]] | None = None,
    internal: list[dict[str, Any]] | None = None,
    area: str = "capture",
) -> Path:
    registry_dir = root / REGISTRY_REL
    for name in AREAS:
        if name == area:
            document: dict[str, Any] = {
                "capabilities": list(capabilities or []),
                "internal": list(internal or []),
            }
        else:
            document = {"capabilities": [], "internal": []}
        _write_area(root, name, document)
    return registry_dir


def _codes(findings: list[Finding]) -> set[str]:
    return {finding.code for finding in findings}


def test_committed_registry_is_valid_and_covers_every_area() -> None:
    assert validate_registry(REPO_ROOT) == []
    registry_dir = REPO_ROOT / REGISTRY_REL
    assert sorted(p.name for p in registry_dir.glob("*.yaml")) == sorted(
        f"{area}.yaml" for area in AREAS
    )
    assert AREAS == (
        "capture",
        "matching",
        "engines",
        "kinetics",
        "render",
        "report",
        "flight",
        "platform",
    )
    assert SURFACES == ("api", "mcp", "pyqt", "react")


def test_schema_is_draft_2020_12_and_forbids_a_status_field() -> None:
    schema = validator.load_schema()
    assert schema["$schema"] == SCHEMA_DRAFT
    assert schema["additionalProperties"] is False
    assert "status" not in schema["$defs"]["capability"]["properties"]
    jsonschema.Draft202012Validator.check_schema(schema)


def test_valid_row_with_all_surfaces_mapped_passes(tmp_path: Path) -> None:
    row = _row(
        surfaces={
            "api": ["GET /api/v1/swings/compare"],
            "mcp": ["compare_swings"],
            "pyqt": ["capture.comparison"],
            "react": ["/capture/compare"],
        },
        tests=["tests/unit/swing_compare/test_compare.py::test_compare"],
        science_refs=["docs/physics/BALL_FLIGHT_MODEL_DOCUMENTATION.md"],
        waivers=[18000],
        issues=[18333],
    )
    _write_registry(tmp_path, capabilities=[row], internal=[_internal()])
    assert validate_registry(tmp_path) == []


@pytest.mark.parametrize(
    ("mutate", "expected_code"),
    [
        (lambda rows: rows[0].pop("outcome"), "malformed_row"),
        (lambda rows: rows[0].update(outcome="   "), "malformed_row"),
        (lambda rows: rows[0].update(owner=""), "malformed_value"),
        (lambda rows: rows[0].update(tier="tier-9"), "invalid_value"),
        (lambda rows: rows.append(_row()), "duplicate_id"),
        (lambda rows: rows[0]["surfaces"].update(cli=[]), "unknown_surface"),
        (lambda rows: rows[0].update(status="wired"), "status_field"),
        (
            lambda rows: rows[0]["surfaces"].update(api=["not-a-route"]),
            "malformed_value",
        ),
        (
            lambda rows: rows[0]["surfaces"].update(api=["GET /a", "GET /a"]),
            "duplicate_entry",
        ),
        (lambda rows: rows[0].update(waivers=["18333"]), "malformed_value"),
        (lambda rows: rows[0].update(id="capture-001"), "malformed_id"),
        (lambda rows: rows[0].update(id="CAP-matching-001"), "id_area_mismatch"),
        (lambda rows: rows[0].update(area="matching"), "area_mismatch"),
    ],
)
def test_malformed_capability_row_fails(
    tmp_path: Path, mutate: Any, expected_code: str
) -> None:
    rows = [_row()]
    mutate(rows)
    _write_registry(tmp_path, capabilities=rows)
    findings = validate_registry(tmp_path)
    assert expected_code in _codes(findings), findings


@pytest.mark.parametrize(
    ("item", "expected_code"),
    [
        ({"surface": "api", "entry": "GET /api/v1/health"}, "missing_reason"),
        (_internal(reason="   "), "missing_reason"),
        (_internal(surface="cli"), "unknown_surface"),
        (_internal(entry=""), "malformed_value"),
        ({**_internal(), "status": "wired"}, "status_field"),
        ({**_internal(), "note": "extra"}, "unknown_key"),
    ],
)
def test_invalid_internal_entry_fails(
    tmp_path: Path, item: dict[str, Any], expected_code: str
) -> None:
    _write_registry(tmp_path, internal=[item])
    findings = validate_registry(tmp_path)
    assert expected_code in _codes(findings), findings


def test_document_level_contract_without_a_repository() -> None:
    document = {"capabilities": [_row(status="declared")], "internal": []}
    findings = validate_document(document, area="capture", source="capture.yaml")
    assert [finding.code for finding in findings] == ["status_field"]
    assert findings[0].path == "capabilities[0].status"


def test_top_level_status_and_unknown_keys_are_rejected(tmp_path: Path) -> None:
    _write_area(
        tmp_path,
        "capture",
        {"capabilities": [], "internal": [], "status": "wired", "extra": 1},
    )
    for name in AREAS:
        if name != "capture":
            _write_area(tmp_path, name, {"capabilities": [], "internal": []})
    findings = validate_registry(tmp_path)
    by_path = {finding.path: finding.code for finding in findings}
    assert by_path["status"] == "status_field"
    assert by_path["extra"] == "unknown_key"


def test_missing_and_unknown_area_files_fail(tmp_path: Path) -> None:
    registry_dir = _write_registry(tmp_path)
    (registry_dir / "flight.yaml").unlink()
    (registry_dir / "extra.yaml").write_text("capabilities: []\n", encoding="utf-8")
    findings = validate_registry(tmp_path)
    assert "missing_area_file" in _codes(findings)
    assert "unknown_area_file" in _codes(findings)


def test_missing_registry_directory_and_invalid_yaml_fail(tmp_path: Path) -> None:
    assert _codes(validate_registry(tmp_path)) == {"missing_registry_dir"}
    registry_dir = _write_registry(tmp_path)
    (registry_dir / "capture.yaml").write_text("capabilities: [\n", encoding="utf-8")
    assert "invalid_yaml" in _codes(validate_registry(tmp_path))


def test_duplicate_ids_are_rejected_across_area_files(tmp_path: Path) -> None:
    _write_registry(tmp_path, capabilities=[_row()], area="capture")
    _write_area(
        tmp_path,
        "matching",
        {"capabilities": [_row()], "internal": []},
    )
    findings = validate_registry(tmp_path)
    assert "duplicate_id" in _codes(findings)


def test_internal_entries_must_be_unique_and_disjoint_from_mappings(
    tmp_path: Path,
) -> None:
    row = _row(
        surfaces={
            "api": ["GET /api/v1/health"],
            "mcp": [],
            "pyqt": [],
            "react": [],
        }
    )
    _write_registry(tmp_path, capabilities=[row], internal=[_internal(), _internal()])
    codes = _codes(validate_registry(tmp_path))
    assert {"duplicate_internal_entry", "entry_mapped_and_internal"} <= codes


def test_cli_passes_on_valid_registry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_registry(tmp_path)
    assert main(["--repo-root", str(tmp_path)]) == 0
    assert "capability registry check passed" in capsys.readouterr().out


def test_cli_fails_and_reports_finding(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_registry(tmp_path, capabilities=[_row(status="wired")])
    assert main(["--repo-root", str(tmp_path)]) == 1
    captured = capsys.readouterr()
    assert "[status_field]" in captured.err
    assert "capabilities[0].status" in captured.err
    assert captured.out == ""


def test_ci_standard_runs_registry_check_for_registry_changes() -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["repo-structure-gates"]["steps"]
    names = [step.get("name", "") for step in steps]
    check_index = names.index("Capability Registry Validation")
    install_index = names.index("Install capability registry validator dependencies")
    assert install_index < check_index
    assert "scripts/check_capability_registry.py" in steps[check_index]["run"]
    assert "jsonschema==4.26.0" in steps[install_index]["run"]
    detect = next(
        step["run"]
        for step in workflow["jobs"]["changed-paths"]["steps"]
        if step.get("id") == "detect"
    )
    arm_start = detect.index("docs/tracking/capabilities/*)")
    arm = detect[arm_start : detect.index(";;", arm_start)]
    assert "code=true" in arm
    assert "docs/* |" in detect
