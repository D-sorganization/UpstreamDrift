"""Prerequisite gate of the Measured Prediction Loop (MPL-3, issue #17178).

Every refusal is exercised by mutating a copy of a minimal, valid ledger
document written through ``tmp_path``.
"""

from __future__ import annotations

import copy
import json
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest
from src.shared.python.physics.impact_model import ImpactModelType
from src.shared.python.prediction_validation import outcome_chain
from src.shared.python.prediction_validation.errors import PrerequisiteError
from src.shared.python.prediction_validation.prerequisites import (
    REQUIRED_FINDINGS,
    Prerequisite,
    blockers_for,
    load_plant_rules,
    load_prerequisites,
    open_findings,
    path_blockers,
    plant_blockers,
    plant_rules_digest,
    validate_release_gate,
)

pytestmark = pytest.mark.unit

_SHA = "a" * 40
CHAIN = "grip_driven_shaft_outcome_chain"
RUST_FLIGHT = "physics.ball_simulator.BallFlightSimulator"


def _entry(finding: str, status: str = "resolved") -> dict[str, Any]:
    resolved = status == "resolved"
    return {
        "finding": finding,
        "title": f"Title of {finding}",
        "status": status,
        "fix_reference": "PR #1" if resolved else None,
        "merge_sha": _SHA if resolved else None,
        "tests": ["tests/unit/example.py"] if resolved else [],
        "note": "Synthetic fixture.",
    }


def _document(release_status: str = "blocked") -> dict[str, Any]:
    return {
        "release_status": release_status,
        "plant_findings": {"plant-1": ["UD-Q-02"]},
        "stage_findings": {"model-1": ["UD-A-10"]},
        "refused_plants": {"plant-2": "Fixture plant."},
        "prerequisites": [_entry(finding) for finding in REQUIRED_FINDINGS],
    }


def _write(tmp_path: Path, document: object) -> Path:
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_the_audit_findings_on_the_prediction_path_are_required() -> None:
    assert set(REQUIRED_FINDINGS) == {
        "UD-A-02",
        "UD-A-10",
        "UD-C-01",
        "UD-Q-02",
        "UD-G-01",
        "UD-H-02",
        "UD-C-23",
        "UD-L-19",
    }


def test_loading_returns_frozen_records(tmp_path: Path) -> None:
    loaded = load_prerequisites(_write(tmp_path, _document()))

    assert tuple(item.finding for item in loaded) == REQUIRED_FINDINGS
    assert isinstance(loaded[0], Prerequisite)
    assert loaded[0].tests == ("tests/unit/example.py",)
    with pytest.raises(FrozenInstanceError):
        loaded[0].status = "open"  # type: ignore[misc]


def test_default_path_is_the_committed_ledger() -> None:
    tracked = {item.finding for item in load_prerequisites()}
    assert tracked == set(REQUIRED_FINDINGS)


def test_open_findings_lists_only_open_entries(tmp_path: Path) -> None:
    document = _document()
    document["prerequisites"][2] = _entry("UD-Q-02", "open")

    loaded = load_prerequisites(_write(tmp_path, document))

    assert open_findings(loaded) == ("UD-Q-02",)


def test_blockers_name_open_and_untracked_findings(tmp_path: Path) -> None:
    document = _document()
    document["prerequisites"][2] = _entry("UD-Q-02", "open")
    loaded = load_prerequisites(_write(tmp_path, document))

    blockers = blockers_for(("UD-A-02", "UD-Q-02", "UD-Z-99"), loaded)

    assert len(blockers) == 2
    assert "UD-Q-02" in blockers[0] and "open" in blockers[0]
    assert "UD-Z-99" in blockers[1] and "not tracked" in blockers[1]


def test_blockers_are_empty_when_every_required_finding_is_resolved(
    tmp_path: Path,
) -> None:
    loaded = load_prerequisites(_write(tmp_path, _document()))

    assert blockers_for(REQUIRED_FINDINGS, loaded) == ()


def test_blockers_default_to_the_committed_ledger() -> None:
    assert blockers_for(("UD-Z-99",))[0].startswith("UD-Z-99")


def test_a_bare_string_of_ids_is_refused() -> None:
    with pytest.raises(PrerequisiteError, match="sequence of finding ids"):
        blockers_for("UD-A-02", ())


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("status", "done", "status"),
        ("finding", "", "finding"),
        ("title", 3, "title"),
        ("note", " ", "note"),
        ("fix_reference", 17, "fix_reference"),
        ("merge_sha", "abc123", "merge_sha"),
        ("merge_sha", None, "merge_sha"),
        ("tests", [], "tests"),
        ("tests", "tests/unit/example.py", "tests"),
        ("fix_reference", None, "fix_reference"),
    ],
)
def test_malformed_resolved_entry_is_refused(
    tmp_path: Path, field: str, value: object, match: str
) -> None:
    document = _document()
    document["prerequisites"][0][field] = value

    with pytest.raises(PrerequisiteError, match=match):
        load_prerequisites(_write(tmp_path, document))
    with pytest.raises(PrerequisiteError, match=match):
        validate_release_gate(document)


@pytest.mark.parametrize("change", ["missing_key", "extra_key"])
def test_entry_keys_are_exact(tmp_path: Path, change: str) -> None:
    document = _document()
    if change == "missing_key":
        del document["prerequisites"][0]["note"]
    else:
        document["prerequisites"][0]["waived"] = True

    with pytest.raises(PrerequisiteError, match="keys"):
        load_prerequisites(_write(tmp_path, document))


@pytest.mark.parametrize(
    "document",
    [[], {}, {"prerequisites": []}, {"prerequisites": {}}, {"prerequisites": [1]}],
)
def test_malformed_block_is_refused(tmp_path: Path, document: object) -> None:
    with pytest.raises(PrerequisiteError):
        load_prerequisites(_write(tmp_path, document))


def test_unreadable_ledger_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "ledger.json"
    with pytest.raises(PrerequisiteError, match="cannot read"):
        load_prerequisites(path)
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(PrerequisiteError, match="cannot read"):
        load_prerequisites(path)


def test_gate_accepts_ready_when_every_finding_is_resolved() -> None:
    validate_release_gate(_document("ready"))


def test_gate_accepts_blocked_with_an_open_finding() -> None:
    document = _document()
    document["prerequisites"][5] = _entry("UD-C-23", "open")

    validate_release_gate(document)


def test_gate_refuses_ready_with_an_open_finding() -> None:
    document = _document("ready")
    document["prerequisites"][5] = _entry("UD-C-23", "open")

    with pytest.raises(PrerequisiteError, match="UD-C-23"):
        validate_release_gate(document)


@pytest.mark.parametrize("finding", REQUIRED_FINDINGS)
def test_gate_refuses_a_missing_finding(finding: str) -> None:
    document = _document()
    document["prerequisites"] = [
        entry for entry in document["prerequisites"] if entry["finding"] != finding
    ]

    with pytest.raises(PrerequisiteError, match=finding):
        validate_release_gate(document)


def test_gate_refuses_a_duplicated_finding(tmp_path: Path) -> None:
    document = _document()
    document["prerequisites"].append(copy.deepcopy(document["prerequisites"][0]))

    with pytest.raises(PrerequisiteError, match="duplicate"):
        validate_release_gate(document)
    with pytest.raises(PrerequisiteError, match="duplicate"):
        load_prerequisites(_write(tmp_path, document))


def test_the_ledger_maps_plants_and_stages_to_findings(tmp_path: Path) -> None:
    found = load_plant_rules(_write(tmp_path, _document()))
    assert found.plant_findings == {"plant-1": ("UD-Q-02",)}
    assert found.stage_findings == {"model-1": ("UD-A-10",)}
    assert found.refused_plants == {"plant-2": "Fixture plant."}
    committed = load_plant_rules()
    assert committed.plant_findings == {CHAIN: ("UD-A-02", "UD-L-19")}
    assert set(committed.refused_plants) == {"manufactured-test-plant"}


@pytest.mark.parametrize("name", ["plant_findings", "stage_findings"])
@pytest.mark.parametrize(
    "block",
    [
        None,
        {},
        [],
        {"p": "UD-A-02"},
        {"p": []},
        {"p": [1]},
        {" ": ["UD-A-02"]},
        {"p": ["UD-Z-99"]},
    ],
)
def test_a_malformed_mapping_is_refused(
    tmp_path: Path, name: str, block: object
) -> None:
    document = _document() | {name: block}
    with pytest.raises(PrerequisiteError):
        load_plant_rules(_write(tmp_path, document))
    with pytest.raises(PrerequisiteError):
        validate_release_gate(document)


@pytest.mark.parametrize("block", [None, {}, {"p": ""}, {"p": 1}, {"plant-1": "Both."}])
def test_a_malformed_refusal_is_refused(tmp_path: Path, block: object) -> None:
    with pytest.raises(PrerequisiteError):
        load_plant_rules(_write(tmp_path, _document() | {"refused_plants": block}))


def test_a_plant_can_add_a_finding_and_never_remove_one() -> None:
    # UD-L-19 is open in the committed ledger, and the plant object is silent.
    (mapped,) = plant_blockers(CHAIN, ())
    assert mapped.startswith("UD-L-19")
    more = plant_blockers(CHAIN, ("UD-L-19", "UD-A-10"))
    assert [item[:7] for item in more] == ["UD-L-19", "UD-A-10"]


def test_a_stage_brings_its_findings_under_any_plant_id() -> None:
    for plant in (CHAIN, "manufactured-test-plant", "renamed"):
        found = path_blockers(plant, (), (RUST_FLIGHT,))
        assert any(item.startswith("UD-A-10") for item in found)
        assert found == plant_blockers(plant, (), (RUST_FLIGHT,))[-len(found) :]
    assert path_blockers("renamed", (), ("another.model",)) == ()


def test_the_models_with_findings_are_the_ones_the_chain_names() -> None:
    # A renamed stage would otherwise lose its findings without a word.
    source = Path(outcome_chain.__file__).read_text(encoding="utf-8")
    impact = f"physics.impact_model.{ImpactModelType.RIGID_BODY.name.lower()}"
    for model in load_plant_rules().stage_findings:
        assert model == impact or f'"{model}"' in source


def test_a_manufactured_plant_supports_no_physical_claim_but_may_predict() -> None:
    (reason,) = plant_blockers("manufactured-test-plant", ())
    assert "never support a physical claim" in reason
    assert path_blockers("manufactured-test-plant", (), ()) == ()


def test_a_plant_the_ledger_does_not_know_is_blocked() -> None:
    assert "not in the prerequisite ledger" in plant_blockers("renamed", ())[0]
    with pytest.raises(PrerequisiteError, match="sequence"):
        plant_blockers("manufactured-test-plant", "UD-A-02")


# --- the digest that a seal and a scorecard name ------------------------------------


def _digest(tmp_path: Path, document: object, *declared: str) -> str:
    path = _write(tmp_path, document)
    return plant_rules_digest("plant-1", declared, ("model-1",), path)


@pytest.mark.parametrize("finding", ["UD-Q-02", "UD-A-10", "UD-C-23"])
@pytest.mark.parametrize(
    "change",
    [
        {"status": "open"},
        {"merge_sha": "b" * 40},
        {"tests": ["tests/unit/other.py"]},
        {"fix_reference": "PR #2"},
    ],
)
def test_the_digest_covers_the_state_of_every_finding_on_the_path(
    tmp_path: Path, finding: str, change: dict[str, Any]
) -> None:
    # On the path by plant id, by stage model and by the plant's own declaration.
    document = _document()
    before = _digest(tmp_path, document, "UD-C-23")
    for entry in document["prerequisites"]:
        if entry["finding"] == finding:
            entry.update(change)
    assert _digest(tmp_path, document, "UD-C-23") != before


def test_the_digest_covers_what_the_ledger_says_about_the_plant(tmp_path: Path) -> None:
    refused = _document()
    del refused["plant_findings"]["plant-1"]
    refused["plant_findings"]["plant-3"] = ["UD-Q-02"]
    unknown = copy.deepcopy(refused)
    refused["refused_plants"]["plant-1"] = "Fixture reason."
    mapped = _document()
    mapped["plant_findings"]["plant-1"].append("UD-G-01")
    found = [_digest(tmp_path, d) for d in (_document(), refused, unknown, mapped)]
    assert len(set(found)) == 4


def test_the_digest_ignores_what_does_not_concern_the_plant(tmp_path: Path) -> None:
    document = _document()
    before = _digest(tmp_path, document)
    for entry in document["prerequisites"]:
        entry["note"] = "Reworded."
        if entry["finding"] == "UD-L-19":
            entry.update(status="open", merge_sha=None)
    document["plant_findings"]["plant-3"] = ["UD-L-19"]
    document["stage_findings"]["model-3"] = ["UD-L-19"]
    document["refused_plants"]["plant-4"] = "Fixture reason."
    assert _digest(tmp_path, document) == before


def test_the_digest_names_a_declared_finding_the_ledger_does_not_track(
    tmp_path: Path,
) -> None:
    document = _document()
    assert _digest(tmp_path, document, "UD-Z-99") != _digest(tmp_path, document)
    with pytest.raises(PrerequisiteError, match="sequence"):
        plant_rules_digest("plant-1", "UD-A-02", ())
