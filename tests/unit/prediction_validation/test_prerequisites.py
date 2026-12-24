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
from src.shared.python.prediction_validation.errors import PrerequisiteError
from src.shared.python.prediction_validation.prerequisites import (
    REQUIRED_FINDINGS,
    Prerequisite,
    blockers_for,
    load_plant_findings,
    load_prerequisites,
    open_findings,
    plant_blockers,
    validate_release_gate,
)

pytestmark = pytest.mark.unit

_SHA = "a" * 40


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
        "plant_findings": {"plant-1": ["UD-Q-02"], "plant-2": []},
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


def test_the_ledger_maps_plants_to_findings(tmp_path: Path) -> None:
    found = load_plant_findings(_write(tmp_path, _document()))
    assert found == {"plant-1": ("UD-Q-02",), "plant-2": ()}
    committed = load_plant_findings()
    assert committed["grip_driven_shaft_outcome_chain"] == ("UD-A-02", "UD-L-19")
    assert committed["manufactured-test-plant"] == ()


@pytest.mark.parametrize(
    "block",
    [None, {}, [], {"p": "UD-A-02"}, {"p": [1]}, {" ": []}, {"p": ["UD-Z-99"]}],
)
def test_a_malformed_plant_mapping_is_refused(tmp_path: Path, block: object) -> None:
    document = _document() | {"plant_findings": block}
    with pytest.raises(PrerequisiteError):
        load_plant_findings(_write(tmp_path, document))
    with pytest.raises(PrerequisiteError):
        validate_release_gate(document)


def test_a_plant_can_add_a_finding_and_never_remove_one() -> None:
    chain = "grip_driven_shaft_outcome_chain"
    # UD-L-19 is open in the committed ledger, and the plant object is silent.
    (mapped,) = plant_blockers(chain, ())
    assert mapped.startswith("UD-L-19")
    more = plant_blockers(chain, ("UD-L-19", "UD-A-10"))
    assert [item[:7] for item in more] == ["UD-L-19", "UD-A-10"]
    assert plant_blockers("manufactured-test-plant", ()) == ()
    assert plant_blockers("manufactured-test-plant", ("UD-X-99",)) != ()


def test_a_plant_the_ledger_does_not_know_is_blocked() -> None:
    assert "not in the prerequisite ledger" in plant_blockers("renamed", ())[0]
    with pytest.raises(PrerequisiteError, match="sequence"):
        plant_blockers("manufactured-test-plant", "UD-A-02")
