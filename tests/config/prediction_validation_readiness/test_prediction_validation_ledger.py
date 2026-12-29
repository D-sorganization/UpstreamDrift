"""CI gate for the Measured Prediction Loop readiness ledger (epic #17175).

``src/config/prediction_validation_readiness.json`` reuses the readiness-ledger
contract of ``src.config.industrial_readiness_loader`` unchanged. These tests
add the epic-specific rules:
    1. All sixteen work packages are tracked, as ``M1`` to ``M16``
    2. Every dependency resolves to a tracked child or the epic itself;
       dependencies on other epics are stated in the plan text
    3. The ``prerequisites`` block tracks every audit finding on the
       prediction path, and ``ready`` is refused while one is open
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from src.config.industrial_readiness_loader import (
    PREDICTION_VALIDATION_LEDGER_PATH,
    REPO_ROOT,
    IndustrialReadinessLedger,
    ReadinessLedgerError,
)

from src.shared.python.prediction_validation.errors import PrerequisiteError
from src.shared.python.prediction_validation.prerequisites import (
    DEFAULT_LEDGER_PATH,
    load_prerequisites,
    validate_release_gate,
)

pytestmark = pytest.mark.unit

EPIC = 17175

#: Work packages MPL-1 to MPL-16, in issue order.
EPIC_CHILDREN = frozenset(range(17176, 17192))


@pytest.fixture(scope="module")
def ledger() -> IndustrialReadinessLedger:
    """The committed ledger, loaded once per module."""
    return IndustrialReadinessLedger.load(PREDICTION_VALIDATION_LEDGER_PATH)


@pytest.fixture(scope="module")
def raw_ledger() -> dict[str, Any]:
    """The committed ledger as raw JSON, for mutation-based contract tests."""
    return json.loads(PREDICTION_VALIDATION_LEDGER_PATH.read_text(encoding="utf-8"))


def _write(tmp_path: Path, payload: dict[str, Any]) -> Path:
    path = tmp_path / "prediction_validation_readiness.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_gate_and_loader_read_the_same_file() -> None:
    assert PREDICTION_VALIDATION_LEDGER_PATH.resolve() == DEFAULT_LEDGER_PATH


def test_ledger_is_for_the_epic(ledger: IndustrialReadinessLedger) -> None:
    assert ledger.epic == EPIC
    assert ledger.acceptance


def test_every_work_package_is_tracked_in_order(
    ledger: IndustrialReadinessLedger,
) -> None:
    assert {item.issue for item in ledger.queue} == EPIC_CHILDREN
    assert [item.key for item in ledger.queue] == [f"M{n}" for n in range(1, 17)]
    assert [item.issue for item in ledger.queue] == sorted(EPIC_CHILDREN)


def test_every_referenced_path_exists(ledger: IndustrialReadinessLedger) -> None:
    missing = [
        path for path in ledger.referenced_paths() if not (REPO_ROOT / path).exists()
    ]
    assert not missing, f"ledger references missing paths: {missing}"


def test_dependencies_resolve_to_tracked_work(
    ledger: IndustrialReadinessLedger,
) -> None:
    tracked = EPIC_CHILDREN | {EPIC}
    for item in ledger.queue:
        assert item.issue not in item.depends_on, f"{item.key} depends on itself"
        dangling = [dep for dep in item.depends_on if dep not in tracked]
        assert not dangling, f"{item.key} depends on untracked issues {dangling}"


def test_release_status_is_blocked_while_work_is_open(
    ledger: IndustrialReadinessLedger,
) -> None:
    if ledger.open_items or not all(c.is_met for c in ledger.acceptance):
        assert ledger.release_status == "blocked"


def test_committed_ledger_passes_the_prerequisite_gate(
    raw_ledger: dict[str, Any],
) -> None:
    validate_release_gate(raw_ledger)


def test_resolved_prerequisite_tests_exist() -> None:
    missing = [
        (entry.finding, path)
        for entry in load_prerequisites()
        for path in entry.tests
        if not (REPO_ROOT / path).is_file()
    ]
    assert not missing, f"prerequisite tests missing from the tree: {missing}"


def test_ready_with_an_open_prerequisite_is_refused(
    raw_ledger: dict[str, Any],
) -> None:
    payload = copy.deepcopy(raw_ledger)
    payload["release_status"] = "ready"
    entry = payload["prerequisites"][0]
    entry["status"] = "open"
    with pytest.raises(PrerequisiteError, match="may not be 'ready'"):
        validate_release_gate(payload)


def test_ready_with_open_queue_items_is_refused_by_the_loader(
    tmp_path: Path, raw_ledger: dict[str, Any]
) -> None:
    payload = copy.deepcopy(raw_ledger)
    payload["release_status"] = "ready"
    with pytest.raises(ReadinessLedgerError, match="may not be 'ready'"):
        IndustrialReadinessLedger.load(_write(tmp_path, payload))


def test_a_missing_finding_is_refused(raw_ledger: dict[str, Any]) -> None:
    payload = copy.deepcopy(raw_ledger)
    removed = payload["prerequisites"].pop()
    with pytest.raises(PrerequisiteError, match=removed["finding"]):
        validate_release_gate(payload)


def test_a_resolved_finding_without_a_sha_is_refused(
    raw_ledger: dict[str, Any],
) -> None:
    payload = copy.deepcopy(raw_ledger)
    entry = next(e for e in payload["prerequisites"] if e["status"] == "resolved")
    entry["merge_sha"] = None
    with pytest.raises(PrerequisiteError, match="merge_sha"):
        validate_release_gate(payload)


def test_hidden_open_work_is_refused(
    tmp_path: Path, raw_ledger: dict[str, Any]
) -> None:
    payload = copy.deepcopy(raw_ledger)
    # A merged entry needs no blocker, so the hidden one has to be open work.
    hidden = next(e["issue"] for e in payload["queue"] if e["status"] == "open")
    for criterion in payload["acceptance"]:
        criterion["blockers"] = [n for n in criterion["blockers"] if n != hidden]
        if not criterion["blockers"]:
            criterion["status"] = "met"
    with pytest.raises(ReadinessLedgerError, match="absent from every acceptance"):
        IndustrialReadinessLedger.load(_write(tmp_path, payload))
