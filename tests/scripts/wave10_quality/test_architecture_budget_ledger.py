"""Unit tests for the architecture-budget removal ledger helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.scripts.wave10_quality import _budget_ledger as ledger

_A = ("src/a.py", "f", "function-lines")
_B = ("src/b.py", "C.g", "parameters")
_C = ("src/c.py", "h", "function-lines")


def _baseline(tmp_path: Path, rows: list[str]) -> Path:
    path = tmp_path / "baseline.tsv"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def _fragment(directory: Path, name: str, payload: object) -> None:
    directory.mkdir(exist_ok=True)
    (directory / name).write_text(json.dumps(payload), encoding="utf-8")


def _row(key: tuple[str, str, str], cohort: str = "-") -> str:
    return "\t".join((*key, cohort))


@pytest.mark.unit
def test_baseline_splits_wave0_cohort(tmp_path: Path) -> None:
    path = _baseline(tmp_path, [_row(_A, "wave0"), _row(_B)])
    keys, wave0 = ledger.load_baseline(path)
    assert keys == {_A, _B}
    assert wave0 == {_A}


@pytest.mark.unit
@pytest.mark.parametrize(
    "rows",
    [
        [_row(_A), _row(_A)],
        ["src/a.py\tf\tfunction-lines"],
        [_row(_A, "wave9")],
        ["src/a.py\t \tfunction-lines\t-"],
    ],
)
def test_baseline_rejects_malformed_rows(tmp_path: Path, rows: list[str]) -> None:
    with pytest.raises(ValueError):
        ledger.load_baseline(_baseline(tmp_path, rows))


@pytest.mark.unit
def test_two_fragments_compose_without_shared_state(tmp_path: Path) -> None:
    """Two waiver PRs each add one file; the merged result needs no edit."""
    removals = tmp_path / "removals"
    _fragment(removals, "101-a.json", {"issue": 101, "reason": "r", "removed": [_A]})
    _fragment(removals, "102-b.json", {"issue": 102, "reason": "r", "removed": [_B]})
    owners = ledger.load_removals(removals)
    assert owners == {_A: "101-a.json", _B: "102-b.json"}
    assert ledger.expected_live_keys(frozenset({_A, _B, _C}), owners) == {_C}


@pytest.mark.unit
def test_missing_removals_directory_means_no_removals(tmp_path: Path) -> None:
    assert ledger.load_removals(tmp_path / "absent") == {}


@pytest.mark.unit
def test_key_claimed_by_two_fragments_is_rejected(tmp_path: Path) -> None:
    removals = tmp_path / "removals"
    _fragment(removals, "101-a.json", {"issue": 101, "reason": "r", "removed": [_A]})
    _fragment(removals, "102-a.json", {"issue": 102, "reason": "r", "removed": [_A]})
    with pytest.raises(ValueError, match="removed by both"):
        ledger.load_removals(removals)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "payload"),
    [
        ("101-a.json", [_A]),
        ("101-a.json", {"issue": "101", "reason": "r", "removed": [_A]}),
        ("101-a.json", {"issue": True, "reason": "r", "removed": [_A]}),
        ("999-a.json", {"issue": 101, "reason": "r", "removed": [_A]}),
        ("101-a.json", {"issue": 101, "reason": " ", "removed": [_A]}),
        ("101-a.json", {"issue": 101, "reason": "r", "removed": []}),
        ("101-a.json", {"issue": 101, "reason": "r", "removed": [["a", "b"]]}),
    ],
)
def test_malformed_fragment_is_rejected(
    tmp_path: Path, name: str, payload: object
) -> None:
    removals = tmp_path / "removals"
    _fragment(removals, name, payload)
    with pytest.raises(ValueError):
        ledger.load_removals(removals)


@pytest.mark.unit
def test_fragment_cannot_remove_a_key_outside_the_baseline() -> None:
    with pytest.raises(ValueError, match="absent from the baseline"):
        ledger.expected_live_keys(frozenset({_A}), {_B: "101-b.json"})


@pytest.mark.unit
def test_digest_is_order_independent() -> None:
    assert ledger.keys_digest([_A, _B]) == ledger.keys_digest([_B, _A])
    assert ledger.keys_digest([_A]) != ledger.keys_digest([_A, _B])


@pytest.mark.unit
def test_fragment_template_is_valid_json_listing_keys() -> None:
    body = json.loads(ledger.fragment_template({_B, _A}))
    assert body["removed"] == [list(_A), list(_B)]
