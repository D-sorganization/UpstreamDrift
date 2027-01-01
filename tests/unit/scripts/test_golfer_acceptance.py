"""Fail-closed post-appearance acceptance gate (#18390 panel point 5)."""

from __future__ import annotations

import json

import pytest

from scripts.showcase_frames import golfer_acceptance as gate

HEAD = "a" * 40


def _all(value: bool) -> dict[str, bool]:
    return dict.fromkeys(gate.CHECKS, value)


def test_passes_only_when_every_check_passes() -> None:
    assert gate.receipt(_all(True), HEAD, {})["result"] == "passed"


@pytest.mark.parametrize("name", gate.CHECKS)
def test_any_failed_check_fails_the_gate(name: str) -> None:
    out = gate.receipt({**_all(True), name: False}, HEAD, {})
    assert out["result"] == "failed"
    assert out["checks"][name] == "failed"


def test_unmeasured_check_is_never_a_pass() -> None:
    results = _all(True)
    del results["penetration"]
    out = gate.receipt(results, HEAD, {})
    assert out["result"] == "not run"
    assert out["checks"]["penetration"] == "not run"


def test_receipt_holds_hashes_not_paths_or_numbers(tmp_path) -> None:
    private = tmp_path / "private_name.npz"
    private.write_bytes(b"123")
    out = gate.receipt(_all(True), HEAD, {"artifact": private})
    assert len(out["sha256"]["artifact"]) == 64
    assert "private_name" not in json.dumps(out)


@pytest.mark.parametrize(
    ("results", "head"),
    [({"unknown": True}, HEAD), ({"hinge": 0.5}, HEAD), ({}, "abc")],
)
def test_rejects_contract_violations(results, head) -> None:
    with pytest.raises(ValueError):
        gate.receipt(results, head, {})
