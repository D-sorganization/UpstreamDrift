from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import check_doc_truth_gate

RECEIPT_REJECTED = {
    "status": "REJECTED",
    "is_physically_accepted": False,
    "outcomes": {"mujoco": {"status": "REJECTED"}},
}


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_receipt(path: Path, payload: object) -> None:
    _write(path, json.dumps(payload))


def _config(documents: list[dict[str, object]]) -> dict[str, object]:
    return {
        "version": 1,
        "documents": documents,
        "disqualifying_statuses": ["blocked", "rejected"],
        "disqualifying_release_claims": ["code_verified_only"],
        "unverified_statuses": ["claimed", "open", "partial", "unverified", "pending"],
        "path_reference_prefixes": ["src/", "tests/", "docs/"],
        "deployment_claim_patterns": [
            "production[- ]ready",
            "approved for production",
            "ready for (?:immediate )?production deployment",
            "suitable for (?:immediate )?deployment",
            "physically accepted",
            "parity (?:is )?accepted",
        ],
        "qualifier_patterns": [
            "not",
            "no longer",
            "rejected",
            "blocked",
            "code_verified_only",
            "withheld",
            "disqualified",
            "cannot",
            "never",
        ],
        "disclosure_tokens": [
            "blocked",
            "rejected",
            "code_verified_only",
            "claimed",
            "not verified",
            "not accepted",
            "withheld",
            "disqualified",
            "unverified",
        ],
    }


def _run(tmp_path: Path, config: dict[str, object]) -> int:
    config_path = tmp_path / "scripts" / "config" / "doc_truth_gate.json"
    _write(config_path, json.dumps(config))
    return check_doc_truth_gate.main(
        ["--root", str(tmp_path), "--config", str(config_path)]
    )


@pytest.mark.unit
def test_missing_document_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _config([{"path": "README.md"}])
    assert _run(tmp_path, config) == 1
    assert "README.md" in capsys.readouterr().err


@pytest.mark.unit
def test_missing_linked_receipt_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(tmp_path / "README.md", "# Readme\n\n[receipt](missing.json)\n")
    assert _run(tmp_path, _config([{"path": "README.md"}])) == 1
    assert "missing.json" in capsys.readouterr().err


@pytest.mark.unit
def test_invalid_receipt_json_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(tmp_path / "README.md", "# Readme\n\n[receipt](receipt.json)\n")
    _write(tmp_path / "receipt.json", "{not json")
    assert _run(tmp_path, _config([{"path": "README.md"}])) == 1
    assert "receipt.json" in capsys.readouterr().err


@pytest.mark.unit
def test_receipt_path_escaping_root_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_receipt(tmp_path.parent / "outside.json", {"status": "accepted"})
    _write(tmp_path / "README.md", "# Readme\n\n[receipt](../outside.json)\n")
    assert _run(tmp_path, _config([{"path": "README.md"}])) == 1
    assert "outside.json" in capsys.readouterr().err


@pytest.mark.unit
def test_rejected_receipt_with_unqualified_deployment_claim_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_receipt(tmp_path / "receipt.json", RECEIPT_REJECTED)
    _write(
        tmp_path / "README.md",
        "# Readme\n\nStatus: PRODUCTION-READY FOR DEPLOYMENT\n\n"
        "[parity receipt](receipt.json)\n",
    )
    assert _run(tmp_path, _config([{"path": "README.md"}])) == 1
    err = capsys.readouterr().err
    assert "README.md" in err
    assert "deployment" in err.lower()


@pytest.mark.unit
def test_rejected_receipt_with_qualified_claim_passes(tmp_path: Path) -> None:
    _write_receipt(tmp_path / "receipt.json", RECEIPT_REJECTED)
    _write(
        tmp_path / "README.md",
        "# Readme\n\nStatus: NOT production-ready; parity REJECTED.\n\n"
        "[parity receipt](receipt.json)\n",
    )
    assert _run(tmp_path, _config([{"path": "README.md"}])) == 0


@pytest.mark.unit
def test_blocked_receipt_requires_disclosure_near_link(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_receipt(tmp_path / "receipt.json", {"status": "blocked"})
    _write(tmp_path / "README.md", "# Readme\n\n[gate receipt](receipt.json)\n")
    assert _run(tmp_path, _config([{"path": "README.md"}])) == 1
    assert "receipt.json" in capsys.readouterr().err

    _write(
        tmp_path / "README.md",
        "# Readme\n\nThe gate receipt is blocked: [gate receipt](receipt.json)\n",
    )
    assert _run(tmp_path, _config([{"path": "README.md"}])) == 0


@pytest.mark.unit
def test_code_verified_only_release_claim_disqualifies_deployment(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_receipt(
        tmp_path / "receipt.json",
        {"release_claim": "code_verified_only", "predictive_accuracy_claim": False},
    )
    _write(
        tmp_path / "README.md",
        "# Readme\n\nAPPROVED FOR PRODUCTION DEPLOYMENT.\n\nThe claim is "
        "code_verified_only: [receipt](receipt.json)\n",
    )
    assert _run(tmp_path, _config([{"path": "README.md"}])) == 1
    assert "production" in capsys.readouterr().err.lower()


@pytest.mark.unit
def test_is_physically_accepted_false_disqualifies_parity_claim(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_receipt(
        tmp_path / "receipt.json",
        {"status": "accepted", "is_physically_accepted": False},
    )
    _write(
        tmp_path / "README.md",
        "# Readme\n\nParity accepted.\n\n[receipt](receipt.json)\n",
    )
    assert _run(tmp_path, _config([{"path": "README.md"}])) == 1
    assert "parity" in capsys.readouterr().err.lower()


@pytest.mark.unit
def test_release_status_blocked_disqualifies_deployment_claim(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_receipt(
        tmp_path / "readiness.json",
        {"release_status": "blocked", "acceptance": [{"status": "partial"}]},
    )
    _write(
        tmp_path / "README.md",
        "# Readme\n\nStatus: PRODUCTION-READY FOR DEPLOYMENT\n\n"
        "[readiness](readiness.json)\n",
    )
    assert _run(tmp_path, _config([{"path": "README.md"}])) == 1
    assert "deployment" in capsys.readouterr().err.lower()


@pytest.mark.unit
def test_cross_engine_blocked_status_requires_full_claim_downgrade(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_receipt(
        tmp_path / "cross_engine.json",
        {"status": "blocked_by_closed_unmerged_dependencies", "comparisons": []},
    )
    config = _config([{"path": "README.md"}])
    config["disqualifying_statuses"] = [
        "blocked",
        "rejected",
        "blocked_by_closed_unmerged_dependencies",
    ]
    config["deployment_claim_patterns"] = ["cross-engine validation.*\\bfull\\b"]
    _write(
        tmp_path / "README.md",
        "# Readme\n\nCross-engine validation: Full\n\n"
        "[cross engine](cross_engine.json)\n",
    )
    assert _run(tmp_path, config) == 1
    assert "full" in capsys.readouterr().err.lower()

    _write(
        tmp_path / "README.md",
        "# Readme\n\nCross-engine validation is blocked, not Full\n\n"
        "[cross engine](cross_engine.json)\n",
    )
    assert _run(tmp_path, config) == 0


@pytest.mark.unit
def test_claimed_receipt_requires_disclosure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_receipt(
        tmp_path / "matrix.json",
        {"capabilities": {"grip": {"cells": {"mujoco": {"status": "claimed"}}}}},
    )
    _write(tmp_path / "README.md", "# Readme\n\n[matrix](matrix.json)\n")
    assert _run(tmp_path, _config([{"path": "README.md"}])) == 1

    _write(
        tmp_path / "README.md",
        "# Readme\n\nThe matrix cells are claimed, not verified: [matrix](matrix.json)\n",
    )
    assert _run(tmp_path, _config([{"path": "README.md"}])) == 0


@pytest.mark.unit
def test_registry_receipt_applies_without_a_link(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_receipt(tmp_path / "receipt.json", {"status": "blocked"})
    _write(tmp_path / "README.md", "# Readme\n\nReady for production deployment.\n")
    config = _config([{"path": "README.md", "receipts": ["receipt.json"]}])
    assert _run(tmp_path, config) == 1
    assert "deployment" in capsys.readouterr().err.lower()


@pytest.mark.unit
def test_nonexistent_repo_path_reference_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(tmp_path / "README.md", "# Readme\n\nSee `src/missing/module.py`.\n")
    assert _run(tmp_path, _config([{"path": "README.md"}])) == 1
    err = capsys.readouterr().err
    assert "src/missing/module.py" in err
    assert "README.md:3" in err


@pytest.mark.unit
def test_existing_repo_path_reference_passes(tmp_path: Path) -> None:
    _write(tmp_path / "src" / "present.py", "value = 1\n")
    _write(tmp_path / "README.md", "# Readme\n\nSee `src/present.py`.\n")
    assert _run(tmp_path, _config([{"path": "README.md"}])) == 0


@pytest.mark.unit
def test_glob_path_reference_is_ignored(tmp_path: Path) -> None:
    _write(tmp_path / "README.md", "# Readme\n\nSee `tests/unit/test_*.py`.\n")
    assert _run(tmp_path, _config([{"path": "README.md"}])) == 0


@pytest.mark.unit
def test_repository_documents_pass() -> None:
    assert check_doc_truth_gate.main([]) == 0
