"""Severity gate must report its own failures as exit 2, never as a finding (#17903).

Exit 1 means "blocked by an advisory"; a crash on bad input or a missing scorer
also exits 1 unless it is converted to the check-failed code.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from scripts.ci import check_pip_audit_severity as gate

pytestmark = pytest.mark.unit

# PYSEC-2026-4322 (brotli), published with a CVSS v4 vector only.
V4_VECTOR = "CVSS:4.0/AV:N/AC:L/AT:P/PR:N/UI:N/VC:H/VI:H/VA:H/SC:N/SI:N/SA:N"


def _report(tmp_path: Path, vulns: Any) -> Path:
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(
            {"dependencies": [{"name": "brotli", "version": "1.2.0", "vulns": vulns}]}
        ),
        encoding="utf-8",
    )
    return path


def _run(tmp_path: Path, report: Path) -> int:
    waivers = tmp_path / "waivers.json"
    waivers.write_text(
        json.dumps({"schema_version": 1, "waivers": []}), encoding="utf-8"
    )
    return gate.main(["--audit-report", str(report), "--waiver-file", str(waivers)])


@pytest.mark.parametrize("scorer", [gate.cvss_v3_base_score, gate.cvss_v4_base_score])
@pytest.mark.parametrize(
    "vector", [True, False, 9.2, float("nan"), float("inf"), None, b"CVSS:4.0", "  "]
)
def test_scorers_refuse_non_string_and_blank_vectors(scorer: Any, vector: Any) -> None:
    with pytest.raises(gate.ContractError):
        scorer(vector)


def test_missing_cvss_package_exits_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setitem(sys.modules, "cvss", None)
    record = {"severity": [{"type": "CVSS_V4", "score": V4_VECTOR}]}
    monkeypatch.setattr(gate, "fetch_advisory", lambda *_a, **_k: record)

    assert _run(tmp_path, _report(tmp_path, [{"id": "PYSEC-2026-4322"}])) == 2
    assert "cvss==3.6" in capsys.readouterr().err


@pytest.mark.parametrize(
    "vulns",
    [
        5,
        True,
        "PYSEC-2026-4322",
        {"id": "PYSEC-2026-4322"},
        [{"id": "PYSEC-2026-4322", "fix_versions": 1}],
        [{"id": "PYSEC-2026-4322", "aliases": True}],
    ],
)
def test_wrong_typed_report_fields_exit_2(tmp_path: Path, vulns: Any) -> None:
    """A wrong-typed field must not crash (exit 1) or silently read as clean."""
    assert _run(tmp_path, _report(tmp_path, vulns)) == 2


@pytest.mark.parametrize("vulns", [None, []])
def test_absent_vulns_stay_clean(tmp_path: Path, vulns: Any) -> None:
    assert _run(tmp_path, _report(tmp_path, vulns)) == 0


def _run_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record: dict[str, Any]
) -> int:
    monkeypatch.setattr(gate, "fetch_advisory", lambda *_a, **_k: record)
    return _run(tmp_path, _report(tmp_path, [{"id": "PYSEC-2026-4322"}]))


@pytest.mark.parametrize("label", ["LOW", "HIGH"])
@pytest.mark.parametrize(
    "severity",
    [
        False,
        True,
        0,
        5,
        "",
        "HIGH",
        {},
        {"type": "CVSS_V4", "score": V4_VECTOR},
        ["HIGH"],
        [None],
    ],
)
def test_wrong_typed_osv_severity_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, severity: Any, label: str
) -> None:
    """A source label must not stand in for a severity list the gate cannot read."""
    record = {"severity": severity, "database_specific": {"severity": label}}

    assert _run_record(tmp_path, monkeypatch, record) == 2
    with pytest.raises(gate.ContractError):
        gate.severity_from_osv_record(record)


@pytest.mark.parametrize("label", ["LOW", "HIGH"])
@pytest.mark.parametrize("kind", ["CVSS_V3", "CVSS_V4"])
@pytest.mark.parametrize("score", ["", "   ", None, True, False, 0, 9.8, [], {}])
def test_unreadable_cvss_score_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, score: Any, kind: str, label: str
) -> None:
    record = {
        "severity": [{"type": kind, "score": score}],
        "database_specific": {"severity": label},
    }

    assert _run_record(tmp_path, monkeypatch, record) == 2


@pytest.mark.parametrize(
    "severity", [None, [], [{"type": "CVSS_V2", "score": None}], [{"type": "Ubuntu"}]]
)
@pytest.mark.parametrize(("label", "expected"), [("LOW", 0), ("HIGH", 1)])
def test_absent_or_unknown_severity_types_defer_to_the_label(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    severity: Any,
    label: str,
    expected: int,
) -> None:
    record = {"severity": severity, "database_specific": {"severity": label}}

    assert _run_record(tmp_path, monkeypatch, record) == expected
