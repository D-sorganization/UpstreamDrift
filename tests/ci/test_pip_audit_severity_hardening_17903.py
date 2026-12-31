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
