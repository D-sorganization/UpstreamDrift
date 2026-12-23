"""The severity gate must fall back to aliases when OSV 404s the reported id (#17054).

pip-audit reports pillow's advisory as ``CVE-2026-137940`` while OSV serves the record
only under its alias ``GHSA-rr9w-vmjp-9cg9``, so the CVE lookup is a 404.
"""

from __future__ import annotations

import http.server
import json
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ci import check_pip_audit_severity as gate  # noqa: E402

pytestmark = pytest.mark.unit

CVE_ID = "CVE-2026-137940"
GHSA_ID = "GHSA-rr9w-vmjp-9cg9"
OTHER_ID = "PYSEC-2026-0000"
MODERATE = {"database_specific": {"severity": "MODERATE"}}
HIGH = {"database_specific": {"severity": "HIGH"}}


class _Service:
    """A local OSV stand-in: 404 for unknown ids, an int entry is an HTTP error."""

    def __init__(self) -> None:
        self.records: dict[str, dict[str, Any] | int] = {}
        self.requested: list[str] = []


@pytest.fixture
def osv(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Service]:
    service = _Service()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            vuln_id = self.path.rsplit("/", 1)[-1]
            service.requested.append(vuln_id)
            record = service.records.get(vuln_id, 404)
            if isinstance(record, int):
                self.send_error(record)
                return
            body = json.dumps(record).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address[:2]
    monkeypatch.setenv("OSV_API_BASE", f"http://{host}:{port}/v1/vulns")
    yield service
    server.shutdown()
    server.server_close()


def _gate(tmp_path: Path, aliases: list[str], waived: str | None = None) -> int:
    vuln = {"id": CVE_ID, "aliases": aliases, "fix_versions": []}
    report = tmp_path / "pip-audit-report.json"
    report.write_text(
        json.dumps(
            {"dependencies": [{"name": "pillow", "version": "13.0.0", "vulns": [vuln]}]}
        ),
        encoding="utf-8",
    )
    waiver = {
        "vuln": waived,
        "package": "pillow",
        "reason": "accepted risk with an owner",
        "tracked_in": "#17054",
        "expires_on": "2099-01-01",
    }
    manifest = tmp_path / "pip_audit_waivers.json"
    manifest.write_text(
        json.dumps({"schema_version": 1, "waivers": [waiver] if waived else []}),
        encoding="utf-8",
    )
    return gate.main(
        [
            "--audit-report",
            str(report),
            "--waiver-file",
            str(manifest),
            "--retries",
            "1",
        ]
    )


def test_alias_below_the_floor_passes(tmp_path: Path, osv: _Service, capsys) -> None:
    osv.records = {GHSA_ID: MODERATE}
    assert _gate(tmp_path, [GHSA_ID]) == 0
    assert osv.requested == [CVE_ID, GHSA_ID]
    assert f"{CVE_ID} in pillow==13.0.0 is medium" in capsys.readouterr().out


def test_alias_at_the_floor_blocks(tmp_path: Path, osv: _Service, capsys) -> None:
    osv.records = {GHSA_ID: HIGH}
    assert _gate(tmp_path, [GHSA_ID]) == 1
    assert f"High-severity advisory {CVE_ID}" in capsys.readouterr().err


@pytest.mark.parametrize("order", [[GHSA_ID, OTHER_ID], [OTHER_ID, GHSA_ID]])
def test_worst_resolving_alias_wins(
    tmp_path: Path, osv: _Service, order: list[str]
) -> None:
    osv.records = {GHSA_ID: HIGH, OTHER_ID: MODERATE}
    assert _gate(tmp_path, order) == 1
    assert osv.requested == [CVE_ID, *order]


def test_nothing_resolving_fails_closed_naming_every_id(
    tmp_path: Path, osv: _Service, capsys
) -> None:
    assert _gate(tmp_path, [GHSA_ID, OTHER_ID]) == 2
    error = capsys.readouterr().err
    assert "severity gate failed" in error
    for vuln_id in (CVE_ID, GHSA_ID, OTHER_ID):
        assert vuln_id in error


@pytest.mark.parametrize(
    "records",
    [{CVE_ID: 500, GHSA_ID: MODERATE}, {GHSA_ID: MODERATE, OTHER_ID: 500}],
    ids=["primary-outage", "alias-outage"],
)
def test_an_outage_is_not_treated_as_a_missing_record(
    tmp_path: Path, osv: _Service, records: dict
) -> None:
    """Only a 404 may be skipped: an unreachable record could be the High one."""
    osv.records = records
    assert _gate(tmp_path, [GHSA_ID, OTHER_ID]) == 2


def test_aliases_are_not_queried_when_the_primary_id_resolves(
    tmp_path: Path, osv: _Service
) -> None:
    osv.records = {CVE_ID: MODERATE, GHSA_ID: HIGH}
    assert _gate(tmp_path, [GHSA_ID]) == 0
    assert osv.requested == [CVE_ID]


def test_a_waiver_still_matches_only_the_reported_id(
    tmp_path: Path, osv: _Service
) -> None:
    osv.records = {GHSA_ID: HIGH}
    assert _gate(tmp_path, [GHSA_ID], waived=GHSA_ID) == 1
    osv.requested.clear()
    assert _gate(tmp_path, [GHSA_ID], waived=CVE_ID) == 0
    assert osv.requested == []
