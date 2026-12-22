"""Advisory-resolution contract for CVE-2026-137940 (#17054, Gemini spec 12221023).

Permanent-unresolvable (OSV 404) and severity-unknown advisories must fail
closed unless an active, exact, non-duplicate, non-wildcard waiver covers them.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ci import check_pip_audit_severity as gate  # noqa: E402
from scripts.ci import check_pip_audit_waivers as waivers_mod  # noqa: E402

pytestmark = pytest.mark.unit

CVE = "CVE-2026-137940"
GHSA = "GHSA-rr9w-vmjp-9cg9"
HIGH = {"database_specific": {"severity": "HIGH"}}


def _waiver(**overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "vuln": CVE,
        "package": "pillow",
        "reason": "No fixed upstream release; OSV 404s this id.",
        "tracked_in": "#17056",
        "expires_on": "2027-01-04",
    }
    entry.update(overrides)
    return entry


def _manifest(tmp_path: Path, entries: list[dict[str, Any]]) -> Path:
    path = tmp_path / "waivers.json"
    path.write_text(
        json.dumps({"schema_version": 1, "waivers": entries}), encoding="utf-8"
    )
    return path


def _report(tmp_path: Path, vuln: dict[str, Any] | None = None) -> Path:
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps(
            {
                "dependencies": [
                    {
                        "name": "pillow",
                        "version": "13.0.0",
                        "vulns": [vuln or {"id": CVE, "aliases": [GHSA]}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return path


# --- fetch_advisory argument contract (bool/NaN/inf/out-of-range/wrong-type) ---


@pytest.mark.parametrize("bad_retries", [True, False, 0, -1, 1.5, "3", None])
def test_fetch_rejects_invalid_retries_before_any_request(bad_retries) -> None:
    with pytest.raises((TypeError, ValueError)):
        gate.fetch_advisory(CVE, api_base="http://127.0.0.1:9/v1", retries=bad_retries)


@pytest.mark.parametrize(
    "bad_timeout", [True, False, math.nan, math.inf, -math.inf, 0.0, -1.0, "20"]
)
def test_fetch_rejects_invalid_timeout_before_any_request(bad_timeout) -> None:
    with pytest.raises((TypeError, ValueError)):
        gate.fetch_advisory(CVE, api_base="http://127.0.0.1:9/v1", timeout=bad_timeout)


@pytest.mark.parametrize("bad_id", ["", "   ", 123, None, True])
def test_fetch_rejects_empty_or_nonstring_advisory_id(bad_id) -> None:
    with pytest.raises((TypeError, ValueError)):
        gate.fetch_advisory(bad_id, api_base="http://127.0.0.1:9/v1")


# --- waiver contract ---


def test_duplicate_waiver_key_refused_even_with_different_expiry(
    tmp_path: Path,
) -> None:
    manifest = _manifest(tmp_path, [_waiver(), _waiver(expires_on="2027-02-01")])
    with pytest.raises(ValueError, match="duplicate"):
        waivers_mod.load_waivers(manifest)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("vuln", "*"),
        ("vuln", "CVE-*"),
        ("vuln", "all"),
        ("vuln", ""),
        ("package", "pillow*"),
        ("package", "?"),
        ("package", "ALL"),
        ("package_version", "*"),
        ("package_version", "13.*"),
    ],
)
def test_wildcard_waiver_fields_refused(tmp_path: Path, field, value) -> None:
    manifest = _manifest(tmp_path, [_waiver(**{field: value})])
    with pytest.raises(ValueError):
        waivers_mod.load_waivers(manifest)


@pytest.mark.parametrize("bad", [123, True, None, ["pillow"]])
def test_nonstring_waiver_key_fields_refused(tmp_path: Path, bad) -> None:
    manifest = _manifest(tmp_path, [_waiver(package=bad)])
    with pytest.raises(ValueError):
        waivers_mod.load_waivers(manifest)


def test_bool_schema_version_refused(tmp_path: Path) -> None:
    path = tmp_path / "waivers.json"
    path.write_text('{"schema_version": true, "waivers": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        waivers_mod.load_waivers(path)


@pytest.mark.parametrize(
    "bad_expires", ["2027-02-29", "2027-1-04", "20270104", 20270104]
)
def test_invalid_expiry_refused(tmp_path: Path, bad_expires) -> None:
    manifest = _manifest(tmp_path, [_waiver(expires_on=bad_expires)])
    with pytest.raises(ValueError):
        waivers_mod.load_waivers(manifest)


def test_valid_leap_day_parses(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path, [_waiver(expires_on="2028-02-29")])
    loaded = waivers_mod.load_waivers(manifest)
    assert loaded[0].expires_on == date(2028, 2, 29)


def test_utc_expiry_boundary_is_deterministic(tmp_path: Path) -> None:
    loaded = waivers_mod.load_waivers(_manifest(tmp_path, [_waiver()]))
    before = datetime(2027, 1, 4, 23, 59, 59, tzinfo=timezone.utc)
    after = datetime(2027, 1, 5, 0, 0, 0, tzinfo=timezone.utc)
    assert waivers_mod.find_expired_waivers(loaded, today=before) == []
    assert waivers_mod.find_expired_waivers(loaded, today=after) == loaded


def test_cyclic_structure_raises_typed_error_not_recursion() -> None:
    cyclic: dict[str, Any] = {}
    cyclic["self"] = cyclic
    with pytest.raises(ValueError, match="cyclic|depth|nested"):
        waivers_mod.validate_bounded_structure(cyclic)


def test_deeply_nested_structure_raises_typed_error() -> None:
    nested: Any = []
    current = nested
    for _ in range(200):
        child: list[Any] = []
        current.append(child)
        current = child
    with pytest.raises(ValueError, match="cyclic|depth|nested"):
        waivers_mod.validate_bounded_structure(nested)


# --- report payload contract ---


def test_nonobject_report_root_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    path.write_text('["not", "an", "object"]', encoding="utf-8")
    assert gate.main(["--audit-report", str(path)]) == 2


def test_nan_constant_in_report_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    path.write_text('{"dependencies": NaN}', encoding="utf-8")
    assert gate.main(["--audit-report", str(path)]) == 2


def test_oversized_report_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    path.write_text(
        json.dumps({"dependencies": [], "padding": "x" * 2_000_000}),
        encoding="utf-8",
    )
    assert gate.main(["--audit-report", str(path)]) == 2


def test_deeply_nested_report_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    nested: Any = []
    current = nested
    for _ in range(200):
        child: list[Any] = []
        current.append(child)
        current = child
    path.write_text(json.dumps({"dependencies": nested}), encoding="utf-8")
    assert gate.main(["--audit-report", str(path)]) == 2


# --- gate resolution: 404 / severity_unknown fail closed unless waived ---


def _run_gate(tmp_path: Path, manifest: Path, fetch, today: str) -> int:
    argv = [
        "--audit-report",
        str(_report(tmp_path)),
        "--waiver-file",
        str(manifest),
        "--retries",
        "1",
        "--today",
        today,
    ]
    original = gate.fetch_advisory
    gate.fetch_advisory = fetch  # type: ignore[misc]
    try:
        return gate.main(argv)
    finally:
        gate.fetch_advisory = original  # type: ignore[misc]


def _not_found(*_args: Any, **_kwargs: Any) -> Any:
    raise gate.AdvisoryNotFoundError("HTTP 404 Not Found")


def test_unwaived_404_fails_closed_as_advisory_unknown(tmp_path: Path, capsys) -> None:
    manifest = _manifest(tmp_path, [])
    assert _run_gate(tmp_path, manifest, _not_found, "2026-12-22") == 2
    assert CVE in capsys.readouterr().err


def test_active_exact_waiver_covers_404_until_expiry_day(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path, [_waiver(package_version="13.0.0")])
    assert _run_gate(tmp_path, manifest, _not_found, "2027-01-04") == 0


def test_expired_waiver_no_longer_covers_404(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path, [_waiver()])
    assert _run_gate(tmp_path, manifest, _not_found, "2027-01-05") == 2


def test_package_version_mismatch_is_not_waived(tmp_path: Path, capsys) -> None:
    manifest = _manifest(tmp_path, [_waiver(package_version="13.0.1")])

    def fetch(*_a: Any, **_k: Any) -> dict[str, Any]:
        return HIGH

    assert _run_gate(tmp_path, manifest, fetch, "2026-12-22") == 1


def test_record_without_severity_is_severity_unknown_and_fails_closed(
    tmp_path: Path,
) -> None:
    manifest = _manifest(tmp_path, [])

    def fetch(*_a: Any, **_k: Any) -> dict[str, Any]:
        return {}

    assert _run_gate(tmp_path, manifest, fetch, "2026-12-22") == 2


def test_declared_alias_waiver_matches_exactly(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path, [_waiver(vuln=GHSA, aliases=[CVE])])
    assert _run_gate(tmp_path, manifest, _not_found, "2026-12-22") == 0


# --- receipt: verifier recomputes the digest, forged records fail ---


def test_receipt_digest_verifies_and_forgery_is_refused() -> None:
    fields = gate.ReceiptFields(
        advisory_id=CVE,
        alias_ids=(GHSA,),
        package_name="pillow",
        package_version="13.0.0",
        resolution_state="advisory_unknown",
        failure_class="permanent_unresolvable",
        http_status=404,
        waiver_expires_on="2027-01-04",
        evaluated_at_utc="2026-12-22T00:00:00Z",
    )
    receipt = gate.build_receipt(fields)
    assert gate.verify_receipt(receipt) is True
    forged = {**receipt, "waiver_expires_on": "2099-01-01"}
    with pytest.raises(ValueError, match="receipt"):
        gate.verify_receipt(forged)
