"""Tests for scripts/ci/check_cargo_audit_waivers.py (#16376).

The cargo-audit gate added in #16374 audits the whole ``rust_core`` workspace and
found 12 pre-existing RustSec vulnerabilities that have nothing to do with the
``rusqlite`` bump that PR ships. Those are recorded as an explicit, dated,
issue-tracked baseline so the gate can be blocking on day one without being red
on day one — the same shape ``scripts/config/pip_audit_waivers.json`` already
uses for pip-audit.

The tests below exist to keep that baseline from turning the new gate back into
the blind-green one #16371 was filed to remove.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pytest

from scripts.ci import check_cargo_audit_waivers as mod

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WAIVER_FILE = ROOT / "scripts" / "config" / "cargo_audit_waivers.json"

pytestmark = pytest.mark.unit

# The advisory this repository's rusqlite 0.43 bump remediates. It must never be
# waived: RUSTSEC-2026-0459 is the proof that the gate is load-bearing.
REMEDIATED_ADVISORY = "RUSTSEC-2026-0459"

BASELINE_ADVISORIES = {
    "RUSTSEC-2026-0258",  # h2 0.3.27
    "RUSTSEC-2026-0176",  # pyo3 0.24.2
    "RUSTSEC-2026-0177",  # pyo3 0.24.2
    "RUSTSEC-2026-0194",  # quick-xml 0.36.2
    "RUSTSEC-2026-0195",  # quick-xml 0.36.2
    "RUSTSEC-2026-0346",  # rustls 0.21.12
    "RUSTSEC-2026-0349",  # rustls 0.21.12
    "RUSTSEC-2026-0098",  # rustls-webpki 0.101.7
    "RUSTSEC-2026-0099",  # rustls-webpki 0.101.7
    "RUSTSEC-2026-0104",  # rustls-webpki 0.101.7
    "RUSTSEC-2026-0382",  # rustls-webpki 0.101.7
    "RUSTSEC-2026-0381",  # webpki-roots 0.25.4
}


def _waiver_dict(**over: object) -> dict:
    base = {
        "vuln": "RUSTSEC-2026-0001",
        "package": "example",
        "reason": "transitive, no direct upgrade path",
        "tracked_in": "#16376",
        "expires_on": (date.today() + timedelta(days=30)).isoformat(),
    }
    base.update(over)
    return base


def _write_manifest(path: Path, waivers: list[dict]) -> Path:
    path.write_text(
        json.dumps({"schema_version": 1, "waivers": waivers}), encoding="utf-8"
    )
    return path


# --- the shipped baseline itself -------------------------------------------


def test_shipped_baseline_loads_and_matches_the_measured_findings() -> None:
    waivers = mod.load_waivers(DEFAULT_WAIVER_FILE)
    assert {w.vuln for w in waivers} == BASELINE_ADVISORIES
    assert len(waivers) == len(BASELINE_ADVISORIES), "duplicate waiver entries"


def test_shipped_baseline_waives_nothing_that_is_not_a_rustsec_advisory_id() -> None:
    """A malformed id cannot act as a wildcard, so every entry must be exact."""
    waivers = mod.load_waivers(DEFAULT_WAIVER_FILE)
    import re

    for waiver in waivers:
        assert re.fullmatch(r"RUSTSEC-\d{4}-\d{4}", waiver.vuln), waiver.vuln
        assert waiver.package, f"{waiver.vuln} has no crate name"


def test_shipped_baseline_does_not_waive_the_remediated_advisory() -> None:
    waivers = mod.load_waivers(DEFAULT_WAIVER_FILE)
    assert REMEDIATED_ADVISORY not in {w.vuln for w in waivers}, (
        f"{REMEDIATED_ADVISORY} is fixed by the rusqlite 0.43 bump; waiving it "
        "would hide the exact regression rust-advisory-audit exists to catch"
    )


def test_shipped_baseline_entries_are_tracked_and_not_expired() -> None:
    waivers = mod.load_waivers(DEFAULT_WAIVER_FILE)
    assert waivers, "baseline should carry the measured #16376 advisories"
    for waiver in waivers:
        assert waiver.tracked_in.startswith("#"), waiver.tracked_in
        assert len(waiver.reason) > 20, f"{waiver.vuln} reason is not explanatory"
    assert mod.find_expired_waivers(waivers) == []


def test_shipped_baseline_matches_the_documented_tracking_issue() -> None:
    waivers = mod.load_waivers(DEFAULT_WAIVER_FILE)
    assert {w.tracked_in for w in waivers} == {"#16376"}


# --- validation reuse and cargo-specific behaviour -------------------------


def test_validation_is_shared_with_the_pip_waiver_checker() -> None:
    """Same governance contract as pip-audit: schema, fields, issue ref, expiry."""
    from scripts.ci import check_pip_audit_waivers as pip_mod

    assert mod.Waiver is pip_mod.Waiver
    assert mod.load_waivers(DEFAULT_WAIVER_FILE)[0].__class__ is pip_mod.Waiver


@pytest.mark.parametrize(
    "mutate",
    [
        lambda w: w.pop("reason"),
        lambda w: w.update(tracked_in="16376"),
        lambda w: w.update(expires_on="not-a-date"),
    ],
)
def test_rejects_the_same_bad_metadata_as_pip(tmp_path: Path, mutate) -> None:
    entry = _waiver_dict()
    mutate(entry)
    path = _write_manifest(tmp_path / "w.json", [entry])
    with pytest.raises(ValueError):
        mod.load_waivers(path)


def test_build_ignore_flags_uses_cargo_audit_long_option() -> None:
    waivers = [
        mod.Waiver("RUSTSEC-2026-0001", "a", "r", "#1", date.today()),
        mod.Waiver("RUSTSEC-2026-0002", "b", "r", "#2", date.today()),
    ]
    assert mod.build_ignore_flags(waivers) == [
        "--ignore",
        "RUSTSEC-2026-0001",
        "--ignore",
        "RUSTSEC-2026-0002",
    ]


def test_load_reported_vulns_reads_the_cargo_audit_json_shape(tmp_path: Path) -> None:
    """``cargo audit --json`` nests the findings under vulnerabilities.list."""
    report = {
        "database": {"advisory-count": 1627},
        "vulnerabilities": {
            "found": True,
            "count": 2,
            "list": [
                {
                    "advisory": {"id": "RUSTSEC-2026-0258"},
                    "package": {"name": "h2", "version": "0.3.27"},
                },
                {
                    "advisory": {"id": "RUSTSEC-2026-0176"},
                    "package": {"name": "pyo3", "version": "0.24.2"},
                },
                {"advisory": {}, "package": {"name": "broken"}},
                "not-a-dict",
            ],
        },
        "warnings": {"unmaintained": [], "unsound": []},
    }
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    assert mod.load_reported_vulns(path) == {
        ("h2", "RUSTSEC-2026-0258"),
        ("pyo3", "RUSTSEC-2026-0176"),
    }


def test_load_reported_vulns_rejects_a_non_audit_report(tmp_path: Path) -> None:
    path = tmp_path / "audit.json"
    path.write_text(json.dumps({"vulnerabilities": "nope"}), encoding="utf-8")
    with pytest.raises(ValueError):
        mod.load_reported_vulns(path)


# --- CLI contract ---------------------------------------------------------


def test_main_prints_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = _write_manifest(tmp_path / "w.json", [_waiver_dict()])
    monkeypatch.setattr("sys.argv", ["x", "--waiver-file", str(path)])
    assert mod.main() == 0
    assert capsys.readouterr().out.split() == ["--ignore", "RUSTSEC-2026-0001"]


def test_main_fails_on_expired(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    entry = _waiver_dict(expires_on=(date.today() - timedelta(days=1)).isoformat())
    path = _write_manifest(tmp_path / "w.json", [entry])
    monkeypatch.setattr("sys.argv", ["x", "--waiver-file", str(path)])
    assert mod.main() == 1
    assert "Expired" in capsys.readouterr().err


def test_main_fails_on_stale_waiver(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = _write_manifest(tmp_path / "w.json", [_waiver_dict()])
    report = tmp_path / "audit.json"
    report.write_text(
        json.dumps({"vulnerabilities": {"found": False, "count": 0, "list": []}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "sys.argv", ["x", "--waiver-file", str(path), "--audit-report", str(report)]
    )
    assert mod.main() == 1
    assert "Stale" in capsys.readouterr().err


def test_default_waiver_file_argument_is_the_shipped_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("sys.argv", ["x"])
    assert mod.parse_args().waiver_file == Path(
        "scripts/config/cargo_audit_waivers.json"
    )


# --- workflow wiring ------------------------------------------------------


def test_ci_standard_feeds_waivers_to_cargo_audit_and_still_blocks() -> None:
    workflow = (ROOT / ".github" / "workflows" / "ci-standard.yml").read_text(
        encoding="utf-8"
    )
    job = workflow.split("  rust-advisory-audit:", 1)[1].split(
        "\n  rust-quality-gate:", 1
    )[0]

    # Module form: the checker imports the shared pip validator, so running it by
    # file path raises ModuleNotFoundError and the gate never gets any flags.
    assert "python3 -m scripts.ci.check_cargo_audit_waivers" in job, (
        "the waiver checker is not invoked in an importable form"
    )
    assert "--audit-report" in job, (
        "without the JSON report the checker cannot reject waivers for advisories "
        "that #16376 has already fixed"
    )
    assert 'cargo audit "${cargo_audit_waiver_flags[@]}"' in job, (
        "cargo audit is run without the waiver flags"
    )
    assert "|| echo" not in job, "the blocking cargo audit must not be masked"
