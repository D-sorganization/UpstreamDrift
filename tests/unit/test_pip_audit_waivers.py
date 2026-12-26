"""Tests for the pip-audit waiver helper."""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

import pytest


def _load_script_module(name: str):
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "ci" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_load_waivers_and_emit_ignore_flags(tmp_path):
    module = _load_script_module("check_pip_audit_waivers")
    waiver_file = tmp_path / "waivers.json"
    waiver_file.write_text(
        """{
  "schema_version": 1,
  "waivers": [
    {
      "vuln": "CVE-2024-0001",
      "package": "demo",
      "reason": "Waiting for upstream fix.",
      "tracked_in": "#3844",
      "expires_on": "2099-01-01"
    }
  ]
}""",
        encoding="utf-8",
    )

    waivers = module.load_waivers(waiver_file)

    assert len(waivers) == 1
    assert module.build_ignore_flags(waivers) == ["--ignore-vuln", "CVE-2024-0001"]


def test_find_expired_waivers_detects_past_dates(tmp_path):
    module = _load_script_module("check_pip_audit_waivers")
    waiver_file = tmp_path / "waivers.json"
    waiver_file.write_text(
        """{
  "schema_version": 1,
  "waivers": [
    {
      "vuln": "CVE-2024-0001",
      "package": "demo",
      "reason": "Waiting for upstream fix.",
      "tracked_in": "#3844",
      "expires_on": "2020-01-01"
    }
  ]
}""",
        encoding="utf-8",
    )

    waivers = module.load_waivers(waiver_file)
    expired = module.find_expired_waivers(waivers, today=date(2026, 4, 23))

    assert [waiver.vuln for waiver in expired] == ["CVE-2024-0001"]


def test_load_waivers_rejects_missing_fields(tmp_path):
    module = _load_script_module("check_pip_audit_waivers")
    waiver_file = tmp_path / "waivers.json"
    waiver_file.write_text(
        """{
  "schema_version": 1,
  "waivers": [
    {
      "vuln": "CVE-2024-0001",
      "package": "demo"
    }
  ]
}""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing waiver field: reason"):
        module.load_waivers(waiver_file)


def test_load_waivers_requires_supported_tier(tmp_path):
    module = _load_script_module("check_pip_audit_waivers")
    waiver_file = tmp_path / "waivers.json"
    waiver_file.write_text(
        """{
  "schema_version": 2,
  "waivers": [
    {
      "vuln": "CVE-2024-0001",
      "package": "demo",
      "reason": "Waiting for upstream fix.",
      "tracked_in": "#3844",
      "expires_on": "2099-01-01"
    }
  ]
}""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unsupported schema_version: 2"):
        module.load_waivers(waiver_file)


def test_find_stale_waivers_detects_fixed_vulns(tmp_path):
    module = _load_script_module("check_pip_audit_waivers")
    waiver_file = tmp_path / "waivers.json"
    waiver_file.write_text(
        """{
  "schema_version": 1,
  "waivers": [
    {
      "vuln": "CVE-2024-0001",
      "package": "demo",
      "reason": "Waiting for upstream fix.",
      "tracked_in": "#3844",
      "expires_on": "2099-01-01"
    }
  ]
}""",
        encoding="utf-8",
    )

    waivers = module.load_waivers(waiver_file)
    stale = module.find_stale_waivers(waivers, reported_vulns=set())

    assert stale == waivers


def test_main_emits_stale_waivers_to_stderr(tmp_path, monkeypatch, capsys):
    module = _load_script_module("check_pip_audit_waivers")
    waiver_file = tmp_path / "waivers.json"
    audit_report = tmp_path / "audit.json"
    waiver_file.write_text(
        """{
  "schema_version": 1,
  "waivers": [
    {
      "vuln": "CVE-2024-0001",
      "package": "demo",
      "reason": "Waiting for upstream fix.",
      "tracked_in": "#3844",
      "expires_on": "2099-01-01"
    }
  ]
}""",
        encoding="utf-8",
    )
    audit_report.write_text('{"dependencies": []}', encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_pip_audit_waivers.py",
            "--waiver-file",
            str(waiver_file),
            "--audit-report",
            str(audit_report),
        ],
    )

    assert module.main() == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Stale pip-audit waiver: CVE-2024-0001 for demo" in captured.err


def _write_manifest(tmp_path: Path, waivers: list[dict[str, object]]) -> Path:
    waiver_file = tmp_path / "waivers.json"
    waiver_file.write_text(
        json.dumps({"schema_version": 1, "waivers": waivers}),
        encoding="utf-8",
    )
    return waiver_file


def _valid_entry(**overrides: object) -> dict[str, object]:
    entry: dict[str, object] = {
        "vuln": "CVE-2026-137940",
        "package": "pillow",
        "reason": "Transitive pillow 13.0.0 has no fixed upstream release.",
        "tracked_in": "#17056",
        "expires_on": "2027-01-04",
    }
    entry.update(overrides)
    return entry


@pytest.mark.unit
def test_cli_rejects_expired_waiver_loudly(tmp_path, monkeypatch, capsys):
    module = _load_script_module("check_pip_audit_waivers")
    waiver_file = _write_manifest(tmp_path, [_valid_entry(expires_on="2027-01-04")])

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_pip_audit_waivers.py",
            "--waiver-file",
            str(waiver_file),
            "--today",
            "2027-01-04",
        ],
    )
    assert module.main() == 0
    assert capsys.readouterr().out == "--ignore-vuln\nCVE-2026-137940\n"

    waivers = module.load_waivers(waiver_file)
    assert module.find_expired_waivers(waivers, today=date(2027, 1, 4)) == []
    assert module.find_expired_waivers(waivers, today=date(2027, 1, 5)) == waivers

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_pip_audit_waivers.py",
            "--waiver-file",
            str(waiver_file),
            "--today",
            "2027-01-05",
        ],
    )
    assert module.main() == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Expired pip-audit waiver: CVE-2026-137940 for pillow" in captured.err


@pytest.mark.unit
def test_cli_rejects_stale_unreported_advisory_loudly(tmp_path, monkeypatch, capsys):
    module = _load_script_module("check_pip_audit_waivers")
    waiver_file = _write_manifest(tmp_path, [_valid_entry()])
    audit_report = tmp_path / "audit.json"
    audit_report.write_text('{"dependencies": []}', encoding="utf-8")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_pip_audit_waivers.py",
            "--waiver-file",
            str(waiver_file),
            "--audit-report",
            str(audit_report),
            "--today",
            "2026-12-25",
        ],
    )
    assert module.main() == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Stale pip-audit waiver: CVE-2026-137940 for pillow" in captured.err


@pytest.mark.unit
@pytest.mark.parametrize(
    "expires_on",
    ["MISSING", "2027-02-30", "not-a-date", 20270104, True],
)
def test_load_waivers_rejects_missing_and_malformed_expires_on(tmp_path, expires_on):
    module = _load_script_module("check_pip_audit_waivers")
    entry = _valid_entry()
    if expires_on == "MISSING":
        del entry["expires_on"]
    else:
        entry["expires_on"] = expires_on
    waiver_file = _write_manifest(tmp_path, [entry])

    with pytest.raises(module.WaiverContractError, match="expires_on"):
        module.load_waivers(waiver_file)


@pytest.mark.unit
@pytest.mark.parametrize("bad_reason", ["", "   ", 123, None, True])
def test_load_waivers_rejects_empty_and_nonstring_reason(tmp_path, bad_reason):
    module = _load_script_module("check_pip_audit_waivers")
    waiver_file = _write_manifest(tmp_path, [_valid_entry(reason=bad_reason)])

    with pytest.raises(module.WaiverContractError, match="reason"):
        module.load_waivers(waiver_file)


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_vuln",
    [
        "NOT_AN_ADVISORY_ID",
        "--fix",
        "CVE-2026",
        "cve-2026-137940",
        "GHSA-",
        "CVE-2026-137940 --dry-run",
    ],
)
def test_load_waivers_rejects_unknown_advisory_id_vuln(tmp_path, bad_vuln):
    module = _load_script_module("check_pip_audit_waivers")
    waiver_file = _write_manifest(tmp_path, [_valid_entry(vuln=bad_vuln)])

    with pytest.raises(module.WaiverContractError, match="vuln"):
        module.load_waivers(waiver_file)


@pytest.mark.unit
@pytest.mark.parametrize("bad_alias", ["NOT_AN_ADVISORY_ID", "--fix"])
def test_load_waivers_rejects_unknown_advisory_id_alias(tmp_path, bad_alias):
    module = _load_script_module("check_pip_audit_waivers")
    waiver_file = _write_manifest(tmp_path, [_valid_entry(aliases=[bad_alias])])

    with pytest.raises(module.WaiverContractError, match="aliases"):
        module.load_waivers(waiver_file)


@pytest.mark.unit
def test_load_waivers_rejects_duplicate_case_and_alias_entries(tmp_path):
    module = _load_script_module("check_pip_audit_waivers")

    case_dup = _write_manifest(
        tmp_path,
        [
            _valid_entry(vuln="GHSA-rr9w-vmjp-9cg9", expires_on="2027-01-04"),
            _valid_entry(vuln="GHSA-RR9W-VMJP-9CG9", expires_on="2027-01-05"),
        ],
    )
    with pytest.raises(module.WaiverContractError, match=r"(?s)duplicate.*vuln"):
        module.load_waivers(case_dup)

    alias_cross_dup = _write_manifest(
        tmp_path,
        [
            _valid_entry(
                vuln="CVE-2026-137940",
                aliases=["GHSA-rr9w-vmjp-9cg9"],
                expires_on="2027-01-04",
            ),
            _valid_entry(vuln="GHSA-rr9w-vmjp-9cg9", expires_on="2027-01-05"),
        ],
    )
    with pytest.raises(
        module.WaiverContractError, match=r"(?s)duplicate.*(vuln|aliases)"
    ):
        module.load_waivers(alias_cross_dup)

    self_alias_dup = _write_manifest(
        tmp_path,
        [_valid_entry(vuln="CVE-2026-137940", aliases=["CVE-2026-137940"])],
    )
    with pytest.raises(module.WaiverContractError, match=r"(?s)duplicate.*aliases"):
        module.load_waivers(self_alias_dup)


@pytest.mark.unit
@pytest.mark.parametrize("bad_tracked_in", ["#", "#abc", "#0"])
def test_load_waivers_rejects_malformed_tracked_in(tmp_path, bad_tracked_in):
    module = _load_script_module("check_pip_audit_waivers")
    waiver_file = _write_manifest(tmp_path, [_valid_entry(tracked_in=bad_tracked_in)])

    with pytest.raises(module.WaiverContractError, match="tracked_in"):
        module.load_waivers(waiver_file)


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_vuln",
    [
        "CVE-٢٠٢٦-١٣٧٩٤٠",
        "CVE-2026-١٣٧٩٤٠",
        "GHSA-rr9w-vmjp-9cg٩",
    ],
)
def test_load_waivers_rejects_non_ascii_digit_advisory_id(tmp_path, bad_vuln):
    module = _load_script_module("check_pip_audit_waivers")
    waiver_file = _write_manifest(tmp_path, [_valid_entry(vuln=bad_vuln)])

    with pytest.raises(module.WaiverContractError, match="vuln"):
        module.load_waivers(waiver_file)


@pytest.mark.unit
@pytest.mark.parametrize("bad_tracked_in", ["#1٢٣", "#12٣"])
def test_load_waivers_rejects_non_ascii_digit_tracked_in(tmp_path, bad_tracked_in):
    module = _load_script_module("check_pip_audit_waivers")
    waiver_file = _write_manifest(tmp_path, [_valid_entry(tracked_in=bad_tracked_in)])

    with pytest.raises(module.WaiverContractError, match="tracked_in"):
        module.load_waivers(waiver_file)


@pytest.mark.unit
def test_load_waivers_rejects_non_ascii_digit_expires_on(tmp_path):
    module = _load_script_module("check_pip_audit_waivers")
    waiver_file = _write_manifest(tmp_path, [_valid_entry(expires_on="٢٠٢٧-01-04")])

    with pytest.raises(module.WaiverContractError, match="expires_on"):
        module.load_waivers(waiver_file)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("first_package", "second_package"),
    [
        ("my-pkg", "my_pkg"),
        ("My.Pkg", "my-pkg"),
        ("my--pkg", "my_pkg"),
    ],
)
def test_load_waivers_rejects_duplicate_via_pep503_package_variant(
    tmp_path, first_package, second_package
):
    module = _load_script_module("check_pip_audit_waivers")
    waiver_file = _write_manifest(
        tmp_path,
        [
            _valid_entry(package=first_package),
            _valid_entry(package=second_package, expires_on="2027-01-05"),
        ],
    )

    with pytest.raises(module.WaiverContractError, match=r"(?s)duplicate.*vuln"):
        module.load_waivers(waiver_file)


@pytest.mark.unit
def test_load_waivers_rejects_alias_duplicate_via_pep503_package_variant(tmp_path):
    module = _load_script_module("check_pip_audit_waivers")
    waiver_file = _write_manifest(
        tmp_path,
        [
            _valid_entry(
                package="my-pkg",
                aliases=["GHSA-rr9w-vmjp-9cg9"],
            ),
            _valid_entry(
                vuln="GHSA-rr9w-vmjp-9cg9",
                package="My_Pkg",
                expires_on="2027-01-05",
            ),
        ],
    )

    with pytest.raises(
        module.WaiverContractError, match=r"(?s)duplicate.*(vuln|aliases)"
    ):
        module.load_waivers(waiver_file)


@pytest.mark.unit
def test_find_stale_waivers_matches_pep503_and_case_variants(tmp_path):
    module = _load_script_module("check_pip_audit_waivers")
    waiver_file = _write_manifest(tmp_path, [_valid_entry(package="My_Pkg")])
    waivers = module.load_waivers(waiver_file)

    reported = {("my-pkg", "cve-2026-137940")}
    assert module.find_stale_waivers(waivers, reported) == []


@pytest.mark.unit
@pytest.mark.parametrize(
    ("overrides", "expected_field"),
    [
        ({"vuln": "NOT_AN_ADVISORY_ID"}, "vuln"),
        ({"reason": ""}, "reason"),
    ],
)
def test_main_fails_loudly_on_contract_error_without_emitting_flags(
    tmp_path, monkeypatch, capsys, overrides, expected_field
):
    module = _load_script_module("check_pip_audit_waivers")
    waiver_file = _write_manifest(tmp_path, [_valid_entry(**overrides)])
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_pip_audit_waivers.py",
            "--waiver-file",
            str(waiver_file),
            "--today",
            "2026-12-25",
        ],
    )

    assert module.main() == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert expected_field in captured.err


_ADVISORY = "CVE-2024-0001"


def _finding(
    name: str = "my-pkg",
    version: object = "1.0",
    advisory: str = _ADVISORY,
    aliases: object = (),
) -> dict[str, object]:
    row: dict[str, object] = {
        "name": name,
        "vulns": [{"id": advisory, "aliases": aliases}],
    }
    if version is not None:
        row["version"] = version
    return row


@pytest.mark.unit
@pytest.mark.parametrize(
    ("rows", "allowed"),
    [
        pytest.param(None, False, id="no-report"),
        pytest.param([_finding("my.pkg")], True, id="exact-canonical"),
        pytest.param(
            [_finding(), _finding("other", "1.1", "GHSA-demo")], True, id="unrelated"
        ),
        pytest.param(
            [_finding(), _finding("other", "1.1", "GHSA-demo", [_ADVISORY])],
            False,
            id="shared-alias",
        ),
        pytest.param([_finding(version="1.1")], False, id="wrong-version"),
        pytest.param([_finding(version=None)], False, id="missing-version"),
        pytest.param([_finding(version=1.0)], False, id="non-string-version"),
        pytest.param([_finding(), _finding(version="1.1")], False, id="mixed"),
        pytest.param([_finding("other"), _finding()], False, id="shared-id"),
        pytest.param([_finding(), _finding(" ")], False, id="unknown-package"),
        pytest.param([_finding(aliases=_ADVISORY)], False, id="malformed-aliases"),
    ],
)
def test_versioned_cli_flag_requires_exact_coverage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    rows: list[dict[str, object]] | None,
    allowed: bool,
) -> None:
    module = _load_script_module("check_pip_audit_waivers")
    entry = _valid_entry(package="My_Pkg", package_version="1.0", vuln=_ADVISORY)
    manifest = _write_manifest(tmp_path, [entry])
    args = ["check", "--waiver-file", str(manifest), "--today", "2026-12-25"]
    if rows is not None:
        report = tmp_path / "report.json"
        report.write_text(json.dumps({"dependencies": rows}), encoding="utf-8")
        args.extend(["--audit-report", str(report)])
    monkeypatch.setattr(sys, "argv", args)

    result = module.main()
    captured = capsys.readouterr()
    if allowed:
        assert (result, captured.out) == (0, f"--ignore-vuln\n{_ADVISORY}\n")
    else:
        assert (result, captured.out) == (1, "")
        assert "version" in captured.err


@pytest.mark.unit
@pytest.mark.parametrize(
    ("version_fields", "diagnostic"),
    [
        ('"package_version": null', "package_version"),
        ('"package_version": "2.0", "package_version": "1.0"', "duplicate"),
    ],
)
def test_cli_refuses_ambiguous_version_declaration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    version_fields: str,
    diagnostic: str,
) -> None:
    module = _load_script_module("check_pip_audit_waivers")
    entry = json.dumps(_valid_entry(package="my-pkg", vuln=_ADVISORY))
    manifest = tmp_path / "waivers.json"
    # Write raw JSON so duplicate fields survive until the real decoder.
    manifest.write_text(
        '{"schema_version": 1, "waivers": ['
        + entry[:-1]
        + ", "
        + version_fields
        + "}]}",
        encoding="utf-8",
    )
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"dependencies": [_finding()]}), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check",
            "--waiver-file",
            str(manifest),
            "--audit-report",
            str(report),
            "--today",
            "2026-12-25",
        ],
    )

    result = module.main()
    captured = capsys.readouterr()
    assert (result, captured.out) == (1, "")
    assert diagnostic in captured.err


@pytest.mark.unit
def test_audit_readers_reject_duplicate_report_keys(tmp_path: Path) -> None:
    from scripts.ci import check_pip_audit_severity, check_pip_audit_waivers

    report = tmp_path / "report.json"
    report.write_text(
        r'{"dependencies":[{"name":"my-pkg","version":"2.0","versi\u006fn":"1.0",'
        r'"vulns":[{"id":"CVE-2024-0001"}]}]}',
        encoding="utf-8",
    )
    for reader in (
        check_pip_audit_waivers.load_reported_vulns,
        check_pip_audit_severity.load_advisories,
    ):
        with pytest.raises(ValueError, match="duplicate.*version"):
            reader(report)
