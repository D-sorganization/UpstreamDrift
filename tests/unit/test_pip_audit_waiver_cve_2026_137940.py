"""Acceptance contract for the CVE-2026-137940 pip-audit waiver (issue #17056)."""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "scripts" / "config" / "pip_audit_waivers.json"
VULN = "CVE-2026-137940"
WAIVED_ON = date(2026, 12, 21)
EXPIRY = date(2027, 1, 18)
# Last day the waiver applies is EXPIRY; it is refused from the next day.
FIRST_REFUSED = EXPIRY + timedelta(days=1)
# The original 14-day window plus one 14-day renewal (owner decision pending).
MAX_WINDOW_DAYS = 28

pytestmark = pytest.mark.unit


def _load_script_module(name: str):
    script_path = ROOT / "scripts" / "ci" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _waiver_entry(expires_on: str) -> dict[str, str]:
    return {
        "vuln": VULN,
        "package": "pillow",
        "reason": "Transitive pillow 13.0.0 has no fixed upstream release.",
        "tracked_in": "#17056",
        "expires_on": expires_on,
    }


def _write_manifest(path: Path, expires_on: str) -> Path:
    path.write_text(
        json.dumps({"schema_version": 1, "waivers": [_waiver_entry(expires_on)]}),
        encoding="utf-8",
    )
    return path


def _write_audit_report(path: Path) -> Path:
    path.write_text(
        json.dumps(
            {
                "dependencies": [
                    {
                        "name": "pillow",
                        "version": "13.0.0",
                        "vulns": [{"id": VULN}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return path


def test_manifest_waives_the_transitive_pillow_advisory() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    matches = [waiver for waiver in manifest["waivers"] if waiver["vuln"] == VULN]

    assert len(matches) == 1
    waiver = matches[0]
    assert waiver["package"] == "pillow"
    assert waiver["tracked_in"] == "#17056"
    assert waiver["expires_on"] == EXPIRY.isoformat()
    assert waiver["reason"].strip()


def test_waiver_expiry_is_a_short_bound_not_a_permanent_exemption() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    waiver = next(item for item in manifest["waivers"] if item["vuln"] == VULN)
    expires_on = date.fromisoformat(waiver["expires_on"])

    assert expires_on > WAIVED_ON
    assert (expires_on - WAIVED_ON).days <= MAX_WINDOW_DAYS


def test_waiver_lapses_the_day_after_its_expiry(tmp_path) -> None:
    module = _load_script_module("check_pip_audit_waivers")
    waivers = module.load_waivers(
        _write_manifest(tmp_path / "waivers.json", EXPIRY.isoformat())
    )

    assert module.find_expired_waivers(waivers, today=FIRST_REFUSED) == waivers
    assert module.find_expired_waivers(waivers, today=EXPIRY) == []


def test_cli_emits_the_ignore_flag_only_while_the_waiver_is_live(
    tmp_path, monkeypatch, capsys
) -> None:
    module = _load_script_module("check_pip_audit_waivers")
    audit_report = _write_audit_report(tmp_path / "audit.json")

    def run(expires_on: str) -> tuple[int, str]:
        waiver_file = _write_manifest(tmp_path / "waivers.json", expires_on)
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
        exit_code = module.main()
        return exit_code, capsys.readouterr().out

    assert run("2099-01-01") == (0, f"--ignore-vuln\n{VULN}\n")
    assert run("2020-01-01") == (1, "")


@pytest.mark.parametrize(
    ("today", "expected"),
    [
        (EXPIRY.isoformat(), (0, f"--ignore-vuln\n{VULN}\n")),
        (FIRST_REFUSED.isoformat(), (1, "")),
    ],
)
def test_committed_manifest_flag_disappears_once_lapsed(
    today, expected, monkeypatch, capsys
) -> None:
    module = _load_script_module("check_pip_audit_waivers")
    monkeypatch.setattr(
        sys,
        "argv",
        ["check", "--waiver-file", str(MANIFEST), "--today", today],
    )

    assert (module.main(), capsys.readouterr().out) == expected


@pytest.mark.parametrize("today", ["20270105", "2027-02-30", "tomorrow"])
def test_cli_rejects_a_malformed_evaluation_date(today, monkeypatch) -> None:
    module = _load_script_module("check_pip_audit_waivers")
    monkeypatch.setattr(sys, "argv", ["check", "--today", today])

    with pytest.raises(SystemExit) as excinfo:
        module.parse_args()

    assert excinfo.value.code == 2


def test_default_evaluation_date_is_utc_not_host_local(tmp_path, monkeypatch) -> None:
    module = _load_script_module("check_pip_audit_waivers")
    waivers = module.load_waivers(
        _write_manifest(tmp_path / "waivers.json", EXPIRY.isoformat())
    )

    class _UtcClock(datetime):
        @classmethod
        def now(cls, tz=None):
            assert tz is timezone.utc
            return cls(2027, 1, 19, 0, 30, tzinfo=tz)

    monkeypatch.setattr(module, "datetime", _UtcClock)

    assert module.find_expired_waivers(waivers) == waivers
