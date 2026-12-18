"""Offline contract for the npm advisory-delta gate (UD #16905, Fix 1a).

Audit reports are injected fixtures; nothing touches the network or live feed.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from scripts.ci import advisory_delta

pytestmark = pytest.mark.unit

SHA = "a" * 40
GHSA_A = "GHSA-aaaa-aaaa-aaaa"
GHSA_B = "GHSA-bbbb-bbbb-bbbb"


def _via(ghsa: str, package: str, severity: str) -> dict[str, object]:
    url = f"https://github.com/advisories/{ghsa}"
    return {"source": 1, "name": package, "severity": severity, "url": url}


def _report(*rows: tuple[str, str, str]) -> dict[str, object]:
    """Build an ``npm audit --json`` (version 2) report from (ghsa, pkg, sev)."""
    vulnerabilities: dict[str, dict[str, object]] = {}
    for ghsa, package, severity in rows:
        entry = vulnerabilities.setdefault(package, {"name": package, "via": []})
        entry["via"].append(_via(ghsa, package, severity))  # type: ignore[union-attr]
    return {"auditReportVersion": 2, "vulnerabilities": vulnerabilities}


def _write(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _run(
    tmp_path: Path, base: object, head: object, *extra: str, base_sha: str = SHA
) -> int:
    base_json = _write(tmp_path / "base.json", base)
    head_json = _write(tmp_path / "head.json", head)
    argv = ["--ecosystem", "npm", "--base-sha", base_sha, "--repo-root", str(tmp_path)]
    argv += ["--base-audit", str(base_json), "--head-audit", str(head_json), *extra]
    return advisory_delta.main(argv)


def _waiver_file(tmp_path: Path, expires_on: str) -> Path:
    waiver = {"vuln": GHSA_A, "package": "left-pad", "reason": "no fix yet"}
    waiver |= {"tracked_in": "#16905", "expires_on": expires_on}
    return _write(tmp_path / "waivers.json", {"schema_version": 1, "waivers": [waiver]})


def test_new_advisory_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(tmp_path, _report(), _report((GHSA_A, "left-pad", "high"))) == 1
    assert f"{GHSA_A} in left-pad" in capsys.readouterr().out
    assert _run(tmp_path, _report(), _report((GHSA_A, "left-pad", "critical"))) == 1


def test_preexisting_and_fixed_advisories_pass(tmp_path: Path) -> None:
    both = _report((GHSA_A, "left-pad", "critical"))
    assert _run(tmp_path, both, both) == 0
    assert _run(tmp_path, both, _report()) == 0


def test_findings_are_keyed_by_advisory_and_package(tmp_path: Path) -> None:
    one = (GHSA_A, "left-pad", "high")
    assert (
        _run(tmp_path, _report(one), _report(one, (GHSA_A, "right-pad", "high"))) == 1
    )


def test_below_threshold_new_advisory_passes_by_default(tmp_path: Path) -> None:
    head = _report((GHSA_A, "left-pad", "moderate"))
    assert _run(tmp_path, _report(), head) == 0
    assert _run(tmp_path, _report(), head, "--fail-on", "moderate") == 1


def test_transitive_pointer_is_not_double_counted() -> None:
    head = _report((GHSA_A, "left-pad", "high"))
    head["vulnerabilities"]["app"] = {"name": "app", "via": ["left-pad"]}  # type: ignore[index]
    assert advisory_delta.parse_audit_report(head) == {(GHSA_A, "left-pad"): "high"}


def test_waiver_applies_only_to_its_own_advisory_and_package(tmp_path: Path) -> None:
    waivers = str(_waiver_file(tmp_path, "2999-01-01"))
    mine = _report((GHSA_A, "left-pad", "high"))
    other = _report((GHSA_B, "left-pad", "high"))
    assert _run(tmp_path, _report(), mine, "--waiver-file", waivers) == 0
    assert _run(tmp_path, _report(), other, "--waiver-file", waivers) == 1


def test_expired_waiver_does_not_apply(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    waivers = str(_waiver_file(tmp_path, "2000-01-01"))
    head = _report((GHSA_A, "left-pad", "high"))
    assert _run(tmp_path, _report(), head, "--waiver-file", waivers) == 1
    assert "expired advisory waiver ignored" in capsys.readouterr().out


@pytest.mark.parametrize("bad_sha", ["", "not-a-sha", "abc", "g" * 40, "a" * 41])
def test_invalid_base_sha_is_a_contract_violation(tmp_path: Path, bad_sha: str) -> None:
    assert _run(tmp_path, _report(), _report(), base_sha=bad_sha) == 2


@pytest.mark.parametrize(
    "broken",
    [
        [],
        {"error": {"code": "ENOAUDIT", "summary": "registry unreachable"}},
        {"auditReportVersion": 2},
        {"vulnerabilities": {"p": {"via": [_via(GHSA_A, "p", "catastrophic")]}}},
        {"vulnerabilities": {"p": {"via": [{"name": "p", "severity": "high"}]}}},
    ],
)
def test_unparsable_audit_fails_closed(tmp_path: Path, broken: object) -> None:
    """A broken report must never read as 'no findings'."""
    assert _run(tmp_path, _report(), broken) == 2


def test_invalid_waiver_file_fails_closed(tmp_path: Path) -> None:
    bad = _write(tmp_path / "bad.json", {"schema_version": 99, "waivers": []})
    assert _run(tmp_path, _report(), _report(), "--waiver-file", str(bad)) == 2


def _git(repo: Path, *args: str) -> str:
    ident = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    done = subprocess.run(
        ["git", *ident, *args], cwd=repo, capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


def _repo_with_lock(tmp_path: Path, base_lock: str, head_lock: str) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    (repo / "ui").mkdir(parents=True)
    _git(repo, "init", "-q")
    (repo / "ui" / "package.json").write_text("{}", encoding="utf-8")
    (repo / "ui" / "package-lock.json").write_text(base_lock, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "ui" / "package-lock.json").write_text(head_lock, encoding="utf-8")
    return repo, base


def _main_in(repo: Path, base: str) -> int:
    argv = ["--ecosystem", "npm", "--base-sha", base, "--repo-root", str(repo)]
    return advisory_delta.main(argv)


def test_unchanged_lockfile_skips(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, base = _repo_with_lock(tmp_path, '{"marker": "same"}', '{"marker": "same"}')
    assert _main_in(repo, base) == 0
    assert "lockfile unchanged" in capsys.readouterr().out


def test_changed_lockfile_audits_base_and_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, base = _repo_with_lock(tmp_path, '{"marker": "base"}', '{"marker": "head"}')
    reports = {'{"marker": "base"}': {}, '{"marker": "head"}': {(GHSA_A, "x"): "high"}}
    audited: list[str] = []

    def fake_audit(_manifest: str, lockfile: str) -> dict[tuple[str, str], str]:
        audited.append(lockfile)
        return reports[lockfile]

    monkeypatch.setattr(advisory_delta, "_run_npm_audit", fake_audit)
    assert _main_in(repo, base) == 1
    assert f"{GHSA_A} in x" in capsys.readouterr().out
    assert audited == list(reports)


def _done(stdout: str, stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(["npm"], 1, stdout, stderr)


def _patch_audit(monkeypatch: pytest.MonkeyPatch, outcomes: list[object]) -> list[int]:
    calls: list[int] = []

    def fake(*_a: object, **_k: object) -> object:
        calls.append(1)
        outcome = outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(advisory_delta.subprocess, "run", fake)
    monkeypatch.setattr(advisory_delta.time, "sleep", lambda _s: None)
    return calls


FLAKY = _done("", "npm ERR! code EAI_AGAIN")
OK = _done(json.dumps(_report((GHSA_A, "left-pad", "high"))))


@pytest.mark.parametrize(
    ("outcomes", "calls", "error"),
    [
        ([subprocess.TimeoutExpired("npm", 1)], 1, "timed out"),
        ([FLAKY] * 5, 3, "no JSON"),
        ([FLAKY, FLAKY, OK], 3, None),
        ([FLAKY, OK], 2, None),
    ],
)
def test_npm_audit_fails_closed_and_retries_transients_boundedly(
    monkeypatch: pytest.MonkeyPatch,
    outcomes: list[object],
    calls: int,
    error: str | None,
) -> None:
    seen = _patch_audit(monkeypatch, outcomes)
    if error:
        with pytest.raises(advisory_delta.AdvisoryDeltaError, match=error):
            advisory_delta._run_npm_audit("{}", "{}")
    else:
        assert advisory_delta._run_npm_audit("{}", "{}") == {
            (GHSA_A, "left-pad"): "high"
        }
    assert len(seen) == calls
