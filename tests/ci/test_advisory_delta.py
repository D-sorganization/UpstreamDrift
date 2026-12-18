"""Offline contract for the npm advisory-delta gate (UD #16905, Fix 1a).

Every audit report is an injected fixture; the only subprocesses are ``git`` on
a throwaway repository and a stub ``npm`` executable, so nothing here touches
the network or the live advisory feed.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path

import pytest

from scripts.ci import advisory_delta

pytestmark = pytest.mark.unit

SHA = "a" * 40
GHSA_A = "GHSA-aaaa-aaaa-aaaa"
GHSA_B = "GHSA-bbbb-bbbb-bbbb"


def _via(ghsa: str, package: str, severity: str) -> dict[str, object]:
    return {
        "source": 1,
        "name": package,
        "severity": severity,
        "url": f"https://github.com/advisories/{ghsa}",
    }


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
    tmp_path: Path,
    base: object,
    head: object,
    *extra: str,
    base_sha: str = SHA,
) -> int:
    return advisory_delta.main(
        [
            "--ecosystem",
            "npm",
            "--base-sha",
            base_sha,
            "--repo-root",
            str(tmp_path),
            "--base-audit",
            str(_write(tmp_path / "base.json", base)),
            "--head-audit",
            str(_write(tmp_path / "head.json", head)),
            *extra,
        ]
    )


def _waiver_file(tmp_path: Path, expires_on: str) -> Path:
    path = tmp_path / "waivers.json"
    _write(
        path,
        {
            "schema_version": 1,
            "waivers": [
                {
                    "vuln": GHSA_A,
                    "package": "left-pad",
                    "reason": "no fixed release yet",
                    "tracked_in": "#16905",
                    "expires_on": expires_on,
                }
            ],
        },
    )
    return path


def test_newly_introduced_high_advisory_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = _run(tmp_path, _report(), _report((GHSA_A, "left-pad", "high")))
    assert code == 1
    assert f"{GHSA_A} in left-pad" in capsys.readouterr().out


def test_newly_introduced_critical_advisory_fails(tmp_path: Path) -> None:
    assert _run(tmp_path, _report(), _report((GHSA_A, "left-pad", "critical"))) == 1


def test_preexisting_advisory_passes(tmp_path: Path) -> None:
    both = _report((GHSA_A, "left-pad", "critical"))
    assert _run(tmp_path, both, both) == 0


def test_findings_are_keyed_by_advisory_and_package(tmp_path: Path) -> None:
    """The same advisory reaching a second package is a new finding."""
    base = _report((GHSA_A, "left-pad", "high"))
    head = _report((GHSA_A, "left-pad", "high"), (GHSA_A, "right-pad", "high"))
    assert _run(tmp_path, base, head) == 1


def test_fixed_advisory_passes(tmp_path: Path) -> None:
    assert _run(tmp_path, _report((GHSA_A, "left-pad", "high")), _report()) == 0


def test_below_threshold_new_advisory_passes_by_default(tmp_path: Path) -> None:
    head = _report((GHSA_A, "left-pad", "moderate"))
    assert _run(tmp_path, _report(), head) == 0
    assert _run(tmp_path, _report(), head, "--fail-on", "moderate") == 1


def test_transitive_pointer_is_not_double_counted(tmp_path: Path) -> None:
    """A string ``via`` points at the carrier's entry and carries no advisory."""
    head = _report((GHSA_A, "left-pad", "high"))
    head["vulnerabilities"]["app"] = {"name": "app", "via": ["left-pad"]}  # type: ignore[index]
    parsed = advisory_delta.parse_audit_report(head)
    assert parsed == {(GHSA_A, "left-pad"): "high"}


def test_waived_advisory_passes(tmp_path: Path) -> None:
    waivers = _waiver_file(tmp_path, "2999-01-01")
    head = _report((GHSA_A, "left-pad", "high"))
    assert _run(tmp_path, _report(), head, "--waiver-file", str(waivers)) == 0


def test_waiver_covers_only_its_own_package_and_advisory(tmp_path: Path) -> None:
    waivers = _waiver_file(tmp_path, "2999-01-01")
    head = _report((GHSA_B, "left-pad", "high"))
    assert _run(tmp_path, _report(), head, "--waiver-file", str(waivers)) == 1


def test_expired_waiver_does_not_apply(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    waivers = _waiver_file(tmp_path, "2000-01-01")
    head = _report((GHSA_A, "left-pad", "high"))
    assert _run(tmp_path, _report(), head, "--waiver-file", str(waivers)) == 1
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
    code = _run(tmp_path, _report(), _report(), "--waiver-file", str(bad))
    assert code == 2


def _git(repo: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
    }
    done = subprocess.run(
        ["git", *args], cwd=repo, env=env, capture_output=True, text=True, check=True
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


def test_unchanged_lockfile_skips_without_auditing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, base = _repo_with_lock(tmp_path, '{"marker": "same"}', '{"marker": "same"}')
    code = advisory_delta.main(
        ["--ecosystem", "npm", "--base-sha", base, "--repo-root", str(repo)]
    )
    assert code == 0
    assert "lockfile unchanged" in capsys.readouterr().out


def _stub_npm(tmp_path: Path, reports: dict[str, object]) -> Path:
    """A real executable standing in for npm: prints the report for the lockfile."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for marker, report in reports.items():
        _write(tmp_path / f"{marker}.report", report)
    script = bin_dir / "npm"
    script.write_text(
        "#!/bin/sh\n"
        f'echo "$@" >> "{tmp_path}/npm-args.log"\n'
        'marker=$(sed -n \'s/.*"marker": *"\\([a-z]*\\)".*/\\1/p\' package-lock.json)\n'
        f'cat "{tmp_path}/$marker.report"\n'
        "exit 1\n",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return bin_dir


def test_changed_lockfile_audits_base_and_head_through_npm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo, base = _repo_with_lock(tmp_path, '{"marker": "base"}', '{"marker": "head"}')
    bin_dir = _stub_npm(
        tmp_path,
        {"base": _report(), "head": _report((GHSA_A, "left-pad", "high"))},
    )
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    code = advisory_delta.main(
        ["--ecosystem", "npm", "--base-sha", base, "--repo-root", str(repo)]
    )
    assert code == 1
    assert f"{GHSA_A} in left-pad" in capsys.readouterr().out
    calls = (tmp_path / "npm-args.log").read_text(encoding="utf-8").splitlines()
    assert calls == ["audit --package-lock-only --json"] * 2


def test_unreadable_npm_output_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, base = _repo_with_lock(tmp_path, '{"marker": "base"}', '{"marker": "head"}')
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    silent = bin_dir / "npm"
    silent.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    silent.chmod(silent.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    code = advisory_delta.main(
        ["--ecosystem", "npm", "--base-sha", base, "--repo-root", str(repo)]
    )
    assert code == 2
