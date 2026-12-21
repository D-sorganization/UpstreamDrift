"""Offline contract for the npm advisory-delta gate (UD #16905, Fix 1a).

Audit reports are injected fixtures; nothing touches the network or live feed.
Every repository fixture is synthetic and local: ``git init`` in ``tmp_path``.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from scripts.ci import advisory_delta

pytestmark = pytest.mark.unit

GHSA_A = "GHSA-aaaa-aaaa-aaaa"
GHSA_B = "GHSA-bbbb-bbbb-bbbb"
MANIFEST = '{"name": "ui", "version": "0.0.0"}'
LOCK = '{"lockfileVersion": 3, "name": "ui", "packages": {}}'
LOCK_B = '{"lockfileVersion": 3, "name": "ui", "packages": {"x": {}}}'


def _via(ghsa: str, package: str, severity: str) -> dict[str, object]:
    url = f"https://github.com/advisories/{ghsa}"
    return {"source": 1, "name": package, "severity": severity, "url": url}


def _report(*rows: tuple[str, str, str]) -> dict[str, object]:
    """Build an ``npm audit --json`` (version 2) report from (ghsa, pkg, sev)."""
    vias: dict[str, list[dict[str, object]]] = {}
    for ghsa, package, severity in rows:
        vias.setdefault(package, []).append(_via(ghsa, package, severity))
    vulnerabilities = {
        name: {"name": name, "via": found} for name, found in vias.items()
    }
    return {"auditReportVersion": 2, "vulnerabilities": vulnerabilities}


def _write(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _git(repo: Path, *args: str) -> str:
    ident = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    done = subprocess.run(
        ["git", *ident, *args], cwd=repo, capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


def _commit(repo: Path, files: dict[str, str] | None, message: str) -> str:
    ui = repo / "ui"
    ui.mkdir(parents=True, exist_ok=True)
    for name in ("package.json", "package-lock.json"):
        target = ui / name
        target.unlink(missing_ok=True)
    for name, text in (files or {}).items():
        (ui / name).write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--allow-empty", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _repo(
    tmp_path: Path,
    *,
    base: dict[str, str] | None = None,
    head: dict[str, str] | None = None,
) -> tuple[Path, str, str]:
    """Create a repo whose base and head commits hold the given ``ui/`` files."""
    base = (
        {"package.json": MANIFEST, "package-lock.json": LOCK} if base is None else base
    )
    head = (
        {"package.json": MANIFEST, "package-lock.json": LOCK_B}
        if head is None
        else head
    )
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    base_sha = _commit(repo, base, "base")
    head_sha = _commit(repo, head, "head")
    return repo, base_sha, head_sha


def _envelope(commit: str, lock_text: str | None, report: object) -> dict[str, object]:
    """Bind one audit payload to the commit and lockfile it was computed from."""
    if lock_text is None:
        digest = "absent"
    else:
        digest = hashlib.sha256(lock_text.encode(encoding="utf-8")).hexdigest()
    return {
        "provenance": {"commit": commit, "lockfile_sha256": digest},
        "report": report,
    }


def _argv(
    repo: Path, base_sha: str, *extra: str, head_sha: str | None = None
) -> list[str]:
    argv = ["--ecosystem", "npm", f"--base-sha={base_sha}", "--repo-root", str(repo)]
    if head_sha is not None:
        argv.append(f"--head-sha={head_sha}")
    return [*argv, *extra]


def _audits(
    tmp_path: Path,
    base: tuple[str, str | None, object],
    head: tuple[str, str | None, object],
) -> list[str]:
    paths: list[str] = []
    for name, (commit, lock_text, report) in (("base", base), ("head", head)):
        paths.append(
            str(_write(tmp_path / f"{name}.json", _envelope(commit, lock_text, report)))
        )
    return ["--base-audit", paths[0], "--head-audit", paths[1]]


def _run(
    tmp_path: Path,
    repo: Path,
    base_sha: str,
    base_report: object,
    head_report: object,
    *extra: str,
    base_lock: str | None = LOCK,
    head_lock: str | None = LOCK_B,
    base_commit: str | None = None,
    head_commit: str | None = None,
    head_sha: str | None = None,
) -> int:
    """Run the gate on bound precomputed reports for the fixture repo."""
    head_rev = head_commit or _git(repo, "rev-parse", "HEAD")
    argv = _argv(
        repo,
        base_sha,
        *_audits(
            tmp_path,
            (base_commit or base_sha, base_lock, base_report),
            (head_rev, head_lock, head_report),
        ),
        *extra,
        head_sha=head_sha,
    )
    return advisory_delta.main(argv)


def _waiver_file(tmp_path: Path, expires_on: str) -> Path:
    waiver = {"vuln": GHSA_A, "package": "left-pad", "reason": "no fix yet"}
    waiver |= {"tracked_in": "#16905", "expires_on": expires_on}
    return _write(tmp_path / "waivers.json", {"schema_version": 1, "waivers": [waiver]})


def test_new_advisory_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo, base, _head = _repo(tmp_path)
    assert (
        _run(tmp_path, repo, base, _report(), _report((GHSA_A, "left-pad", "high")))
        == 1
    )
    assert f"{GHSA_A} in left-pad" in capsys.readouterr().out
    raised = _report((GHSA_A, "left-pad", "critical"))
    assert _run(tmp_path, repo, base, _report(), raised) == 1


def test_preexisting_and_fixed_advisories_pass(tmp_path: Path) -> None:
    repo, base, _head = _repo(tmp_path)
    both = _report((GHSA_A, "left-pad", "critical"))
    assert _run(tmp_path, repo, base, both, both) == 0
    assert _run(tmp_path, repo, base, both, _report()) == 0


def test_findings_are_keyed_by_advisory_and_package(tmp_path: Path) -> None:
    repo, base, _head = _repo(tmp_path)
    one = (GHSA_A, "left-pad", "high")
    head = _report(one, (GHSA_A, "right-pad", "high"))
    assert _run(tmp_path, repo, base, _report(one), head) == 1


def test_below_threshold_new_advisory_passes_by_default(tmp_path: Path) -> None:
    repo, base, _head = _repo(tmp_path)
    head = _report((GHSA_A, "left-pad", "moderate"))
    assert _run(tmp_path, repo, base, _report(), head) == 0
    assert _run(tmp_path, repo, base, _report(), head, "--fail-on", "moderate") == 1


def test_transitive_pointer_is_not_double_counted() -> None:
    head = _report((GHSA_A, "left-pad", "high"))
    head["vulnerabilities"]["app"] = {"name": "app", "via": ["left-pad"]}  # type: ignore[index]
    assert advisory_delta.parse_audit_report(head) == {(GHSA_A, "left-pad"): "high"}


def test_waiver_applies_only_to_its_own_advisory_and_package(tmp_path: Path) -> None:
    repo, base, _head = _repo(tmp_path)
    waivers = str(_waiver_file(tmp_path, "2999-01-01"))
    mine = _report((GHSA_A, "left-pad", "high"))
    other = _report((GHSA_B, "left-pad", "high"))
    assert _run(tmp_path, repo, base, _report(), mine, "--waiver-file", waivers) == 0
    assert _run(tmp_path, repo, base, _report(), other, "--waiver-file", waivers) == 1


def test_expired_waiver_does_not_apply(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, base, _head = _repo(tmp_path)
    waivers = str(_waiver_file(tmp_path, "2000-01-01"))
    head = _report((GHSA_A, "left-pad", "high"))
    assert _run(tmp_path, repo, base, _report(), head, "--waiver-file", waivers) == 1
    assert "expired advisory waiver ignored" in capsys.readouterr().out


@pytest.mark.parametrize(
    "bad_sha",
    ["", " ", "not-a-sha", "abc", "g" * 40, "a" * 41, "b" * 40, "-n", "HEAD~9"],
)
def test_unresolvable_base_sha_is_a_contract_violation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bad_sha: str
) -> None:
    repo, _base, _head = _repo(tmp_path)
    assert _run(tmp_path, repo, bad_sha, _report(), _report()) == 2
    assert "--base-sha" in capsys.readouterr().out


@pytest.mark.parametrize("bad_sha", ["", "b" * 40, "no-such-branch"])
def test_unresolvable_head_sha_is_a_contract_violation(
    tmp_path: Path, bad_sha: str
) -> None:
    repo, base, _head = _repo(tmp_path)
    assert _run(tmp_path, repo, base, _report(), _report(), head_sha=bad_sha) == 2


def test_short_sha_and_branch_name_resolve_to_commits(tmp_path: Path) -> None:
    repo, base, _head = _repo(tmp_path)
    short = _git(repo, "rev-parse", "--short", base)
    _git(repo, "branch", "base-line", base)
    head_report = _report((GHSA_A, "left-pad", "high"))
    assert _run(tmp_path, repo, short, _report(), head_report, base_commit=base) == 1
    assert (
        _run(tmp_path, repo, "base-line", _report(), head_report, base_commit=base) == 1
    )


def test_worktree_content_is_never_audited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gate audits the commits the event names, not a dirty working tree."""
    repo, base, _head = _repo(tmp_path)
    (repo / "ui" / "package-lock.json").write_text('{"dirty": true}', encoding="utf-8")
    audited: list[str] = []

    def fake_audit(_manifest: str, lockfile: str) -> dict[tuple[str, str], str]:
        audited.append(lockfile)
        return {}

    monkeypatch.setattr(advisory_delta, "_run_npm_audit", fake_audit)
    assert advisory_delta.main(_argv(repo, base)) == 0
    assert audited == [LOCK, LOCK_B]


def test_identical_pairs_are_not_applicable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pair = {"package.json": MANIFEST, "package-lock.json": LOCK}
    repo, base, _head = _repo(tmp_path, base=pair, head=pair)
    monkeypatch.setattr(
        advisory_delta, "_run_npm_audit", lambda *_a: pytest.fail("must not audit")
    )
    assert advisory_delta.main(_argv(repo, base)) == 0
    assert "not applicable" in capsys.readouterr().out


def test_absent_head_pair_is_not_applicable_on_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, base, _head = _repo(tmp_path, head={})
    monkeypatch.setattr(
        advisory_delta, "_run_npm_audit", lambda *_a: pytest.fail("must not audit")
    )
    assert advisory_delta.main(_argv(repo, base)) == 0
    assert "not applicable" in capsys.readouterr().out


def test_absent_base_pair_counts_every_head_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, base, _head = _repo(tmp_path, base={})
    monkeypatch.setattr(
        advisory_delta,
        "_run_npm_audit",
        lambda *_a: {(GHSA_A, "left-pad"): "high"},
    )
    assert advisory_delta.main(_argv(repo, base)) == 1
    out = capsys.readouterr().out
    assert "absent at base" in out
    assert f"{GHSA_A} in left-pad" in out


@pytest.mark.parametrize(
    "files",
    [
        {"package.json": MANIFEST},
        {"package-lock.json": LOCK},
        {"package.json": "{not json", "package-lock.json": LOCK},
        {"package.json": MANIFEST, "package-lock.json": '{"packages": {}}'},
        {"package.json": MANIFEST, "package-lock.json": '{"lockfileVersion": true}'},
    ],
)
def test_unqualified_head_pair_fails_closed(
    tmp_path: Path, files: dict[str, str]
) -> None:
    repo, base, _head = _repo(tmp_path, head=files)
    assert advisory_delta.main(_argv(repo, base)) == 2


@pytest.mark.parametrize(
    "files", [{"package.json": MANIFEST}, {"package-lock.json": LOCK}]
)
def test_half_base_pair_fails_closed(tmp_path: Path, files: dict[str, str]) -> None:
    repo, base, _head = _repo(tmp_path, base=files)
    assert advisory_delta.main(_argv(repo, base)) == 2


def test_git_failure_is_not_reported_as_an_absent_lockfile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, base, head = _repo(tmp_path)
    real_run = subprocess.run

    def broken(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        if list(cmd[:2]) == ["git", "ls-tree"] and base in cmd:
            return subprocess.CompletedProcess(
                cmd, 128, b"", b"fatal: unable to read tree"
            )
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(advisory_delta.subprocess, "run", broken)
    assert _run(tmp_path, repo, base, _report(), _report(), head_commit=head) == 2
    assert "cannot list" in capsys.readouterr().out


@pytest.mark.parametrize("ui_dir", ["..", "../etc", "/etc", "."])
def test_ui_dir_outside_the_repo_is_rejected(tmp_path: Path, ui_dir: str) -> None:
    repo, base, _head = _repo(tmp_path)
    assert advisory_delta.main(_argv(repo, base, "--ui-dir", ui_dir)) == 2


@pytest.mark.parametrize(
    "broken",
    [
        [],
        "  ",
        {},
        {"error": {"code": "ENOAUDIT", "summary": "registry unreachable"}},
        {"auditReportVersion": 2},
        {"auditReportVersion": 3, "vulnerabilities": {}},
        {"vulnerabilities": {"p": {"via": [_via(GHSA_A, "p", "catastrophic")]}}},
        {"vulnerabilities": {"p": {"via": [{"name": "p", "severity": "high"}]}}},
        {"vulnerabilities": {"p": {"name": "p"}}},
        {"vulnerabilities": {"p": {"via": "left-pad"}}},
        {"vulnerabilities": {"p": {"via": ["left-pad"]}}},
    ],
)
def test_unparsable_audit_fails_closed(tmp_path: Path, broken: object) -> None:
    """A broken, empty or unknown report must never read as 'no findings'."""
    repo, base, _head = _repo(tmp_path)
    assert _run(tmp_path, repo, base, _report(), broken) == 2


def test_invalid_waiver_file_fails_closed(tmp_path: Path) -> None:
    repo, base, _head = _repo(tmp_path)
    bad = _write(tmp_path / "bad.json", {"schema_version": 99, "waivers": []})
    assert (
        _run(tmp_path, repo, base, _report(), _report(), "--waiver-file", str(bad)) == 2
    )


def _bound(
    tmp_path: Path, name: str, commit: str, lock: str | None, report: object
) -> str:
    return str(_write(tmp_path / f"{name}.json", _envelope(commit, lock, report)))


def test_precomputed_reports_need_bound_provenance(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, base, head = _repo(tmp_path)
    head_report = _report((GHSA_A, "left-pad", "high"))
    plain = _write(tmp_path / "plain.json", head_report)
    good_base = _bound(tmp_path, "good_base", base, LOCK, _report())
    assert (
        advisory_delta.main(
            _argv(repo, base, "--base-audit", str(plain), "--head-audit", str(plain))
        )
        == 2
    )
    assert "provenance" in capsys.readouterr().out
    stale = _bound(tmp_path, "stale", "c" * 40, LOCK_B, head_report)
    assert (
        advisory_delta.main(
            _argv(repo, base, "--base-audit", good_base, "--head-audit", stale)
        )
        == 2
    )
    assert "bound to commit" in capsys.readouterr().out
    wrong_lock = _bound(tmp_path, "wrong_lock", head, LOCK, head_report)
    assert (
        advisory_delta.main(
            _argv(repo, base, "--base-audit", good_base, "--head-audit", wrong_lock)
        )
        == 2
    )
    assert "lockfile_sha256" in capsys.readouterr().out


@pytest.mark.parametrize("mutation", ["extra-key", "extra-provenance", "absent-digest"])
def test_precomputed_provenance_rejects_unknown_shape(
    tmp_path: Path, mutation: str
) -> None:
    repo, base, head = _repo(tmp_path)
    envelope = _envelope(head, LOCK_B, _report())
    if mutation == "extra-key":
        envelope["note"] = "trust me"
    elif mutation == "extra-provenance":
        envelope["provenance"]["lockfile"] = "ui/package-lock.json"  # type: ignore[index]
    else:
        envelope["provenance"]["lockfile_sha256"] = "absent"  # type: ignore[index]
    path = _write(tmp_path / "shaped.json", envelope)
    good_base = _bound(tmp_path, "good_base", base, LOCK, _report())
    argv = _argv(repo, base, "--base-audit", good_base, "--head-audit", str(path))
    assert advisory_delta.main(argv) == 2


def test_precomputed_reports_must_be_supplied_together(tmp_path: Path) -> None:
    repo, base, _head = _repo(tmp_path)
    only = _bound(tmp_path, "only", base, LOCK, _report())
    assert advisory_delta.main(_argv(repo, base, "--base-audit", only)) == 2
    assert advisory_delta.main(_argv(repo, base, "--head-audit", only)) == 2


def test_bound_precomputed_reports_are_audited_offline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, base, head = _repo(tmp_path)
    argv = _argv(
        repo,
        base,
        *_audits(
            tmp_path,
            (base, LOCK, _report()),
            (head, LOCK_B, _report((GHSA_A, "left-pad", "high"))),
        ),
    )
    assert advisory_delta.main(argv) == 1
    out = capsys.readouterr().out
    assert "source=precomputed" in out
    assert f"{GHSA_A} in left-pad" in out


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
