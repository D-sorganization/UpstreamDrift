"""Fail-closed ingress and escalation contract for the advisory-delta gate (UD #16905).

Offline and deterministic: audit payloads are injected fixtures and every
repository fixture is a synthetic ``git init`` in ``tmp_path``. Nothing reaches
the network.

These vectors cover the parts of #16905's Design-by-Contract acceptance that the
first implementation wave left open:

* ``json.loads`` accepts ``NaN``/``Infinity``/``-Infinity`` as data, so a corrupt
  audit document was silently reinterpreted instead of failing closed;
* the ``via`` graph was walked without a node bound;
* a finding already present at base but *escalated* across ``--fail-on`` at head
  counted as neither new nor blocking.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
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
NON_FINITE = ("NaN", "Infinity", "-Infinity")


def _via(ghsa: str, package: str, severity: str) -> dict[str, object]:
    return {
        "source": 1,
        "name": package,
        "severity": severity,
        "url": f"https://github.com/advisories/{ghsa}",
    }


def _report(*rows: tuple[str, str, str]) -> dict[str, object]:
    vias: dict[str, list[dict[str, object]]] = {}
    for ghsa, package, severity in rows:
        vias.setdefault(package, []).append(_via(ghsa, package, severity))
    vulnerabilities = {
        name: {"name": name, "via": found} for name, found in vias.items()
    }
    return {"auditReportVersion": 2, "vulnerabilities": vulnerabilities}


def _git(repo: Path, *args: str) -> str:
    ident = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    done = subprocess.run(
        ["git", *ident, *args], cwd=repo, capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


def _commit(repo: Path, files: dict[str, str], message: str) -> str:
    ui = repo / "ui"
    ui.mkdir(parents=True, exist_ok=True)
    for name in ("package.json", "package-lock.json"):
        (ui / name).unlink(missing_ok=True)
    for name, text in files.items():
        (ui / name).write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _repo(tmp_path: Path, *, head_lock: str = LOCK_B) -> tuple[Path, str, str]:
    """A repo whose base/head differ only in ``ui/package-lock.json`` content."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    base_sha = _commit(
        repo, {"package.json": MANIFEST, "package-lock.json": LOCK}, "base"
    )
    head_sha = _commit(
        repo, {"package.json": MANIFEST, "package-lock.json": head_lock}, "head"
    )
    return repo, base_sha, head_sha


def _envelope(commit: str, lock_text: str, report: object) -> dict[str, object]:
    digest = hashlib.sha256(lock_text.encode(encoding="utf-8")).hexdigest()
    return {
        "provenance": {"commit": commit, "lockfile_sha256": digest},
        "report": report,
    }


def _run(
    tmp_path: Path,
    repo: Path,
    base_sha: str,
    base_report: object,
    head_report: object,
    *extra: str,
    head_lock: str = LOCK_B,
) -> int:
    """Drive the real CLI entry point on bound, precomputed reports."""
    head_sha = _git(repo, "rev-parse", "HEAD")
    base_doc = tmp_path / "base.json"
    head_doc = tmp_path / "head.json"
    base_doc.write_text(
        json.dumps(_envelope(base_sha, LOCK, base_report)), encoding="utf-8"
    )
    head_doc.write_text(
        json.dumps(_envelope(head_sha, head_lock, head_report)), encoding="utf-8"
    )
    return advisory_delta.main(
        [
            "--ecosystem",
            "npm",
            f"--base-sha={base_sha}",
            "--repo-root",
            str(repo),
            "--base-audit",
            str(base_doc),
            "--head-audit",
            str(head_doc),
            *extra,
        ]
    )


# --- ingress: non-finite JSON tokens must never read as data ---------------

NON_FINITE_SLOTS = {
    # a NaN source used to become the advisory id "nan"
    "advisory source": (
        '{"auditReportVersion":2,"vulnerabilities":{"p":{"name":"p","via":[{"source": '
        '{t},"severity":"high","url":"https://github.com/advisories/GHSA-a"}]}}}'
    ),
    "package name": (
        '{"auditReportVersion":2,"vulnerabilities":{"p":{"name": {t},'
        '"via":[{"source":1,"severity":"high",'
        '"url":"https://github.com/advisories/GHSA-a"}]}}}'
    ),
    "report version": '{"auditReportVersion": {t},"vulnerabilities":{}}',
}


@pytest.mark.parametrize("slot", sorted(NON_FINITE_SLOTS))
@pytest.mark.parametrize("token", NON_FINITE)
def test_non_finite_token_in_a_report_is_not_data(token: str, slot: str) -> None:
    doc = NON_FINITE_SLOTS[slot].replace("{t}", token)
    with pytest.raises(advisory_delta.AdvisoryDeltaError, match="non-finite"):
        advisory_delta.parse_audit_text(doc)


@pytest.mark.parametrize("token", NON_FINITE)
def test_non_finite_lockfile_value_fails_closed(
    tmp_path: Path, token: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """A corrupt lockfile is a contract violation, never an empty audit."""
    corrupt = (
        '{"lockfileVersion": 3, "name": "ui", "packages": {"x": {"v": ' + token + "}}}"
    )
    repo, base, _head = _repo(tmp_path, head_lock=corrupt)
    rc = advisory_delta.main(
        ["--ecosystem", "npm", f"--base-sha={base}", "--repo-root", str(repo)]
    )
    assert rc == 2
    assert "non-finite" in capsys.readouterr().out


def test_finite_numbers_still_parse() -> None:
    """The guard rejects JSON *constants*, not ordinary numeric data."""
    doc = json.dumps(
        {
            "auditReportVersion": 2,
            "vulnerabilities": {
                "p": {"name": "p", "via": [_via(GHSA_A, "p", "high")], "range": "1.0"}
            },
        }
    )
    assert advisory_delta.parse_audit_text(doc) == {(GHSA_A, "p"): "high"}


# --- ingress: bounded via-graph -------------------------------------------


def test_via_graph_is_bounded() -> None:
    bound = advisory_delta.MAX_VIA_NODES
    assert isinstance(bound, int)
    assert not isinstance(bound, bool)
    assert 0 < bound <= 100_000


def test_via_nodes_over_the_bound_fail_closed() -> None:
    over = advisory_delta.MAX_VIA_NODES + 1
    report = {
        "auditReportVersion": 2,
        "vulnerabilities": {
            "p": {
                "name": "p",
                "via": [
                    {
                        "source": index,
                        "severity": "high",
                        "url": f"https://github.com/advisories/GHSA-{index}",
                    }
                    for index in range(over)
                ],
            }
        },
    }
    with pytest.raises(advisory_delta.AdvisoryDeltaError, match="node limit"):
        advisory_delta.parse_audit_report(report)


def test_cyclic_via_pointers_terminate() -> None:
    """Mutual ``pkg-a <-> pkg-b`` references must not recurse or hang."""
    report: dict[str, Any] = {
        "auditReportVersion": 2,
        "vulnerabilities": {
            "pkg-a": {
                "name": "pkg-a",
                "via": ["pkg-b", _via("GHSA-cyc0-0001-0002", "pkg-a", "high")],
            },
            "pkg-b": {"name": "pkg-b", "via": ["pkg-a", "pkg-b"]},
        },
    }
    findings = advisory_delta.parse_audit_report(report)
    assert ("GHSA-cyc0-0001-0002", "pkg-a") in findings


# --- the delta must see a threshold-crossing escalation --------------------


@pytest.mark.parametrize(
    ("base_sev", "head_sev", "expected"),
    [
        ("moderate", "critical", 1),  # crosses --fail-on high
        ("high", "critical", 1),
        ("info", "low", 0),  # stays below the threshold
        ("critical", "moderate", 0),  # de-escalation is a fix, not a finding
        ("low", "moderate", 0),
    ],
)
def test_threshold_crossing_escalation_blocks(
    tmp_path: Path, base_sev: str, head_sev: str, expected: int
) -> None:
    """A finding already at base whose rank rises across --fail-on is new."""
    repo, base, _head = _repo(tmp_path)
    rc = _run(
        tmp_path,
        repo,
        base,
        _report((GHSA_A, "left-pad", base_sev)),
        _report((GHSA_A, "left-pad", head_sev)),
        "--fail-on",
        "high",
    )
    assert rc == expected


def test_unchanged_preexisting_finding_still_passes(tmp_path: Path) -> None:
    """Publishing an advisory against an untouched pin must not evict the queue."""
    repo, base, _head = _repo(tmp_path)
    same = _report((GHSA_A, "left-pad", "critical"))
    assert _run(tmp_path, repo, base, same, same, "--fail-on", "high") == 0


def test_escalation_is_scoped_to_its_own_advisory_and_package(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A sibling package that did not escalate must not be pulled into the delta."""
    repo, base, _head = _repo(tmp_path)
    base_report = _report(
        (GHSA_A, "left-pad", "moderate"), (GHSA_B, "right-pad", "high")
    )
    head_report = _report(
        (GHSA_A, "left-pad", "critical"), (GHSA_B, "right-pad", "high")
    )
    rc = _run(tmp_path, repo, base, base_report, head_report, "--fail-on", "high")
    assert rc == 1
    out = capsys.readouterr().out
    assert f"{GHSA_A} in left-pad" in out
    assert GHSA_B not in out


def test_escalation_respects_an_active_waiver(tmp_path: Path) -> None:
    waiver = {
        "vuln": GHSA_A,
        "package": "left-pad",
        "reason": "upstream fix pending",
        "tracked_in": "#16905",
        "expires_on": "2999-01-01",
    }
    waiver_file = tmp_path / "waivers.json"
    waiver_file.write_text(
        json.dumps({"schema_version": 1, "waivers": [waiver]}), encoding="utf-8"
    )
    repo, base, _head = _repo(tmp_path)
    rc = _run(
        tmp_path,
        repo,
        base,
        _report((GHSA_A, "left-pad", "moderate")),
        _report((GHSA_A, "left-pad", "critical")),
        "--fail-on",
        "high",
        "--waiver-file",
        str(waiver_file),
    )
    assert rc == 0


# --- the gate validates payloads it is handed, not the caller's word -------


def test_forged_precomputed_report_with_non_finite_payload_fails_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Correct provenance must not vouch for a corrupt report body.

    The envelope is bound to the real commit and the real lockfile digest, so the
    only defect left is the payload — which the gate must still recompute.
    """
    repo, base, head = _repo(tmp_path)
    clean = json.dumps(_envelope(head, LOCK_B, _report((GHSA_A, "left-pad", "high"))))
    forged = clean.replace('"source": 1', '"source": NaN')
    assert forged != clean, "fixture injection was a no-op"
    head_doc = tmp_path / "forged.json"
    head_doc.write_text(forged, encoding="utf-8")
    base_doc = tmp_path / "base.json"
    base_doc.write_text(json.dumps(_envelope(base, LOCK, _report())), encoding="utf-8")
    rc = advisory_delta.main(
        [
            "--ecosystem",
            "npm",
            f"--base-sha={base}",
            "--repo-root",
            str(repo),
            "--base-audit",
            str(base_doc),
            "--head-audit",
            str(head_doc),
        ]
    )
    assert rc == 2
    assert "non-finite" in capsys.readouterr().out


# --- python -O parity: guards are explicit raises, never asserts ----------


def test_module_guards_survive_python_O() -> None:
    """Every contract check must be an ``if ...: raise``, not a bare ``assert``."""
    source = inspect.getsource(advisory_delta)
    code = re.sub(r"^\s*assert\b", "BARE_ASSERT", source, flags=re.MULTILINE)
    assert "BARE_ASSERT" not in code, "advisory_delta.py relies on assert for DbC"
