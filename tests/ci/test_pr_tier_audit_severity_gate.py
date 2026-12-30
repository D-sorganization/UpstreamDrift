"""The PR-tier dependency audit must block High/Critical OSV advisories (#16370).

Measured on ``origin/main`` (``0cccf0acdb6``): the PR-tier ``Security Audit`` step of the
``code-quality`` job built its pip-audit report from the default PyPI/ESMS feed, which
reports **0** findings for both committed locks even though OSV lists ``mako==1.3.12``
-> ``PYSEC-2026-4243``; and every step declaring a ``severity: CRITICAL,HIGH`` floor
lives in ``security-scans``, which never runs on a pull request.
"""

from __future__ import annotations

import http.server
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci-standard.yml"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ci import check_pip_audit_severity as gate  # noqa: E402

pytestmark = pytest.mark.unit

#: PYSEC-2026-4243's own vector: 6.5, i.e. Medium, which is why today's tree passes.
MAKO_VECTOR = "AV:N/AC:H/PR:N/UI:N/S:U/C:H/I:L/A:N"
#: An 8.8 High vector, used as the blocking fixture.
HIGH_VECTOR = "AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:H/A:H"
#: CVSS v3.1 changed-scope vectors. A changed scope adds a 1.08 multiplier to the
#: base score, so both land a full severity band above what an unchanged-scope
#: reading of the same metrics yields.
SCOPE_CHANGED_HIGH = "AV:N/AC:L/PR:N/UI:N/S:C/C:L/I:L/A:N"
SCOPE_CHANGED_CRITICAL = "AV:N/AC:L/PR:L/UI:N/S:C/C:H/I:H/A:N"
HIGH_ID = "GHSA-test-high-0001"
HIGH_RECORD = {"severity": [{"type": "CVSS_V3", "score": f"CVSS:3.1/{HIGH_VECTOR}"}]}
MEDIUM_RECORD = {"database_specific": {"severity": "MODERATE"}}
LOCKED = {
    "dependencies": [
        {
            "name": "widget",
            "version": "1.2.3",
            "vulns": [{"id": HIGH_ID, "fix_versions": ["1.2.4"]}],
        }
    ]
}


@pytest.mark.parametrize(
    ("vector", "expected"),
    [
        ("AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H", 9.8),
        (HIGH_VECTOR, 8.8),
        (MAKO_VECTOR, 6.5),
        ("AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H", 10.0),
        (SCOPE_CHANGED_HIGH, 7.2),
        (SCOPE_CHANGED_CRITICAL, 9.6),
        # No CIA impact means no base score, even though exploitability is maximal.
        ("AV:N/AC:L/PR:N/UI:N/S:U/C:N/I:N/A:N", 0.0),
        ("AV:N/AC:L/PR:N/UI:N/S:C/C:N/I:N/A:N", 0.0),
    ],
)
def test_cvss_v3_base_score_matches_published_scores(vector, expected) -> None:
    assert gate.cvss_v3_base_score(f"CVSS:3.1/{vector}") == pytest.approx(expected)


@pytest.mark.parametrize(
    ("vector", "expected"),
    [(SCOPE_CHANGED_HIGH, "high"), (SCOPE_CHANGED_CRITICAL, "critical")],
)
def test_changed_scope_vectors_reach_their_published_severity_band(
    vector, expected
) -> None:
    """A changed-scope advisory must not be downgraded below its published band.

    Without the 1.08 scope multiplier the vectors below resolve one band low (6.7 ->
    medium, 8.9 -> high), so a PYSEC-style record that carries only a CVSS vector would
    clear the default ``--fail-on high`` floor.
    """
    record = {"severity": [{"type": "CVSS_V3", "score": f"CVSS:3.1/{vector}"}]}
    assert gate.severity_from_osv_record(record) == expected


def test_cvss_v3_base_score_rejects_an_unsupported_version() -> None:
    with pytest.raises(ValueError, match="unsupported CVSS"):
        gate.cvss_v3_base_score("CVSS:4.0/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H")


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        (HIGH_RECORD, "high"),
        (
            {"severity": [{"type": "CVSS_V3.1", "score": f"CVSS:3.1/{HIGH_VECTOR}"}]},
            "high",
        ),
        (
            {"severity": [{"type": "CVSS_V3", "score": f"CVSS:3.1/{MAKO_VECTOR}"}]},
            "medium",
        ),
        (MEDIUM_RECORD, "medium"),
        ({}, "low"),
        ({**HIGH_RECORD, "database_specific": {"severity": "MODERATE"}}, "high"),
    ],
)
def test_severity_from_osv_record(record, expected) -> None:
    assert gate.severity_from_osv_record(record) == expected


def _fixture(tmp_path: Path, waivers: list[dict[str, str]] | None = None) -> list[str]:
    report = tmp_path / "pip-audit-report.json"
    report.write_text(json.dumps(LOCKED), encoding="utf-8")
    manifest = tmp_path / "pip_audit_waivers.json"
    manifest.write_text(
        json.dumps({"schema_version": 1, "waivers": waivers or []}), encoding="utf-8"
    )
    return ["--audit-report", str(report), "--waiver-file", str(manifest)]


def _waiver(package: str = "widget", expires_on: str = "2099-01-01") -> dict[str, str]:
    return {
        "vuln": HIGH_ID,
        "package": package,
        "reason": "accepted risk with an owner",
        "tracked_in": "#16370",
        "expires_on": expires_on,
    }


def _run(
    tmp_path: Path, argv: list[str], record: dict | None = None, error: bool = False
) -> int:
    def fetch(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        if error:
            raise OSError("temporary name resolution failure")
        return record or HIGH_RECORD

    with pytest.MonkeyPatch.context() as monkey:
        monkey.setattr(gate, "fetch_advisory", fetch)
        return gate.main(argv)


@pytest.mark.parametrize(
    ("extra", "record", "expected"),
    [
        pytest.param([], None, 1, id="high-blocks"),
        pytest.param([], MEDIUM_RECORD, 0, id="medium-passes"),
        pytest.param(["--fail-on", "critical"], None, 0, id="critical-floor"),
        pytest.param(["--fail-on", "nonsense"], None, 2, id="bad-floor"),
    ],
)
def test_gate_exit_codes(tmp_path, extra, record, expected) -> None:
    assert _run(tmp_path, _fixture(tmp_path) + extra, record) == expected


# PYSEC-2026-4322 is v4-only. Its 9.2 base score must block as Critical.
V4_CRITICAL = "CVSS:4.0/AV:N/AC:L/AT:P/PR:N/UI:N/VC:H/VI:H/VA:H/SC:N/SI:N/SA:N"
V4_MEDIUM = "CVSS:4.0/AV:N/AC:L/AT:N/PR:N/UI:N/VC:L/VI:N/VA:N/SC:N/SI:N/SA:N"


@pytest.mark.parametrize(
    ("vector", "expected"),
    [
        (V4_CRITICAL, 1),
        (V4_MEDIUM, 0),
        (V4_CRITICAL + "/AV:L", 2),
        (V4_CRITICAL + "/E:invalid", 2),
        ("CVSS:4.0/AV:N", 2),
        ("CVSS:3.1/" + HIGH_VECTOR, 2),
    ],
)
def test_v4_only_audit_decision(tmp_path: Path, vector: str, expected: int) -> None:
    record = {"severity": [{"type": "CVSS_V4", "score": vector}]}
    assert _run(tmp_path, _fixture(tmp_path), record) == expected


@pytest.mark.parametrize("suffix", ["", "/E:U", "/MVC:N/MVI:N/MVA:N"])
def test_v4_base_score_ignores_threat_and_environment(suffix: str) -> None:
    assert gate.cvss_v4_base_score(V4_CRITICAL + suffix) == pytest.approx(9.2)


@pytest.mark.parametrize(
    ("vector", "expected"), [(V4_CRITICAL, "critical"), (V4_MEDIUM, "high")]
)
def test_mixed_vectors_keep_the_worst_severity(vector: str, expected: str) -> None:
    v4 = {"type": "CVSS_V4", "score": vector}
    record = {**MEDIUM_RECORD, "severity": [*HIGH_RECORD["severity"], v4]}
    assert gate.severity_from_osv_record(record) == expected


def test_isolated_audit_installs_the_locked_v4_scorer() -> None:
    lock = (REPO_ROOT / "requirements-dev.lock").read_text(encoding="utf-8")
    pin = next(line for line in lock.splitlines() if line.startswith("cvss=="))
    step = _step("code-quality", "Security Audit")["run"]
    assert any(
        line.strip().startswith('"$audit_python" -m pip install ') and pin in line
        for line in step.splitlines()
    )


def test_waivers_only_cover_the_advisory_and_expiry_they_name(tmp_path: Path) -> None:
    cases = ((_waiver(),), (_waiver("other"),), (_waiver(expires_on="2020-01-01"),))
    for waivers, expected in zip(cases, (0, 1, 1), strict=True):
        assert _run(tmp_path, _fixture(tmp_path, list(waivers))) == expected


def test_blocking_annotation_names_package_and_fix(tmp_path: Path, capsys) -> None:
    assert _run(tmp_path, _fixture(tmp_path)) == 1
    captured = capsys.readouterr().err
    assert f"::error::High-severity advisory {HIGH_ID}" in captured
    assert "widget==1.2.3" in captured and "1.2.4" in captured


def test_empty_report_does_not_query_the_advisory_service(tmp_path: Path) -> None:
    def explode(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("an empty report must not query OSV")

    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"dependencies": []}), encoding="utf-8")
    argv = _fixture(tmp_path)
    with pytest.MonkeyPatch.context() as monkey:
        monkey.setattr(gate, "fetch_advisory", explode)
        assert gate.main(["--audit-report", str(empty), *argv[2:]]) == 0


def test_gate_fails_closed_on_service_and_report_errors(tmp_path: Path, capsys) -> None:
    assert _run(tmp_path, _fixture(tmp_path), error=True) == 2
    assert "severity gate failed" in capsys.readouterr().err
    assert gate.main(["--audit-report", str(tmp_path / "absent.json")]) == 2


def _job(name: str) -> dict[str, Any]:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    job: dict[str, Any] = workflow["jobs"][name]
    return job


def _step(job_name: str, step_name: str) -> dict[str, Any]:
    return next(s for s in _job(job_name)["steps"] if s.get("name") == step_name)


def test_gate_runs_on_the_pull_request_tier() -> None:
    """A gate that only runs at full tier cannot block a pull request (#16370)."""
    assert "tier" not in (_job("code-quality").get("if") or "")
    step = _step("code-quality", "Security Audit")
    assert "tier" not in (step.get("if") or "")
    assert step.get("continue-on-error") is not True


_STUB_PIP_AUDIT = '''"""Stand in for ``python -m pip_audit`` inside the Security Audit step."""
import json
import os
import sys

argv = sys.argv[1:]
out = argv[argv.index("--output") + 1] if "--output" in argv else None
report_call = out is not None or (
    "--format" in argv and argv[argv.index("--format") + 1] == "json"
)
high = report_call and "osv" in argv and os.environ["UD_STUB_MODE"] == "high"
report = json.loads(os.environ["UD_STUB_REPORT"]) if high else {"dependencies": []}
if out:
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(report, handle)
print(json.dumps(report))
raise SystemExit(1 if high else 0)
'''

_STUB_PYTHON = """#!/usr/bin/env bash
set -u
if [ "${1:-}" = "-m" ]; then
    case "${2:-}" in
        venv)
            mkdir -p "$3/bin"
            printf '#!/usr/bin/env bash\\nexec "$SHIM" "$@"\\n' > "$3/bin/python"
            chmod +x "$3/bin/python"
            exit 0
            ;;
        pip|ensurepip) exit 0 ;;
        pip_audit)
            shift 2
            exec "$UD_PY" "$UD_STUB_AUDIT" "$@"
            ;;
        scripts.ci.check_pip_audit_severity) exec "$UD_PY" "$@" ;;
    esac
fi
exec "$UD_PY" "$@"
"""


class _AdvisoryHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        if self.path.rstrip("/") != f"/v1/vulns/{HIGH_ID}":
            self.send_error(404)
            return
        body = json.dumps(HIGH_RECORD).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: object) -> None:
        return


def _find_bash() -> str | None:
    """Return a shell that shares this process's filesystem view.

    On Windows ``shutil.which`` can resolve to the WSL launcher, whose paths do not
    exist for it, so an MSYS-family bash is required there.
    """
    candidates: list[str | None] = [shutil.which("bash")]
    if os.name != "posix" and (git := shutil.which("git")):
        candidates.insert(0, str(Path(git).resolve().parents[1] / "bin" / "bash.exe"))
    for candidate in candidates:
        if not candidate or not Path(candidate).is_file():
            continue
        if os.name == "posix":
            return candidate
        probe = subprocess.run(
            [candidate, "-c", "uname -s"], capture_output=True, text=True, check=False
        )
        if probe.stdout.strip().startswith(("MINGW", "MSYS", "CYGWIN")):
            return candidate
    return None


BASH = _find_bash()


def _run_step(tmp_path: Path, mode: str) -> tuple[int, str]:
    assert BASH is not None, "bash is required to execute the workflow step"
    (tmp_path / "bin").mkdir()
    stub = tmp_path / "bin" / "python3"
    stub.write_text(_STUB_PYTHON, encoding="utf-8", newline="\n")
    (tmp_path / "stub_pip_audit.py").write_text(_STUB_PIP_AUDIT, encoding="utf-8")
    (tmp_path / "requirements-dev.lock").write_text("widget==1.2.3\n", encoding="utf-8")
    (tmp_path / "scripts" / "ci").mkdir(parents=True)
    shutil.copy2(
        REPO_ROOT / "scripts" / "ci" / "check_pip_audit_waivers.py",
        tmp_path / "scripts" / "ci" / "check_pip_audit_waivers.py",
    )
    shutil.copytree(REPO_ROOT / "scripts" / "config", tmp_path / "scripts" / "config")
    # MSYS only execs a script when the owner-execute bit survives, and the step calls
    # both ``python3`` and bare ``python``.
    os.chmod(stub, stat.S_IRWXU)
    shutil.copyfile(stub, tmp_path / "bin" / "python")
    os.chmod(tmp_path / "bin" / "python", stat.S_IRWXU)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _AdvisoryHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address[:2]
    assert isinstance(host, str)
    env = {
        **os.environ,
        # The sandbox bin/ shadows python3 and python; the host PATH stays in place so
        # bash still finds date and sleep.
        "PATH": os.pathsep.join(
            [(tmp_path / "bin").as_posix(), os.environ.get("PATH", "")]
        ),
        "SHIM": stub.as_posix(),
        "UD_PY": Path(sys.executable).as_posix(),
        "UD_STUB_AUDIT": (tmp_path / "stub_pip_audit.py").as_posix(),
        "UD_STUB_MODE": mode,
        "UD_STUB_REPORT": json.dumps(LOCKED),
        "OSV_API_BASE": f"http://{host}:{port}/v1/vulns",
        "RUNNER_TEMP": (tmp_path / "temp").as_posix(),
        "PYTHONPATH": REPO_ROOT.as_posix(),
    }
    log = tmp_path / "step.log"
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(
            [
                BASH,
                "--noprofile",
                "--norc",
                "-c",
                _step("code-quality", "Security Audit")["run"],
            ],
            cwd=str(tmp_path),
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            timeout=180,
            check=False,
        )
    text = log.read_text(encoding="utf-8", errors="replace")
    print(text)
    # The stub always prints its report, so its absence means the shell never ran the
    # step and no assertion below would mean anything.
    assert '"dependencies"' in text, "the Security Audit step did not execute"
    return result.returncode, text


@pytest.mark.skipif(BASH is None, reason="a usable bash shell is required")
def test_step_fails_when_only_osv_sees_the_high_advisory(tmp_path: Path) -> None:
    """The severity gate fails the step on a High OSV advisory even if the scan passes."""
    status, text = _run_step(tmp_path, "high")
    assert status != 0
    assert f"High-severity advisory {HIGH_ID}" in text


@pytest.mark.skipif(BASH is None, reason="a usable bash shell is required")
def test_step_passes_when_the_feed_is_clean(tmp_path: Path) -> None:
    status, _text = _run_step(tmp_path, "clean")
    assert status == 0


def test_fetch_advisory_rejects_non_http_scheme() -> None:
    with pytest.raises(ValueError, match="unsupported OSV API URL"):
        gate.fetch_advisory("GHSA-test-0001", api_base="file:///etc")
