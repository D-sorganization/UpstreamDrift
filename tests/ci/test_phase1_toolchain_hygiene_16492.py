"""Phase 1 toolchain, quarantine and shadow-waiver hygiene gate (#16492).

Offline, zero mocks, real ``tmp_path`` trees; the CLI case runs under ``-O`` to
prove every contract survives assert stripping.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.ci.check_phase1_toolchain_hygiene_16492 import (
    HygieneViolation,
    Phase1HygieneReport,
    run_phase1_hygiene_check,
    scan_core_quarantined_tests,
    validate_shadow_waivers,
    validate_toolchain_config,
)
from src.shared.python.contracts import ContractViolationError

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

AS_OF = dt.date(2026, 12, 16)
REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "ci" / "check_phase1_toolchain_hygiene_16492.py"

VALID_PYPROJECT = """\
[project]
name = "upstream-drift"
requires-python = ">=3.11,<3.13"
dependencies = ["numpy>=1.26,<3.0", "scipy>=1.11,<2.0"]

[tool.mypy]
python_version = "3.11"
warn_unused_ignores = true

[[tool.mypy.overrides]]
module = ["src.shared.python.*"]
ignore_errors = false

[[tool.mypy.overrides]]
module = ["third_party_lib.*"]
ignore_errors = true

[tool.pytest.ini_options]
xfail_strict = true
addopts = "-ra --strict-markers --strict-config"
"""

VALID_SHADOWS = """\
schema_version: 1
shadows:
  ai:
    tracking_issue: 5623
    sunset_date: "2027-03-16"
    owner: "@D-sorganization/core-maintainers"
  chat:
    tracking_issue: 5623
    sunset_date: "2026-12-16"
    owner: "@platform-eng"
  realtime:
    tracking_issue: 12046
    adr_ruling: "docs/adr/0061-realtime-provider-split-ruling.md"
    owner: "@D-sorganization/core-maintainers"
"""

BOUNDED_XFAIL = (
    "import pytest\n\n"
    "@pytest.mark.xfail(reason='Upstream bug #16492 expires: 2027-02-01')\n"
    "def test_bounded_xfail() -> None:\n"
    "    pass\n"
)


def _write_clean_repo(root: Path) -> None:
    (root / "pyproject.toml").write_text(VALID_PYPROJECT, encoding="utf-8")
    ledger = root / "scripts" / "config" / "shadow_modules.yaml"
    ledger.parent.mkdir(parents=True)
    ledger.write_text(VALID_SHADOWS, encoding="utf-8")
    for sub in ("unit", "shared"):
        (root / "tests" / sub).mkdir(parents=True)
    (root / "tests" / "unit" / "test_clean_core.py").write_text(
        BOUNDED_XFAIL, encoding="utf-8"
    )


def _run_cli(root: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-O", str(SCRIPT_PATH), "--repo-root", str(root), *extra],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def test_toolchain_config_passes_on_aligned_pyproject(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(VALID_PYPROJECT, encoding="utf-8")
    assert validate_toolchain_config(pyproject) == ()


def test_toolchain_config_flags_mypy_numpy_and_pytest_drift(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[project]\nrequires-python = ">=3.11"\ndependencies = ["numpy"]\n\n'
        '[tool.mypy]\npython_version = "3.10"\nignore_errors = true\n\n'
        '[[tool.mypy.overrides]]\nmodule = "src.api.*"\nignore_errors = true\n\n'
        "[tool.pytest.ini_options]\nxfail_strict = false\naddopts = []\n",
        encoding="utf-8",
    )
    codes = [v.code for v in validate_toolchain_config(pyproject)]
    assert codes == sorted(codes)
    assert codes.count("MYPY_CORE_IGNORE_ERRORS_FORBIDDEN") == 2
    assert {
        "MYPY_PYTHON_VERSION_MISMATCH",
        "MYPY_WARN_UNUSED_IGNORES_DISABLED",
        "NUMPY_UNBOUNDED_SPEC",
        "PYTEST_XFAIL_STRICT_DISABLED",
        "PYTEST_STRICT_FLAGS_MISSING",
    } <= set(codes)


def test_numpy_with_only_lower_bound_is_unbounded(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        VALID_PYPROJECT.replace("numpy>=1.26,<3.0", "numpy>=2.0.0"), encoding="utf-8"
    )
    codes = [v.code for v in validate_toolchain_config(pyproject)]
    assert codes == ["NUMPY_UNBOUNDED_SPEC"]


def test_quarantine_scan_rejects_quarantine_and_unbounded_xfail(
    tmp_path: Path,
) -> None:
    unit_dir = tmp_path / "tests" / "unit"
    unit_dir.mkdir(parents=True)
    (unit_dir / "test_bad_markers.py").write_text(
        "import pytest\n\n"
        "@pytest.mark.quarantine\n"
        "def test_quarantined() -> None:\n    pass\n\n"
        "@pytest.mark.xfail(reason='flaky no expiry')\n"
        "def test_xfail_missing_expiry() -> None:\n    pass\n\n"
        "@pytest.mark.xfail(reason='stale #16492 expires: 2026-12-15')\n"
        "def test_xfail_expired() -> None:\n    pass\n\n"
        "@pytest.mark.xfail(reason='too far #16492 expires: 2027-03-17')\n"
        "def test_xfail_over_90d() -> None:\n    pass\n\n"
        "def test_imperative() -> None:\n"
        "    pytest.xfail('no issue expires: 2027-01-01')\n\n"
        "@pytest.mark.xfail(reason='edge #1 expires: 2027-03-16')\n"
        "def test_xfail_exact_90d() -> None:\n    pass\n",
        encoding="utf-8",
    )
    (unit_dir / "helper_not_a_test.py").write_text(
        "import pytest\n\n@pytest.mark.quarantine\ndef f() -> None:\n    pass\n",
        encoding="utf-8",
    )
    codes = [v.code for v in scan_core_quarantined_tests((unit_dir,), as_of_date=AS_OF)]
    assert codes == [
        "CORE_QUARANTINE_FORBIDDEN",
        "XFAIL_EXPIRED",
        "XFAIL_MISSING_EXPIRY_OR_ISSUE",
        "XFAIL_MISSING_EXPIRY_OR_ISSUE",
        "XFAIL_TTL_EXCEEDED",
    ]


def test_shadow_waivers_enforce_owner_ttl_and_ratchet(tmp_path: Path) -> None:
    path = tmp_path / "shadow_modules.yaml"
    path.write_text(
        "shadows:\n"
        "  a:\n    owner: 'TBD'\n    sunset_date: '2027-01-10'\n"
        "  b:\n    owner: '@eng'\n    sunset_date: '2026-12-15'\n"
        "  c:\n    owner: '@eng'\n    sunset_date: '2027-03-17'\n"
        "  d:\n    owner: '@eng'\n    sunset_date: 'soon'\n",
        encoding="utf-8",
    )
    codes = {
        v.code for v in validate_shadow_waivers(path, as_of_date=AS_OF, max_waivers=2)
    }
    assert codes == {
        "WAIVER_UNOWNED",
        "WAIVER_EXPIRED",
        "WAIVER_TTL_EXCEEDED",
        "WAIVER_EXPIRY_INVALID",
        "WAIVER_COUNT_RATCHET_EXCEEDED",
    }


def test_shadow_waivers_exact_0d_and_90d_boundaries_pass(tmp_path: Path) -> None:
    path = tmp_path / "shadow_modules.yaml"
    path.write_text(VALID_SHADOWS, encoding="utf-8")
    assert validate_shadow_waivers(path, as_of_date=AS_OF, max_waivers=15) == ()


def test_dbc_preconditions_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(ContractViolationError):
        validate_toolchain_config(tmp_path / "does_not_exist.toml")
    ledger = tmp_path / "shadow_modules.yaml"
    ledger.write_text(VALID_SHADOWS, encoding="utf-8")
    with pytest.raises(ContractViolationError):
        validate_shadow_waivers(ledger, as_of_date=AS_OF, max_waivers=0)
    with pytest.raises(ContractViolationError):
        scan_core_quarantined_tests((), as_of_date=AS_OF)
    with pytest.raises(ContractViolationError):
        scan_core_quarantined_tests(
            (tmp_path,), as_of_date=dt.datetime(2026, 12, 16, tzinfo=dt.UTC)
        )


def test_report_postconditions_and_read_only(tmp_path: Path) -> None:
    _write_clean_repo(tmp_path)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    report = run_phase1_hygiene_check(tmp_path, as_of_date=AS_OF)
    assert isinstance(report, Phase1HygieneReport)
    assert report.passed and report.violation_count == 0
    after = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert before == after


def test_cli_exit_codes_and_json_contract_under_python_o(tmp_path: Path) -> None:
    _write_clean_repo(tmp_path)
    ok = _run_cli(tmp_path, "--as-of-date", AS_OF.isoformat(), "--json")
    assert ok.returncode == 0, ok.stderr
    payload = json.loads(ok.stdout)
    assert payload == {
        "as_of_date": "2026-12-16",
        "passed": True,
        "violation_count": 0,
        "violations": [],
    }

    (tmp_path / "scripts" / "config" / "shadow_modules.yaml").write_text(
        "shadows:\n  m:\n    owner: ''\n    sunset_date: '2026-01-01'\n",
        encoding="utf-8",
    )
    bad = _run_cli(tmp_path, "--as-of-date", AS_OF.isoformat(), "--json")
    assert bad.returncode == 1, bad.stderr
    bad_payload = json.loads(bad.stdout)
    assert bad_payload["passed"] is False
    assert bad_payload["violation_count"] == 2
    codes = [v["code"] for v in bad_payload["violations"]]
    assert codes == sorted(codes)
    report = run_phase1_hygiene_check(tmp_path, as_of_date=AS_OF)
    assert all(isinstance(v, HygieneViolation) for v in report.violations)


def test_cli_exit_2_on_bad_arguments_or_corrupt_input(tmp_path: Path) -> None:
    _write_clean_repo(tmp_path)
    assert _run_cli(tmp_path, "--as-of-date", "16/12/2026").returncode == 2
    (tmp_path / "pyproject.toml").write_text("[project\n", encoding="utf-8")
    assert _run_cli(tmp_path, "--as-of-date", AS_OF.isoformat()).returncode == 2
    assert _run_cli(tmp_path / "missing", "--as-of-date", "2026-12-16").returncode == 2
