"""Guard against blanket/unused ``type: ignore`` comments (#16977).

Spec: band2-upstreamdrift-20261221-6414
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
TARGETS = [
    "tests/unit/motion_matching/test_lineage_parity_admission_audit_16886.py",
    "tests/unit/motion_matching/test_lineage_parity_admission_gate_14756.py",
    "tests/unit/motion_matching/test_lineage_parity_admission_gate_contracts_14756.py",
]

pytestmark = pytest.mark.unit


def _mypy_available() -> bool:
    result = subprocess.run(
        [sys.executable, "-m", "mypy", "--version"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    return result.returncode == 0


def _run_mypy(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "mypy", *args],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )


def test_no_blanket_ignores_remain() -> None:
    for rel in TARGETS:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if stripped.endswith("# type: ignore"):
                raise AssertionError(f"Blanket type: ignore at {rel}:{lineno}")


# Ignores that suppress a real error against the typed gate signatures
# (None / SimpleNamespace passed where a concrete dataclass is annotated,
# and indexed assignment into the Final Mapping ceilings). They only look
# unused under --follow-imports=skip, which cannot see the gate module.
USED_IGNORES = {
    ("test_lineage_parity_admission_audit_16886.py", 69),
    ("test_lineage_parity_admission_audit_16886.py", 126),
    ("test_lineage_parity_admission_gate_contracts_14756.py", 149),
    ("test_lineage_parity_admission_gate_contracts_14756.py", 151),
    ("test_lineage_parity_admission_gate_contracts_14756.py", 153),
    ("test_lineage_parity_admission_gate_contracts_14756.py", 375),
}


def test_no_unused_ignores_in_lineage_parity_tests() -> None:
    if not _mypy_available():
        pytest.skip("mypy is not installed in this environment")
    result = _run_mypy(
        "--warn-unused-ignores",
        "--follow-imports=skip",
        "--no-error-summary",
        *TARGETS,
    )
    if result.returncode not in (0, 1):
        raise AssertionError(
            f"mypy exited with code {result.returncode}:\n{result.stdout}\n{result.stderr}"
        )
    unexpected = []
    for line in result.stdout.splitlines():
        if "Unused" not in line or "type: ignore" not in line:
            continue
        location = line.split(":", 1)[0].rsplit("\\", 1)[-1].rsplit("/", 1)[-1]
        lineno = int(line.split(":", 2)[1])
        if (location, lineno) not in USED_IGNORES:
            unexpected.append(line)
    assert not unexpected, "\n".join(unexpected)


def test_mypy_crash_fails_the_unused_ignore_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mypy crash (exit code outside 0/1) must fail the guard, not pass vacuously."""
    monkeypatch.setattr(sys.modules[__name__], "_mypy_available", lambda: True)
    monkeypatch.setattr(
        sys.modules[__name__],
        "_run_mypy",
        lambda *args: subprocess.CompletedProcess(
            args, 2, stdout="", stderr="mypy: error: invalid config"
        ),
    )
    with pytest.raises(AssertionError, match="exited with code 2"):
        test_no_unused_ignores_in_lineage_parity_tests()


def test_reintroduced_unused_ignore_is_caught(tmp_path: Path) -> None:
    if not _mypy_available():
        pytest.skip("mypy is not installed in this environment")
    probe = tmp_path / "probe_ignore.py"
    probe.write_text("x: int = 1  # type: ignore[assignment]\n", encoding="utf-8")
    result = _run_mypy("--warn-unused-ignores", "--no-error-summary", str(probe))
    assert result.returncode != 0
    assert "Unused" in result.stdout


def test_admission_still_passes_after_ignore_removal() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            *TARGETS,
            "-q",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
