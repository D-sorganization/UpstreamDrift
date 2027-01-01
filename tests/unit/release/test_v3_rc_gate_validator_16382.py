"""Failing-first contract tests for the UpstreamDrift#16382 v3.0-rc release gate."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.release.v3_rc_gate_validator import (
    ReleaseGateError,
    ReleaseGateResult,
    evaluate_v3_rc_release_gate,
    validate_locked_env_manifest,
    validate_release_zip_gate,
)

pytestmark = pytest.mark.unit


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _valid_manifest() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "target_platform": "win-64",
        "python_version": "3.11.9",
        "python_abi": "cp311",
        "packages": [
            {"name": "mujoco", "version": "3.2.0", "sha256": "a" * 64},
            {"name": "PyQt6", "version": "6.7.1", "sha256": "b" * 64},
            {"name": "numpy", "version": "1.26.4", "sha256": "c" * 64},
            {"name": "scipy", "version": "1.13.1", "sha256": "d" * 64},
        ],
    }


def _build_test_zip(
    tmp_path: Path,
    files: dict[str, bytes],
    *,
    sort_members: bool = True,
    tamper_sidecar: bool = False,
    tamper_manifest_hash: str | None = None,
    unlisted: dict[str, bytes] | None = None,
) -> tuple[Path, Path]:
    zip_path = tmp_path / "upstreamdrift-v3.0.0-rc1-win64.zip"
    sidecar_path = tmp_path / "upstreamdrift-v3.0.0-rc1-win64.zip.sha256"
    members = []
    for rel_path in sorted(files):
        data = files[rel_path]
        digest = "0" * 64 if rel_path == tamper_manifest_hash else _sha256(data)
        members.append({"path": rel_path, "size": len(data), "sha256": digest})
    manifest_bytes = json.dumps(
        {"schema_version": 1, "release_tag": "v3.0.0-rc1", "members": members},
        sort_keys=True,
    ).encode("utf-8")
    all_files = {**files, **(unlisted or {})}
    all_files["RELEASE_MANIFEST.json"] = manifest_bytes
    names = sorted(all_files)
    if not sort_members:
        names.reverse()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in names:
            info = zipfile.ZipInfo(filename=name, date_time=(1980, 1, 1, 0, 0, 0))
            zf.writestr(info, all_files[name])
    digest = "f" * 64 if tamper_sidecar else _sha256(zip_path.read_bytes())
    sidecar_path.write_text(f"{digest}  {zip_path.name}\n", encoding="utf-8")
    return zip_path, sidecar_path


def _code(exc_info: pytest.ExceptionInfo[ReleaseGateError]) -> str:
    return exc_info.value.code


def test_locked_env_manifest_accepts_valid_pins() -> None:
    report = validate_locked_env_manifest(_valid_manifest())
    assert report.target_platform == "win-64"
    assert report.python_version == "3.11.9"
    assert {"mujoco", "PyQt6", "numpy", "scipy"} <= report.pinned_packages
    canonical = json.dumps(_valid_manifest(), sort_keys=True).encode("utf-8")
    assert report.manifest_sha256 == hashlib.sha256(canonical).hexdigest()


def _set(path: tuple[Any, ...], value: Any) -> Any:
    def mutate(manifest: dict[str, Any]) -> None:
        target: Any = manifest
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return mutate


_UNPINNED = ["*", ">=3.2.0", "~=6.7", "!=1.0", "latest", "", "git+https://x"]
_MANIFEST_REJECTIONS = [
    *[(_set(("packages", 0, "version"), v), "UNPINNED_DEPENDENCY") for v in _UNPINNED],
    (_set(("packages", 0, "version"), "1.0 @ file://x"), "UNPINNED_DEPENDENCY"),
    (_set(("schema_version",), True), "INVALID_MANIFEST_SCHEMA"),
    (_set(("target_platform",), "linux-64"), "INVALID_MANIFEST_SCHEMA"),
    (_set(("python_version",), "3.13.0"), "INVALID_MANIFEST_SCHEMA"),
    (_set(("python_abi",), "cp313"), "INVALID_MANIFEST_SCHEMA"),
    (_set(("packages",), []), "INVALID_MANIFEST_SCHEMA"),
    (_set(("packages", 1, "sha256"), "B" * 64), "INVALID_PACKAGE_HASH"),
    (lambda m: m["packages"].pop(0), "MISSING_RUNTIME_ANCHOR"),
]


@pytest.mark.parametrize(("mutate", "code"), _MANIFEST_REJECTIONS)
def test_locked_env_manifest_rejections(mutate: Any, code: str) -> None:
    manifest = _valid_manifest()
    mutate(manifest)
    with pytest.raises(ReleaseGateError) as exc_info:
        validate_locked_env_manifest(manifest)
    assert _code(exc_info) == code


def test_release_zip_gate_passes_on_clean_archive(tmp_path: Path) -> None:
    zip_path, sidecar_path = _build_test_zip(
        tmp_path,
        {
            "launch_upstream_drift.py": b"def main() -> int:\n    return 0\n",
            "src/__init__.py": b"__version__ = '3.0.0rc1'\n",
        },
    )
    zip_report = validate_release_zip_gate(zip_path, sidecar_path)
    assert zip_report.archive_sha256 == _sha256(zip_path.read_bytes())
    assert zip_report.member_count == 3


_APP = {"src/app.py": b"X = 1\n"}
_FORBIDDEN = [
    "installer/sidekick.spec",
    ".github/workflows/package-standalone-sidekick.yml",
    "src/engines/mujoco/assets/driver-head-460cc.xml",
    "src/engines/mujoco/assets/capsuled-hand.xml",
    # A neutral name: the hygiene guard (#16772) forbids naming removed payloads.
    "src/engines/pinocchio/data/club_swing_dataset/held_capture.mat",
    "src/__pycache__/mod.cpython-311.pyc",
    "src/legacy.pyo",
    ".pytest_cache/v/cache/nodeids",
    ".git/config",
    "matlab/.MATLABDriveTag",
]
# zipfile rewrites backslashes to "/" on Windows, so a backslash name cannot
# round-trip through an archive here; the guard still rejects it.
_UNSAFE = ["../evil.py", "/abs/evil.py", "C:/evil.py"]
_DEEP = "/".join(["seg" * 15] * 5) + "/mod.py"  # 231 chars > 180
_ZIP_REJECTIONS: list[tuple[dict[str, bytes], dict[str, Any], dict[str, Any], str]] = [
    (_APP, {"tamper_sidecar": True}, {}, "ARCHIVE_CHECKSUM_MISMATCH"),
    (_APP, {"tamper_manifest_hash": "src/app.py"}, {}, "MEMBER_CHECKSUM_MISMATCH"),
    (_APP, {"unlisted": {"src/x.py": b""}}, {}, "MEMBER_SET_MISMATCH"),
    (
        {"a.py": b"", "b.py": b""},
        {"sort_members": False},
        {},
        "NONDETERMINISTIC_MEMBER_ORDER",
    ),
    ({_DEEP: b""}, {}, {"max_member_path_len": 180}, "WINDOWS_PATH_BUDGET_EXCEEDED"),
    (_APP, {}, {"max_member_path_len": True}, "INVALID_GATE_ARGUMENT"),
    *[({p: b"x"}, {}, {}, "UNSAFE_MEMBER_PATH") for p in _UNSAFE],
    *[({p: b"leak"}, {}, {}, "FORBIDDEN_ARCHIVE_MEMBER") for p in _FORBIDDEN],
]


@pytest.mark.parametrize(("files", "build", "gate", "code"), _ZIP_REJECTIONS)
def test_release_zip_gate_rejections(
    tmp_path: Path,
    files: dict[str, bytes],
    build: dict[str, Any],
    gate: dict[str, Any],
    code: str,
) -> None:
    zip_path, sidecar_path = _build_test_zip(tmp_path, files, **build)
    with pytest.raises(ReleaseGateError) as exc_info:
        validate_release_zip_gate(zip_path, sidecar_path, **gate)
    assert _code(exc_info) == code


def _smoke(**overrides: Any) -> dict[str, Any]:
    base = {"exit_code": 0, "mujoco_ok": True, "pyqt6_offscreen_ok": True}
    return {**base, "elapsed_seconds": 4.25, **overrides}


def _bound_smoke(gate_inputs: tuple[Any, Any], **overrides: Any) -> dict[str, Any]:
    manifest_report, zip_report = gate_inputs
    return _smoke(
        archive_sha256=zip_report.archive_sha256,
        manifest_sha256=manifest_report.manifest_sha256,
        **overrides,
    )


@pytest.fixture
def gate_inputs(tmp_path: Path) -> tuple[Any, Any]:
    zip_path, sidecar_path = _build_test_zip(tmp_path, {"src/__init__.py": b""})
    return (
        validate_locked_env_manifest(_valid_manifest()),
        validate_release_zip_gate(zip_path, sidecar_path),
    )


def test_evaluate_release_gate_passes_clean_smoke(gate_inputs: tuple[Any, Any]) -> None:
    result = evaluate_v3_rc_release_gate(*gate_inputs, _bound_smoke(gate_inputs))
    assert isinstance(result, ReleaseGateResult)
    assert result.passed is True
    assert result.failed_checks == ()
    assert result.member_count == 2


_BAD_SMOKE = [("exit_code", False), ("exit_code", "0"), ("mujoco_ok", 1)] + [
    ("elapsed_seconds", v) for v in (float("nan"), float("inf"), True)
]


@pytest.mark.parametrize("overrides", [dict([kv]) for kv in _BAD_SMOKE])
def test_evaluate_release_gate_rejects_malformed_smoke(
    gate_inputs: tuple[Any, Any], overrides: dict[str, Any]
) -> None:
    with pytest.raises(ReleaseGateError) as exc_info:
        evaluate_v3_rc_release_gate(
            *gate_inputs, _bound_smoke(gate_inputs, **overrides)
        )
    assert _code(exc_info) == "INVALID_SMOKE_REPORT"


def test_evaluate_release_gate_reports_sorted_failed_checks(
    gate_inputs: tuple[Any, Any],
) -> None:
    result = evaluate_v3_rc_release_gate(
        *gate_inputs,
        _bound_smoke(
            gate_inputs, exit_code=3, pyqt6_offscreen_ok=False, elapsed_seconds=61.0
        ),
    )
    assert result.passed is False
    assert result.failed_checks == (
        "SMOKE_ELAPSED_OUT_OF_RANGE",
        "SMOKE_EXIT_NONZERO",
        "SMOKE_PYQT6_OFFSCREEN_FAILED",
    )


def test_evaluate_rejects_unbound_smoke(gate_inputs: tuple[Any, Any]) -> None:
    with pytest.raises(ReleaseGateError) as exc_info:
        evaluate_v3_rc_release_gate(*gate_inputs, _smoke())
    assert _code(exc_info) == "INVALID_SMOKE_REPORT"


def test_smoke_receipt_for_archive_a_rejects_archive_b(
    gate_inputs: tuple[Any, Any], tmp_path: Path
) -> None:
    other_dir = tmp_path / "b"
    other_dir.mkdir()
    zip_path_b, sidecar_b = _build_test_zip(other_dir, {"src/__init__.py": b"B"})
    zip_report_b = validate_release_zip_gate(zip_path_b, sidecar_b)
    assert zip_report_b.archive_sha256 != gate_inputs[1].archive_sha256
    result = evaluate_v3_rc_release_gate(
        gate_inputs[0], zip_report_b, _bound_smoke(gate_inputs)
    )
    assert result.passed is False
    assert result.failed_checks == ("SMOKE_ARCHIVE_MISMATCH",)


def test_smoke_receipt_for_other_lock_rejects(
    gate_inputs: tuple[Any, Any],
) -> None:
    other_manifest = _valid_manifest()
    other_manifest["packages"][0] = {
        "name": "mujoco",
        "version": "3.2.1",
        "sha256": "e" * 64,
    }
    other_report = validate_locked_env_manifest(other_manifest)
    result = evaluate_v3_rc_release_gate(
        other_report, gate_inputs[1], _bound_smoke(gate_inputs)
    )
    assert result.passed is False
    assert result.failed_checks == ("SMOKE_LOCK_MISMATCH",)
