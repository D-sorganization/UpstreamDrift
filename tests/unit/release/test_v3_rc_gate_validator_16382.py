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


@pytest.mark.parametrize(
    "bad_version",
    ["*", ">=3.2.0", "~=6.7", "!=1.0", "latest", "", "git+https://x", "1.0 @ file://x"],
)
def test_locked_env_manifest_rejects_unpinned_versions(bad_version: str) -> None:
    manifest = _valid_manifest()
    manifest["packages"][0]["version"] = bad_version
    with pytest.raises(ReleaseGateError) as exc_info:
        validate_locked_env_manifest(manifest)
    assert _code(exc_info) == "UNPINNED_DEPENDENCY"


def test_locked_env_manifest_rejects_bool_schema_version_pre_coercion() -> None:
    manifest = _valid_manifest()
    manifest["schema_version"] = True
    with pytest.raises(ReleaseGateError) as exc_info:
        validate_locked_env_manifest(manifest)
    assert _code(exc_info) == "INVALID_MANIFEST_SCHEMA"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("target_platform", "linux-64"),
        ("python_version", "3.13.0"),
        ("python_abi", "cp313"),
        ("packages", []),
    ],
)
def test_locked_env_manifest_rejects_bad_header(field: str, value: Any) -> None:
    manifest = _valid_manifest()
    manifest[field] = value
    with pytest.raises(ReleaseGateError) as exc_info:
        validate_locked_env_manifest(manifest)
    assert _code(exc_info) == "INVALID_MANIFEST_SCHEMA"


def test_locked_env_manifest_rejects_bad_sha_and_missing_anchor() -> None:
    manifest = _valid_manifest()
    manifest["packages"][1]["sha256"] = "B" * 64
    with pytest.raises(ReleaseGateError) as exc_sha:
        validate_locked_env_manifest(manifest)
    assert _code(exc_sha) == "INVALID_PACKAGE_HASH"

    manifest = _valid_manifest()
    del manifest["packages"][0]
    with pytest.raises(ReleaseGateError) as exc_anchor:
        validate_locked_env_manifest(manifest)
    assert _code(exc_anchor) == "MISSING_RUNTIME_ANCHOR"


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


def test_release_zip_gate_rejects_sidecar_and_member_tampering(
    tmp_path: Path,
) -> None:
    zip_a, sidecar_a = _build_test_zip(
        tmp_path, {"src/app.py": b"X = 1\n"}, tamper_sidecar=True
    )
    with pytest.raises(ReleaseGateError) as exc_a:
        validate_release_zip_gate(zip_a, sidecar_a)
    assert _code(exc_a) == "ARCHIVE_CHECKSUM_MISMATCH"

    zip_b, sidecar_b = _build_test_zip(
        tmp_path, {"src/app.py": b"X = 1\n"}, tamper_manifest_hash="src/app.py"
    )
    with pytest.raises(ReleaseGateError) as exc_b:
        validate_release_zip_gate(zip_b, sidecar_b)
    assert _code(exc_b) == "MEMBER_CHECKSUM_MISMATCH"


def test_release_zip_gate_rejects_unlisted_member(tmp_path: Path) -> None:
    zip_path, sidecar_path = _build_test_zip(
        tmp_path, {"src/app.py": b"X = 1\n"}, unlisted={"src/extra.py": b"Y = 2\n"}
    )
    with pytest.raises(ReleaseGateError) as exc_info:
        validate_release_zip_gate(zip_path, sidecar_path)
    assert _code(exc_info) == "MEMBER_SET_MISMATCH"


def test_release_zip_gate_rejects_unsorted_members(tmp_path: Path) -> None:
    zip_path, sidecar_path = _build_test_zip(
        tmp_path, {"a.py": b"", "b.py": b""}, sort_members=False
    )
    with pytest.raises(ReleaseGateError) as exc_info:
        validate_release_zip_gate(zip_path, sidecar_path)
    assert _code(exc_info) == "NONDETERMINISTIC_MEMBER_ORDER"


# zipfile rewrites backslashes to "/" on Windows, so a backslash name cannot
# round-trip through an archive here; the guard still rejects it.
@pytest.mark.parametrize("unsafe_path", ["../evil.py", "/abs/evil.py", "C:/evil.py"])
def test_release_zip_gate_rejects_zip_slip(tmp_path: Path, unsafe_path: str) -> None:
    zip_path, sidecar_path = _build_test_zip(tmp_path, {unsafe_path: b"x"})
    with pytest.raises(ReleaseGateError) as exc_info:
        validate_release_zip_gate(zip_path, sidecar_path)
    assert _code(exc_info) == "UNSAFE_MEMBER_PATH"


@pytest.mark.parametrize(
    "forbidden_path",
    [
        "installer/sidekick.spec",
        ".github/workflows/package-standalone-sidekick.yml",
        "src/engines/mujoco/assets/driver-head-460cc.xml",
        "src/engines/mujoco/assets/capsuled-hand.xml",
        "src/engines/pinocchio/data/club_swing_dataset/GW_ProV1.mat",
        "src/__pycache__/mod.cpython-311.pyc",
        "src/legacy.pyo",
        ".pytest_cache/v/cache/nodeids",
        ".git/config",
        "matlab/.MATLABDriveTag",
    ],
)
def test_release_zip_gate_rejects_standing_holds_and_caches(
    tmp_path: Path, forbidden_path: str
) -> None:
    zip_path, sidecar_path = _build_test_zip(tmp_path, {forbidden_path: b"leak"})
    with pytest.raises(ReleaseGateError) as exc_info:
        validate_release_zip_gate(zip_path, sidecar_path)
    assert _code(exc_info) == "FORBIDDEN_ARCHIVE_MEMBER"


def test_release_zip_gate_rejects_windows_max_path_violation(tmp_path: Path) -> None:
    deep_path = "/".join(["seg" * 15] * 5) + "/mod.py"
    assert len(deep_path) > 180
    zip_path, sidecar_path = _build_test_zip(tmp_path, {deep_path: b"x = 1\n"})
    with pytest.raises(ReleaseGateError) as exc_info:
        validate_release_zip_gate(zip_path, sidecar_path, max_member_path_len=180)
    assert _code(exc_info) == "WINDOWS_PATH_BUDGET_EXCEEDED"


def test_release_zip_gate_rejects_bool_path_budget(tmp_path: Path) -> None:
    zip_path, sidecar_path = _build_test_zip(tmp_path, {"a.py": b""})
    with pytest.raises(ReleaseGateError) as exc_info:
        validate_release_zip_gate(
            zip_path,
            sidecar_path,
            max_member_path_len=True,  # type: ignore[arg-type]
        )
    assert _code(exc_info) == "INVALID_GATE_ARGUMENT"


def _smoke(**overrides: Any) -> dict[str, Any]:
    report: dict[str, Any] = {
        "exit_code": 0,
        "mujoco_ok": True,
        "pyqt6_offscreen_ok": True,
        "elapsed_seconds": 4.25,
    }
    report.update(overrides)
    return report


@pytest.fixture
def gate_inputs(tmp_path: Path) -> tuple[Any, Any]:
    zip_path, sidecar_path = _build_test_zip(tmp_path, {"src/__init__.py": b""})
    return (
        validate_locked_env_manifest(_valid_manifest()),
        validate_release_zip_gate(zip_path, sidecar_path),
    )


def test_evaluate_release_gate_passes_clean_smoke(gate_inputs: tuple[Any, Any]) -> None:
    result = evaluate_v3_rc_release_gate(*gate_inputs, _smoke())
    assert isinstance(result, ReleaseGateResult)
    assert result.passed is True
    assert result.failed_checks == ()
    assert result.member_count == 2


@pytest.mark.parametrize(
    "overrides",
    [
        {"exit_code": False},
        {"elapsed_seconds": float("nan")},
        {"elapsed_seconds": float("inf")},
        {"elapsed_seconds": True},
        {"mujoco_ok": 1},
        {"exit_code": "0"},
    ],
)
def test_evaluate_release_gate_rejects_malformed_smoke(
    gate_inputs: tuple[Any, Any], overrides: dict[str, Any]
) -> None:
    with pytest.raises(ReleaseGateError) as exc_info:
        evaluate_v3_rc_release_gate(*gate_inputs, _smoke(**overrides))
    assert _code(exc_info) == "INVALID_SMOKE_REPORT"


def test_evaluate_release_gate_reports_sorted_failed_checks(
    gate_inputs: tuple[Any, Any],
) -> None:
    result = evaluate_v3_rc_release_gate(
        *gate_inputs,
        _smoke(exit_code=3, pyqt6_offscreen_ok=False, elapsed_seconds=61.0),
    )
    assert result.passed is False
    assert result.failed_checks == (
        "SMOKE_ELAPSED_OUT_OF_RANGE",
        "SMOKE_EXIT_NONZERO",
        "SMOKE_PYQT6_OFFSCREEN_FAILED",
    )
