"""Offline v3.0-rc release gate validator (UpstreamDrift#16382).

Validates the three receipts a Windows + MuJoCo + PyQt6 locked-env release
candidate must produce before it may be tagged:

1. the locked-environment manifest (exact pins, hashes, runtime anchors);
2. the release zip (sidecar SHA-256, per-member manifest, deterministic
   ordering, zip-slip / MAX_PATH guards, zero standing-hold leakage);
3. the offline smoke report (exit code, MuJoCo and PyQt6 offscreen probes,
   bounded elapsed time).

Every gate check raises :class:`ReleaseGateError` explicitly, so the gate
fails closed under ``python -O`` and when DbC contracts are disabled.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

from src.shared.python.contracts import ensure

REQUIRED_RUNTIME_ANCHORS = frozenset({"mujoco", "PyQt6", "numpy", "scipy"})
RELEASE_MANIFEST_NAME = "RELEASE_MANIFEST.json"
MAX_SMOKE_SECONDS = 60.0
_MAX_PATH_BUDGET_CEILING = 240

_PYTHON_VERSION_RE = re.compile(r"^3\.(11|12)\.\d+$")
_PYTHON_ABI_RE = re.compile(r"^cp31[12]$")
_EXACT_VERSION_RE = re.compile(r"^\d+(\.\d+)*([a-z0-9.+!-]*)$", re.IGNORECASE)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")

# Sidekick packaging and C3 holds, plus caches/VCS metadata, never ship.
_FORBIDDEN_MEMBER_PATTERNS: tuple[str, ...] = (
    "*__pycache__/*",
    "*.pyc",
    "*.pyo",
    "*.pytest_cache/*",
    ".git/*",
    "*/.git/*",
    "*.spec",
    "*package-standalone-sidekick.yml",
    "*driver-head-460cc.xml",
    "*capsuled-hand*",
    "*club_swing_dataset/*.mat",
    "*.MATLABDriveTag",
)


class ReleaseGateError(ValueError):
    """A release-gate failure carrying a stable machine-readable ``code``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


@dataclass(frozen=True, slots=True)
class LockedEnvReport:
    """Validated summary of the locked-environment manifest."""

    target_platform: str
    python_version: str
    python_abi: str
    pinned_packages: frozenset[str]


@dataclass(frozen=True, slots=True)
class ReleaseZipReport:
    """Validated summary of the release archive."""

    archive_sha256: str
    member_count: int


@dataclass(frozen=True, slots=True)
class ReleaseGateResult:
    """Overall gate verdict; ``passed`` iff ``failed_checks`` is empty."""

    passed: bool
    failed_checks: tuple[str, ...]
    archive_sha256: str
    member_count: int


def _fail_unless(condition: bool, code: str, message: str) -> None:
    if not condition:
        raise ReleaseGateError(code, message)


def _is_non_bool_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_package(entry: object) -> str:
    if not isinstance(entry, Mapping):
        raise ReleaseGateError("INVALID_MANIFEST_SCHEMA", "package must be a mapping")
    name, version, sha = entry.get("name"), entry.get("version"), entry.get("sha256")
    _fail_unless(
        isinstance(name, str) and bool(name),
        "INVALID_MANIFEST_SCHEMA",
        f"package name must be a non-empty string, got {name!r}",
    )
    _fail_unless(
        isinstance(version, str) and _EXACT_VERSION_RE.match(version) is not None,
        "UNPINNED_DEPENDENCY",
        f"{name}: version {version!r} is not an exact pin",
    )
    _fail_unless(
        isinstance(sha, str) and _SHA256_RE.match(sha) is not None,
        "INVALID_PACKAGE_HASH",
        f"{name}: sha256 must be 64 lowercase hex characters",
    )
    return str(name)


def validate_locked_env_manifest(manifest: Mapping[str, Any]) -> LockedEnvReport:
    """Validate a decoded locked-env manifest.

    Preconditions: ``manifest`` is a mapping with ``schema_version`` (non-bool
    int == 1), ``target_platform == "win-64"``, a CPython 3.11/3.12 version
    and ABI, and a non-empty ``packages`` list.

    Postcondition: every package is exactly pinned with a lowercase SHA-256
    and the required runtime anchors are a subset of ``pinned_packages``.
    """
    schema_ok = isinstance(manifest, Mapping)
    schema_ok = schema_ok and _is_non_bool_int(manifest.get("schema_version"))
    schema_ok = schema_ok and manifest.get("schema_version") == 1
    _fail_unless(schema_ok, "INVALID_MANIFEST_SCHEMA", "schema_version must be 1")
    platform = manifest.get("target_platform")
    version = manifest.get("python_version")
    abi = manifest.get("python_abi")
    packages = manifest.get("packages")
    _fail_unless(
        platform == "win-64",
        "INVALID_MANIFEST_SCHEMA",
        f"target_platform must be 'win-64', got {platform!r}",
    )
    _fail_unless(
        isinstance(version, str) and _PYTHON_VERSION_RE.match(version) is not None,
        "INVALID_MANIFEST_SCHEMA",
        f"python_version {version!r} is not 3.11.x or 3.12.x",
    )
    _fail_unless(
        isinstance(abi, str) and _PYTHON_ABI_RE.match(abi) is not None,
        "INVALID_MANIFEST_SCHEMA",
        f"python_abi {abi!r} is not cp311 or cp312",
    )
    if not isinstance(packages, list) or not packages:
        raise ReleaseGateError(
            "INVALID_MANIFEST_SCHEMA", "packages must be a non-empty list"
        )
    pinned = frozenset(_validate_package(entry) for entry in packages)
    missing = sorted(REQUIRED_RUNTIME_ANCHORS - pinned)
    _fail_unless(
        not missing, "MISSING_RUNTIME_ANCHOR", f"missing runtime anchors: {missing}"
    )
    report = LockedEnvReport(str(platform), str(version), str(abi), pinned)
    ensure(report.pinned_packages >= REQUIRED_RUNTIME_ANCHORS, "anchors pinned")
    return report


def _check_member_safety(name: str, max_member_path_len: int) -> None:
    unsafe = (
        name.startswith("/")
        or "\\" in name
        or _DRIVE_PREFIX_RE.match(name) is not None
        or ".." in name.split("/")
    )
    _fail_unless(not unsafe, "UNSAFE_MEMBER_PATH", f"unsafe member path {name!r}")
    _fail_unless(
        not any(fnmatchcase(name, pat) for pat in _FORBIDDEN_MEMBER_PATTERNS),
        "FORBIDDEN_ARCHIVE_MEMBER",
        f"standing-hold or cache member {name!r} must not ship",
    )
    _fail_unless(
        len(name) <= max_member_path_len,
        "WINDOWS_PATH_BUDGET_EXCEEDED",
        f"{name!r} is {len(name)} chars (> {max_member_path_len})",
    )


def _read_sidecar_digest(sidecar_sha256_path: Path) -> str:
    tokens = sidecar_sha256_path.read_text(encoding="utf-8").split()
    return tokens[0].lower() if tokens else ""


def _load_release_manifest(zf: zipfile.ZipFile) -> dict[str, tuple[int, str]]:
    names = zf.namelist()
    _fail_unless(
        RELEASE_MANIFEST_NAME in names,
        "MISSING_RELEASE_MANIFEST",
        f"{RELEASE_MANIFEST_NAME} must sit at the zip root",
    )
    try:
        payload = json.loads(zf.read(RELEASE_MANIFEST_NAME).decode("utf-8"))
        return {
            str(m["path"]): (int(m["size"]), str(m["sha256"]))
            for m in payload["members"]
        }
    except (ValueError, KeyError, TypeError) as exc:
        raise ReleaseGateError(
            "INVALID_RELEASE_MANIFEST", f"cannot parse {RELEASE_MANIFEST_NAME}"
        ) from exc


def _verify_members(zf: zipfile.ZipFile, listed: dict[str, tuple[int, str]]) -> None:
    payload_names = {n for n in zf.namelist() if n != RELEASE_MANIFEST_NAME}
    _fail_unless(
        payload_names == set(listed),
        "MEMBER_SET_MISMATCH",
        f"missing={sorted(set(listed) - payload_names)} "
        f"unlisted={sorted(payload_names - set(listed))}",
    )
    for name in sorted(payload_names):
        data = zf.read(name)
        size, sha = listed[name]
        _fail_unless(
            len(data) == size and hashlib.sha256(data).hexdigest() == sha,
            "MEMBER_CHECKSUM_MISMATCH",
            f"{name!r} does not match its manifest size/sha256",
        )


def validate_release_zip_gate(
    zip_path: Path,
    sidecar_sha256_path: Path,
    *,
    max_member_path_len: int = 180,
) -> ReleaseZipReport:
    """Validate the release archive against its sidecar and member manifest.

    Preconditions: both paths are files; ``max_member_path_len`` is a non-bool
    int in ``[1, 240]``.

    Postcondition: the archive digest equals the sidecar digest, members are
    sorted and safe, and ``RELEASE_MANIFEST.json`` covers every member.
    """
    _fail_unless(
        _is_non_bool_int(max_member_path_len)
        and 1 <= max_member_path_len <= _MAX_PATH_BUDGET_CEILING,
        "INVALID_GATE_ARGUMENT",
        f"max_member_path_len must be an int in [1, {_MAX_PATH_BUDGET_CEILING}]",
    )
    _fail_unless(
        Path(zip_path).is_file() and Path(sidecar_sha256_path).is_file(),
        "INVALID_GATE_ARGUMENT",
        "zip_path and sidecar_sha256_path must both be existing files",
    )
    archive_sha256 = _sha256_file(Path(zip_path))
    _fail_unless(
        _read_sidecar_digest(Path(sidecar_sha256_path)) == archive_sha256,
        "ARCHIVE_CHECKSUM_MISMATCH",
        "sidecar SHA-256 does not match the archive bytes",
    )
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        _fail_unless(
            names == sorted(names),
            "NONDETERMINISTIC_MEMBER_ORDER",
            "zip members must be stored in lexicographic order",
        )
        for name in names:
            _check_member_safety(name, max_member_path_len)
        _verify_members(zf, _load_release_manifest(zf))
    report = ReleaseZipReport(archive_sha256=archive_sha256, member_count=len(names))
    ensure(report.member_count >= 1, "archive contains the release manifest")
    return report


def _validate_smoke_report(smoke_report: Mapping[str, Any]) -> None:
    elapsed = smoke_report.get("elapsed_seconds")
    well_formed = (
        _is_non_bool_int(smoke_report.get("exit_code"))
        and isinstance(smoke_report.get("mujoco_ok"), bool)
        and isinstance(smoke_report.get("pyqt6_offscreen_ok"), bool)
        and isinstance(elapsed, int | float)
        and not isinstance(elapsed, bool)
        and math.isfinite(elapsed)
    )
    _fail_unless(
        well_formed,
        "INVALID_SMOKE_REPORT",
        "smoke report needs int exit_code, bool probes, finite elapsed_seconds",
    )


def evaluate_v3_rc_release_gate(
    manifest_report: LockedEnvReport,
    zip_report: ReleaseZipReport,
    smoke_report: Mapping[str, Any],
) -> ReleaseGateResult:
    """Combine validated receipts with the offline smoke report.

    Raises ``INVALID_SMOKE_REPORT`` for malformed (bool/NaN/wrong-typed)
    fields. Postcondition: ``passed == (failed_checks == ())`` and
    ``failed_checks`` is sorted.
    """
    _fail_unless(
        isinstance(manifest_report, LockedEnvReport)
        and isinstance(zip_report, ReleaseZipReport),
        "INVALID_GATE_ARGUMENT",
        "manifest_report and zip_report must come from the validators",
    )
    _fail_unless(
        isinstance(smoke_report, Mapping),
        "INVALID_SMOKE_REPORT",
        "smoke_report must be a mapping",
    )
    _validate_smoke_report(smoke_report)
    checks = {
        "SMOKE_EXIT_NONZERO": smoke_report["exit_code"] == 0,
        "SMOKE_MUJOCO_FAILED": smoke_report["mujoco_ok"] is True,
        "SMOKE_PYQT6_OFFSCREEN_FAILED": smoke_report["pyqt6_offscreen_ok"] is True,
        "SMOKE_ELAPSED_OUT_OF_RANGE": 0.0
        <= smoke_report["elapsed_seconds"]
        <= MAX_SMOKE_SECONDS,
    }
    failed = tuple(sorted(code for code, ok in checks.items() if not ok))
    result = ReleaseGateResult(
        passed=not failed,
        failed_checks=failed,
        archive_sha256=zip_report.archive_sha256,
        member_count=zip_report.member_count,
    )
    ensure(result.passed == (result.failed_checks == ()), "verdict consistent")
    return result
