"""Offline v3.0-rc release gate validator (UpstreamDrift#16382).

Checks the three receipts a Windows + MuJoCo + PyQt6 locked-env release
candidate must produce: the locked-env manifest (exact pins, hashes, runtime
anchors), the release zip (sidecar and per-member SHA-256, deterministic
order, zip-slip / MAX_PATH guards, no standing-hold leakage) and the offline
smoke report. Every check raises :class:`ReleaseGateError` explicitly, so the
gate fails closed under ``python -O`` and with DbC contracts disabled.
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
_SCHEMA = "INVALID_MANIFEST_SCHEMA"

# (field, required pattern) for the manifest header.
_HEADER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("target_platform", re.compile(r"^win-64$")),
    ("python_version", re.compile(r"^3\.(11|12)\.\d+$")),
    ("python_abi", re.compile(r"^cp31[12]$")),
)
_EXACT_VERSION_RE = re.compile(r"^\d+(\.\d+)*[a-z0-9.+!-]*$", re.IGNORECASE)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")

# Sidekick packaging and C3 holds, plus caches/VCS metadata, never ship.
_FORBIDDEN_MEMBER_PATTERNS: tuple[str, ...] = (
    *("*__pycache__/*", "*.pyc", "*.pyo", "*.pytest_cache/*", ".git/*", "*/.git/*"),
    *("*.spec", "*package-standalone-sidekick.yml", "*.MATLABDriveTag"),
    *("*driver-head-460cc.xml", "*capsuled-hand*", "*club_swing_dataset/*.mat"),
)


class ReleaseGateError(ValueError):
    """A release-gate failure carrying a stable machine-readable ``code``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


@dataclass(frozen=True, slots=True)
class LockedEnvReport:
    target_platform: str
    python_version: str
    python_abi: str
    pinned_packages: frozenset[str]
    # SHA-256 of the canonical (sorted-key) JSON encoding of the source
    # manifest; "" when constructed directly instead of via the validator,
    # which then fails smoke binding closed (SMOKE_LOCK_MISMATCH).
    manifest_sha256: str = ""


@dataclass(frozen=True, slots=True)
class ReleaseZipReport:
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


def _matches(pattern: re.Pattern[str], value: object) -> bool:
    return isinstance(value, str) and pattern.match(value) is not None


def _validate_package(entry: object) -> str:
    if not isinstance(entry, Mapping):
        raise ReleaseGateError(_SCHEMA, "package must be a mapping")
    name, version = entry.get("name"), entry.get("version")
    _fail_unless(isinstance(name, str) and bool(name), _SCHEMA, f"bad name {name!r}")
    pinned = _matches(_EXACT_VERSION_RE, version)
    _fail_unless(pinned, "UNPINNED_DEPENDENCY", f"{name}: {version!r} not exact")
    hashed = _matches(_SHA256_RE, entry.get("sha256"))
    _fail_unless(hashed, "INVALID_PACKAGE_HASH", f"{name}: sha256 not lowercase hex")
    return str(name)


def validate_locked_env_manifest(manifest: Mapping[str, Any]) -> LockedEnvReport:
    """Validate a decoded locked-env manifest.

    Preconditions: ``schema_version`` is a non-bool int equal to 1, the
    platform is ``win-64``, Python is CPython 3.11/3.12 and ``packages`` is a
    non-empty list. Postcondition: every package is exactly pinned with a
    lowercase SHA-256 and the runtime anchors are all pinned.
    """
    if not isinstance(manifest, Mapping):
        raise ReleaseGateError(_SCHEMA, "manifest must be a mapping")
    version = manifest.get("schema_version")
    _fail_unless(_is_non_bool_int(version) and version == 1, _SCHEMA, "schema != 1")
    for field, pattern in _HEADER_PATTERNS:
        value = manifest.get(field)
        _fail_unless(_matches(pattern, value), _SCHEMA, f"bad {field}: {value!r}")
    packages = manifest.get("packages")
    if not isinstance(packages, list) or not packages:
        raise ReleaseGateError(_SCHEMA, "packages must be a non-empty list")
    pinned = frozenset(_validate_package(entry) for entry in packages)
    missing = sorted(REQUIRED_RUNTIME_ANCHORS - pinned)
    _fail_unless(not missing, "MISSING_RUNTIME_ANCHOR", f"missing: {missing}")
    platform, python, abi = (manifest[field] for field, _ in _HEADER_PATTERNS)
    canonical = json.dumps(manifest, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    report = LockedEnvReport(platform, python, abi, pinned, digest)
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
    held = any(fnmatchcase(name, pat) for pat in _FORBIDDEN_MEMBER_PATTERNS)
    _fail_unless(not held, "FORBIDDEN_ARCHIVE_MEMBER", f"{name!r} must not ship")
    fits = len(name) <= max_member_path_len
    _fail_unless(
        fits, "WINDOWS_PATH_BUDGET_EXCEEDED", f"{name!r} > {max_member_path_len}"
    )


def _load_release_manifest(zf: zipfile.ZipFile) -> dict[str, tuple[int, str]]:
    found = RELEASE_MANIFEST_NAME in zf.namelist()
    _fail_unless(found, "MISSING_RELEASE_MANIFEST", "no root RELEASE_MANIFEST.json")
    try:
        payload = json.loads(zf.read(RELEASE_MANIFEST_NAME).decode("utf-8"))
        return {
            str(m["path"]): (int(m["size"]), str(m["sha256"]))
            for m in payload["members"]
        }
    except (ValueError, KeyError, TypeError) as exc:
        raise ReleaseGateError("INVALID_RELEASE_MANIFEST", str(exc)) from exc


def _verify_members(zf: zipfile.ZipFile, listed: dict[str, tuple[int, str]]) -> None:
    present = {n for n in zf.namelist() if n != RELEASE_MANIFEST_NAME}
    _fail_unless(
        present == set(listed),
        "MEMBER_SET_MISMATCH",
        f"missing={sorted(set(listed) - present)} "
        f"unlisted={sorted(present - set(listed))}",
    )
    for name in sorted(present):
        data = zf.read(name)
        _fail_unless(
            (len(data), hashlib.sha256(data).hexdigest()) == listed[name],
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
    int in ``[1, 240]``. Postcondition: the archive digest equals the sidecar
    digest, members are sorted and safe, and the manifest covers every member.
    """
    _fail_unless(
        _is_non_bool_int(max_member_path_len)
        and 1 <= max_member_path_len <= _MAX_PATH_BUDGET_CEILING,
        "INVALID_GATE_ARGUMENT",
        f"max_member_path_len must be an int in [1, {_MAX_PATH_BUDGET_CEILING}]",
    )
    zip_path, sidecar_path = Path(zip_path), Path(sidecar_sha256_path)
    exists = zip_path.is_file() and sidecar_path.is_file()
    _fail_unless(exists, "INVALID_GATE_ARGUMENT", "zip and sidecar must be files")
    archive_sha256 = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    sidecar = sidecar_path.read_text(encoding="utf-8").split()
    matched = bool(sidecar) and sidecar[0].lower() == archive_sha256
    _fail_unless(matched, "ARCHIVE_CHECKSUM_MISMATCH", "sidecar != archive SHA-256")
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        ordered = names == sorted(names)
        _fail_unless(ordered, "NONDETERMINISTIC_MEMBER_ORDER", "members not sorted")
        for name in names:
            _check_member_safety(name, max_member_path_len)
        _verify_members(zf, _load_release_manifest(zf))
    return ReleaseZipReport(archive_sha256=archive_sha256, member_count=len(names))


def _smoke_report_well_formed(smoke: Mapping[str, Any]) -> bool:
    elapsed = smoke.get("elapsed_seconds")
    return (
        _is_non_bool_int(smoke.get("exit_code"))
        and isinstance(smoke.get("mujoco_ok"), bool)
        and isinstance(smoke.get("pyqt6_offscreen_ok"), bool)
        and isinstance(elapsed, int | float)
        and not isinstance(elapsed, bool)
        and math.isfinite(elapsed)
        and _matches(_SHA256_RE, smoke.get("archive_sha256"))
        and _matches(_SHA256_RE, smoke.get("manifest_sha256"))
    )


def evaluate_v3_rc_release_gate(
    manifest_report: LockedEnvReport,
    zip_report: ReleaseZipReport,
    smoke_report: Mapping[str, Any],
) -> ReleaseGateResult:
    """Combine validated receipts with the offline smoke report.

    Raises ``INVALID_SMOKE_REPORT`` for bool, non-finite or wrong-typed
    fields, including missing/malformed ``archive_sha256`` /
    ``manifest_sha256`` binding fields. A receipt stamped for another
    archive or lock fails closed via ``SMOKE_ARCHIVE_MISMATCH`` /
    ``SMOKE_LOCK_MISMATCH`` instead of labelling this candidate green.
    Postcondition: ``passed == (failed_checks == ())`` and
    ``failed_checks`` is sorted.
    """
    _fail_unless(
        isinstance(manifest_report, LockedEnvReport)
        and isinstance(zip_report, ReleaseZipReport),
        "INVALID_GATE_ARGUMENT",
        "manifest_report and zip_report must come from the validators",
    )
    _fail_unless(
        isinstance(smoke_report, Mapping) and _smoke_report_well_formed(smoke_report),
        "INVALID_SMOKE_REPORT",
        "smoke report needs int exit_code, bool probes, finite elapsed_seconds "
        "and lowercase-hex archive_sha256/manifest_sha256 binding fields",
    )
    elapsed = smoke_report["elapsed_seconds"]
    checks = {
        "SMOKE_EXIT_NONZERO": smoke_report["exit_code"] == 0,
        "SMOKE_MUJOCO_FAILED": smoke_report["mujoco_ok"],
        "SMOKE_PYQT6_OFFSCREEN_FAILED": smoke_report["pyqt6_offscreen_ok"],
        "SMOKE_ELAPSED_OUT_OF_RANGE": 0.0 <= elapsed <= MAX_SMOKE_SECONDS,
        "SMOKE_ARCHIVE_MISMATCH": smoke_report["archive_sha256"]
        == zip_report.archive_sha256,
        "SMOKE_LOCK_MISMATCH": smoke_report["manifest_sha256"]
        == manifest_report.manifest_sha256,
    }
    failed = tuple(sorted(code for code, ok in checks.items() if not ok))
    archive = (zip_report.archive_sha256, zip_report.member_count)
    result = ReleaseGateResult(not failed, failed, *archive)
    ensure(result.passed == (result.failed_checks == ()), "verdict consistent")
    return result
