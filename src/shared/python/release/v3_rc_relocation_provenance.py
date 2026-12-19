"""Extracted locked-env v3.0-rc relocation & native binary provenance verifier."""

from __future__ import annotations

import base64
import csv
import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import yaml

_TEXT_SUFFIXES = frozenset(
    {".bat", ".cmd", ".ps1", ".py", ".pth", ".json", ".yaml", ".yml", ".cfg", ".ini"}
)
_NATIVE_SUFFIXES = frozenset({".dll", ".pyd"})
_HELD_C3_NAMES = frozenset(
    {"driver-head-460cc.xml", "capsuled-hand", "club_swing_dataset"}
)
# Drive-rooted Users/ and runner a/ dirs with any separator: one or two backslashes
# (raw or JSON-escaped) or forward slashes, plus unexpanded %USERPROFILE%.
_SEP = r"(?:\\{1,2}|/)"
_HOST_PATH_RE = re.compile(
    rf"(?i)(?:[a-z]:{_SEP}(?:Users|a){_SEP}|%USERPROFILE%|/home/|/Users/"
    r"|\\\\\?\\|file:///|\.git/)"
)
_ABS_OR_DRIVE_RE = re.compile(r"^(?:[A-Za-z]:|[\\/]{2}|/)")
_LEAK = "DEV_PATH_LEAK"
_LAUNCHER = "NON_RELOCATABLE_LAUNCHER"
_BIN = "MISSING_NATIVE_BINARY"
_HASH = "NATIVE_HASH_MISMATCH"
_ASSET = "MISSING_MODEL_ASSET"


class RelocationProvenanceError(ValueError):
    """Fail-closed contract error for extracted v3.0-rc bundle relocation & provenance."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


@dataclass(frozen=True, slots=True)
class BundleRelocationReport:
    """Immutable audit summary for an extracted v3.0-rc bundle."""

    scanned_text_files: int
    verified_native_binaries: int
    verified_model_assets: int
    anchor_distributions: frozenset[str]


def _check(cond: bool, code: str, msg: str) -> None:
    if not cond:
        raise RelocationProvenanceError(code, msg)


def _require_bundle_dir(bundle_root: Path) -> Path:
    ok = isinstance(bundle_root, Path) and bundle_root.is_dir()
    _check(ok, "INVALID_BUNDLE_ROOT", f"{bundle_root!r}")
    return bundle_root.resolve()


def _require_non_bool_int(
    name: str, val: object, *, low: int, high: int, code: str
) -> int:
    ok = isinstance(val, int) and not isinstance(val, bool) and low <= val <= high
    _check(ok, code, f"{name} must be in [{low}, {high}], got {val!r}")
    assert isinstance(val, int)
    return val


def _resolve_inside_bundle(root: Path, rel_path: Path | str, *, code: str) -> Path:
    raw = str(rel_path).strip()
    _check(
        bool(raw) and not _ABS_OR_DRIVE_RE.match(raw), code, f"non-relative: {raw!r}"
    )
    target = (root / raw.replace("\\", "/")).resolve()
    _check(target == root or root in target.parents, code, f"escapes root: {raw!r}")
    return target


def _pep376_sha256_file(path: Path) -> tuple[str, int]:
    data = path.read_bytes()
    b64 = (
        base64.urlsafe_b64encode(hashlib.sha256(data).digest())
        .decode("ascii")
        .rstrip("=")
    )
    return f"sha256={b64}", len(data)


def _find_site_packages(root: Path) -> Path:
    preferred = root / "python" / "Lib" / "site-packages"
    if preferred.is_dir():
        return preferred
    for candidate in sorted(root.rglob("site-packages")):
        if candidate.is_dir():
            return candidate
    raise RelocationProvenanceError("MISSING_SITE_PACKAGES", "site-packages not found")


def _check_pth_entries(root: Path, pth_file: Path, content: str, *, code: str) -> None:
    for line in content.splitlines():
        entry = line.strip()
        if not entry or entry.startswith(("#", "import ")):
            continue
        _check(not _ABS_OR_DRIVE_RE.match(entry), code, f"abs .pth: {entry!r}")
        resolved = (pth_file.parent / entry.replace("\\", "/")).resolve()
        _check(
            resolved == root or root in resolved.parents,
            code,
            f".pth escapes: {entry!r}",
        )


def verify_zero_dev_path_leakage(
    bundle_root: Path, *, max_scan_bytes: int = 8_388_608
) -> int:
    """Scan text-bearing surfaces for build-host paths, .git dirs, or escaping .pth entries."""
    root = _require_bundle_dir(bundle_root)
    budget = _require_non_bool_int(
        "max_scan_bytes",
        max_scan_bytes,
        low=1024,
        high=67_108_864,
        code="INVALID_SCAN_BUDGET",
    )
    scanned, total_bytes = 0, 0
    for path in sorted(root.rglob("*")):
        if path.is_dir():
            _check(path.name != ".git", _LEAK, f"forbidden .git dir: {path.name}")
            continue
        parent_name = path.parent.name
        is_record = path.name == "RECORD" and parent_name.endswith(".dist-info")
        if path.suffix.lower() not in _TEXT_SUFFIXES and not is_record:
            continue
        total_bytes += path.stat().st_size
        _check(
            total_bytes <= budget, "INVALID_SCAN_BUDGET", "scan byte budget exceeded"
        )
        text = path.read_text(encoding="utf-8", errors="replace")
        _check(_HOST_PATH_RE.search(text) is None, _LEAK, f"host path in {path.name}")
        if path.suffix.lower() == ".pth":
            _check_pth_entries(root, path, text, code=_LEAK)
        scanned += 1
    _check(scanned >= 1, _LEAK, "no scannable text files found")
    return scanned


def verify_launcher_relocatability(bundle_root: Path) -> None:
    """Verify Windows .bat and .py launchers anchor strictly to bundle_root."""
    root = _require_bundle_dir(bundle_root)
    bat_path, py_path = (
        root / "launch_upstream_drift.bat",
        root / "launch_upstream_drift.py",
    )
    _check(bat_path.is_file() and py_path.is_file(), _LAUNCHER, "missing launcher")
    bat_text = bat_path.read_text(encoding="utf-8", errors="replace").lower()
    _check("%~dp0" in bat_text and "pythonpath" not in bat_text, _LAUNCHER, "bad .bat")
    py_text = py_path.read_text(encoding="utf-8", errors="replace")
    _check("__file__" in py_text and "PYTHONPATH" not in py_text, _LAUNCHER, "bad .py")
    for cfg in root.rglob("pyvenv.cfg"):
        has_home = bool(
            re.search(
                r"(?im)^\s*home\s*=", cfg.read_text(encoding="utf-8", errors="replace")
            )
        )
        _check(not has_home, _LAUNCHER, f"pyvenv.cfg home= in {cfg.name}")
    for pth in _find_site_packages(root).glob("*.pth"):
        _check_pth_entries(
            root, pth, pth.read_text(encoding="utf-8", errors="replace"), code=_LAUNCHER
        )


def _match_anchor(dist_name: str, anchors: Sequence[str]) -> str | None:
    norm_dist = dist_name.lower().replace("-", "_")
    for anchor in anchors:
        norm_anchor = anchor.lower().replace("-", "_")
        if norm_dist == norm_anchor or norm_dist.startswith(f"{norm_anchor}_"):
            return anchor
    return None


def verify_native_binary_provenance(
    bundle_root: Path, *, required_anchors: Sequence[str] = ("mujoco", "PyQt6")
) -> tuple[int, frozenset[str]]:
    """Verify bijective .dll/.pyd coverage and PEP 376 SHA-256 parity against RECORD."""
    root = _require_bundle_dir(bundle_root)
    valid_anchors = (
        not isinstance(required_anchors, (str, bytes))
        and bool(required_anchors)
        and all(
            isinstance(a, str) and a.isascii() and a.strip() for a in required_anchors
        )
    )
    _check(valid_anchors, "INVALID_ANCHORS", "required_anchors must be non-empty ASCII")
    site_pkgs = _find_site_packages(root)
    recorded: set[str] = set()
    anchor_counts: dict[str, int] = dict.fromkeys(required_anchors, 0)
    matched_anchors: set[str] = set()

    for record_file in sorted(site_pkgs.glob("*.dist-info/RECORD")):
        dist_dir_name = record_file.parent.name
        dist_stripped = dist_dir_name.removesuffix(".dist-info")
        dist_name = dist_stripped.split("-", 1)[0]
        anchor = _match_anchor(dist_name, required_anchors)
        with record_file.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.reader(handle):
                if len(row) < 3 or Path(row[0]).suffix.lower() not in _NATIVE_SUFFIXES:
                    continue
                rel_posix = row[0].replace("\\", "/")
                target = _resolve_inside_bundle(site_pkgs, rel_posix, code=_BIN)
                _check(target.is_file(), _BIN, f"missing binary: {rel_posix}")
                _check(row[2].isdigit(), _HASH, f"bad size: {rel_posix}")
                digest, size = _pep376_sha256_file(target)
                _check(size == int(row[2]) and digest == row[1], _HASH, rel_posix)
                recorded.add(rel_posix)
                if anchor is not None:
                    matched_anchors.add(anchor)
                    anchor_counts[anchor] += 1

    for disk_bin in sorted(site_pkgs.rglob("*")):
        if disk_bin.is_file() and disk_bin.suffix.lower() in _NATIVE_SUFFIXES:
            rel_posix = disk_bin.relative_to(site_pkgs).as_posix()
            _check(rel_posix in recorded, "UNTRACKED_NATIVE_BINARY", rel_posix)

    for anchor in required_anchors:
        _check(anchor in matched_anchors and anchor_counts[anchor] >= 1, _BIN, anchor)
    return len(recorded), frozenset(matched_anchors)


def _file_asset_path(item: object) -> str | None:
    """Return the plain relative file path an entry names, or None to skip it.

    The shipped ``models.yaml`` is a launcher registry, not a pure asset list:
    entries may omit ``path`` (shortcut forwards), use ``tools://`` URIs,
    declare an external ``provider``/``source_root`` sibling checkout, point
    at ``virtual/`` placeholders or bare sibling directories
    (``MuJoCo_Models``), or be ``hidden:`` legacy aliases.  Only entries that
    syntactically name a plain relative file must exist inside the bundle;
    the held-C3 disk scan below stays fail-closed regardless.
    """
    if not isinstance(item, dict):
        return None
    if item.get("held") is True or item.get("hidden") is True:
        return None
    if "provider" in item or "source_root" in item:
        return None
    raw = item.get("path")
    if not isinstance(raw, str) or not raw.strip():
        return None
    posix = raw.strip().replace("\\", "/")
    if "://" in posix or posix.startswith("virtual/"):
        return None
    if PurePosixPath(posix).suffix == "":
        return None
    return posix


def verify_bundled_model_assets(bundle_root: Path) -> int:
    """Verify models.yaml plain-file assets exist inside bundle_root; zero held C3 files."""
    root = _require_bundle_dir(bundle_root)
    for entry in root.rglob("*"):
        _check(entry.name not in _HELD_C3_NAMES, "HELD_ASSET_PRESENT", entry.name)
    models_yaml = root / "src" / "config" / "models.yaml"
    _check(models_yaml.is_file(), _ASSET, "missing src/config/models.yaml")
    data = yaml.safe_load(models_yaml.read_text(encoding="utf-8"))
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list):
        raise RelocationProvenanceError(_ASSET, "models.yaml must define models list")
    verified = 0
    for item in models:
        asset_rel = _file_asset_path(item)
        if asset_rel is None:
            continue
        target = _resolve_inside_bundle(root, asset_rel, code="ASSET_ESCAPES_ROOT")
        _check(target.is_file() and target.stat().st_size > 0, _ASSET, asset_rel)
        verified += 1
    _check(verified >= 1, _ASSET, "no non-held model assets verified")
    return verified


def audit_extracted_rc_bundle(
    bundle_root: Path, *, max_scan_bytes: int = 8_388_608
) -> BundleRelocationReport:
    """Run all relocation and provenance checks on an extracted v3.0-rc bundle."""
    scanned = verify_zero_dev_path_leakage(bundle_root, max_scan_bytes=max_scan_bytes)
    verify_launcher_relocatability(bundle_root)
    native_count, anchors = verify_native_binary_provenance(bundle_root)
    asset_count = verify_bundled_model_assets(bundle_root)
    return BundleRelocationReport(
        scanned_text_files=scanned,
        verified_native_binaries=native_count,
        verified_model_assets=asset_count,
        anchor_distributions=anchors,
    )
