"""Extracted locked-env v3.0-rc relocation verifier and bundle-internal consistency check.

Native binary digests are compared with the PEP 376 ``RECORD`` and the
``RELEASE_MANIFEST.json`` shipped inside the same bundle. Those hashes are a
consistency check between parts of one bundle, not independent proof of
provenance: a forged bundle can ship a matching RECORD. What the module does
establish is that nothing in the extracted tree points back at a build host and
that every recorded binary matches the file next to it.
"""

from __future__ import annotations

import ast
import base64
import codecs
import csv
import hashlib
import json
import math
import os
import re
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from yaml.nodes import MappingNode, Node

_TEXT_SUFFIXES = frozenset(
    {
        ".bat",
        ".cmd",
        ".ps1",
        ".reg",
        ".py",
        ".pth",
        ".json",
        ".yaml",
        ".yml",
        ".cfg",
        ".ini",
    }
)
_NATIVE_BIN_SUFFIXES = frozenset({".dll", ".pyd", ".exe", ".so", ".dylib"})
_HELD_C3_NAMES = frozenset(
    {"driver-head-460cc.xml", "capsuled-hand", "club_swing_dataset"}
)
_HELD_C3_TOKENS = (
    "driver-head-460cc",
    "capsuled-hand",
    "club_swing_dataset",
    ".matlabdrivetag",
)
# Build-host fingerprints with any separator: drive-rooted Users/, runner a/,
# Windows/Program Files/ProgramData roots (one or two backslashes, raw or
# JSON-escaped, or forward slashes), env-var redirections, POSIX runner roots,
# generic UNC shares, file:// URIs and .git dirs under either separator.
_SEP = r"(?:\\{1,2}|/)"
_HOST_PATH_RE = re.compile(
    rf"(?i)(?:[a-z]:{_SEP}(?:Users|a|Windows|Program Files|ProgramData){_SEP}"
    r"|%USERPROFILE%|%LOCALAPPDATA%|%APPDATA%"
    r"|/home/|/Users/|/opt/|/tmp/|/var/|/private/|~/|\$HOME"
    r"|\\\\[A-Za-z0-9$._-]+\\|\\\\\?\\|file://|\.git[\\/])"
)
_ABS_OR_DRIVE_RE = re.compile(r"^(?:[A-Za-z]:|[\\/]{2}|/)")
_WIN_FORBIDDEN_CHARS = frozenset(':<>"|?*')
_WIN_RESERVED_STEMS = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
_PEP376_SHA256_RE = re.compile(r"^sha256=[A-Za-z0-9_-]{43}$")
_ASCII_SIZE_RE = re.compile(r"^[0-9]{1,12}$")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_HASH_CHUNK_BYTES = 65_536
_DEFAULT_MAX_BINARY_BYTES = 268_435_456
_DEFAULT_MAX_YAML_BYTES = 1_048_576
_MAX_RECORD_BYTES = 8_388_608
_YAML_NODE_BUDGET = 10_000
_LEAK = "DEV_PATH_LEAK"
_LAUNCHER = "NON_RELOCATABLE_LAUNCHER"
_BIN = "MISSING_NATIVE_BINARY"
_HASH = "NATIVE_HASH_MISMATCH"
_ASSET = "MISSING_MODEL_ASSET"


class RelocationProvenanceError(ValueError):
    """Fail-closed contract error for v3.0-rc bundle relocation and internal consistency."""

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
    _check(isinstance(bundle_root, Path), "INVALID_BUNDLE_ROOT", f"{bundle_root!r}")
    _check(
        not os.path.islink(bundle_root),
        "SYMLINK_FORBIDDEN",
        f"Symlink root forbidden: {bundle_root}",
    )
    _check(bundle_root.is_dir(), "INVALID_BUNDLE_ROOT", f"{bundle_root!r}")
    return bundle_root.resolve()


def _require_non_bool_int(
    name: str,
    val: object,
    *,
    low: int = 1,
    high: int | None = None,
    code: str = "INVALID_INT_BOUND",
    min_value: int | None = None,
) -> int:
    effective_low = min_value if min_value is not None else low
    ok = (
        isinstance(val, int)
        and not isinstance(val, bool)
        and val >= effective_low
        and (high is None or val <= high)
    )
    upper = f", {high}" if high is not None else ""
    _check(
        ok,
        code,
        f"{name} must be a non-bool int in [{effective_low}{upper}], got {val!r}",
    )
    if not isinstance(val, int):
        raise RelocationProvenanceError(code, f"{name} must be int, got {val!r}")
    return val


def _resolve_inside_bundle(
    root: Path, rel_path: Path | str, *, code: str = "PATH_ESCAPE"
) -> Path:
    _check(
        isinstance(rel_path, (str, Path)), code, f"path must be str/Path: {rel_path!r}"
    )
    raw = str(rel_path)
    _check(
        bool(raw.strip())
        and raw.strip() == raw
        and not _ABS_OR_DRIVE_RE.match(raw)
        and all(ord(ch) >= 32 for ch in raw)
        and not any(ch in _WIN_FORBIDDEN_CHARS for ch in raw),
        code,
        f"non-relative or forbidden path: {raw!r}",
    )
    parts = raw.replace("\\", "/").split("/")
    for seg in parts:
        _check(
            seg not in ("", ".", "..")
            and not seg.endswith((".", " "))
            and seg.split(".", 1)[0].upper() not in _WIN_RESERVED_STEMS,
            code,
            f"forbidden path segment {seg!r} in {raw!r}",
        )
    _check(
        not os.path.islink(root), "SYMLINK_FORBIDDEN", f"Symlink root forbidden: {root}"
    )
    root_resolved = root.resolve()
    cur = root_resolved
    for part in parts:
        cur = cur / part
        _check(
            not os.path.islink(cur),
            "SYMLINK_FORBIDDEN",
            f"Symlink forbidden in bundle: {cur}",
        )
    _check(cur.resolve().is_relative_to(root_resolved), code, f"escapes root: {raw!r}")
    return cur


def _raise_unreadable(exc: OSError) -> None:
    """Refuse a directory ``os.walk`` would otherwise skip without a trace."""
    raise RelocationProvenanceError("UNREADABLE_BUNDLE_ENTRY", str(exc)) from exc


def _iter_bundle_entries(bundle_root: Path) -> list[Path]:
    _check(
        isinstance(bundle_root, Path),
        "INVALID_BUNDLE_ROOT",
        f"{bundle_root!r}",
    )
    _check(
        not os.path.islink(bundle_root),
        "SYMLINK_FORBIDDEN",
        f"Symlink root forbidden: {bundle_root}",
    )
    _check(bundle_root.is_dir(), "MISSING_BUNDLE_ROOT", f"{bundle_root!r}")
    entries: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(
        bundle_root, topdown=True, onerror=_raise_unreadable, followlinks=False
    ):
        dirnames.sort()
        filenames.sort()
        for name in dirnames + filenames:
            cand = Path(dirpath) / name
            _check(
                not os.path.islink(cand),
                "SYMLINK_FORBIDDEN",
                f"Symlink forbidden in bundle: {cand}",
            )
            entries.append(cand)
    entries.sort(key=lambda p: p.as_posix())
    return entries


def _iter_bundle_files(bundle_root: Path) -> list[Path]:
    return [p for p in _iter_bundle_entries(bundle_root) if p.is_file()]


def _pep376_sha256_file(
    path: Path, *, max_binary_bytes: int = _DEFAULT_MAX_BINARY_BYTES
) -> tuple[str, int]:
    cap = _require_non_bool_int("max_binary_bytes", max_binary_bytes)
    st = os.lstat(path)
    _check(
        not stat.S_ISLNK(st.st_mode),
        "SYMLINK_FORBIDDEN",
        f"Symlink forbidden: {path}",
    )
    _check(
        stat.S_ISREG(st.st_mode), "NON_REGULAR_BINARY", f"not a regular file: {path}"
    )
    _check(
        st.st_size <= cap,
        "BINARY_SIZE_EXCEEDED",
        f"{path} size {st.st_size} exceeds cap {cap}",
    )
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            _check(
                total <= cap,
                "BINARY_SIZE_EXCEEDED",
                f"{path} read exceeds cap {cap}",
            )
            digest.update(chunk)
    _check(
        total == st.st_size,
        "BINARY_SIZE_MISMATCH",
        f"{path} read {total} != lstat {st.st_size}",
    )
    b64 = base64.urlsafe_b64encode(digest.digest()).rstrip(b"=").decode("ascii")
    return f"sha256={b64}", total


def _find_site_packages(root: Path) -> Path:
    preferred = root / "python" / "Lib" / "site-packages"
    if preferred.is_dir() and not os.path.islink(preferred):
        return preferred
    for candidate in _iter_bundle_entries(root):
        if candidate.name == "site-packages" and candidate.is_dir():
            return candidate
    raise RelocationProvenanceError("MISSING_SITE_PACKAGES", "site-packages not found")


def _check_pth_entries(root: Path, pth_file: Path, content: str, *, code: str) -> None:
    for line in content.splitlines():
        entry = line.strip()
        if not entry or entry.startswith("#"):
            continue
        # ``site`` executes import lines instead of adding them to sys.path.
        if entry.startswith(("import ", "import\t")):
            _check(
                not _has_absolute_sys_path_insert(_parse_python(entry, code=code)),
                code,
                f"abs sys.path in .pth import line: {entry!r}",
            )
            continue
        _check("\x00" not in entry, code, f"NUL in .pth entry: {entry!r}")
        _check(not _ABS_OR_DRIVE_RE.match(entry), code, f"abs .pth: {entry!r}")
        resolved = (pth_file.parent / entry.replace("\\", "/")).resolve()
        _check(
            resolved == root or root in resolved.parents,
            code,
            f".pth escapes: {entry!r}",
        )


def _decode_strict_text(raw: bytes, *, name: str, code: str) -> str:
    """Decode text fail-closed, honouring BOMs and NUL-interleaved UTF-16/32."""
    try:
        if raw.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
            return raw.decode("utf-32")
        if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            return raw.decode("utf-16")
        if raw.startswith(codecs.BOM_UTF8):
            return raw.decode("utf-8-sig")
        head = raw[:4096]
        if head and head.count(0) * 4 >= len(head):
            for encoding in ("utf-16-le", "utf-16-be"):
                try:
                    return raw.decode(encoding)
                except UnicodeDecodeError:
                    continue
            raise RelocationProvenanceError(
                code, f"undecodable NUL-interleaved text: {name}"
            )
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RelocationProvenanceError(
            code, f"undecodable text: {name}: {exc}"
        ) from exc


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
    for path in _iter_bundle_entries(root):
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
        text = _decode_strict_text(path.read_bytes(), name=path.name, code=_LEAK)
        _check(_HOST_PATH_RE.search(text) is None, _LEAK, f"host path in {path.name}")
        if path.suffix.lower() == ".pth":
            _check_pth_entries(root, path, text, code=_LEAK)
        scanned += 1
    _check(scanned >= 1, _LEAK, "no scannable text files found")
    return scanned


def _strip_bat_comments(text: str) -> str:
    """Drop REM/:: comment lines so spoofed tokens in comments anchor nothing."""
    return "\n".join(
        line
        for line in text.splitlines()
        if not re.match(r"(?i)^\s*(?:@\s*)?(?:rem\b|::)", line)
    )


def _has_absolute_sys_path_insert(tree: ast.AST) -> bool:
    """True when the AST inserts or appends a hardcoded absolute sys.path entry."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr not in ("insert", "append"):
            continue
        value = node.func.value
        if not (
            isinstance(value, ast.Attribute)
            and value.attr == "path"
            and isinstance(value.value, ast.Name)
            and value.value.id == "sys"
        ):
            continue
        args = node.args[1:] if node.func.attr == "insert" else node.args
        for arg in args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                if _ABS_OR_DRIVE_RE.match(arg.value):
                    return True
    return False


def _parse_python(source: str, *, code: str) -> ast.AST:
    """Parse Python source, refusing anything the parser cannot handle."""
    try:
        return ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise RelocationProvenanceError(
            code, f"unparsable Python source: {exc}"
        ) from exc


def _require_live_file_anchor(py_text: str) -> None:
    """Require a live ``__file__`` AST Name and reject env/sys.path mutations."""
    tree = _parse_python(py_text, code=_LAUNCHER)
    has_anchor = any(
        isinstance(node, ast.Name) and node.id == "__file__" for node in ast.walk(tree)
    )
    _check(has_anchor, _LAUNCHER, "launcher must reference __file__ in live AST")
    lowered = py_text.lower()
    _check(
        "pythonhome" not in lowered and "pythonpath" not in lowered,
        _LAUNCHER,
        "PYTHONHOME/PYTHONPATH mutation in launcher",
    )
    _check(
        not _has_absolute_sys_path_insert(tree),
        _LAUNCHER,
        "hardcoded absolute sys.path insertion in launcher",
    )


def verify_launcher_relocatability(bundle_root: Path) -> None:
    """Verify Windows .bat and .py launchers anchor strictly to bundle_root."""
    root = _require_bundle_dir(bundle_root)
    bat_path, py_path = (
        root / "launch_upstream_drift.bat",
        root / "launch_upstream_drift.py",
    )
    _check(bat_path.is_file() and py_path.is_file(), _LAUNCHER, "missing launcher")
    bat_text = _decode_strict_text(
        bat_path.read_bytes(), name=bat_path.name, code=_LAUNCHER
    ).lower()
    active_bat = _strip_bat_comments(bat_text)
    _check(
        "%~dp0" in active_bat
        and "pythonpath" not in active_bat
        and "pythonhome" not in active_bat,
        _LAUNCHER,
        "bad .bat",
    )
    py_text = _decode_strict_text(
        py_path.read_bytes(), name=py_path.name, code=_LAUNCHER
    )
    _require_live_file_anchor(py_text)
    all_files = _iter_bundle_files(root)
    for cfg in [p for p in all_files if p.name.lower() == "pyvenv.cfg"]:
        cfg_text = _decode_strict_text(cfg.read_bytes(), name=cfg.name, code=_LAUNCHER)
        has_home = bool(re.search(r"(?im)^\s*home\s*=", cfg_text))
        _check(not has_home, _LAUNCHER, f"pyvenv.cfg home= in {cfg.name}")
    site_pkgs = _find_site_packages(root)
    site_files = [p for p in all_files if p.parent == site_pkgs]
    for pth in [p for p in site_files if p.suffix.lower() == ".pth"]:
        pth_text = _decode_strict_text(pth.read_bytes(), name=pth.name, code=_LAUNCHER)
        _check_pth_entries(root, pth, pth_text, code=_LAUNCHER)


def _match_anchor(dist_name: str, anchors: Sequence[str]) -> str | None:
    norm_dist = dist_name.lower().replace("-", "_")
    for anchor in anchors:
        norm_anchor = anchor.lower().replace("-", "_")
        if norm_dist == norm_anchor or norm_dist.startswith(f"{norm_anchor}_"):
            return anchor
    return None


def _strict_json_loads(text: str) -> object:
    def _reject_constant(value: str) -> object:
        raise ValueError(f"non-finite JSON constant: {value}")

    def _object_no_dup(pairs: list[tuple[str, object]]) -> dict[str, object]:
        out: dict[str, object] = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"duplicate JSON key: {key!r}")
            out[key] = value
        return out

    return json.loads(
        text, parse_constant=_reject_constant, object_pairs_hook=_object_no_dup
    )


def _normalize_digest(raw: object) -> str:
    if not isinstance(raw, str):
        raise RelocationProvenanceError(
            "INVALID_RECORD_DIGEST", f"digest not str: {raw!r}"
        )
    if _HEX64_RE.fullmatch(raw):
        b64 = base64.urlsafe_b64encode(bytes.fromhex(raw)).rstrip(b"=").decode("ascii")
        return f"sha256={b64}"
    _check(
        bool(_PEP376_SHA256_RE.fullmatch(raw)),
        "INVALID_RECORD_DIGEST",
        f"bad digest: {raw!r}",
    )
    return raw


def _normalize_size(raw: object, *, cap: int) -> int:
    if isinstance(raw, bool):
        raise RelocationProvenanceError(
            "INVALID_RECORD_SIZE", f"size must not be bool: {raw!r}"
        )
    if isinstance(raw, int):
        size = raw
    elif isinstance(raw, str) and _ASCII_SIZE_RE.fullmatch(raw):
        size = int(raw)
    else:
        raise RelocationProvenanceError("INVALID_RECORD_SIZE", f"bad size: {raw!r}")
    _check(0 <= size <= cap, "INVALID_RECORD_SIZE", f"size out of range: {raw!r}")
    return size


def _runtime_manifest_provenance(
    root: Path,
    runtime_manifest_rel: str,
    *,
    cap: int,
    provenance: dict[str, tuple[str, str, int]],
) -> None:
    """Cross-check out-of-site-packages binaries against the bundle manifest.

    ``runtime_manifest_rel`` is resolved strictly inside ``root``: absolute
    paths and ``..`` escapes are rejected before any file is read. The manifest
    ships in the same bundle as the binaries it lists, so the digest comparison
    is an internal consistency check, not independent proof of provenance.
    """
    manifest_path = _resolve_inside_bundle(
        root, runtime_manifest_rel, code="INVALID_RUNTIME_MANIFEST"
    )
    if not manifest_path.is_file():
        return
    try:
        data = _strict_json_loads(manifest_path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as exc:
        raise RelocationProvenanceError("INVALID_RUNTIME_MANIFEST", str(exc)) from exc
    if not isinstance(data, Mapping):
        raise RelocationProvenanceError(
            "INVALID_RUNTIME_MANIFEST", "manifest must be object"
        )
    entries = data.get("native_binaries")
    if entries is None:
        entries = data.get("files")
    if not isinstance(entries, list):
        raise RelocationProvenanceError(
            "INVALID_RUNTIME_MANIFEST", "native_binaries/files must be a list"
        )
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise RelocationProvenanceError(
                "INVALID_RUNTIME_MANIFEST", f"entry must be object: {entry!r}"
            )
        rel_raw = entry.get("path")
        if not isinstance(rel_raw, str) or not rel_raw.strip():
            raise RelocationProvenanceError(
                "INVALID_RUNTIME_MANIFEST", f"entry path missing: {entry!r}"
            )
        rel_posix = rel_raw.replace("\\", "/")
        if Path(rel_posix).suffix.lower() not in _NATIVE_BIN_SUFFIXES:
            continue
        _resolve_inside_bundle(root, rel_posix, code="INVALID_RUNTIME_MANIFEST")
        digest_raw = (
            entry.get("sha256_pep376") or entry.get("sha256") or entry.get("digest")
        )
        digest = _normalize_digest(digest_raw)
        size_raw = entry.get("size_bytes", entry.get("size"))
        size = _normalize_size(size_raw, cap=cap)
        folded = rel_posix.casefold()
        _check(
            folded not in provenance,
            "DUPLICATE_RECORD_ENTRY",
            f"duplicate native entry: {rel_posix}",
        )
        provenance[folded] = (rel_posix, digest, size)


def _record_row_under_site_packages(rel_posix: str) -> bool:
    """True when a RECORD row stays inside site-packages after ``..`` folding.

    Installer-written RECORDs list script entry points above site-packages
    (``../../Scripts/pip.exe``), which are outside this verifier's
    "native binaries under site-packages" contract. Such a row names a file the
    runtime manifest has to account for; it must not reject a faithful bundle.
    Out-of-scope rows are therefore discarded before their hash/size columns are
    parsed: PEP 376 permits empty fields there, and the row carries no provenance
    duty once it is skipped.
    """
    if _ABS_OR_DRIVE_RE.match(rel_posix):
        return False
    depth = 0
    for part in PurePosixPath(rel_posix).parts:
        if part == "..":
            depth -= 1
        elif part != ".":
            depth += 1
        if depth < 0:
            return False
    return True


def _read_record_rows(record_file: Path) -> list[list[str]]:
    """Read a size-capped PEP 376 RECORD, refusing undecodable or malformed CSV."""
    _check(
        os.lstat(record_file).st_size <= _MAX_RECORD_BYTES,
        "RECORD_TOO_LARGE",
        f"RECORD too large: {record_file}",
    )
    try:
        with record_file.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.reader(handle))
    except (UnicodeDecodeError, csv.Error) as exc:
        raise RelocationProvenanceError(
            "INVALID_RECORD", f"malformed RECORD {record_file}: {exc}"
        ) from exc


def _collect_record_provenance(
    all_files: Sequence[Path],
    site_pkgs: Path,
    sp_rel: str,
    required_anchors: Sequence[str],
    cap: int,
) -> tuple[dict[str, tuple[str, str, int]], dict[str, str | None]]:
    """Collect bundle-local PEP 376 RECORD entries for native binaries under site-packages.

    The RECORD lives in the same bundle as the binaries, so the returned digests
    are consistency data between two parts of one bundle, not provenance of
    their origin.
    """
    provenance: dict[str, tuple[str, str, int]] = {}
    anchor_by_folded: dict[str, str | None] = {}
    record_files: list[Path] = []
    for candidate in all_files:
        parent_dir = candidate.parent
        parent_name = parent_dir.name
        if (
            candidate.name == "RECORD"
            and parent_name.endswith(".dist-info")
            and candidate.is_relative_to(site_pkgs)
        ):
            record_files.append(candidate)
    for record_file in record_files:
        parent_dir = record_file.parent
        parent_name = parent_dir.name
        dist_name = parent_name.removesuffix(".dist-info").split("-", 1)[0]
        anchor = _match_anchor(dist_name, required_anchors)
        for row in _read_record_rows(record_file):
            if not row or not row[0].strip():
                continue
            rel_posix = row[0].replace("\\", "/")
            if Path(rel_posix).suffix.lower() not in _NATIVE_BIN_SUFFIXES:
                continue
            if not _record_row_under_site_packages(rel_posix):
                continue
            _check(len(row) >= 3, "INVALID_RECORD_DIGEST", rel_posix)
            _check(
                bool(_PEP376_SHA256_RE.fullmatch(row[1])),
                "INVALID_RECORD_DIGEST",
                f"bad digest for {rel_posix}: {row[1]!r}",
            )
            size = _normalize_size(row[2], cap=cap)
            bundle_rel = rel_posix if sp_rel == "." else f"{sp_rel}/{rel_posix}"
            folded = bundle_rel.casefold()
            _check(
                folded not in provenance,
                "DUPLICATE_RECORD_ENTRY",
                f"duplicate RECORD entry: {bundle_rel}",
            )
            target = _resolve_inside_bundle(site_pkgs, rel_posix, code=_BIN)
            _check(target.is_file(), _BIN, f"missing binary: {rel_posix}")
            provenance[folded] = (bundle_rel, row[1], size)
            anchor_by_folded[folded] = anchor
    return provenance, anchor_by_folded


def verify_native_binary_provenance(
    bundle_root: Path,
    *,
    required_anchors: Sequence[str] = ("mujoco", "PyQt6"),
    max_binary_bytes: int = _DEFAULT_MAX_BINARY_BYTES,
    runtime_manifest_rel: str = "RELEASE_MANIFEST.json",
) -> tuple[int, frozenset[str]]:
    """Verify bijective native-binary coverage and SHA-256 consistency.

    Digests are compared against the bundle's own PEP 376 ``RECORD`` (and the
    bundle-local runtime manifest for binaries outside ``site-packages``). This
    is a consistency check between parts of one bundle, not independent proof
    of the binaries' provenance.

    Required distribution anchors default to ``("mujoco", "PyQt6")``. Each
    anchor matches a distribution by exact name or by ``<anchor>_`` prefix, so
    ``PyQt6_Qt6`` is attributed to the ``PyQt6`` anchor rather than required as
    its own anchor.
    """
    root = _require_bundle_dir(bundle_root)
    cap = _require_non_bool_int("max_binary_bytes", max_binary_bytes)
    valid_anchors = (
        not isinstance(required_anchors, (str, bytes))
        and bool(required_anchors)
        and all(
            isinstance(a, str) and a.isascii() and a.strip() for a in required_anchors
        )
    )
    _check(valid_anchors, "INVALID_ANCHORS", "required_anchors must be non-empty ASCII")
    site_pkgs = _find_site_packages(root)
    all_files = _iter_bundle_files(root)
    sp_rel = site_pkgs.relative_to(root).as_posix()
    provenance, anchor_by_folded = _collect_record_provenance(
        all_files, site_pkgs, sp_rel, required_anchors, cap
    )

    outside_bins = [
        p
        for p in all_files
        if p.suffix.lower() in _NATIVE_BIN_SUFFIXES and not p.is_relative_to(site_pkgs)
    ]
    if outside_bins:
        _runtime_manifest_provenance(
            root, runtime_manifest_rel, cap=cap, provenance=provenance
        )

    anchor_counts: dict[str, int] = dict.fromkeys(required_anchors, 0)
    matched_anchors: set[str] = set()
    disk_folded: set[str] = set()
    for disk_bin in [p for p in all_files if p.suffix.lower() in _NATIVE_BIN_SUFFIXES]:
        exact_rel = disk_bin.relative_to(root).as_posix()
        folded = exact_rel.casefold()
        disk_folded.add(folded)
        _check(
            folded in provenance,
            "UNTRACKED_NATIVE_BINARY",
            f"Unverified binary: {exact_rel}",
        )
        rec_exact, exp_digest, exp_size = provenance[folded]
        _check(
            exact_rel == rec_exact,
            "CASE_MISMATCH_RECORD_ENTRY",
            f"Disk {exact_rel!r} != recorded {rec_exact!r}",
        )
        digest, size = _pep376_sha256_file(disk_bin, max_binary_bytes=cap)
        _check(digest == exp_digest, _HASH, exact_rel)
        _check(size == exp_size, "BINARY_SIZE_MISMATCH", exact_rel)
        anchor = anchor_by_folded.get(folded)
        if anchor is not None:
            matched_anchors.add(anchor)
            anchor_counts[anchor] += 1

    for folded, (rec_exact, _digest, _size) in provenance.items():
        _check(
            folded in disk_folded,
            "MISSING_RECORDED_BINARY",
            f"recorded binary missing on disk: {rec_exact}",
        )
    for anchor in required_anchors:
        _check(anchor in matched_anchors and anchor_counts[anchor] >= 1, _BIN, anchor)
    return len(provenance), frozenset(matched_anchors)


class _StrictYamlLoader(yaml.SafeLoader):
    """SafeLoader with node/construction budgets and duplicate-key rejection."""

    def __init__(self, stream: str) -> None:
        self._node_count = 0
        self._construct_count = 0
        super().__init__(stream)

    def compose_node(self, parent: Node | None, index: int) -> Node | None:
        """Compose a node while enforcing the YAML node budget."""
        self._node_count += 1
        if self._node_count > _YAML_NODE_BUDGET:
            raise yaml.YAMLError("YAML node budget exceeded")
        return super().compose_node(parent, index)

    def construct_object(self, node: Node, deep: bool = False) -> Any:
        """Construct an object while enforcing the YAML construction budget."""
        self._construct_count += 1
        if self._construct_count > _YAML_NODE_BUDGET:
            raise yaml.YAMLError("YAML construction budget exceeded")
        return super().construct_object(node, deep=deep)

    def construct_mapping(
        self, node: MappingNode, deep: bool = False
    ) -> dict[Any, Any]:
        """Construct a mapping while rejecting duplicate and bool keys."""
        seen: set[object] = set()
        for key_node, _value_node in node.value:
            key = self.construct_object(key_node, deep=True)
            if isinstance(key, bool):
                raise yaml.YAMLError(f"Duplicate or bool key forbidden: {key!r}")
            try:
                hash(key)
            except TypeError as exc:
                raise yaml.YAMLError(f"Unhashable key: {key!r}") from exc
            if key in seen:
                raise yaml.YAMLError(f"Duplicate key: {key!r}")
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def _load_strict_yaml(manifest_path: Path, *, max_yaml_bytes: int) -> object:
    cap = _require_non_bool_int("max_yaml_bytes", max_yaml_bytes)
    st = os.lstat(manifest_path)
    _check(
        not stat.S_ISLNK(st.st_mode),
        "SYMLINK_FORBIDDEN",
        f"Symlink forbidden: {manifest_path}",
    )
    _check(
        stat.S_ISREG(st.st_mode),
        "INVALID_MANIFEST_YAML",
        f"not a regular file: {manifest_path}",
    )
    _check(
        st.st_size <= cap,
        "MANIFEST_TOO_LARGE",
        f"manifest size {st.st_size} exceeds cap {cap}",
    )
    raw = manifest_path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RelocationProvenanceError("INVALID_MANIFEST_YAML", str(exc)) from exc
    try:
        # The loader only narrows yaml.SafeLoader, so no arbitrary objects are built.
        data = yaml.load(text, Loader=_StrictYamlLoader)  # nosec B506
    except (yaml.YAMLError, ValueError, RecursionError) as exc:
        raise RelocationProvenanceError("INVALID_MANIFEST_YAML", str(exc)) from exc
    stack: list[object] = [data]
    while stack:
        value = stack.pop()
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            raise RelocationProvenanceError(
                "NON_FINITE_YAML_SCALAR", f"non-finite YAML scalar: {value!r}"
            )
        if isinstance(value, Mapping):
            stack.extend(value.keys())
            stack.extend(value.values())
        elif isinstance(value, (list, tuple, set, frozenset)):
            stack.extend(value)
    return data


def _file_asset_path(item: object) -> str | None:
    """Return the plain relative file path an entry names, or None to skip it.

    Only entries that syntactically name a plain relative file must exist
    inside the bundle; ``held:``/``hidden:`` entries, ``tools://`` URIs,
    ``virtual/`` placeholders and bare directories are skipped here. The
    held-C3 disk scan in ``verify_bundled_model_assets`` stays fail-closed.
    """
    if not isinstance(item, dict):
        return None
    if item.get("held") is True or item.get("hidden") is True:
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


def _check_held_absent(root: Path, item: Mapping) -> None:
    raw = item.get("path")
    if not isinstance(raw, str) or not raw.strip() or "://" in raw:
        return
    try:
        target = _resolve_inside_bundle(root, raw.strip(), code=_ASSET)
    except RelocationProvenanceError:
        return
    _check(not target.exists(), "HELD_ASSET_PRESENT", f"held asset present: {raw!r}")


def verify_bundled_model_assets(
    bundle_root: Path, *, max_yaml_bytes: int = _DEFAULT_MAX_YAML_BYTES
) -> int:
    """Verify models.yaml plain-file assets exist inside bundle_root; zero held C3 files."""
    root = _require_bundle_dir(bundle_root)
    for entry in _iter_bundle_entries(root):
        if entry.name in _HELD_C3_NAMES:
            raise RelocationProvenanceError(
                "HELD_ASSET_PRESENT", f"held asset present: {entry.name}"
            )
        rel_posix = entry.relative_to(root).as_posix()
        segments = rel_posix.casefold().split("/")
        if any(tok in seg for seg in segments for tok in _HELD_C3_TOKENS):
            raise RelocationProvenanceError(
                "HELD_C3_ASSET_FORBIDDEN", f"Held C3 asset leaked: {rel_posix}"
            )
    models_yaml = root / "src" / "config" / "models.yaml"
    _check(models_yaml.is_file(), _ASSET, "missing src/config/models.yaml")
    data = _load_strict_yaml(models_yaml, max_yaml_bytes=max_yaml_bytes)
    models = data.get("models") if isinstance(data, Mapping) else None
    if not isinstance(models, list) or len(models) == 0:
        raise RelocationProvenanceError(
            "INVALID_MANIFEST_SCHEMA",
            "models.yaml must define a non-empty models list",
        )
    verified = 0
    for item in models:
        _check(
            isinstance(item, Mapping),
            "INVALID_MODEL_PROVENANCE",
            f"model entry must be a mapping: {item!r}",
        )
        item_id = item.get("id")
        _check(
            isinstance(item_id, str) and bool(item_id.strip()),
            "INVALID_MODEL_PROVENANCE",
            f"model entry id missing: {item!r}",
        )
        if "held" in item:
            _check(
                isinstance(item["held"], bool),
                "INVALID_MODEL_PROVENANCE",
                f"held must be bool for {item_id}",
            )
        if item.get("held") is True:
            _check_held_absent(root, item)
            continue
        if item.get("hidden") is True:
            continue
        has_external = False
        if "provider" in item:
            provider = item["provider"]
            _check(
                isinstance(provider, str) and bool(provider.strip()),
                "INVALID_MODEL_PROVENANCE",
                f"provider must be non-empty str for {item_id}: {provider!r}",
            )
            has_external = True
        if "source_root" in item:
            source_root = item["source_root"]
            _check(
                isinstance(source_root, str) and bool(source_root.strip()),
                "INVALID_MODEL_PROVENANCE",
                f"source_root must be non-empty str for {item_id}: {source_root!r}",
            )
            has_external = True
        if has_external:
            continue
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
    """Run all relocation and bundle-internal consistency checks on a v3.0-rc bundle."""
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
