"""Offline plugin discovery with a fail-closed ABI-mismatch matrix (#16346).

Deterministic scan of paired ``*.so``/``*.dylib``/``*.dll`` plugins and their
``*.abi.json`` descriptors. Pure contract code: stdlib plus shared contracts
only -- no ``opensim``, no ``ctypes``, no network -- and every guard raises
explicitly, so behavior is identical under ``python -O``.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Final, NoReturn

from src.engines.physics_engines.opensim.python.osim46_plugin_contract import (
    OPENSIM_46_MAJOR,
    OPENSIM_46_MINOR,
    REAL_SIZEOF_BYTES,
    UD_OSIM_ABI_MAJOR,
    OpenSim46ContractError,
)

SUPPORTED_PLUGIN_EXTENSIONS: Final = frozenset({".so", ".dylib", ".dll"})
DESCRIPTOR_SUFFIX: Final = ".abi.json"
DESCRIPTOR_SCHEMA_VERSION: Final = "ud_osim46_plugin_desc_v1"
ALLOWED_STDLIB_ABI_TAGS: Final = frozenset({"libstdc++_cxx11", "libc++", "msvc_md"})
ALLOWED_CPYTHON_ABI_TAGS: Final = frozenset({"cp311-64", "cp312-64", "cp313-64"})
_VER_KEYS = ("opensim_major", "opensim_minor")
_INT_KEYS: Final = ("abi_major", "abi_minor", "sizeof_real", *_VER_KEYS)
_TAG_KEYS: Final = ("simbody_abi_tag", "stdlib_abi_tag", "cpython_abi_tag")
_STR_KEYS: Final = ("plugin_id", "library_relpath", *_TAG_KEYS)
_HOST_KEYS: Final = (*_VER_KEYS, "abi_major", "min_abi_minor", "max_abi_minor")
_D = dict[str, Any]


class PluginDiscoveryAbiError(OpenSim46ContractError):
    """Structured failure naming the plugin/field that broke the contract."""

    code, verb = "PLUGIN_DISCOVERY_ABI", "violates the discovery contract"

    def __init__(self, plugin_id: str, field: str, expected: str, actual: str) -> None:
        msg = f"plugin '{plugin_id}' {self.verb} at '{field}': {expected} != {actual}"
        super().__init__(msg)
        self.plugin_id = plugin_id
        self.field = field
        self.expected = expected
        self.actual = actual


class PluginPathSecurityError(PluginDiscoveryAbiError):
    code, verb = "PATH_SECURITY_VIOLATION", "escapes the plugin directory"


class DuplicatePluginIdError(PluginDiscoveryAbiError):
    code, verb = "DUPLICATE_PLUGIN_ID", "re-claims a plugin_id"


class PluginDescriptorSchemaError(PluginDiscoveryAbiError):
    code, verb = "DESCRIPTOR_SCHEMA", "breaks the descriptor schema"


class OpenSimHostVersionMismatchError(PluginDiscoveryAbiError):
    code, verb = "OPENSIM_HOST_VERSION", "pins another OpenSim release"


class SimbodyVersionMismatchError(PluginDiscoveryAbiError):
    code, verb = "SIMBODY_VERSION", "pins another Simbody ABI tag"


class ToolchainStdlibAbiError(PluginDiscoveryAbiError):
    code, verb = "TOOLCHAIN_STDLIB_ABI", "pins another toolchain stdlib"


class CpythonAbiMismatchError(PluginDiscoveryAbiError):
    code, verb = "CPYTHON_ABI", "pins an unloadable CPython ABI"


class PluginAbiMajorMinorError(PluginDiscoveryAbiError):
    code, verb = "PLUGIN_ABI_RANGE", "breaks the plugin ABI version range"


class PluginHostEnvironmentError(PluginDiscoveryAbiError):
    code, verb = "HOST_ABI_ENVIRONMENT", "fails the host ABI preconditions"


class UnpairedPluginLibraryError(PluginDiscoveryAbiError):
    code, verb = "UNPAIRED_PLUGIN_LIBRARY", "is a library without a descriptor"


@dataclass(frozen=True, slots=True)
class HostAbiEnvironmentV1:
    """Frozen ABI surface that the running host advertises to plugins."""

    opensim_major: int
    opensim_minor: int
    simbody_abi_tag: str
    stdlib_abi_tag: str
    cpython_abi_tag: str
    abi_major: int
    min_abi_minor: int
    max_abi_minor: int


@dataclass(frozen=True, slots=True)
class DiscoveredPluginRecordV1:
    """One admitted plugin as pinned by its descriptor."""

    plugin_id: str
    filename: str
    opensim_version: str
    simbody_abi_tag: str
    stdlib_abi_tag: str
    cpython_abi_tag: str
    abi_major: int
    abi_minor: int


@dataclass(frozen=True, slots=True)
class DiscoveryMatrixReportV1:
    """Sealed report: sorted records, scanned count, canonical digest."""

    admitted_plugins: tuple[DiscoveredPluginRecordV1, ...]
    scanned_count: int
    report_sha256: str


_ALLOWED_TAGS: Final = {
    "stdlib_abi_tag": ALLOWED_STDLIB_ABI_TAGS,
    "cpython_abi_tag": ALLOWED_CPYTHON_ABI_TAGS,
}
ABI_COMPATIBILITY_RULES: Final = (
    ("opensim_version", OpenSimHostVersionMismatchError, "pair"),
    ("simbody_abi_tag", SimbodyVersionMismatchError, "eq"),
    ("stdlib_abi_tag", ToolchainStdlibAbiError, "in"),
    ("cpython_abi_tag", CpythonAbiMismatchError, "in"),
    ("uses_cpython_c_api", CpythonAbiMismatchError, "no"),
    ("abi_major", PluginAbiMajorMinorError, "eq"),
    ("abi_minor", PluginAbiMajorMinorError, "range"),
    ("sizeof_real", PluginAbiMajorMinorError, "real"),
)


def _rule_ok(kind: str, d: _D, h: HostAbiEnvironmentV1, f: str) -> bool:
    if kind == "eq":
        return d[f] == getattr(h, f)
    if kind == "in":
        return d[f] == getattr(h, f) and d[f] in _ALLOWED_TAGS[f]
    if kind == "pair":
        pinned = (d["opensim_major"], d["opensim_minor"])
        return pinned == (h.opensim_major, h.opensim_minor)
    if kind == "range":
        return h.min_abi_minor <= d["abi_minor"] <= h.max_abi_minor
    if kind == "real":
        return d["sizeof_real"] == REAL_SIZEOF_BYTES
    if kind == "no":
        return d["uses_cpython_c_api"] is False
    raise PluginDiscoveryAbiError("<rules>", f, "known rule kind", kind)


def _expected(kind: str, f: str, h: HostAbiEnvironmentV1) -> str:
    if kind == "pair":
        return f"{h.opensim_major}.{h.opensim_minor}"
    if kind == "range":
        return f"[{h.min_abi_minor}, {h.max_abi_minor}]"
    if kind == "real":
        return str(REAL_SIZEOF_BYTES)
    if kind == "no":
        return "False"
    return str(getattr(h, f, ""))


def _is_plain_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _reject_json_constant(name: str) -> float:
    raise ValueError(f"forbidden JSON constant: {name}")


def _security_error(pid: str, field: str, expected: str, actual: str) -> NoReturn:
    raise PluginPathSecurityError(pid, field, expected, actual)


def _schema_error(pid: str, field: str, expected: str, actual: str) -> NoReturn:
    raise PluginDescriptorSchemaError(pid, field, expected, actual)


def _validate_root(plugin_dir: Path) -> tuple[Path, Path]:
    if not isinstance(plugin_dir, (str, os.PathLike)):
        _security_error("<root>", "plugin_dir", "path-like directory", repr(plugin_dir))
    try:
        root = Path(plugin_dir)
    except (TypeError, ValueError) as err:
        _security_error("<root>", "plugin_dir", "path-like directory", str(err))
    try:
        info = root.lstat()
    except (OSError, ValueError) as err:
        _security_error("<root>", "plugin_dir", "existing directory", str(err))
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        _security_error("<root>", "plugin_dir", "real directory", str(root))
    return root, root.resolve()


def _host_error(field: str, expected: str, actual: object) -> NoReturn:
    raise PluginHostEnvironmentError("<host>", field, expected, repr(actual))


def _validate_host_env(env: object) -> None:
    if not isinstance(env, HostAbiEnvironmentV1):
        _host_error("host_env", "HostAbiEnvironmentV1", type(env).__name__)
    for name in _HOST_KEYS:
        if not _is_plain_int(getattr(env, name)):
            _host_error(name, "plain int", getattr(env, name))
    pinned = (env.opensim_major, env.opensim_minor, env.abi_major)
    canonical = (OPENSIM_46_MAJOR, OPENSIM_46_MINOR, UD_OSIM_ABI_MAJOR)
    if pinned != canonical:
        _host_error("opensim_version", "OpenSim 4.6 with plugin ABI 1", pinned)
    if not 0 <= env.min_abi_minor <= env.max_abi_minor:
        _host_error("abi_minor_window", "0 <= min <= max", env.min_abi_minor)
    for name in _TAG_KEYS:
        tag = getattr(env, name)
        if not isinstance(tag, str) or not tag:
            _host_error(name, "non-empty str", tag)
    for name, allowed in _ALLOWED_TAGS.items():
        if getattr(env, name) not in allowed:
            _host_error(name, "allowlisted tag", getattr(env, name))


def _ensure_regular_file(path: Path, pid: str, field: str) -> None:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        _security_error(pid, field, "regular non-symlink file", str(path))


def _parse_descriptor(sidecar: Path, pid: str) -> _D:
    try:
        text = sidecar.read_text(encoding="utf-8")
        data = json.loads(text, parse_constant=_reject_json_constant)
    except (OSError, ValueError, RecursionError) as err:
        # UnicodeDecodeError and JSONDecodeError are ValueError subclasses.
        reason = type(err).__name__
        _schema_error(pid, "json", "readable UTF-8 canonical JSON object", reason)
    if not isinstance(data, dict):
        _schema_error(pid, "json", "JSON object", type(data).__name__)
    return data


def _validate_schema(data: _D, filename: str) -> str:
    version = str(data.get("schema_version"))
    if version != DESCRIPTOR_SCHEMA_VERSION:
        _schema_error(filename, "schema_version", DESCRIPTOR_SCHEMA_VERSION, version)
    for name in _STR_KEYS:
        value = data.get(name)
        if not isinstance(value, str) or not value.strip():
            _schema_error(filename, name, "non-empty str", repr(value))
        # library_relpath NULs are reported by the path-security check below.
        if name != "library_relpath" and "\x00" in value:
            _schema_error(filename, name, "str without NUL byte", repr(value))
    for name in _INT_KEYS:
        if not _is_plain_int(data.get(name)):
            _schema_error(filename, name, "non-bool int", repr(data.get(name)))
    if not isinstance(data.get("uses_cpython_c_api"), bool):
        api = repr(data.get("uses_cpython_c_api"))
        _schema_error(filename, "uses_cpython_c_api", "bool", api)
    return str(data["plugin_id"])


def _validate_library_relpath(
    relpath: str, root_resolved: Path, pid: str, paired: str
) -> None:
    if "\x00" in relpath:
        _security_error(
            pid, "library_relpath", "filename without NUL byte", repr(relpath)
        )
    posix = PurePosixPath(relpath)
    windows = PureWindowsPath(relpath)
    tokens = "$" in relpath or "%" in relpath
    if tokens or not relpath or posix.name != relpath or windows.name != relpath:
        _security_error(pid, "library_relpath", "bare child filename", relpath)
    if not (root_resolved / relpath).resolve().is_relative_to(root_resolved):
        _security_error(pid, "library_relpath", "inside plugin_dir", relpath)
    if relpath != paired:
        _schema_error(pid, "library_relpath", paired, relpath)


def _assert_unique_plugin_ids(candidates: list[tuple[str, str, _D]]) -> None:
    claimed: dict[str, list[str]] = {}
    for pid, filename, _data in candidates:
        claimed.setdefault(pid, []).append(filename)
    for pid, filenames in sorted(claimed.items()):
        if len(filenames) > 1:
            clash = ", ".join(sorted(filenames))
            raise DuplicatePluginIdError(pid, "plugin_id", "unique", clash)


def _evaluate_abi_matrix(d: _D, h: HostAbiEnvironmentV1, pid: str) -> None:
    for f, exc_cls, kind in ABI_COMPATIBILITY_RULES:
        if _rule_ok(kind, d, h, f):
            continue
        act = d[f] if kind != "pair" else f"{d['opensim_major']}.{d['opensim_minor']}"
        raise exc_cls(pid, f, _expected(kind, f, h), str(act))


def _build_record(pid: str, name: str, d: _D) -> DiscoveredPluginRecordV1:
    osim = f"{d['opensim_major']}.{d['opensim_minor']}"
    tags = (d["simbody_abi_tag"], d["stdlib_abi_tag"], d["cpython_abi_tag"])
    return DiscoveredPluginRecordV1(
        pid, name, osim, *tags, int(d["abi_major"]), int(d["abi_minor"])
    )


def _seal_report(
    records: tuple[DiscoveredPluginRecordV1, ...], count: int
) -> DiscoveryMatrixReportV1:
    obj = {"admitted_plugins": [asdict(r) for r in records], "scanned_count": count}
    canonical = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return DiscoveryMatrixReportV1(records, count, digest)


def discover_and_verify_plugins(
    plugin_dir: Path, host_env: HostAbiEnvironmentV1
) -> DiscoveryMatrixReportV1:
    """Scan ``plugin_dir`` offline and admit only ABI-exact plugins.

    PRE: plugin_dir is a real (non-symlink) directory and host_env is a
    HostAbiEnvironmentV1 that passes the host ABI preconditions; violations
    raise PluginPathSecurityError / PluginHostEnvironmentError (both
    PluginDiscoveryAbiError) early. Every library with a supported extension
    (matched case-insensitively) must have a ``.abi.json`` descriptor, else
    UnpairedPluginLibraryError.
    POST: unique plugin_ids sorted lexicographically, scanned_count ==
    len(admitted_plugins), and a 64-hex canonical RFC-8259 digest.
    """
    root, root_resolved = _validate_root(plugin_dir)
    _validate_host_env(host_env)
    candidates: list[tuple[str, str, _D]] = []
    for lib_path in sorted(root.iterdir(), key=lambda p: p.name):
        if lib_path.suffix.lower() not in SUPPORTED_PLUGIN_EXTENSIONS:
            continue
        name = lib_path.name
        sidecar = root / f"{name}{DESCRIPTOR_SUFFIX}"
        # lexists: a dangling symlinked descriptor must fail closed, not vanish.
        if not os.path.lexists(sidecar):
            raise UnpairedPluginLibraryError(name, "descriptor", DESCRIPTOR_SUFFIX, "")
        _ensure_regular_file(lib_path, name, "library")
        _ensure_regular_file(sidecar, name, "descriptor")
        data = _parse_descriptor(sidecar, name)
        pid = _validate_schema(data, name)
        _validate_library_relpath(data["library_relpath"], root_resolved, pid, name)
        candidates.append((pid, name, data))
    _assert_unique_plugin_ids(candidates)
    records: list[DiscoveredPluginRecordV1] = []
    for pid, name, data in candidates:
        _evaluate_abi_matrix(data, host_env, pid)
        records.append(_build_record(pid, name, data))
    ordered = tuple(sorted(records, key=lambda r: r.plugin_id))
    return _seal_report(ordered, len(candidates))
