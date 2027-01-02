"""Zero-fork OpenSim 4.6 plugin admission for UpstreamDrift (#16346).

UpstreamDrift binds an *unmodified* upstream ``opensim-core`` 4.6: the custom
golf-biomechanics components live out-of-tree in ``libud_osim46_plugin`` and load
only after that binary's SHA-256 digest and ABI probe match a manifest. Admission is
a pure disk/ABI decision -- this module never imports ``opensim`` nor touches the
``OpenSim::Object`` registry, so a rejected plugin cannot half-register
(DBC-16346-POST-02). Relative names and PATH scanning are rejected at construction.

Breaches raise the typed :class:`OpenSim46ContractError` family rather than calling
:func:`src.shared.python.contracts.require`, so a fail-closed verdict holds even when
``DBC_LEVEL`` is relaxed.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.shared.python.contracts import ContractViolationError, ensure, require

UD_OSIM_ABI_MAJOR = 1
OPENSIM_46_MAJOR = 4
OPENSIM_46_MINOR = 6
REAL_SIZEOF_BYTES = 8
_DIGEST_PATTERN = re.compile(r"^[0-9a-f]{64}$")
# ``tropter`` is the shared token of the module and the solver class that OpenSim
# 4.6 removed, so one token covers both spellings.
_REMOVED_46_TOKENS = ("tropter",)
_REMOVED_46_MIGRATION = (
    "use MocoCasADiSolver (Bordalba2023 / Posa2016) with FunctionBasedPath, "
    "PolynomialPathFitter and SynergyController instead"
)
_CHUNK_BYTES = 1 << 20


class OpenSim46ContractError(ContractViolationError):
    """Base for every #16346 OpenSim 4.6 contract violation."""

    def __init__(self, message: str, value: Any = None) -> None:
        super().__init__("open-sim-46-contract", message, value)


class OpenSimAssetAdmissionError(OpenSim46ContractError):
    """Raised when a plugin file fails its exact-path or SHA-256 gate."""


class OpenSimAbiMismatchError(OpenSim46ContractError):
    """Raised when a plugin was built against a different OpenSim ABI."""


class OpenSim46PluginIsolationError(OpenSim46ContractError):
    """Raised when a plugin reports a patched (forked) opensim-core."""


class OpenSimRemovedApiError(OpenSim46ContractError):
    """Raised when a caller names an API that OpenSim 4.6 removed."""


@dataclass(frozen=True, slots=True)
class PluginManifestV1:
    """Exact-path plus digest declaration for one out-of-tree plugin build."""

    plugin_name: str
    exact_path: str
    sha256: str
    expected_abi_major: int
    expected_stdlib_abi_tag: str

    def __post_init__(self) -> None:
        require(bool(self.plugin_name), "plugin_name must be non-empty")
        if not _DIGEST_PATTERN.match(self.sha256):
            raise OpenSimAssetAdmissionError(
                "sha256 must be 64 lowercase hex characters", self.sha256
            )
        path = Path(self.exact_path)
        if not path.is_absolute():
            raise OpenSimAssetAdmissionError(
                f"exact_path must be absolute; PATH scanning is forbidden (got {path})",
                str(path),
            )


@dataclass(frozen=True, slots=True)
class PluginAbiInfo:
    """``ud_osim_abi_info_t`` as read from the plugin before registration."""

    opensim_major: int
    opensim_minor: int
    sizeof_real: int
    abi_major: int
    stdlib_abi_tag: str
    uses_upstream_unpatched_core: bool


@dataclass(frozen=True, slots=True)
class PluginAdmissionReceipt:
    """Evidence that one plugin binary passed every admission gate."""

    admitted: bool
    plugin_name: str
    library_path: str
    sha256: str


def _require_asset(condition: bool, message: str, value: Any = None) -> None:
    if not condition:
        raise OpenSimAssetAdmissionError(message, value)


def _match(expected: object, actual: object, label: str) -> None:
    """Require one probed ABI field to equal what the manifest expects."""
    if type(actual) is not type(expected) or expected != actual:
        # Do not format arbitrary objects or unbounded integers from a probe.
        raise OpenSimAbiMismatchError(
            f"{label} mismatch: expected {expected!r} ({type(expected).__name__}), "
            f"received incompatible {type(actual).__name__}"
        )


def _sha256_of(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(_CHUNK_BYTES), b""):
            hasher.update(block)
    return hasher.hexdigest()


def verify_zero_fork_plugin_admission(
    manifest: PluginManifestV1, probed_abi: PluginAbiInfo
) -> PluginAdmissionReceipt:
    """Admit a plugin binary only when its bytes and ABI match the manifest.

    Runs before any ``dlopen`` / ``LoadOpenSimLibraryExact`` call, so a rejected
    plugin leaves the OpenSim class registry untouched (DBC-16346-POST-02).
    """
    _require_asset(
        isinstance(manifest, PluginManifestV1)
        and isinstance(probed_abi, PluginAbiInfo),
        "admission needs a PluginManifestV1 and the probed PluginAbiInfo",
    )
    path = Path(manifest.exact_path)
    _require_asset(path.is_file(), f"plugin is missing on disk: {path}", str(path))
    digest = _sha256_of(path)
    _require_asset(
        digest == manifest.sha256,
        f"plugin sha256 mismatch for {path.name}: disk bytes are {digest}",
        digest,
    )
    version_label = f"OpenSim version {OPENSIM_46_MAJOR}.{OPENSIM_46_MINOR}"
    _match(OPENSIM_46_MAJOR, probed_abi.opensim_major, version_label + " major")
    _match(OPENSIM_46_MINOR, probed_abi.opensim_minor, version_label + " minor")
    _match(REAL_SIZEOF_BYTES, probed_abi.sizeof_real, "sizeof_real")
    _match(UD_OSIM_ABI_MAJOR, manifest.expected_abi_major, "manifest ABI major")
    _match(UD_OSIM_ABI_MAJOR, probed_abi.abi_major, "ABI major")
    tag = manifest.expected_stdlib_abi_tag
    if not isinstance(tag, str) or not tag.strip():
        raise OpenSimAbiMismatchError("manifest needs a non-empty stdlib ABI tag")
    _match(tag, probed_abi.stdlib_abi_tag, "stdlib ABI tag")
    if probed_abi.uses_upstream_unpatched_core is not True:
        raise OpenSim46PluginIsolationError(
            "plugin reports a patched opensim-core; the zero-fork contract binds "
            "unmodified upstream 4.6 only",
            manifest.plugin_name,
        )
    receipt = PluginAdmissionReceipt(
        admitted=True,
        plugin_name=manifest.plugin_name,
        library_path=str(path),
        sha256=digest,
    )
    ensure(receipt.sha256 == manifest.sha256, "receipt must echo the verified digest")
    return receipt


def reject_removed_46_apis(symbol_names: Iterable[str]) -> None:
    """Reject every name that refers to an API that OpenSim 4.6 removed."""
    for raw in symbol_names:
        if not isinstance(raw, str) or not raw:
            raise OpenSimRemovedApiError(
                "each removed-API name must be a non-empty str"
            )
        if any(token in raw.lower() for token in _REMOVED_46_TOKENS):
            raise OpenSimRemovedApiError(
                f"{raw} was removed in OpenSim 4.6; {_REMOVED_46_MIGRATION}", raw
            )
