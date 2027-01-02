"""Fail-closed OpenSim 4.6 runtime resolution for UpstreamDrift (#16346).

Importing this module never imports ``opensim``: resolution happens only when a
caller asks for the runtime, and a missing or non-4.6 runtime raises rather than
degrading to a stub, ``None`` or a zero-filled array (DBC-16346 sec.1.2).

The typed errors are raised explicitly instead of through
:func:`src.shared.python.contracts.require` so the guard stays fail-closed at
every ``DBC_LEVEL``.
"""

from __future__ import annotations

import importlib.util
from types import ModuleType

from src.shared.python.engine_core.opensim_runtime import import_opensim

from .muscle_abi import parse_opensim_version
from .osim46_plugin_contract import OPENSIM_46_MAJOR, OPENSIM_46_MINOR

OPENSIM_IMPORT_NAME = "opensim"
OPENSIM_46_SERIES = f"{OPENSIM_46_MAJOR}.{OPENSIM_46_MINOR}"


class OpenSimGuardError(RuntimeError):
    """Base for OpenSim runtime-resolution failures."""


class OpenSimUnavailableError(OpenSimGuardError):
    """Raised when the ``opensim`` bindings cannot be imported at all."""


class OpenSimVersionError(OpenSimGuardError):
    """Raised when an installed runtime is outside the OpenSim 4.6 series."""


def is_opensim_available() -> bool:
    """Return True when ``opensim`` is importable, without importing it.

    Uncached on purpose: unlike ``engine_availability.is_dependency_present``, a
    memoised verdict outlives a later runtime install and any test-local
    ``sys.modules`` override -- the stale answers this guard must never give.
    """
    return importlib.util.find_spec(OPENSIM_IMPORT_NAME) is not None


def _resolve_runtime() -> tuple[ModuleType, str]:
    """Read the version on the exact module returned by the shared SDK loader."""
    try:
        module = import_opensim()
    except ImportError as exc:
        raise OpenSimUnavailableError(f"cannot import opensim: {exc}") from exc
    get_version = getattr(module, "GetVersion", None)
    if not callable(get_version):
        raise OpenSimVersionError("opensim must expose GetVersion()")
    try:
        version = get_version()
    except (RuntimeError, TypeError, ValueError) as exc:
        raise OpenSimVersionError("opensim.GetVersion() failed") from exc
    if not isinstance(version, str) or not version.strip():
        raise OpenSimVersionError("opensim.GetVersion() must return version text")
    return module, version


def opensim_version() -> str:
    """Return the runtime's version text without requiring a specific series.

    Raises:
        OpenSimUnavailableError: If the bindings cannot be imported.
        OpenSimVersionError: If the runtime has no usable version API.
    """
    return _resolve_runtime()[1]


def require_opensim_46() -> ModuleType:
    """Return the same bindings whose numeric major and minor match OpenSim 4.6.

    Raises:
        OpenSimUnavailableError: If the bindings cannot be imported.
        OpenSimVersionError: If the runtime cannot establish the required series.
    """
    module, version = _resolve_runtime()
    try:
        major, minor, _ = parse_opensim_version(version)
    except ValueError as exc:
        raise OpenSimVersionError(f"invalid opensim version {version!r}") from exc
    if (major, minor) != (OPENSIM_46_MAJOR, OPENSIM_46_MINOR):
        raise OpenSimVersionError(
            f"opensim {version} is not supported by the "
            f"unmodified upstream {OPENSIM_46_SERIES} build path"
        )
    return module
