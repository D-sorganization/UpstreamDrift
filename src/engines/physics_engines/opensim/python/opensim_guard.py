"""Fail-closed OpenSim 4.6 runtime resolution for UpstreamDrift (#16346).

Importing this module never imports ``opensim``: resolution happens only when a
caller asks for the runtime, and a missing or non-4.6 runtime raises rather than
degrading to a stub, ``None`` or a zero-filled array (DBC-16346 sec.1.2).

The typed errors are raised explicitly instead of through
:func:`src.shared.python.contracts.require` so the guard stays fail-closed at
every ``DBC_LEVEL``.
"""

from __future__ import annotations

import importlib
import importlib.util
from types import ModuleType
from typing import Any

from src.shared.python.contracts import ensure

OPENSIM_IMPORT_NAME = "opensim"
OPENSIM_46_SERIES = "4.6"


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


def opensim_version() -> str:
    """Return the installed OpenSim version string.

    Raises:
        OpenSimUnavailableError: If the bindings are not importable.
        OpenSimVersionError: If the runtime reports no version at all.
    """
    if not is_opensim_available():
        raise OpenSimUnavailableError(
            "opensim is not installed; the OpenSim engine path is unavailable "
            "(install the opensim-core 4.6 bindings or run the core_only profile)"
        )
    module: Any = importlib.import_module(OPENSIM_IMPORT_NAME)
    version = str(module.GetVersion())
    if not version:
        raise OpenSimVersionError(
            "opensim.GetVersion() returned an empty version string"
        )
    return version


def require_opensim_46() -> ModuleType:
    """Import and return the OpenSim bindings, admitting the 4.6 series only.

    Raises:
        OpenSimUnavailableError: If ``opensim`` is missing or blocked.
        OpenSimVersionError: If the resolved runtime is not OpenSim 4.6.x.
    """
    version = opensim_version()
    if not version.startswith(OPENSIM_46_SERIES):
        raise OpenSimVersionError(
            f"opensim {version} is not supported; this build path binds the "
            f"unmodified upstream {OPENSIM_46_SERIES} series"
        )
    module: Any = importlib.import_module(OPENSIM_IMPORT_NAME)
    ensure(
        hasattr(module, "GetVersion"), "resolved opensim module must expose GetVersion"
    )
    return module
