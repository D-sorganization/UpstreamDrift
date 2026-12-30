"""UpstreamDrift policy on top of Tools ``SharedImportAliasFinder``.

``model_generation`` and ``humanoid_character_builder`` are ruled ud-canonical in
``docs/shared_tools/seam_rulings.v1.json``. Their implementations live under
``src/shared/python``; ``src.shared.python.<root>`` must resolve there instead
of being rewritten into the pinned Tools tree by the alias finder (issue #12177).

This module is UD-owned so we do not edit the Tools child copy
``import_aliases.py`` directly.
"""

from __future__ import annotations

import enum
import importlib
import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, cast

from src.shared.python.import_aliases import (
    SharedImportAliasFinder,
    _AliasLoader,
    _bind_legacy_src_namespaces,
    _coalesce_loaded_aliases,
    _DOWNSTREAM_SRC_ALIAS_ROOTS,
)
from src.shared.python._contracts_level import (
    _contract_level_for_module,
    _contract_level_value,
)

__all__ = [
    "PINNED_TOOLS_MODULES",
    "UD_CANONICAL_SRC_ROOTS",
    "UD_OWNED_SHARED_PYTHON_ROOTS",
    "UdSharedImportAliasFinder",
    "install_contract_level_alias_sync",
    "install_ud_canonical_shared_import_aliases",
]

_CONTRACT_MODULE_NAMES = frozenset(
    {
        "src.shared.python.contracts",
        "shared.python.contracts",
    }
)

UD_CANONICAL_SRC_ROOTS = frozenset({"humanoid_character_builder", "model_generation"})

# Packages UD owns that pinned Tools code nevertheless imports as
# ``shared.python.<root>`` (e.g. ``data_explorer._embed_adapter`` imports
# ``shared.python.launcher_embed``; UD #12895). Tools has no such module, so the
# spelling is served from UD's single copy instead of failing or loading a twin.
UD_OWNED_SHARED_PYTHON_ROOTS = frozenset({"launcher_embed"})

# Exact Tools-owned modules inside packages that otherwise keep their local path:
# chat retains a UD-only _qt/runtime.py, and ``ai`` and ``sidekick`` are split
# rulings still pending cleanup. The CLI adapters and the tool bridge they need
# load from the pinned provider so subscription backends can call tools (#17303).
PINNED_TOOLS_MODULES = frozenset(
    {
        "ai.adapters.antigravity_cli_adapter",
        "ai.adapters.claude_code_adapter",
        "ai.adapters.cli_hygiene",
        "ai.adapters.cli_prompt_delivery",
        "ai.adapters.cli_subprocess_runner",
        "ai.adapters.cli_subprocess_termination",
        "ai.adapters.cli_tool_bridge",
        "ai.adapters.cli_turn_lifecycle",
        "ai.adapters.cli_wait_clock",
        "ai.adapters.codex_cli_adapter",
        "ai.adapters.gemini_cli_adapter",
        "chat._qt.bubbles",
        "chat._qt.messaging",
        "chat._qt.ui_builder",
        "chat.turn_wire",
        "chat.websocket_protocol",
        "sidekick.agent.cli_bridge",
    }
)
# Only the launcher panel, its continuation worker and its confirmation ledger
# belong to UD. Keep the rest of the split ai package on the normal provider
# search path.
_UD_PANEL_MODULES = frozenset(
    {
        "ai.gui.assistant_panel",
        "ai.gui._panel_stream",
        "ai.gui._panel_confirmations",
    }
)
_CANONICAL_PREFIX = "shared.python."
_LEGACY_PREFIX = "src.shared.python."
_TOOLS_SHARED_PYTHON = (
    Path(__file__).resolve().parents[3]
    / "vendor"
    / "ud-tools"
    / "src"
    / "shared"
    / "python"
)


class UdSharedImportAliasFinder(SharedImportAliasFinder):
    """Apply UD ownership rules and exact pinned-provider aliases.

    Decline ``src.shared.python`` aliasing for ud-canonical package roots,
    serve UD-owned modules from UD's copy, and route ``PINNED_TOOLS_MODULES``
    to Tools without redirecting the rest of their locally extended packages.
    """

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        """Resolve pinned and UD-owned modules before the shared alias finder.

        ``PINNED_TOOLS_MODULES`` load from the pinned Tools provider. Their
        legacy spelling, and ``shared.python`` names under
        ``UD_OWNED_SHARED_PYTHON_ROOTS``, alias that provider or UD's copy.
        Every other name is delegated to the parent finder.

        Preconditions: ``fullname`` is a dotted module name.
        Postcondition: a module spec, or None when the parent finder declines.
        The pinned-provider path raises ``ModuleNotFoundError`` or
        ``ImportError`` when that provider cannot be loaded.
        """
        tail = fullname.removeprefix(_LEGACY_PREFIX).removeprefix(_CANONICAL_PREFIX)
        if tail in _UD_PANEL_MODULES:
            local_name = _LEGACY_PREFIX + tail
            if fullname != local_name:
                return self._alias_spec(fullname, importlib.import_module(local_name))
            source = Path(__file__).parent.joinpath(*tail.split(".")).with_suffix(".py")
            return importlib.util.spec_from_file_location(fullname, source)

        if fullname.startswith(_CANONICAL_PREFIX):
            if fullname.removeprefix(_CANONICAL_PREFIX) in PINNED_TOOLS_MODULES:
                return self._pinned_module_spec(fullname)
        elif fullname.startswith(_LEGACY_PREFIX):
            if fullname.removeprefix(_LEGACY_PREFIX) in PINNED_TOOLS_MODULES:
                canonical = importlib.import_module(fullname.removeprefix("src."))
                return self._alias_spec(fullname, canonical)
        elif fullname in PINNED_TOOLS_MODULES:
            canonical = importlib.import_module(f"{_CANONICAL_PREFIX}{fullname}")
            return self._alias_spec(fullname, canonical)

        parts = fullname.split(".")
        if (
            len(parts) >= 3
            and parts[:2] == ["shared", "python"]
            and parts[2] in UD_OWNED_SHARED_PYTHON_ROOTS
        ):
            canonical = importlib.import_module(
                ".".join(["src", "shared", "python", *parts[2:]])
            )
            return self._alias_spec(fullname, canonical)
        return super().find_spec(fullname, path, target)

    @staticmethod
    def _alias_spec(fullname: str, canonical: ModuleType) -> Any:
        """Build an alias spec while preserving its canonical module origin."""
        spec = importlib.util.spec_from_loader(
            fullname,
            cast(Any, _AliasLoader(canonical)),
            origin=canonical.__file__,
        )
        if spec is not None:
            spec.submodule_search_locations = getattr(canonical, "__path__", None)
        return spec

    def _pinned_module_spec(self, fullname: str) -> Any:
        """Load one exact Tools-owned module from vendor or an install."""
        tail = fullname.removeprefix(_CANONICAL_PREFIX)
        relative = Path(*tail.split(".")).with_suffix(".py")
        tools_root = _TOOLS_SHARED_PYTHON.resolve()
        vendored_provider = (tools_root / relative).resolve()
        provider: Path | None = (
            vendored_provider
            if vendored_provider.is_relative_to(tools_root)
            and vendored_provider.is_file()
            else self._installed_module_path(fullname, relative)
        )
        if provider is None:
            raise ModuleNotFoundError(
                f"{fullname} requires the pinned Tools provider; no vendored or "
                "installed Tools module was found",
                name=fullname,
            )
        spec = importlib.util.spec_from_file_location(fullname, provider)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load pinned Tools provider for {fullname}")
        return spec

    def _installed_module_path(self, fullname: str, relative: Path) -> Path | None:
        """Find the exact canonical module in installed Tools, never UD's copy."""
        finder_position = next(
            (index for index, finder in enumerate(sys.meta_path) if finder is self),
            None,
        )
        if finder_position is not None:
            sys.meta_path.pop(finder_position)
        try:
            spec = importlib.util.find_spec(fullname)
        except (ImportError, ValueError):
            return None
        finally:
            if finder_position is not None:
                sys.meta_path.insert(finder_position, self)

        if spec is None or spec.origin is None:
            return None
        provider = Path(spec.origin).resolve()
        ud_shared_python = Path(__file__).resolve().parent
        if (
            provider.is_relative_to(ud_shared_python)
            or provider.parts[-len(relative.parts) :] != relative.parts
            or not provider.is_file()
        ):
            return None
        return provider

    def _parse(self, fullname: str) -> tuple[str | None, str]:
        parts = fullname.split(".")
        if len(parts) >= 4 and parts[:3] == ["src", "shared", "python"]:
            root = parts[3]
            if root in UD_CANONICAL_SRC_ROOTS:
                return (None, "")
            allowed_roots = _DOWNSTREAM_SRC_ALIAS_ROOTS
            return (root, ".".join(parts[4:])) if root in allowed_roots else (None, "")
        return super()._parse(fullname)

    def _aliases(self, root: str, suffix: str) -> list[str]:
        """Return alias spellings without retargeting downstream contracts.

        Preconditions: ``root`` is a non-empty shared package name. ``suffix``
        is the dotted remainder, or empty for the package itself.

        ``_canonical_module`` points every returned name at one module object.
        ``src.shared.python.contracts`` is the class identity BodyParameters
        captures at import. Including that spelling folds a later
        ``shared.python.contracts`` copy onto it and makes ``pytest.raises``
        miss ``PreconditionError``. Other shared roots keep their aliases.

        Postcondition: when ``root`` is ``contracts``, no returned name starts
        with ``src.shared.python.``; otherwise the parent alias list is
        unchanged. Every returned name is non-empty.
        """
        if not isinstance(root, str) or not root:
            raise ValueError("alias root must be a non-empty string")
        if not isinstance(suffix, str):
            raise TypeError("alias suffix must be a string")
        aliases = super()._aliases(root, suffix)
        if root != "contracts":
            return aliases
        kept = [
            alias for alias in aliases if not alias.startswith("src.shared.python.")
        ]
        if not kept or any(not alias for alias in kept):
            raise ValueError("alias list must contain usable module names")
        return kept


def _sync_contract_level_aliases(
    level: Any,
    *,
    primary_state: Any,
) -> None:
    """Mirror DBC_LEVEL onto every loaded contracts module spelling."""
    updates: list[tuple[ModuleType, enum.Enum, bool, Any]] = []
    for mod_name in _CONTRACT_MODULE_NAMES:
        module = sys.modules.get(mod_name)
        if module is None:
            continue
        module_level, contracts_enabled, state = _contract_level_for_module(
            level, module
        )
        updates.append((module, module_level, contracts_enabled, state))
    for target_module, module_level, contracts_enabled, state in updates:
        target_module.DBC_LEVEL = module_level  # type: ignore[attr-defined]
        target_module.CONTRACTS_ENABLED = contracts_enabled  # type: ignore[attr-defined]
        if state is not None and state is not primary_state:
            state.level = module_level


def install_contract_level_alias_sync() -> None:
    """Keep ``set_contract_level`` consistent across Tools and UD spellings (#12177)."""
    contracts = importlib.import_module("src.shared.python.contracts")
    original: Callable[[Any], None] = contracts.set_contract_level
    if getattr(original, "_ud_contract_level_sync_installed", False):
        return
    primary_state = contracts._ContractState

    def set_contract_level_with_sync(level: Any) -> None:
        normalized = contracts.ContractLevel(_contract_level_value(level))
        original(normalized)
        _sync_contract_level_aliases(
            contracts.get_contract_level(),
            primary_state=primary_state,
        )

    set_contract_level_with_sync._ud_contract_level_sync_installed = True  # type: ignore[attr-defined]
    contracts.set_contract_level = set_contract_level_with_sync  # type: ignore[attr-defined]


def install_ud_canonical_shared_import_aliases() -> None:
    """Install the UD policy finder once per interpreter."""
    _bind_legacy_src_namespaces()
    for index, finder in enumerate(sys.meta_path):
        if isinstance(finder, SharedImportAliasFinder):
            if type(finder) is UdSharedImportAliasFinder:
                _coalesce_loaded_aliases(finder)
                install_contract_level_alias_sync()
                return
            policy_finder = UdSharedImportAliasFinder()
            sys.meta_path[index] = policy_finder
            _coalesce_loaded_aliases(policy_finder)
            install_contract_level_alias_sync()
            return
    finder = UdSharedImportAliasFinder()
    _coalesce_loaded_aliases(finder)
    sys.meta_path.insert(0, finder)
    _coalesce_loaded_aliases(finder)
    install_contract_level_alias_sync()
