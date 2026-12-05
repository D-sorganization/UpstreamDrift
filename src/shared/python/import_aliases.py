"""Shared import aliasing for legacy Tools package spellings.

The canonical import root for shared code is ``shared.python``. Older entry
points and downstream repos still import selected packages as top-level modules
(``sidekick``, ``theme``, ``ai``) or as ``src.shared.python``. This installer
keeps those spellings pointed at one canonical module object during the
deprecation window.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types
import warnings
from collections.abc import Mapping, Sequence
from importlib.abc import MetaPathFinder
from importlib.machinery import ModuleSpec
from pathlib import Path
from typing import Any, cast

__all__ = [
    "SharedImportAliasFinder",
    "install_aliases",
    "install_shared_import_aliases",
]

_SHARED_ROOTS = frozenset(
    {
        "ai",
        "calc_backend",
        "chat",
        "chat_contracts",
        "compatibility",
        "config",
        "contracts",
        "cors",
        "codemap",
        "deprecation",
        "humanoid_character_builder",
        "logging_pkg",
        "model_generation",
        "notes",
        "programmatic_pid",
        "rotation_transforms",
        "safe_eval",
        "sidekick",
        "signal_toolkit",
        "theme",
        "upstream_drift_tools",
    }
)
_DOWNSTREAM_SRC_ALIAS_ROOTS = frozenset({"chat", "sidekick", "upstream_drift_tools"})
_TOOLS_SRC_ROOT = Path(__file__).resolve().parents[2]


def alias_legacy_package(
    legacy_name: str,
    canonical_name: str,
    *,
    warning: str | None = None,
) -> types.ModuleType:
    """Bind a top-level compatibility package to its canonical package.

    Thin shim packages under ``src/`` use this during the deprecation window
    after ``src/shared/python`` stops being a package-discovery root. The shim
    preserves old import spellings without installing a second physical copy of
    the same shared package tree.
    """
    partial_shim = sys.modules.pop(legacy_name, None)
    if warning is not None:
        warnings.warn(warning, DeprecationWarning, stacklevel=2)
    try:
        install_shared_import_aliases()
        module = importlib.import_module(canonical_name)
        sys.modules[legacy_name] = module
    except Exception:
        if partial_shim is not None:
            sys.modules[legacy_name] = partial_shim
        raise
    return module


_CHECKOUT_ROOT = _TOOLS_SRC_ROOT.parent
_CHECKOUT_LOADS: set[str] = set()


def _module_origin(module: types.ModuleType) -> str | None:
    """Return the file this module was loaded from, including a spec still executing."""
    file = getattr(module, "__file__", None)
    if isinstance(file, str) and file:
        return file
    origin = getattr(getattr(module, "__spec__", None), "origin", None)
    if isinstance(origin, str) and origin:
        return origin
    return None


def _path_in_checkout(path: str | None) -> bool:
    """True when *path* resolves inside this repository, independent of cwd."""
    if not path:
        return False
    try:
        return Path(path).resolve().is_relative_to(_CHECKOUT_ROOT.resolve())
    except OSError:
        return False


def _bind_aliases(
    aliases: Sequence[str], module: types.ModuleType, *, replace: bool
) -> None:
    """Point alias names at *module*. Existing names only, unless *replace*."""
    for alias in aliases:
        if replace or alias in sys.modules:
            sys.modules[alias] = module


def _checkout_file(canonical_name: str) -> Path | None:
    """Return the in-repo file for ``shared.python.<name>``, if this checkout has it."""
    prefix = "shared.python."
    if not canonical_name.startswith(prefix):
        return None
    relative = canonical_name[len(prefix) :]
    if not relative or not all(part.isidentifier() for part in relative.split(".")):
        return None
    base = _TOOLS_SRC_ROOT.joinpath("shared", "python", *relative.split("."))
    init = base / "__init__.py"
    if init.is_file():
        return init
    module = base.with_suffix(".py")
    if module.is_file():
        return module
    return None


def _load_checkout_module(
    canonical_name: str, aliases: Sequence[str]
) -> types.ModuleType | None:
    """Load *canonical_name* from this checkout and bind every alias to it.

    An editable install copies ``shared`` into a venv outside the checkout.
    Importing that copy first must not become the cached project module.
    """
    if canonical_name in _CHECKOUT_LOADS:
        cached = sys.modules.get(canonical_name)
        if isinstance(cached, types.ModuleType) and _path_in_checkout(
            _module_origin(cached)
        ):
            return cached
        return None
    checkout_file = _checkout_file(canonical_name)
    if checkout_file is None:
        return None
    search = (
        [str(checkout_file.parent)] if checkout_file.name == "__init__.py" else None
    )
    spec = importlib.util.spec_from_file_location(
        canonical_name,
        checkout_file,
        submodule_search_locations=search,
    )
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    _CHECKOUT_LOADS.add(canonical_name)
    _bind_aliases(aliases, module, replace=True)
    loaded = False
    try:
        spec.loader.exec_module(module)
        loaded = True
    finally:
        _CHECKOUT_LOADS.discard(canonical_name)
        if not loaded:
            for alias in aliases:
                if sys.modules.get(alias) is module:
                    sys.modules.pop(alias, None)
    _bind_aliases(aliases, module, replace=True)
    return module


def _canonical_module(aliases: Sequence[str]) -> types.ModuleType | None:
    """Return one module object for *aliases*, preferring this checkout.

    Postcondition: when a cached alias was loaded from outside the checkout
    and this checkout has that module, every alias names the checkout copy.
    """
    canonical_name = aliases[0]
    for module in (sys.modules.get(alias) for alias in aliases):
        if isinstance(module, types.ModuleType) and _path_in_checkout(
            _module_origin(module)
        ):
            _bind_aliases(aliases, module, replace=True)
            return module

    outside_cached = any(
        isinstance(module, types.ModuleType)
        and not _path_in_checkout(_module_origin(module))
        for module in (sys.modules.get(alias) for alias in aliases)
    )
    if outside_cached:
        loaded = _load_checkout_module(canonical_name, aliases)
        if loaded is not None:
            return loaded

    canonical = sys.modules.get(canonical_name)
    if isinstance(canonical, types.ModuleType):
        _bind_aliases(aliases, canonical, replace=False)
        return canonical

    for alias in aliases:
        module = sys.modules.get(alias)
        if isinstance(module, types.ModuleType):
            _bind_aliases(aliases, module, replace=False)
            sys.modules[canonical_name] = module
            return module
    return None


class _AliasLoader:
    def __init__(self, module: types.ModuleType) -> None:
        self.module = module

    def create_module(self, spec: ModuleSpec) -> types.ModuleType:
        return self.module

    def exec_module(self, module: types.ModuleType) -> None:
        return None


class _CanonicalAliasLoader:
    def __init__(self, canonical_spec: ModuleSpec, aliases: list[str]) -> None:
        self.canonical_spec = canonical_spec
        self.aliases = aliases
        self.canonical_name = aliases[0]

    def create_module(self, spec: ModuleSpec) -> types.ModuleType:
        return importlib.import_module(self.canonical_name)

    def get_code(self, fullname: str) -> types.CodeType | None:
        """Return canonical code when ``runpy`` executes an alias with ``-m``."""
        del fullname
        canonical_loader = self.canonical_spec.loader
        canonical_get_code = getattr(canonical_loader, "get_code", None)
        if canonical_get_code is None:
            return None
        return cast(types.CodeType | None, canonical_get_code(self.canonical_name))

    def exec_module(self, module: types.ModuleType) -> None:
        canonical = _canonical_module(self.aliases)
        if canonical is None:
            canonical = importlib.import_module(self.canonical_name)
            adopted = _canonical_module(self.aliases)
            if adopted is not None:
                canonical = adopted
        for alias in self.aliases:
            sys.modules[alias] = canonical


class SharedImportAliasFinder(MetaPathFinder):
    """Map deprecated shared import spellings to canonical module objects."""

    def _parse(self, fullname: str) -> tuple[str | None, str]:
        parts = fullname.split(".")
        if len(parts) >= 3 and parts[:2] == ["shared", "python"]:
            return (
                (parts[2], ".".join(parts[3:]))
                if parts[2] in _SHARED_ROOTS
                else (None, "")
            )
        if len(parts) >= 4 and parts[:3] == ["src", "shared", "python"]:
            allowed_roots = (
                _DOWNSTREAM_SRC_ALIAS_ROOTS
                if _external_src_package_is_available()
                else _SHARED_ROOTS
            )
            return (
                (parts[3], ".".join(parts[4:]))
                if parts[3] in allowed_roots
                else (None, "")
            )
        if parts and parts[0] in _SHARED_ROOTS:
            return parts[0], ".".join(parts[1:])
        return None, ""

    def _aliases(self, root: str, suffix: str) -> list[str]:
        suffix_part = f".{suffix}" if suffix else ""
        canonical_root = "sidekick" if root == "upstream_drift_tools" else root
        aliases = [
            f"shared.python.{canonical_root}{suffix_part}",
            f"src.shared.python.{canonical_root}{suffix_part}",
            f"{canonical_root}{suffix_part}",
        ]
        if root in {"sidekick", "upstream_drift_tools"}:
            aliases.extend(
                [
                    f"shared.python.upstream_drift_tools{suffix_part}",
                    f"src.shared.python.upstream_drift_tools{suffix_part}",
                    f"upstream_drift_tools{suffix_part}",
                ]
            )
        return list(dict.fromkeys(aliases))

    def _find_canonical_spec(self, aliases: list[str]) -> ModuleSpec | None:
        removed = False
        if self in sys.meta_path:
            sys.meta_path.remove(self)
            removed = True
        try:
            for alias in aliases:
                try:
                    spec = importlib.util.find_spec(alias)
                except Exception:
                    continue
                if spec is not None and spec.loader is not None:
                    return spec
            return None
        finally:
            if removed:
                sys.meta_path.insert(0, self)

    def _redirect_spec(
        self, fullname: str, loader: Any, canonical_spec: ModuleSpec
    ) -> ModuleSpec:
        spec = ModuleSpec(
            fullname,
            loader,
            origin=canonical_spec.origin,
            loader_state=canonical_spec.loader_state,
        )
        spec.submodule_search_locations = canonical_spec.submodule_search_locations
        spec.cached = canonical_spec.cached
        spec.has_location = canonical_spec.has_location
        return spec

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None = None,
        target: types.ModuleType | None = None,
    ) -> ModuleSpec | None:
        if fullname == "shared.python" or fullname.startswith("shared.python."):
            return None
        if ".tests." in fullname or fullname.endswith(".tests"):
            return None
        root, suffix = self._parse(fullname)
        if root is None:
            return None
        if root == "upstream_drift_tools" or fullname.startswith(
            "upstream_drift_tools."
        ):
            warnings.warn(
                "upstream_drift_tools is deprecated; import shared.python.sidekick.",
                DeprecationWarning,
                stacklevel=2,
            )
        aliases = self._aliases(root, suffix)
        module = _canonical_module(aliases)
        if module is not None:
            alias_spec = self._find_canonical_spec(aliases) or ModuleSpec(
                fullname, None
            )
            return self._redirect_spec(fullname, _AliasLoader(module), alias_spec)
        canonical_spec = self._find_canonical_spec(aliases)
        if canonical_spec is None:
            return None
        return self._redirect_spec(
            fullname, _CanonicalAliasLoader(canonical_spec, aliases), canonical_spec
        )


def _coalesce_loaded_aliases(finder: SharedImportAliasFinder) -> None:
    for fullname in list(sys.modules):
        root, suffix = finder._parse(fullname)
        if root is None:
            continue
        _canonical_module(finder._aliases(root, suffix))


def _src_search_locations() -> tuple[str, ...]:
    legacy_src = sys.modules.get("src")
    if legacy_src is not None:
        locations = getattr(legacy_src, "__path__", ())
        return tuple(str(location) for location in locations)
    try:
        spec = importlib.util.find_spec("src")
    except (ImportError, ValueError):
        return ()
    locations = None if spec is None else spec.submodule_search_locations
    return tuple(str(location) for location in locations or ())


def _external_src_package_is_available() -> bool:
    for location in _src_search_locations():
        try:
            if Path(location).resolve() != _TOOLS_SRC_ROOT:
                return True
        except OSError:
            return True
    return False


def _bind_legacy_src_namespaces() -> None:
    """Fill missing ``src.shared`` parents without replacing downstream packages."""
    shared = sys.modules.get("shared")
    shared_python = sys.modules.get("shared.python")
    if shared is None or shared_python is None or _external_src_package_is_available():
        return
    legacy_shared = sys.modules.setdefault("src.shared", shared)
    legacy_python = sys.modules.setdefault("src.shared.python", shared_python)
    legacy_src = sys.modules.get("src")
    if legacy_src is not None and not hasattr(legacy_src, "shared"):
        legacy_src.shared = legacy_shared  # type: ignore[attr-defined]
    if not hasattr(legacy_shared, "python"):
        legacy_shared.python = legacy_python  # type: ignore[attr-defined]


def install_shared_import_aliases() -> None:
    """Install the shared import alias finder once per interpreter."""
    _bind_legacy_src_namespaces()
    for finder in sys.meta_path:
        if isinstance(finder, SharedImportAliasFinder):
            _coalesce_loaded_aliases(finder)
            return
    finder = SharedImportAliasFinder()
    _coalesce_loaded_aliases(finder)
    sys.meta_path.insert(0, finder)
    _coalesce_loaded_aliases(finder)


def install_aliases(aliases: Mapping[str, str] | None = None) -> None:
    """Compatibility wrapper for shim packages that install shared aliases."""
    install_shared_import_aliases()
