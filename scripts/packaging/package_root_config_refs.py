"""The ``pyproject.toml`` surfaces that issue #16383 must rewrite with the root.

#16383 renames the import root ``src`` to ``upstream_drift`` after the v3.0-rc
freeze, so nothing here renames anything -- this is the prep asset that makes the
eventual pass verifiable over the *configuration* surface.
:mod:`scripts.packaging.package_root_refs` classifies module-identity strings
inside ``.py`` files; it cannot see the build, packaging, lint, type and test pins
declared in ``pyproject.toml``, and those fail silently rather than loudly: a
stale ``[project.scripts]`` value installs cleanly and only raises
``ModuleNotFoundError`` when someone runs the command, a stale
``tool.mypy.overrides.module`` pattern quietly stops type-checking a subtree, a
stale ``pythonpath`` entry quietly collects zero tests.

Classification is by *ruled surface*, not by value pattern. ``GOVERNED`` names
every config surface whose relationship to the package root has been ruled on,
plus whether it holds dotted module names or filesystem paths. A rooted string at
any other surface, or in a shape its surface does not declare, is reported as
``UNRULED`` instead of being dropped: a rename pass must not silently skip a site
because this tool had never been told about it. Nothing here imports ``src``, so
the ledger keeps working over a half-migrated tree, and ``root`` is a parameter so
the same scan can verify the rename after it lands.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Mapping

from scripts.packaging.package_root_refs import CURRENT_ROOT

#: A dotted ``module`` or ``module:attr`` installed as launcher/console metadata.
ENTRY_POINT: Final = "entry_point"
#: A dotted module pattern consumed by a type checker (may carry ``*``).
MODULE_PATTERN: Final = "module_pattern"
#: A filesystem path pin relative to the repository root.
PATH: Final = "path"
#: A wildcarded filesystem path pin, which matches nothing instead of failing.
GLOB: Final = "glob"
#: A rooted site in a surface #16383 has not ruled on yet -- never rewrite blindly.
UNRULED: Final = "unruled"

#: Surface kinds. A value's shape must agree with the surface that carries it.
DOTTED: Final = "dotted"
PATHISH: Final = "pathish"

# A bare root name (``"src"``) fits either kind: it is the root itself.
_BARE: Final = "bare"

_GLOB_MARKERS: Final = ("*", "?")
_DOTTED_TAIL: Final = re.compile(r"[\w*]+(?:\.[\w*]+)*(?::[\w.\[\]-]+)?")

#: Every config surface whose package-root behaviour has been ruled on, mapped to
#: the kind of root reference it carries. Surface names are dotted TOML paths with
#: list and array-of-table indices collapsed; a surface also rules its own nested
#: tables, because ``project.entry-points`` holds one table per group.
GOVERNED: Final[Mapping[str, str]] = {
    "project.entry-points": DOTTED,
    "project.gui-scripts": DOTTED,
    "project.scripts": DOTTED,
    "tool.coverage.run.omit": PATHISH,
    "tool.coverage.run.source": PATHISH,
    "tool.hatch.build.exclude": PATHISH,
    "tool.hatch.build.include": PATHISH,
    "tool.hatch.build.targets.wheel.packages": PATHISH,
    "tool.mypy.exclude": PATHISH,
    "tool.mypy.overrides.module": DOTTED,
    "tool.pytest.ini_options.pythonpath": PATHISH,
    "tool.pytest.ini_options.testpaths": PATHISH,
    "tool.ruff.exclude": PATHISH,
    "tool.ruff.lint.per-file-ignores": PATHISH,
    "tool.ruff.src": PATHISH,
}

#: Ruled surfaces whose values are distribution metadata rather than tool config.
ENTRY_POINT_RULINGS: Final[frozenset[str]] = frozenset(
    {"project.entry-points", "project.gui-scripts", "project.scripts"}
)

_DEFAULT_PYPROJECT: Final[Path] = Path(__file__).resolve().parents[2] / "pyproject.toml"


@dataclass(frozen=True)
class ConfigRootRef:
    """One package-root reference declared in a structured configuration file."""

    location: str
    family: str
    value: str
    ruling: str | None
    is_key: bool


def _rule(container: str) -> str | None:
    """Return the longest ruled surface that governs *container*, or ``None``."""
    best = ""
    for ruled in GOVERNED:
        nested = container == ruled or container.startswith(f"{ruled}.")
        if nested and len(ruled) > len(best):
            best = ruled
    return best or None


def _shape(value: str, root: str) -> str | None:
    """Classify the *leading* segment of *value* as the package root, or reject it.

    Only the leading segment counts: a pinned Tools path
    (``vendor/ud-tools/src/shared/python``) belongs to a different tree, and an
    engine directory that happens to nest its own ``src`` segment
    (``src/engines/.../drake/python/src/``) is not a second rename site.
    """
    if value == root:
        return _BARE
    if value.startswith(f"{root}."):
        tail = value[len(root) + 1 :]
        return DOTTED if tail and _DOTTED_TAIL.fullmatch(tail) else None
    if value.startswith((f"{root}/", f"{root}\\")):
        return PATHISH
    return None


def _family(ruling: str, shape: str, value: str) -> str:
    """Map a ruled surface and a value shape onto the family the rename pass needs."""
    kind = GOVERNED[ruling]
    if shape not in (kind, _BARE):
        return UNRULED
    if kind == DOTTED:
        return ENTRY_POINT if ruling in ENTRY_POINT_RULINGS else MODULE_PATTERN
    return GLOB if any(marker in value for marker in _GLOB_MARKERS) else PATH


def _record(
    out: list[ConfigRootRef],
    location: str,
    value: str,
    ruling: str | None,
    root: str,
    is_key: bool,
) -> None:
    """Append *value* as a root site, unless its leading segment is not the root."""
    shape = _shape(value, root)
    if shape is None:
        return
    family = UNRULED if ruling is None else _family(ruling, shape, value)
    out.append(ConfigRootRef(location, family, value, ruling, is_key))


def _walk(
    node: Any, location: str, container: str, root: str, out: list[ConfigRootRef]
) -> None:
    ruling = _rule(container)
    if isinstance(node, Mapping):
        for key, value in node.items():
            child = f"{location}.{key}" if location else str(key)
            # A table key spelled exactly like the root is an option name
            # (``[tool.ruff] src``), never a path that moves with the package.
            if key != root:
                _record(out, child, str(key), ruling, root, True)
            _walk(
                value, child, f"{container}.{key}" if container else str(key), root, out
            )
    elif isinstance(node, list):
        for index, value in enumerate(node):
            _walk(value, f"{location}[{index}]", container, root, out)
    elif isinstance(node, str):
        _record(out, location, node, ruling, root, False)


def scan_config_document(
    document: Mapping[str, Any], *, root: str = CURRENT_ROOT
) -> tuple[ConfigRootRef, ...]:
    """Return every package-root site in a parsed TOML *document*, in document order.

    Args:
        document: The output of :func:`tomllib.loads`.
        root: The package root to look for. Defaults to ``src``; pass
            ``upstream_drift`` to verify the rename once it has landed.

    Returns:
        One :class:`ConfigRootRef` per rooted table key or string value.
    """
    out: list[ConfigRootRef] = []
    _walk(document, "", "", root, out)
    return tuple(out)


def scan_pyproject(
    path: Path = _DEFAULT_PYPROJECT, *, root: str = CURRENT_ROOT
) -> tuple[ConfigRootRef, ...]:
    """Return every package-root site declared in the repository ``pyproject.toml``."""
    return scan_config_document(
        tomllib.loads(path.read_text(encoding="utf-8")), root=root
    )
