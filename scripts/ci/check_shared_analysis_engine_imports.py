#!/usr/bin/env python3
"""Fail CI when shared analysis imports a physics engine directly (#15794 B4).

Shared analysis, reporting and playback must consume engines through the
immutable ``SimulationOutput`` record and the optional ``DynamicsQuery`` seam,
so every feature works across engines by construction. This gate walks the
gated roots with ``ast`` (lazy, function-level imports included) and reports
any import whose module is a forbidden engine package or starts with a
forbidden prefix such as ``src.engines``.

It is a ratchet. Violations that predate the gate are grandfathered by exact
``(path, module)`` pair, each with a reason, in
``scripts/config/shared_analysis_engine_import_baseline.json``. A new pair
fails, and a grandfathered pair that no longer occurs fails as stale, so the
baseline can only shrink.

Limitation: ``importlib.import_module(name)`` with a computed ``name`` is not
visible to a static check.

Exit codes: 0 clean, 1 violations or stale baseline entries, 2 bad invocation.
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = Path("scripts/config/shared_analysis_engine_import_baseline.json")
_CONFIG_KEYS = (
    "gated_roots",
    "forbidden_top_level_modules",
    "forbidden_module_prefixes",
    "grandfathered",
)


@dataclass(frozen=True)
class EngineImportViolation:
    """One direct engine import found in a gated file."""

    path: str
    module: str
    line: int


@dataclass(frozen=True)
class EngineImportGateResult:
    """Outcome of one gate run."""

    violations: tuple[EngineImportViolation, ...]
    stale_grandfathered: tuple[tuple[str, str], ...]
    files_scanned: int

    @property
    def ok(self) -> bool:
        """True when there is no new violation and no stale baseline entry."""
        return not self.violations and not self.stale_grandfathered


def _string_list(raw: Mapping[str, Any], key: str) -> tuple[str, ...]:
    value = raw.get(key)
    if isinstance(value, str) or not isinstance(value, Sequence) or not value:
        raise ValueError(f"{key} must be a non-empty list of strings")
    if not all(isinstance(item, str) and item.strip() for item in value):
        raise ValueError(f"{key} entries must be non-empty strings")
    return tuple(item.strip() for item in value)


@dataclass(frozen=True)
class EngineImportGateConfig:
    """Validated gate settings: what is gated, what is forbidden, what is old."""

    gated_roots: tuple[str, ...]
    forbidden_top_level_modules: tuple[str, ...]
    forbidden_module_prefixes: tuple[str, ...]
    grandfathered: frozenset[tuple[str, str]]

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> EngineImportGateConfig:
        """Validate a decoded config mapping; raise ``ValueError`` naming the key."""
        if not isinstance(raw, Mapping):
            raise ValueError("gate config must be a mapping")
        missing = [key for key in _CONFIG_KEYS if key not in raw]
        if missing:
            raise ValueError(f"gate config is missing keys: {missing}")
        roots = _string_list(raw, "gated_roots")
        for root in roots:
            if PurePosixPath(root).is_absolute() or ".." in PurePosixPath(root).parts:
                raise ValueError(f"gated_roots must be repo-relative, got {root!r}")
        entries = raw["grandfathered"]
        if isinstance(entries, str) or not isinstance(entries, Sequence):
            raise ValueError("grandfathered must be a list")
        pairs: set[tuple[str, str]] = set()
        for entry in entries:
            if not isinstance(entry, Mapping):
                raise ValueError("each grandfathered entry must be a mapping")
            fields = [entry.get(name) for name in ("path", "module", "reason")]
            if not all(isinstance(f, str) and f.strip() for f in fields):
                raise ValueError(
                    "grandfathered entries need non-empty path, module and reason"
                )
            pair = (str(fields[0]).strip(), str(fields[1]).strip())
            if pair in pairs:
                raise ValueError(f"duplicate grandfathered pair: {pair}")
            pairs.add(pair)
        return cls(
            gated_roots=roots,
            forbidden_top_level_modules=_string_list(
                raw, "forbidden_top_level_modules"
            ),
            forbidden_module_prefixes=_string_list(raw, "forbidden_module_prefixes"),
            grandfathered=frozenset(pairs),
        )

    def is_forbidden(self, module: str) -> bool:
        """True when ``module`` is an engine package or under a forbidden prefix."""
        if module.split(".", 1)[0] in self.forbidden_top_level_modules:
            return True
        return any(
            module == prefix or module.startswith(prefix + ".")
            for prefix in self.forbidden_module_prefixes
        )


def load_gate_config(path: Path) -> EngineImportGateConfig:
    """Read and validate the gate config JSON at ``path``."""
    if not path.is_file():
        raise ValueError(f"gate config not found: {path}")
    return EngineImportGateConfig.from_mapping(
        json.loads(path.read_text(encoding="utf-8"))
    )


def _engine_imports(
    path: Path, config: EngineImportGateConfig
) -> list[tuple[str, int]]:
    """Forbidden absolute imports in ``path`` as ``(module, line)`` pairs.

    ``from pkg import name`` is reported as ``pkg`` when ``pkg`` itself is
    forbidden, else as ``pkg.name`` for each imported name that is, so
    ``from src import engines`` cannot slip past the ``src.engines`` prefix.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            qualified = [f"{node.module}.{alias.name}" for alias in node.names]
            names = [node.module] if config.is_forbidden(node.module) else qualified
        else:
            continue
        found.extend((name, node.lineno) for name in names if config.is_forbidden(name))
    return found


def check_engine_imports(
    repo_root: Path, config: EngineImportGateConfig
) -> EngineImportGateResult:
    """Scan every gated root under ``repo_root`` and apply the ratchet.

    Preconditions: ``repo_root`` is a directory and every gated root exists in
    it. Postcondition: violations and stale pairs are sorted and repo-relative.
    """
    if not repo_root.is_dir():
        raise ValueError(f"repo_root is not a directory: {repo_root}")
    violations: list[EngineImportViolation] = []
    seen_pairs: set[tuple[str, str]] = set()
    files_scanned = 0
    for root in config.gated_roots:
        base = repo_root / root
        if not base.is_dir():
            raise ValueError(f"gated root does not exist: {root}")
        for path in sorted(base.rglob("*.py")):
            files_scanned += 1
            relative = path.relative_to(repo_root).as_posix()
            for module, line in _engine_imports(path, config):
                seen_pairs.add((relative, module))
                if (relative, module) not in config.grandfathered:
                    violations.append(EngineImportViolation(relative, module, line))
    stale = tuple(sorted(config.grandfathered - seen_pairs))
    return EngineImportGateResult(
        violations=tuple(sorted(violations, key=lambda v: (v.path, v.line, v.module))),
        stale_grandfathered=stale,
        files_scanned=files_scanned,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; see the module docstring for exit codes."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    config_path = args.config or repo_root / DEFAULT_CONFIG_PATH
    try:
        result = check_engine_imports(repo_root, load_gate_config(config_path))
    except (ValueError, OSError, SyntaxError) as exc:
        logger.error("shared-analysis engine import gate could not run: %s", exc)
        return 2
    for violation in result.violations:
        logger.error(
            "%s:%d imports engine module %s directly; use SimulationOutput or "
            "DynamicsQuery (#15794 B4)",
            violation.path,
            violation.line,
            violation.module,
        )
    for path, module in result.stale_grandfathered:
        logger.error(
            "stale grandfathered pair %s -> %s: remove it from the baseline",
            path,
            module,
        )
    if result.ok:
        logger.info(
            "shared-analysis engine import gate: OK (%d files)", result.files_scanned
        )
        return 0
    return 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    sys.exit(main())
