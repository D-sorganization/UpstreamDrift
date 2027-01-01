#!/usr/bin/env python3
"""Fail CI when a cross-engine contract gains another definer (#15794).

The drift-prevention epic requires ONE immutable ``SimulationOutput`` record,
ONE optional ``DynamicsQuery`` seam and ONE A1 reference fixture. Parallel
lanes produced several of each. This gate walks the scan roots and lists
every file that defines a governed class name (at any nesting depth, found
with ``ast``) or whose filename ends with a governed module suffix.

It is a ratchet. Today's definers are grandfathered by exact path, each with
a reason, in ``scripts/config/contract_singularity_baseline.json``. A new
definer fails, and a baseline entry that no longer defines the name fails as
stale, so consolidation can only shrink the list.

Exit codes: 0 clean, 1 new or stale definers, 2 bad invocation.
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
DEFAULT_CONFIG_PATH = Path("scripts/config/contract_singularity_baseline.json")
_HINT = "(consolidate onto an existing definer instead)"


def _entries(value: Any, name: str) -> frozenset[str]:
    """Validate ``[{path, reason}, ...]`` and return the set of paths."""
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list of {{path, reason}} entries")
    paths: list[str] = []
    for i, entry in enumerate(value):
        if not isinstance(entry, Mapping):
            raise ValueError(f"{name}[{i}] must be an object")
        path, reason = entry.get("path"), entry.get("reason")
        if not isinstance(path, str) or not path.endswith(".py"):
            raise ValueError(f"{name}[{i}].path must be a .py path")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"{name}[{i}] needs a non-empty reason")
        paths.append(path)
    if len(set(paths)) != len(paths):
        raise ValueError(f"{name} lists a duplicate path")
    return frozenset(paths)


@dataclass(frozen=True)
class ContractGateConfig:
    """Validated gate configuration (scan roots plus grandfathered definers)."""

    scan_roots: tuple[str, ...]
    governed_classes: Mapping[str, frozenset[str]]
    governed_module_suffixes: Mapping[str, frozenset[str]]

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> ContractGateConfig:
        """Build from the JSON mapping; raise ``ValueError`` on any bad field."""
        if raw.get("schema_version") != 1:
            raise ValueError("schema_version must be 1")
        roots = raw.get("scan_roots")
        if (
            not isinstance(roots, list)
            or not roots
            or not all(isinstance(r, str) and r for r in roots)
            or any(
                PurePosixPath(r).is_absolute() or ".." in PurePosixPath(r).parts
                for r in roots
            )
        ):
            raise ValueError("scan_roots must be non-empty relative paths")
        for key in ("governed_classes", "governed_module_suffixes"):
            if not isinstance(raw.get(key), Mapping):
                raise ValueError(f"{key} must be an object")
        classes = {
            str(name): _entries(value, f"governed_classes.{name}")
            for name, value in raw["governed_classes"].items()
        }
        suffixes: dict[str, frozenset[str]] = {}
        for suffix, value in raw["governed_module_suffixes"].items():
            if not (str(suffix).startswith("_") and str(suffix).endswith(".py")):
                raise ValueError(f"module suffix {suffix!r} must look like _name.py")
            suffixes[str(suffix)] = _entries(
                value, f"governed_module_suffixes.{suffix}"
            )
        return cls(tuple(roots), classes, suffixes)


def load_gate_config(path: Path) -> ContractGateConfig:
    """Read and validate the baseline JSON at ``path``."""
    return ContractGateConfig.from_mapping(json.loads(path.read_text(encoding="utf-8")))


def _python_files(root: Path, config: ContractGateConfig) -> list[Path]:
    files: set[Path] = set()
    for scan_root in config.scan_roots:
        base = root / scan_root
        if base.is_dir():
            files.update(p for p in base.rglob("*.py") if p.is_file())
    return sorted(files)


def check_contract_singularity(root: Path, config: ContractGateConfig) -> list[str]:
    """Return problems (new definers, stale entries, unparseable candidates).

    Only files whose text mentions a governed class name are parsed: Python
    identifiers are literal in source, so a file without the token cannot
    define a ``class`` of that name. This keeps the live-repository scan fast.

    Postcondition: an empty list means the tree matches the baseline exactly.
    """
    found: dict[str, set[str]] = {name: set() for name in config.governed_classes}
    modules: dict[str, set[str]] = {s: set() for s in config.governed_module_suffixes}
    governed_names = tuple(config.governed_classes)
    problems: list[str] = []
    for path in _python_files(root, config):
        rel = path.relative_to(root).as_posix()
        for suffix, hits in modules.items():
            if path.name.endswith(suffix):
                hits.add(rel)
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError, ValueError):
            problems.append(f"cannot parse {rel}")
            continue
        if not any(name in source for name in governed_names):
            continue
        try:
            tree = ast.parse(source, filename=rel)
        except (SyntaxError, ValueError):
            problems.append(f"cannot parse {rel}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name in found:
                found[node.name].add(rel)
    for name, allowed in config.governed_classes.items():
        problems += [
            f"new definer of class {name}: {p} {_HINT}"
            for p in sorted(found[name] - allowed)
        ]
        problems += [
            f"stale baseline entry for class {name}: {p} no longer defines it; "
            "remove the entry"
            for p in sorted(allowed - found[name])
        ]
    for suffix, allowed in config.governed_module_suffixes.items():
        problems += [
            f"new module matching *{suffix}: {p} {_HINT}"
            for p in sorted(modules[suffix] - allowed)
        ]
        problems += [
            f"stale baseline entry for *{suffix}: {p} no longer exists; "
            "remove the entry"
            for p in sorted(allowed - modules[suffix])
        ]
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; see the module docstring for exit codes."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args(argv)
    config_path = args.config or args.root / DEFAULT_CONFIG_PATH
    try:
        config = load_gate_config(config_path)
    except (OSError, ValueError) as exc:
        logger.error("contract-singularity gate: bad config %s: %s", config_path, exc)
        return 2
    problems = check_contract_singularity(args.root, config)
    for problem in problems:
        logger.error("contract-singularity gate: %s", problem)
    return 1 if problems else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.exit(main())
