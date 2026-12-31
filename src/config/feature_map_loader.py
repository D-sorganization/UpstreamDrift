"""Feature map loader: entry point -> production path -> outcome (#17438).

``feature_map.json`` names, for each mapped entry point, the functions a
production call must pass through and what a user can observe afterwards. A
bug-fix proof cites the entry it exercised, so a green helper test cannot stand
in for the shipped path.

Design by Contract:
    Preconditions: symbols are ``module:qualname``; every feature has a path and
    an outcome; a probe is ``advisory`` or absent.
    Postconditions: feature ids are unique; the map is immutable.
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CONFIG_DIR = Path(__file__).parent
REPO_ROOT = CONFIG_DIR.parents[1]
MAP_PATH = CONFIG_DIR / "feature_map.json"

SCHEMA_VERSION = "feature-map/1"
KINDS = frozenset({"cli", "gui", "api", "simulation_runner"})
#: ``blocking`` joins once #17438 has shadow-run evidence to promote a probe.
PROBE_MODES = frozenset({None, "advisory"})
_SYMBOL = re.compile(r"[A-Za-z_][\w.]*:[A-Za-z_][\w.]*")


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _texts(raw: Mapping[str, Any], key: str, where: str) -> tuple[str, ...]:
    values = raw.get(key)
    valid = isinstance(values, list) and values and all(map(_is_text, values))
    _check(bool(valid), f"{where}: {key} must be a non-empty list of text")
    return tuple(values or ())


@dataclass(frozen=True)
class Feature:
    """One entry point, the path it must take and what it must produce."""

    feature_id: str
    kind: str
    surface: str
    entry: str
    path: tuple[str, ...]
    outcomes: tuple[str, ...]
    probe: str | None

    @classmethod
    def from_raw(cls, raw: Mapping[str, Any]) -> Feature:
        """Parse one entry; raise ``ValueError`` naming the bad field."""
        where = str(raw.get("id"))
        for key in ("id", "surface", "entry"):
            _check(_is_text(raw.get(key)), f"{where}: {key} must be text")
        _check(raw.get("kind") in KINDS, f"{where}: kind must be in {sorted(KINDS)}")
        _check(
            raw.get("probe") in PROBE_MODES,
            f"{where}: probe mode must be null or 'advisory'",
        )
        feature = cls(
            feature_id=raw["id"],
            kind=raw["kind"],
            surface=raw["surface"],
            entry=raw["entry"],
            path=_texts(raw, "path", where),
            outcomes=_texts(raw, "outcomes", where),
            probe=raw.get("probe"),
        )
        for symbol in feature.symbols():
            _check(
                _SYMBOL.fullmatch(symbol) is not None,
                f"{where}: {symbol!r} is not module:qualname",
            )
        return feature

    def symbols(self) -> tuple[str, ...]:
        """The entry point followed by its production path."""
        return (self.entry, *self.path)


def _symbol_exists(symbol: str) -> bool:
    """Whether ``module:qualname`` is defined in this repository's source."""
    module, _, qualname = symbol.partition(":")
    source = REPO_ROOT.joinpath(*module.split(".")).with_suffix(".py")
    if not source.is_file():
        return False
    body: list[ast.stmt] = ast.parse(source.read_text(encoding="utf-8")).body
    for name in qualname.split("."):
        found = [
            node
            for node in body
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
            and node.name == name
        ]
        if not found:
            return False
        body = found[-1].body
    return True


@dataclass(frozen=True)
class FeatureMap:
    """Every mapped feature, in file order."""

    features: tuple[Feature, ...]
    external_scripts: dict[str, str]

    @classmethod
    def load(cls, path: Path = MAP_PATH) -> FeatureMap:
        """Parse the map stored at ``path``; raise ``ValueError`` on a bad entry."""
        return cls.from_raw(json.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def from_raw(cls, raw: Mapping[str, Any]) -> FeatureMap:
        """Build a map from a decoded document, validating every entry."""
        _check(raw.get("schema_version") == SCHEMA_VERSION, "unknown schema_version")
        features = tuple(Feature.from_raw(entry) for entry in raw["features"])
        ids = {feature.feature_id for feature in features}
        _check(len(ids) == len(features), "feature ids must be unique")
        return cls(features, dict(raw["external_scripts"]))

    def feature(self, feature_id: str) -> Feature:
        """The feature called ``feature_id``; ``KeyError`` when unmapped."""
        for feature in self.features:
            if feature.feature_id == feature_id:
                return feature
        raise KeyError(feature_id)

    def unresolved_symbols(self) -> list[str]:
        """``"<id>: <symbol>"`` for each mapped symbol missing from source."""
        return [
            f"{feature.feature_id}: {symbol}"
            for feature in self.features
            for symbol in feature.symbols()
            if not _symbol_exists(symbol)
        ]
