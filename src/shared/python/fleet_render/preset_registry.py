"""Validate fleet-render catalogs without importing or executing render scripts."""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, TypeAdapter

from .adapters import IDENTIFIER, InputSchemaError
from .showcase_regenerator import validate_manifest_structure

PROJECT_ROOT = Path(__file__).resolve().parents[4]
Name = Annotated[str, Field(pattern=rf"^{IDENTIFIER}$")]
Text = Annotated[str, Field(pattern=r"\S")]
_PATH = r"^(?:[\w-][\w.-]*/)*[\w-][\w.-]*"
Relative = Annotated[str, Field(pattern=_PATH + "$")]
Script = Annotated[str, Field(pattern=_PATH + r"\.py$")]
Digest = Annotated[str, Field(pattern="^[0-9a-f]{64}$")]
LegacyBaseline = frozenset[tuple[Name, Script]]
_BASELINE: TypeAdapter[LegacyBaseline] = TypeAdapter(LegacyBaseline)


class _Record(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, allow_inf_nan=False
    )


class Receipt(_Record):
    path: Relative
    sha256: Digest


class Run(_Record):
    run_id: Name
    overrides: dict[Name, Text | int | float | bool] = Field(min_length=1)


class Preset(_Record):
    preset_id: Name
    family: Name
    script_path: Script
    owner: Text
    status: Literal["canonical", "verified", "glitchy", "deprecated"]
    reason: Text | None = None
    quirks: list[Text]
    issue: PositiveInt | None
    successor: Name | None
    dependency_locks: dict[Name, Digest]
    asset_locks: dict[Relative, Digest]
    qc_profile: Name
    receipt_ref: Receipt | None
    runs: list[Run] = Field(default_factory=list, min_length=1)

    @property
    def runnable(self) -> bool:
        """Return True when the preset status permits execution."""
        return self.status in ("canonical", "verified")


class RegistryManifest(_Record):
    schema_version: Literal["fleet-render-presets/1"]
    presets: list[Preset]


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise InputSchemaError("Duplicate keys")
    return fields


def read_json(path: Path) -> Any:
    """Read UTF-8 JSON, rejecting duplicate keys at any depth."""
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    except (OSError, ValueError, RecursionError) as exc:
        raise InputSchemaError("Unreadable render input") from exc


def _regular(path: Path) -> None:
    if not path.is_file() or path.resolve() != path:
        raise InputSchemaError("Missing or redirected render file")


def _check_preset(p: Preset, baseline: LegacyBaseline) -> None:
    legacy = any(part.lower().startswith("work_") for part in p.script_path.split("/"))
    if legacy:
        if (p.preset_id, p.script_path) not in baseline or (
            p.status != "glitchy" or p.reason != "unverified"
        ):
            raise InputSchemaError("New or promoted legacy entrypoint")
    elif p.reason == "unverified" or any(p.preset_id == key for key, _ in baseline):
        raise InputSchemaError("Invalid legacy identity")
    if p.runnable and not (p.receipt_ref and p.dependency_locks and p.asset_locks):
        raise InputSchemaError("Runnable presets require locks and a package receipt")
    if len(p.runs) != len({run.run_id for run in p.runs}):
        raise InputSchemaError("Duplicate run ID")


class PresetRegistry:
    """Index a validated manifest, reserving at most one default per family."""

    def __init__(
        self, root: Path, manifest: RegistryManifest, baseline: LegacyBaseline
    ):
        self.root = root
        self._entries = {p.preset_id: p for p in manifest.presets}
        if len(self._entries) != len(manifest.presets):
            raise InputSchemaError("Duplicate preset ID")
        defaults: set[str] = set()
        for p in manifest.presets:
            _regular(root / p.script_path)
            _check_preset(p, baseline)
            if p.status == "canonical":
                if p.family in defaults:
                    raise InputSchemaError("Duplicate canonical default")
                defaults.add(p.family)
            if p.successor:
                target = self._entries.get(p.successor)
                if not target or not target.runnable or target is p:
                    raise InputSchemaError("Invalid successor")

    def resolve(self, preset_id: str) -> Preset:
        """Return a registered, runnable preset or raise a CLI schema error."""
        if not isinstance(preset_id, str):
            raise InputSchemaError("Expected a preset ID")
        preset = self._entries.get(preset_id)
        if preset is None:
            raise InputSchemaError("Unregistered preset")
        if not preset.runnable:
            action = f"use-successor {preset.successor}" if preset.successor else None
            raise InputSchemaError("Preset is disabled", next_action=action)
        return preset.model_copy(deep=True)

    def require_entrypoints(self, paths: Iterable[str]) -> None:
        """Require every supplied script path to be explicitly inventoried."""
        known = {p.script_path for p in self._entries.values()}
        if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
            raise InputSchemaError("Expected a collection of entrypoints")
        if any(not isinstance(path, str) or path not in known for path in paths):
            raise InputSchemaError("Unregistered entrypoint")


def load_registry(
    root: Path = PROJECT_ROOT, *, legacy_baseline: LegacyBaseline = frozenset()
) -> PresetRegistry:
    """Read a project catalog. Only trusted prior (ID, path) pairs may remain."""
    if not isinstance(root, Path):
        raise TypeError("Expected a project root Path")
    try:
        root = root.resolve()
        catalog = root / "src/config/render/presets/registry.json"
        _regular(catalog)
        data = read_json(catalog)
        validate_manifest_structure(data)
        baseline = _BASELINE.validate_python(legacy_baseline, strict=True)
        return PresetRegistry(root, RegistryManifest.model_validate(data), baseline)
    except (OSError, ValueError, RuntimeError) as exc:
        raise InputSchemaError("Invalid render preset catalog") from exc
