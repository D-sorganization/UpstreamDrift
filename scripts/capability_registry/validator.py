"""Validate the input-only capability registry (issue #18333, epic #18332).

The registry is one YAML file per area at
``docs/tracking/capabilities/<area>.yaml``. Humans declare intent and surface
mappings only: there is no status field, because CI computes status from the
declared mappings and runtime introspection (#18334).

``schemas/capability-registry-v1.json`` is the schema; this module applies it
with ``jsonschema`` and then enforces the invariants the schema cannot express:
the file declares its own area, a row's area and id prefix match that file,
capability ids are unique across the whole registry, internal entries are
unique and never duplicate a mapped entry. Every violation is reported as a
:class:`Finding` with a stable code; nothing is fixed up or defaulted.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cache
import json
from pathlib import Path
from typing import Any

import jsonschema
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "schemas" / "capability-registry-v1.json"
REGISTRY_RELATIVE_DIR = Path("docs/tracking/capabilities")
AREA_FILE_SUFFIX = ".yaml"
YAML_SUFFIXES = frozenset({".yaml", ".yml"})


@dataclass(frozen=True)
class Finding:
    """One registry contract violation: stable code, location and message."""

    code: str
    source: str
    path: str
    message: str

    def __str__(self) -> str:
        return f"[{self.code}] {self.source}:{self.path}: {self.message}"


@cache
def load_schema() -> dict[str, Any]:
    """Return the parsed capability registry JSON Schema."""
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _schema_enum(schema: Mapping[str, Any], definition: str) -> tuple[str, ...]:
    values = schema["$defs"][definition]["enum"]
    return tuple(str(value) for value in values)


AREAS: tuple[str, ...] = _schema_enum(load_schema(), "area")
SURFACES: tuple[str, ...] = _schema_enum(load_schema(), "surface")


def _mapping_list(value: Any) -> list[Mapping[str, Any]]:
    """Return the mapping items of ``value`` when it is a list, else empty."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, Mapping)]


def _format_path(parts: Iterable[Any]) -> str:
    """Render a jsonschema error path as ``capabilities[0].surfaces.api``."""
    text = ""
    for part in parts:
        if isinstance(part, int):
            text += f"[{part}]"
        else:
            text += f".{part}" if text else str(part)
    return text or "$"


def _unexpected_properties(error: jsonschema.ValidationError) -> list[str]:
    """Return keys present on an object that its schema does not allow."""
    schema_obj: Any = error.schema
    instance: Any = error.instance
    properties = (
        schema_obj.get("properties", {}) if isinstance(schema_obj, Mapping) else {}
    )
    return [str(key) for key in instance if key not in properties]


def _required_findings(
    error: jsonschema.ValidationError, source: str, location: list[str]
) -> list[Finding]:
    """Map a missing-property error to a row, document or reason finding."""
    validator_value: Any = error.validator_value
    instance: Any = error.instance
    required = validator_value if isinstance(validator_value, list) else []
    missing = [str(key) for key in required if key not in instance]
    findings: list[Finding] = []
    for key in missing or ["<unknown>"]:
        path = _format_path([*error.absolute_path, key])
        if location[:1] == ["internal"] and key == "reason":
            code, message = "missing_reason", "internal entry must state a reason"
        elif location:
            code, message = "malformed_row", f"row is missing required key {key!r}"
        else:
            code, message = (
                "malformed_document",
                f"document is missing required key {key!r}",
            )
        findings.append(Finding(code, source, path, message))
    return findings


def _additional_property_findings(
    error: jsonschema.ValidationError, source: str, location: list[str]
) -> list[Finding]:
    """Map an unexpected-property error to status, surface or key findings."""
    findings: list[Finding] = []
    for key in _unexpected_properties(error):
        path = _format_path([*error.absolute_path, key])
        if key == "status":
            code = "status_field"
            message = "status is computed by CI, never declared; remove the status key"
        elif location[-1:] == ["surfaces"]:
            code = "unknown_surface"
            allowed = ", ".join(SURFACES)
            message = f"unknown surface {key!r}; allowed surfaces: {allowed}"
        else:
            code, message = "unknown_key", f"unknown key {key!r}"
        findings.append(Finding(code, source, path, message))
    return findings


def _value_findings(
    error: jsonschema.ValidationError, source: str, location: list[str]
) -> list[Finding]:
    """Map enum, pattern, type and uniqueness errors to stable codes."""
    path = _format_path(error.absolute_path)
    last = location[-1] if location else ""
    if error.validator == "enum":
        if last == "surface":
            return [
                Finding(
                    "unknown_surface",
                    source,
                    path,
                    f"unknown surface {error.instance!r}",
                )
            ]
        if last == "area":
            return [
                Finding(
                    "unknown_area", source, path, f"unknown area {error.instance!r}"
                )
            ]
        return [Finding("invalid_value", source, path, error.message)]
    if error.validator == "pattern":
        if last == "id":
            return [Finding("malformed_id", source, path, error.message)]
        if location[:1] == ["internal"] and last == "reason":
            return [
                Finding(
                    "missing_reason", source, path, "internal entry must state a reason"
                )
            ]
        if last == "outcome":
            return [
                Finding("malformed_row", source, path, "outcome must be non-empty text")
            ]
    if error.validator == "uniqueItems":
        return [Finding("duplicate_entry", source, path, "duplicate entry in list")]
    return [Finding("malformed_value", source, path, error.message)]


def _findings_from_schema_error(
    error: jsonschema.ValidationError, source: str
) -> list[Finding]:
    """Convert one jsonschema error into one or more stable findings."""
    location = [str(part) for part in error.absolute_path]
    if error.validator == "required":
        return _required_findings(error, source, location)
    if error.validator == "additionalProperties":
        return _additional_property_findings(error, source, location)
    return _value_findings(error, source, location)


def _identifier_findings(
    document: Mapping[str, Any], *, area: str, source: str
) -> list[Finding]:
    """Enforce the area contract the schema cannot: file area vs row area/id."""
    findings: list[Finding] = []
    for index, row in enumerate(_mapping_list(document.get("capabilities"))):
        row_area = row.get("area")
        if isinstance(row_area, str) and row_area != area:
            findings.append(
                Finding(
                    "area_mismatch",
                    source,
                    f"capabilities[{index}].area",
                    f"row area {row_area!r} does not match file area {area!r}",
                )
            )
        cap_id = row.get("id")
        if isinstance(cap_id, str) and not cap_id.startswith(f"CAP-{area}-"):
            findings.append(
                Finding(
                    "id_area_mismatch",
                    source,
                    f"capabilities[{index}].id",
                    f"id {cap_id!r} must start with 'CAP-{area}-'",
                )
            )
    return findings


def validate_document(
    document: Any,
    *,
    area: str,
    source: str = "<memory>",
    schema: Mapping[str, Any] | None = None,
) -> list[Finding]:
    """Return every contract violation in one area document (empty when valid)."""
    schema_doc = schema if schema is not None else load_schema()
    validator = jsonschema.Draft202012Validator(schema_doc)
    ordered = sorted(
        validator.iter_errors(document),
        key=lambda error: ([str(part) for part in error.absolute_path], error.message),
    )
    findings: list[Finding] = []
    for error in ordered:
        findings.extend(_findings_from_schema_error(error, source))
    if isinstance(document, Mapping):
        findings.extend(_identifier_findings(document, area=area, source=source))
    return findings


def _cross_document_findings(
    documents: Mapping[str, tuple[str, Any]],
) -> list[Finding]:
    """Enforce registry-wide uniqueness and the mapped/internal boundary."""
    findings: list[Finding] = []
    id_owner: dict[str, str] = {}
    internal_owner: dict[tuple[str, str], str] = {}
    mapped_owner: dict[tuple[str, str], str] = {}
    for area in sorted(documents):
        source, document = documents[area]
        if not isinstance(document, Mapping):
            continue
        for index, row in enumerate(_mapping_list(document.get("capabilities"))):
            cap_id = row.get("id")
            if isinstance(cap_id, str):
                if cap_id in id_owner:
                    findings.append(
                        Finding(
                            "duplicate_id",
                            source,
                            f"capabilities[{index}].id",
                            f"duplicate capability id {cap_id!r}; first declared in {id_owner[cap_id]}",
                        )
                    )
                else:
                    id_owner[cap_id] = source
            surfaces = row.get("surfaces")
            if isinstance(surfaces, Mapping):
                for surface, entries in surfaces.items():
                    if not isinstance(surface, str) or not isinstance(entries, list):
                        continue
                    owner = (
                        f"{cap_id} in {source}" if isinstance(cap_id, str) else source
                    )
                    for entry in entries:
                        if isinstance(entry, str):
                            mapped_owner.setdefault((surface, entry), owner)
        for index, item in enumerate(_mapping_list(document.get("internal"))):
            surface, entry = item.get("surface"), item.get("entry")
            if not isinstance(surface, str) or not isinstance(entry, str):
                continue
            key = (surface, entry)
            if key in internal_owner:
                findings.append(
                    Finding(
                        "duplicate_internal_entry",
                        source,
                        f"internal[{index}]",
                        f"internal entry {surface} {entry!r} is declared more than once; "
                        f"first declared in {internal_owner[key]}",
                    )
                )
            else:
                internal_owner[key] = source
    for (surface, entry), source in sorted(internal_owner.items()):
        mapped = mapped_owner.get((surface, entry))
        if mapped is not None:
            findings.append(
                Finding(
                    "entry_mapped_and_internal",
                    source,
                    "internal",
                    f"{surface} entry {entry!r} is marked internal but also mapped to {mapped}",
                )
            )
    return findings


def _relative(path: Path, repo_root: Path) -> str:
    """Return ``path`` relative to ``repo_root`` as a POSIX string."""
    return path.resolve().relative_to(repo_root.resolve()).as_posix()


def validate_registry(
    repo_root: Path, *, schema: Mapping[str, Any] | None = None
) -> list[Finding]:
    """Validate every area file under ``docs/tracking/capabilities``.

    Postcondition: an empty list means every area file exists, parses, matches
    the schema and satisfies the cross-file invariants.
    """
    schema_doc = schema if schema is not None else load_schema()
    areas = _schema_enum(schema_doc, "area")
    root = Path(repo_root)
    registry_dir = root / REGISTRY_RELATIVE_DIR
    if not registry_dir.is_dir():
        return [
            Finding(
                "missing_registry_dir",
                REGISTRY_RELATIVE_DIR.as_posix(),
                "$",
                "capability registry directory does not exist",
            )
        ]
    findings: list[Finding] = []
    expected_names = {f"{area}{AREA_FILE_SUFFIX}" for area in areas}
    for path in sorted(registry_dir.iterdir()):
        if (
            path.is_file()
            and path.suffix in YAML_SUFFIXES
            and path.name not in expected_names
        ):
            findings.append(
                Finding(
                    "unknown_area_file",
                    _relative(path, root),
                    "$",
                    f"unexpected registry file; expected one of {sorted(expected_names)}",
                )
            )
    documents: dict[str, tuple[str, Any]] = {}
    for area in areas:
        path = registry_dir / f"{area}{AREA_FILE_SUFFIX}"
        source = _relative(path, root)
        if not path.is_file():
            findings.append(
                Finding(
                    "missing_area_file",
                    source,
                    "$",
                    f"missing registry file for area {area!r}",
                )
            )
            continue
        try:
            document = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            findings.append(
                Finding("invalid_yaml", source, "$", f"YAML parse error: {exc}")
            )
            continue
        findings.extend(
            validate_document(document, area=area, source=source, schema=schema_doc)
        )
        documents[area] = (source, document)
    findings.extend(_cross_document_findings(documents))
    return findings
