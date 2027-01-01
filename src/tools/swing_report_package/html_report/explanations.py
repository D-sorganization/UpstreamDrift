"""Plain-language texts of the swing report, kept in ``explanations.json`` (#18234)."""

from __future__ import annotations

from importlib.resources import files
import json
from typing import Any

_SCHEMA_VERSION = 1
_SECTION_KEYS = ("title", "intro")
_ITEM_KEYS = ("title", "shows", "read", "caution")


class ExplanationsError(ValueError):
    """The explanations data does not match the expected shape."""


def _require_texts(where: str, record: Any, keys: tuple[str, ...]) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise ExplanationsError(f"{where}: expected an object")
    for key in keys:
        value = record.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ExplanationsError(f"{where}.{key}: expected a non-empty string")
    return record


def validate_explanations(loaded: Any) -> dict[str, Any]:
    """Return ``loaded`` unchanged if it matches the explanations shape.

    Raises :class:`ExplanationsError` naming the first problem found, so
    malformed data fails at this boundary instead of as a bare
    ``KeyError``/``AttributeError`` in a consumer.
    """
    if not isinstance(loaded, dict):
        raise ExplanationsError("expected an object at the top level")
    version = loaded.get("schema_version")
    if type(version) is not int or version != _SCHEMA_VERSION:
        raise ExplanationsError(f"schema_version: expected {_SCHEMA_VERSION}")
    sections = loaded.get("sections")
    if not isinstance(sections, dict) or not sections:
        raise ExplanationsError("sections: expected a non-empty object")
    items = loaded.get("items")
    if not isinstance(items, dict) or not items:
        raise ExplanationsError("items: expected a non-empty object")
    for name, section in sections.items():
        _require_texts(f"sections.{name}", section, _SECTION_KEYS)
    for name, item in items.items():
        record = _require_texts(f"items.{name}", item, _ITEM_KEYS)
        if record.get("section") not in sections:
            raise ExplanationsError(f"items.{name}.section: unknown section")
    return loaded


def load_explanations() -> dict[str, Any]:
    """``sections`` with a title and intro, and ``items`` with title and texts.

    An item is a showcase video or an entry of the package catalogue. ``shows`` says
    what it is, ``read`` how to read it and ``caution`` what to keep in mind.
    """
    text = files(__package__).joinpath("explanations.json").read_text("utf-8")
    return validate_explanations(json.loads(text))
