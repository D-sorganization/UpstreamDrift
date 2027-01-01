"""Shared, versioned render-request schema (#18327 first slice, #18328 core).

One JSON document accepted by the command line and (per #18328) reused as-is
by the REST API, the MCP tools, the later PyQt GUI and the React/Tauri
client: ``from_dict``/``to_dict`` are the shared core, with no feature logic
in any client. This module owns only the request shape; it builds no
widgets and no feature registry.

Narrow interfaces left for the lanes that follow:

- ``preset`` is a *name* referring to ``scripts/showcase_render/presets.json``
  (PR #18301: ``legacy``, ``studio``, ``dressed``, ``mannequin``). This module
  never duplicates those definitions; :func:`load_preset_names` reads the
  names from that file, and callers may pass any catalog to validation.
- ``feature_ids`` are opaque registry ids owned by #18326. They are checked
  for shape and uniqueness here, and against a caller-supplied
  ``known_feature_ids`` set when the registry exists.

Contract: every malformed document raises :class:`RenderRequestError`
(a ``ValueError``). Booleans are never accepted where a number belongs,
non-finite numbers are rejected, unknown keys are rejected so a newer
file cannot be silently misread by this version, and duplicate JSON keys
in a file are rejected instead of silently resolving to the last value.

Schema defaults (part of version 1): an omitted ``camera_view`` is
``"side"``, an omitted ``playback_speed`` is ``1.0`` and an omitted
``resolution`` is ``[1280, 720]``; ``to_dict()`` always writes them
explicitly. The other optional fields default to ``None``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
PROFILES = ("full", "fast")
DEFAULT_CAMERA_VIEW = "side"
DEFAULT_PLAYBACK_SPEED = 1.0
DEFAULT_RESOLUTION = (1280, 720)
MAX_RESOLUTION_DIMENSION = 16384

_ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9_.-]*")
_FIELDS = frozenset(
    {
        "schema_version",
        "source",
        "feature_ids",
        "preset",
        "profile",
        "camera_view",
        "playback_speed",
        "resolution",
        "lighting",
        "environment",
        "avatar",
        "attire",
    }
)
_REQUIRED = ("schema_version", "source", "feature_ids", "profile")


class RenderRequestError(ValueError):
    """A render-request document violates schema version 1."""


def _fail(field: str, message: str) -> RenderRequestError:
    return RenderRequestError(f"{field}: {message}")


def _id_list(value: Any, field: str) -> tuple[str, ...]:
    if type(value) not in (list, tuple) or not value:
        raise _fail(field, "must be a non-empty list of ids")
    for item in value:
        if type(item) is not str or not _ID_PATTERN.fullmatch(item):
            raise _fail(field, f"id {item!r} is not a valid identifier")
    if len(set(value)) != len(value):
        raise _fail(field, "duplicate id")
    return tuple(value)


def _text(value: Any, field: str) -> str:
    if type(value) is not str or not value:
        raise _fail(field, "must be a non-empty string")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise _fail(field, "must be encodable as UTF-8") from error
    return value


def _optional_text(doc: dict[str, Any], field: str) -> str | None:
    value = doc.get(field)
    if value is None:
        return None
    return _text(value, field)


def _resolution(value: Any) -> tuple[int, int]:
    if type(value) not in (list, tuple) or len(value) != 2:
        raise _fail("resolution", "must be [width, height]")
    width, height = value
    for dimension in (width, height):
        if type(dimension) is not int or not 1 <= dimension <= MAX_RESOLUTION_DIMENSION:
            raise _fail(
                "resolution",
                f"each dimension must be an integer in 1..{MAX_RESOLUTION_DIMENSION}",
            )
    return (width, height)


def _speed(value: Any) -> float:
    if type(value) is bool or type(value) not in (int, float):
        raise _fail("playback_speed", "must be a number")
    try:
        speed = float(value)
    except OverflowError as error:
        raise _fail("playback_speed", "must be finite and positive") from error
    if not math.isfinite(speed) or speed <= 0:
        raise _fail("playback_speed", "must be finite and positive")
    return speed


def _checked_fields(
    doc: Any,
    known_presets: Collection[str] | None = None,
    known_feature_ids: Collection[str] | None = None,
    *,
    skip_catalogs: bool = False,
) -> dict[str, Any]:
    """Validate a document and return ``RenderRequest`` constructor fields."""
    if type(doc) is not dict:
        raise _fail("$", "document must be a JSON object")
    if not all(type(key) is str for key in doc):
        raise _fail("$", "document keys must be strings")
    unknown = set(doc) - _FIELDS
    if unknown:
        raise _fail("unknown", f"unknown field(s) {sorted(unknown)}")
    for field in _REQUIRED:
        if field not in doc:
            raise _fail(field, "is required")
    version = doc["schema_version"]
    if type(version) is not int or version != SCHEMA_VERSION:
        raise _fail("schema_version", f"unsupported version {version!r}")
    profile = doc["profile"]
    if type(profile) is not str or profile not in PROFILES:
        raise _fail("profile", f"must be one of {', '.join(PROFILES)}")
    preset = _optional_text(doc, "preset")
    if preset is not None:
        if not _ID_PATTERN.fullmatch(preset):
            raise _fail("preset", f"name {preset!r} is not a valid identifier")
        if (
            not skip_catalogs
            and known_presets is not None
            and preset not in known_presets
        ):
            raise _fail("preset", f"unknown preset {preset!r}")
    feature_ids = _id_list(doc["feature_ids"], "feature_ids")
    if (
        not skip_catalogs
        and known_feature_ids is not None
        and not set(feature_ids) <= set(known_feature_ids)
    ):
        raise _fail(
            "feature_ids",
            f"unknown feature id(s) {sorted(set(feature_ids) - set(known_feature_ids))}",
        )
    return {
        "source": _text(doc["source"], "source"),
        "feature_ids": feature_ids,
        "profile": profile,
        "preset": preset,
        "camera_view": _text(
            doc.get("camera_view", DEFAULT_CAMERA_VIEW), "camera_view"
        ),
        "playback_speed": _speed(doc.get("playback_speed", DEFAULT_PLAYBACK_SPEED)),
        "resolution": _resolution(doc.get("resolution", list(DEFAULT_RESOLUTION))),
        "lighting": _optional_text(doc, "lighting"),
        "environment": _optional_text(doc, "environment"),
        "avatar": _optional_text(doc, "avatar"),
        "attire": _optional_text(doc, "attire"),
    }


@dataclass(frozen=True, slots=True)
class RenderRequest:
    """One validated render request (schema version 1)."""

    source: str
    feature_ids: tuple[str, ...]
    profile: str
    schema_version: int = SCHEMA_VERSION
    preset: str | None = None
    camera_view: str = DEFAULT_CAMERA_VIEW
    playback_speed: float = DEFAULT_PLAYBACK_SPEED
    resolution: tuple[int, int] = DEFAULT_RESOLUTION
    lighting: str | None = None
    environment: str | None = None
    avatar: str | None = None
    attire: str | None = None

    def __post_init__(self) -> None:
        # Direct construction obeys the same contract as from_dict(), without
        # catalog membership (the preset/feature catalogs are caller-owned)
        # and without constructing a second instance. Build the document
        # from the raw field values (not to_dict(), which listifies
        # feature_ids/resolution) so a bare string or scalar is rejected
        # as RenderRequestError, not silently char-split or leaked as
        # a TypeError from list().
        doc = {
            "schema_version": self.schema_version,
            "source": self.source,
            "feature_ids": self.feature_ids,
            "preset": self.preset,
            "profile": self.profile,
            "camera_view": self.camera_view,
            "playback_speed": self.playback_speed,
            "resolution": self.resolution,
            "lighting": self.lighting,
            "environment": self.environment,
            "avatar": self.avatar,
            "attire": self.attire,
        }
        checked = _checked_fields(doc, skip_catalogs=True)
        object.__setattr__(self, "feature_ids", checked["feature_ids"])
        object.__setattr__(self, "resolution", checked["resolution"])
        object.__setattr__(self, "playback_speed", checked["playback_speed"])

    @classmethod
    def from_dict(
        cls,
        doc: dict[str, Any],
        *,
        known_presets: Collection[str] | None = None,
        known_feature_ids: Collection[str] | None = None,
    ) -> RenderRequest:
        """Validate ``doc``; optional catalogs narrow preset/feature ids."""
        return cls(**_checked_fields(doc, known_presets, known_feature_ids))

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON document; optional fields stay explicit."""
        return {
            "schema_version": self.schema_version,
            "source": self.source,
            "feature_ids": list(self.feature_ids),
            "preset": self.preset,
            "profile": self.profile,
            "camera_view": self.camera_view,
            "playback_speed": self.playback_speed,
            "resolution": list(self.resolution),
            "lighting": self.lighting,
            "environment": self.environment,
            "avatar": self.avatar,
            "attire": self.attire,
        }


def save(request: RenderRequest, path: Path) -> None:
    """Write ``request`` as JSON, refusing non-finite numbers."""
    if not isinstance(request, RenderRequest):
        raise TypeError(f"expected RenderRequest, got {type(request).__name__}")
    try:
        text = json.dumps(request.to_dict(), indent=2, allow_nan=False) + "\n"
    except ValueError as error:
        raise _fail(
            "playback_speed", f"not serializable as finite JSON: {error}"
        ) from error
    try:
        Path(path).write_text(text, encoding="utf-8")
    except (OSError, UnicodeEncodeError) as error:
        raise _fail("$", f"cannot write render request {path}: {error}") from error


def _strict_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    doc: dict[str, Any] = {}
    for key, value in pairs:
        if key in doc:
            raise ValueError(f"duplicate key {key!r}")
        doc[key] = value
    return doc


def _loads_strict(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_strict_pairs)


def load(
    path: Path,
    *,
    known_presets: Collection[str] | None = None,
    known_feature_ids: Collection[str] | None = None,
) -> RenderRequest:
    """Read and validate a render-request file."""
    try:
        doc = _loads_strict(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as error:
        raise _fail("$", f"cannot read render request {path}: {error}") from error
    return RenderRequest.from_dict(
        doc, known_presets=known_presets, known_feature_ids=known_feature_ids
    )


def load_preset_names(path: Path) -> frozenset[str]:
    """Read preset names from a PR #18301 ``presets.json`` file."""
    try:
        doc = _loads_strict(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as error:
        raise _fail("preset", f"cannot read preset catalog {path}: {error}") from error
    presets = doc.get("presets") if type(doc) is dict else None
    if type(presets) is not dict or not presets:
        raise _fail("preset", "catalog needs a non-empty 'presets' object")
    if not all(type(name) is str and name for name in presets):
        raise _fail("preset", "preset names must be non-empty strings")
    return frozenset(presets)


def _catalog_arg(value: str | None, flag: str) -> frozenset[str] | None:
    if value is None:
        return None
    names = [name.strip() for name in value.split(",")]
    if not names or any(not name for name in names):
        raise _fail(flag, "catalog must name at least one entry")
    return frozenset(names)


def _write(stream: Any, text: str) -> None:
    """Write ``text`` to a text stream, escaping what it cannot encode.

    A valid request may carry non-ASCII text (for example a CJK source
    file name) that a cp1252 console stream cannot encode; that must
    not turn a successful validation into a traceback.
    """
    try:
        stream.write(text)
    except UnicodeEncodeError:
        encoding = getattr(stream, "encoding", None) or "utf-8"
        stream.write(text.encode(encoding, errors="backslashreplace").decode(encoding))


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point: ``validate <file> [--preset-catalog NAMES]``."""
    parser = argparse.ArgumentParser(prog="render_request")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate", help="check a render-request file")
    validate.add_argument("file")
    validate.add_argument(
        "--preset-catalog",
        help="comma-separated preset names the preset field may use",
    )
    validate.add_argument(
        "--feature-catalog",
        help="comma-separated feature ids the feature_ids field may use",
    )
    validate.add_argument(
        "--preset-catalog-file",
        help="path to a presets.json catalog the preset field may use",
    )
    args = parser.parse_args(argv)
    try:
        known_presets = _catalog_arg(
            getattr(args, "preset_catalog", None), "--preset-catalog"
        )
        catalog_file = getattr(args, "preset_catalog_file", None)
        if catalog_file is not None:
            if known_presets is not None:
                raise _fail(
                    "--preset-catalog",
                    "use either --preset-catalog or --preset-catalog-file",
                )
            known_presets = load_preset_names(Path(catalog_file))
        known_feature_ids = _catalog_arg(
            getattr(args, "feature_catalog", None), "--feature-catalog"
        )
        request = load(
            Path(args.file),
            known_presets=known_presets,
            known_feature_ids=known_feature_ids,
        )
    except RenderRequestError as error:
        _write(sys.stderr, f"invalid render request: {error}\n")
        return 2
    _write(
        sys.stdout,
        f"ok source={request.source} preset={request.preset} "
        f"profile={request.profile} features={','.join(request.feature_ids)}\n",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
