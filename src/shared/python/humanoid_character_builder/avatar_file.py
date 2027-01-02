"""One golfer avatar parameter file for both physics and render (#18282, #18449).

A ``golfer-avatar-v1`` JSON file holds a generic golfer id, the body build
(:class:`SpecCharacterParameters`, which compiles the physics spec) and the
general appearance (colours, cap, hair, visual build), which becomes the
``appearance-v1`` sidecar the renderers already read. Face-shape fields and
image textures are not accepted: avatars are stylised, not likenesses.

Real golfers' files and everything built from them are private: keep them
outside the repository. Export refuses an output folder inside it.

    python3 -m src.shared.python.humanoid_character_builder.avatar_file \\
        FILE --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from src.shared.python.humanoid_character_builder.spec_export import compile_character
from src.shared.python.humanoid_character_builder.spec_params import (
    SpecCharacterParameters,
    serialize_spec,
)
from src.shared.python.model_appearance.appearance_selection import (
    AppearanceOverrides,
    resolve_appearance,
)
from src.shared.python.model_appearance.schema import appearance_path_for
from src.shared.python.motion_matching.execution.spec_revisions import (
    with_current_golfer_model,
)

SCHEMA_VERSION = "golfer-avatar-v1"
LOCK_VERSION = "golfer-avatar-lock-v1"
EXAMPLE_FILE = Path(__file__).with_name("presets") / "avatar_example.json"
REPO_ROOT = Path(__file__).resolve().parents[4]

# A single letter or a number: too short to spell anybody's name.
_GOLFER_ID = re.compile(r"golfer_(?:[a-z]|[0-9]{1,4})")
_TOP_KEYS = frozenset({"schema_version", "golfer_id", "build", "appearance"})
_OVERRIDE_KEYS = frozenset(f.name for f in fields(AppearanceOverrides))
_APPEARANCE_KEYS = _OVERRIDE_KEYS | {"body_build", "head"}
# General head dressing only; morph, detail and age_detail shape a face.
_HEAD_KEYS = frozenset(
    {
        "headwear",
        "headwear_material",
        "hair_style",
        "hair_part",
        "facial_hair",
        "eye_color",
        "cap_style",
        "cap_material",
        "cap_brim",
    }
)


@dataclass(frozen=True)
class AvatarParameters:
    """A validated avatar: ``appearance`` is a canonical ``appearance-v1``."""

    golfer_id: str
    build: SpecCharacterParameters
    appearance: dict[str, Any]


def _section(value: Any, allowed: frozenset[str], label: str) -> dict[str, Any]:
    """``value`` as a mapping holding only ``allowed`` keys."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"{label} does not accept {unknown}")
    return dict(value)


def _build(value: Any) -> SpecCharacterParameters:
    """The body build; stature and mass are never defaulted."""
    if not isinstance(value, Mapping) or not {"stature_m", "mass_kg"} <= set(value):
        raise ValueError("build must be an object giving stature_m and mass_kg")
    try:
        return SpecCharacterParameters.from_dict(value)
    except TypeError as error:
        raise ValueError(f"build: {error}") from error


def _appearance(value: Any, golfer_id: str) -> dict[str, Any]:
    given = _section(value, _APPEARANCE_KEYS, "appearance")
    document: dict[str, Any] = {
        "name": golfer_id,
        "head": _section(given.get("head", {}), _HEAD_KEYS, "appearance.head"),
    }
    if "body_build" in given:
        document["body_build"] = given["body_build"]
    chosen = {key: given[key] for key in _OVERRIDE_KEYS & set(given)}
    try:
        return resolve_appearance(AppearanceOverrides(**chosen), document)
    except TypeError as error:  # e.g. a list where a preset name belongs
        raise ValueError(f"appearance: {error}") from error


def parse_avatar(data: Any) -> AvatarParameters:
    """Validate a ``golfer-avatar-v1`` mapping; raises ``ValueError``."""
    top = _section(data, _TOP_KEYS, "avatar file")
    if top.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION!r}")
    golfer_id = top.get("golfer_id")
    if not isinstance(golfer_id, str) or not _GOLFER_ID.fullmatch(golfer_id):
        raise ValueError("golfer_id must be generic, like golfer_a or golfer_12")
    return AvatarParameters(
        golfer_id,
        _build(top.get("build")),
        _appearance(top.get("appearance", {}), golfer_id),
    )


def load_avatar(path: Path | str) -> AvatarParameters:
    """Read and validate an avatar file (``OSError`` or ``ValueError``)."""
    return parse_avatar(json.loads(Path(path).read_bytes()))


def _write(path: Path, text: str) -> str:
    """Write ``text`` with LF endings on every host and return its sha256."""
    data = text.encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _current_golfer_spec(build: SpecCharacterParameters) -> str:
    """Canonical text of ``build`` on the current golfer model (skinned, flex)."""
    compiled = compile_character(None, build.to_dict())
    subject = compiled.document["subject"]
    document, _receipt = with_current_golfer_model(compiled.document, subject)
    return serialize_spec(document)


def export_avatar(source: Path | str, out_dir: Path | str) -> Path:
    """Write the physics spec, appearance sidecar and lock; return the lock.

    Precondition: ``out_dir`` is outside the repository (``ValueError``).
    Postcondition: the same file gives byte-identical outputs, and the
    sidecar's ``spec_sha256`` names the spec written beside it.
    """
    source, out = Path(source), Path(out_dir).resolve()
    if out.is_relative_to(REPO_ROOT):
        raise ValueError(f"the output folder must be outside the repository: {out}")
    raw = source.read_bytes()
    avatar = parse_avatar(json.loads(raw))
    spec_text = _current_golfer_spec(avatar.build)
    spec_sha256 = hashlib.sha256(spec_text.encode("utf-8")).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    spec_path = out / f"{avatar.golfer_id}.json"
    sidecar = avatar.appearance | {"spec_sha256": spec_sha256}
    lock = {
        "schema_version": LOCK_VERSION,
        "golfer_id": avatar.golfer_id,
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "spec_sha256": _write(spec_path, spec_text),
        "appearance_sha256": _write(
            appearance_path_for(spec_path), json.dumps(sidecar, indent=2) + "\n"
        ),
    }
    lock_path = out / f"{avatar.golfer_id}.avatar.lock.json"
    _write(lock_path, json.dumps(lock, indent=2) + "\n")
    return lock_path


def main(argv: Sequence[str] | None = None) -> int:
    """Command line; exit 0 on success, 2 on refused or bad input."""
    parser = argparse.ArgumentParser(description="Build a golfer avatar from a file.")
    parser.add_argument("params", type=Path, help=f"{SCHEMA_VERSION} JSON file")
    parser.add_argument("--out", type=Path, required=True, help="outside the repo")
    args = parser.parse_args(argv)
    try:
        lock = export_avatar(args.params, args.out)
    except (OSError, ValueError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2
    sys.stdout.write(f"lock: {lock}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
