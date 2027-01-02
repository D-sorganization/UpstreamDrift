"""Build a dedicated showcase directory using a synchronous, trusted renderer."""

import hashlib
import json
import os
import re
import shutil
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from typing import Protocol

SCHEMA_VERSION = "1.0"
CANONICAL_PRESET_COUNT = 9
MAX_MANIFEST_DEPTH = 16
SHAFT_FLEX_RUNS = ("L", "A", "R", "S", "rigid_twin")
SHOWCASE_VIEWS = ("FO", "DTL")


class ShowcaseRegeneratorError(ValueError):
    """Invalid showcase contract."""


class PresetSetError(ShowcaseRegeneratorError):
    """Incomplete or ambiguous preset selection."""


class ManifestHashMismatchError(ShowcaseRegeneratorError):
    """Package content changed."""


class OutputPathTraversalError(ShowcaseRegeneratorError):
    """Path escapes its designated directory."""


class CyclicManifestError(ShowcaseRegeneratorError):
    """Manifest exceeds structural limits."""


@dataclass(frozen=True, slots=True)
class PresetEntry:
    preset_id: str
    preset_relpath: str
    runs: tuple[str, ...]
    views: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RenderedAsset:
    preset_id: str
    run_id: str
    view: str
    rel_path: str
    sha256: str
    byte_size: int


@dataclass(frozen=True, slots=True)
class ShowcaseManifest:
    schema_version: str
    commit_sha: str
    preset_ids: tuple[str, ...]
    assets: tuple[RenderedAsset, ...]
    manifest_sha256: str


class FleetRenderRunner(Protocol):
    def __call__(
        self, preset: PresetEntry, run_id: str, view: str, staging_dir: Path
    ) -> Path: ...


def _text(value: object) -> str:
    if type(value) is not str or not value:
        raise ShowcaseRegeneratorError("Expected a nonempty string")
    return value


def _commit(value: str) -> str:
    if not re.fullmatch("[0-9a-f]{40}", _text(value)):
        raise ShowcaseRegeneratorError("Invalid commit SHA")
    return value


def _relative(name: str) -> Path:
    path = PureWindowsPath(_text(name))
    if (
        not path.parts
        or path.anchor
        or ".." in path.parts
        or re.search(r"[:\x00]", name)
    ):
        raise OutputPathTraversalError(name)
    return Path(*path.parts)


def _inside(base: Path, path: Path) -> Path:
    if not isinstance(path, Path):
        raise ShowcaseRegeneratorError("Expected a Path")
    if ".." in path.parts or "\x00" in str(path):
        raise OutputPathTraversalError(path)
    target = path.resolve()
    if target == base or not target.is_relative_to(base) or target != path.absolute():
        raise OutputPathTraversalError(path)
    return target


def _unique(values: Iterable[str]) -> tuple[str, ...]:
    if isinstance(values, str) or not isinstance(values, Iterable):
        raise PresetSetError("Expected a collection")
    items = tuple(_text(v) for v in values)
    if not items or len(items) != len(set(items)):
        raise PresetSetError("Expected distinct, nonempty entries")
    return items


def _declared_ids(
    canonical_ids: Iterable[str], comparison_ids: Iterable[str]
) -> tuple[frozenset[str], frozenset[str]]:
    """Return the mandatory ids and every declared id, with no overlap."""
    nine = _unique(canonical_ids)
    if len(nine) != CANONICAL_PRESET_COUNT:
        raise PresetSetError("Expected nine canonical ids")
    if isinstance(comparison_ids, str):
        raise PresetSetError("Expected a collection")
    declared = _unique((*nine, *comparison_ids))
    return frozenset(nine), frozenset(declared)


def validate_preset_set(
    presets: Iterable[PresetEntry],
    *,
    canonical_ids: Iterable[str],
    comparison_ids: Iterable[str] = (),
) -> tuple[PresetEntry, ...]:
    """Require each canonical and declared comparison preset exactly once."""
    _, expected = _declared_ids(canonical_ids, comparison_ids)
    entries = tuple(presets)
    if set(_unique(p.preset_id for p in entries)) != expected:
        raise PresetSetError("Expected the nine canonical presets and comparisons")
    for p in entries:
        _relative(p.preset_relpath)
        _unique(p.runs)
        _unique(p.views)
    return tuple(sorted(entries, key=lambda p: p.preset_id))


def validate_manifest_structure(
    payload: Mapping[str, object], *, max_depth: int = MAX_MANIFEST_DEPTH
) -> None:
    """Bound container nesting without rejecting shared acyclic branches."""
    if type(max_depth) is not int or max_depth < 1 or not isinstance(payload, Mapping):
        raise ShowcaseRegeneratorError("Expected a mapping and positive depth")
    stack: list[tuple[object, frozenset[int]]] = [(payload, frozenset())]
    while stack:
        node, ancestors = stack.pop()
        if isinstance(node, (Mapping, list, tuple)):
            if id(node) in ancestors or len(ancestors) > max_depth:
                raise CyclicManifestError("Cycle or excessive nesting")
            children = node.values() if isinstance(node, Mapping) else node
            active = ancestors | {id(node)}
            stack.extend((child, active) for child in children)


def _encode(body: object) -> bytes:
    return json.dumps(
        body, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_showcase_manifest(
    manifest_path: Path,
    *,
    canonical_ids: Iterable[str],
    comparison_ids: Iterable[str] = (),
    output_dir: Path,
    root_dir: Path,
) -> ShowcaseManifest:
    """Verify package content against the caller's declared preset ids.

    Postcondition: the manifest covers exactly the nine canonical ids plus the
    declared comparison ids. Its own list is never taken as the declaration.
    """
    _, expected = _declared_ids(canonical_ids, comparison_ids)
    manifest = _load_manifest(manifest_path, output_dir=output_dir, root_dir=root_dir)
    if set(manifest.preset_ids) != expected:
        raise PresetSetError("Manifest does not match the declared presets")
    return manifest


def _load_manifest(
    manifest_path: Path, *, output_dir: Path, root_dir: Path
) -> ShowcaseManifest:
    """Recompute the canonical body hash and check every file under the package."""
    out = _inside(root_dir.resolve(), output_dir)
    try:
        body = json.loads(_inside(out, manifest_path).read_bytes())
        validate_manifest_structure(body)
        if body["schema_version"] != SCHEMA_VERSION:
            raise ShowcaseRegeneratorError("Unsupported schema")
        digest = body.pop("manifest_sha256")
        if hashlib.sha256(_encode(body)).hexdigest() != digest:
            raise ManifestHashMismatchError("Manifest digest mismatch")
        ids = _unique(body["preset_ids"])
        assets = tuple(RenderedAsset(**row) for row in body["assets"])
        if set(ids) != {_text(a.preset_id) for a in assets}:
            raise PresetSetError("Asset coverage mismatch")
        _unique(a.rel_path for a in assets)
        for asset in assets:
            _text(asset.run_id)
            _text(asset.view)
            if type(asset.byte_size) is not int:
                raise ShowcaseRegeneratorError("Invalid byte size")
            path = _inside(out, out / _relative(asset.rel_path))
            if (
                not path.is_file()
                or path.stat().st_size != asset.byte_size
                or _digest(path) != asset.sha256
            ):
                raise ManifestHashMismatchError(asset.rel_path)
        return ShowcaseManifest(
            SCHEMA_VERSION, _commit(body["commit_sha"]), ids, assets, digest
        )
    except RecursionError as exc:
        raise CyclicManifestError("Excessive JSON nesting") from exc
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ShowcaseRegeneratorError("Malformed manifest") from exc


def regenerate_showcase_package(
    presets: Iterable[PresetEntry],
    *,
    canonical_ids: Iterable[str],
    comparison_ids: Iterable[str] = (),
    output_dir: Path,
    root_dir: Path,
    commit_sha: str,
    runner: FleetRenderRunner,
    manifest_filename: str = "showcase_manifest.json",
) -> ShowcaseManifest:
    """Publish a verified package into a dedicated directory with a single writer.

    An existing package must hold the nine canonical presets and no undeclared
    comparison, so a refresh may add a comparison but never silently drop one.

    Replacing an existing directory needs two renames. Readers may see a brief
    absence during refresh. Restore the previous package on a failed rename.
    """
    mandatory, declared = _declared_ids(canonical_ids, comparison_ids)
    entries = validate_preset_set(
        presets, canonical_ids=mandatory, comparison_ids=declared - mandatory
    )
    ids = tuple(p.preset_id for p in entries)
    out = _inside(root_dir.resolve(), output_dir)
    name = _relative(manifest_filename)
    _commit(commit_sha)
    if not callable(runner):
        raise ShowcaseRegeneratorError("Expected callable runner")
    if out.exists() and any(out.iterdir()):
        old = _load_manifest(out / name, output_dir=out, root_dir=root_dir)
        if not mandatory <= set(old.preset_ids) <= declared:
            raise PresetSetError("Existing package does not match the declaration")
        owned = {out / name, *(out / a.rel_path for a in old.assets)}
        if any(p not in owned and not p.is_dir() for p in out.rglob("*")):
            raise ShowcaseRegeneratorError("Unmanaged files in output directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".staging-") as temp:
        stage = Path(temp)
        assets = []
        for preset in entries:
            for run in preset.runs:
                for view in preset.views:
                    path = _inside(stage, runner(preset, run, view, stage))
                    rel = path.relative_to(stage).as_posix()
                    key = preset.preset_id, run, view
                    asset = RenderedAsset(*key, rel, _digest(path), path.stat().st_size)
                    assets.append(asset)
        body: dict[str, object] = {
            "schema_version": SCHEMA_VERSION,
            "commit_sha": commit_sha,
            "preset_ids": ids,
            "assets": [asdict(a) for a in assets],
        }
        body["manifest_sha256"] = hashlib.sha256(_encode(body)).hexdigest()
        target = _inside(stage, stage / name)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(_encode(body))
            stream.flush()
            os.fsync(stream.fileno())
        verified = verify_showcase_manifest(
            target,
            canonical_ids=mandatory,
            comparison_ids=declared - mandatory,
            output_dir=stage,
            root_dir=root_dir,
        )
        backup = stage.with_name(stage.name + ".previous")
        if out.exists():
            os.replace(out, backup)
        try:
            os.replace(stage, out)
        except OSError:
            if backup.exists():
                os.replace(backup, out)
            raise
        if backup.exists():
            shutil.rmtree(backup)
        return verified
