"""Build a dedicated showcase directory using a synchronous, trusted renderer."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections.abc import Collection, Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Protocol

from src.shared.python.showcase import preset_07_registry as p07

if TYPE_CHECKING:
    from src.shared.python.playback.parkland_fairway_scene import ParklandSceneGeometry

SCHEMA_VERSION = "1.0"
CANONICAL_PRESET_COUNT = 9
MAX_MANIFEST_DEPTH = 16
SHAFT_FLEX_RUNS = ("L", "A", "R", "S", "rigid_twin")
SHOWCASE_VIEWS = ("FO", "DTL")
_ID_07 = p07.CANONICAL_PRESET_07_ID
_DESCRIPTOR_07 = f"src/shared/python/showcase/presets/{_ID_07}.json"
# The reserved package ID keeps legacy nine-preset callers independent of NumPy.
_ID_10 = "10_ZTCF_ZVCF_Hand_Forces"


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
class Preset07Evidence:
    manifest_id: str
    descriptor_sha256: str
    script_sha256: str
    scene_source_sha256: str
    plate_id: str
    plate_sha256: str
    benchmark: p07.BenchmarkRecord


@dataclass(frozen=True, slots=True)
class Preset07Entry(PresetEntry):
    project_root: Path
    script_path: Path
    plan: p07.RegeneratorDryRunPlan
    plate: ParklandSceneGeometry
    evidence: Preset07Evidence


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
    preset_07: Preset07Evidence | None = None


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


def _unique(values: Iterable[str], *, allow_empty: bool = False) -> tuple[str, ...]:
    if isinstance(values, str) or not isinstance(values, Iterable):
        raise PresetSetError("Expected a collection")
    items = tuple(_text(v) for v in values)
    if not (items or allow_empty) or len(items) != len(set(items)):
        raise PresetSetError("Expected distinct, nonempty entries")
    return items


def _check_roster(canonical: Collection[str], extra: Collection[str]) -> None:
    if len(set(canonical) - {_ID_10}) != CANONICAL_PRESET_COUNT or _ID_10 in extra:
        raise PresetSetError(
            "Expected nine base presets and optional canonical Preset 10"
        )


def validate_preset_set(
    presets: Iterable[PresetEntry],
    *,
    canonical_ids: Iterable[str],
    comparison_ids: Iterable[str] = (),
) -> tuple[PresetEntry, ...]:
    """Require each canonical and declared comparison preset exactly once."""
    ids = _unique(canonical_ids)
    extra = _unique(comparison_ids, allow_empty=True)
    _check_roster(ids, extra)
    expected = set(_unique((*ids, *extra)))
    entries = tuple(presets)
    given = set(_unique(p.preset_id for p in entries))
    if given != expected:
        raise PresetSetError("Expected all canonical presets and comparisons")
    for p in entries:
        _relative(p.preset_relpath)
        _unique(p.runs)
        _unique(p.views)
        if p.preset_id == _ID_10:
            from .preset10_package import checked_entry

            checked_entry(p)
        if p.preset_id == _ID_07 or isinstance(p, Preset07Entry):
            if not isinstance(p, Preset07Entry) or p != preset_07_entry(
                p.evidence.benchmark, project_root=p.project_root
            ):
                raise PresetSetError("Expected a verified preset 07 plan")
            _check_predecessor(p.evidence.benchmark, ids)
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


def _asset(stage: Path, path: Path, key: tuple[str, str, str]) -> RenderedAsset:
    path = _inside(stage, path)
    rel = path.relative_to(stage).as_posix()
    return RenderedAsset(*key, rel, _digest(path), path.stat().st_size)


def preset_07_entry(
    benchmark: p07.BenchmarkRecord, *, project_root: Path | None = None
) -> Preset07Entry:
    """Bind the registered script, signed-load plan, plate and measured timings."""
    from src.shared.python.playback.parkland_fairway_scene import (
        build_parkland_fairway_scene,
    )

    from .preset_registry import PROJECT_ROOT, load_registry, read_json

    catalog = load_registry(PROJECT_ROOT if project_root is None else project_root)
    root, row = catalog.root, catalog.resolve(_ID_07)
    ref = row.receipt_ref
    if (
        row.status != "canonical"
        or row.family != "showcase-07"
        or row.script_path != "scripts/showcase07.py"
        or row.runs
        or ref is None
        or ref.path != _DESCRIPTOR_07
    ):
        raise PresetSetError("Invalid preset 07 registration")
    script = root / row.script_path
    descriptor = _inside(root, root / ref.path)
    source = _inside(
        root, root / "src/shared/python/playback/parkland_fairway_scene.py"
    )
    plate = build_parkland_fairway_scene()
    locks = {path.name: _digest(path) for path in (script, source)}
    if (
        row.dependency_locks != locks
        or ref.sha256 != _digest(descriptor)
        or row.asset_locks != {p07.CANONICAL_PLATE_ID: plate.scene_sha256}
    ):
        raise ManifestHashMismatchError("Preset 07 input lock mismatch")
    spec = p07.parse_preset_spec(read_json(descriptor))
    registry = p07.PresetRegistry()
    registry.register(spec)
    plan = p07.build_regenerator_dry_run_plan(registry, _ID_07, benchmark=benchmark)
    if (
        spec.preset_index != 7
        or plan.output_relpath != p07.CANONICAL_PRESET_07_OUTPUT
        or plan.benchmark is None
        or not plan.reuses_parkland_fairway_plate
    ):
        raise PresetSetError("Invalid preset 07 plan")
    evidence = Preset07Evidence(
        plan.manifest_id,
        ref.sha256,
        locks[script.name],
        locks[source.name],
        plan.plate_id,
        plate.scene_sha256,
        plan.benchmark,
    )
    return Preset07Entry(
        _ID_07, ref.path, ("default",), ("FO_DTL",), root, script, plan, plate, evidence
    )


def _check_predecessor(
    benchmark: p07.BenchmarkRecord, canonical: Collection[str]
) -> None:
    previous = [p for p in canonical if re.fullmatch(r"(?:preset_)?06(?:[_-].+)?", p)]
    if _ID_07 not in canonical or previous != [benchmark.previous_preset_id]:
        raise PresetSetError(
            "Expected canonical preset 07 and its unique 06 predecessor"
        )


def _verify_07(
    record: object,
    nine: set[str],
    assets: tuple[RenderedAsset, ...],
    expected: Preset07Entry | None,
) -> Preset07Evidence:
    if not isinstance(record, dict):
        raise PresetSetError("Missing preset 07 evidence")
    entry = preset_07_entry(
        p07.BenchmarkRecord(**record["benchmark"]),
        project_root=expected.project_root if expected else None,
    )
    _check_predecessor(entry.evidence.benchmark, nine)
    if record != asdict(entry.evidence) or (expected and entry != expected):
        raise ManifestHashMismatchError("Preset 07 evidence changed")
    matches = [a for a in assets if a.preset_id == _ID_07]
    if (
        len(matches) != 1
        or matches[0].rel_path != entry.plan.output_relpath
        or matches[0].run_id != entry.runs[0]
        or matches[0].view != entry.views[0]
        or matches[0].byte_size <= 0
    ):
        raise PresetSetError("Expected preset 07 composite and canonical filename")
    return entry.evidence


def verify_showcase_manifest(
    manifest_path: Path,
    *,
    output_dir: Path,
    root_dir: Path,
    expected_canonical_ids: Iterable[str] | None = None,
    expected_comparison_ids: Iterable[str] | None = None,
    expected_preset_07: Preset07Entry | None = None,
    expected_preset_10: PresetEntry | None = None,
    allow_preset_10_upgrade: bool = False,
) -> ShowcaseManifest:
    """Check package integrity and each supplied set of trusted preset IDs.

    Omit a set to check only its internal consistency. Pass an empty comparison
    collection to require a canonical-only package. Order is immaterial.
    During an upgrade only, allow the previous package to lack Preset 10.
    """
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
        extra = set(_unique(body.get("comparison_ids", ()), allow_empty=True))
        canonical = set(ids) - extra if extra <= set(ids) else set()
        _check_roster(canonical, extra)
        if set(ids) != {_text(a.preset_id) for a in assets}:
            raise PresetSetError("Asset coverage mismatch")
        if expected_canonical_ids is not None:
            expected = set(_unique(expected_canonical_ids))
            if allow_preset_10_upgrade and _ID_10 not in ids:
                expected.discard(_ID_10)
            if canonical != expected:
                raise PresetSetError(
                    "Canonical preset IDs differ from the expected set"
                )
        if expected_comparison_ids is not None and extra != set(
            _unique(expected_comparison_ids, allow_empty=True)
        ):
            raise PresetSetError("Comparison preset IDs differ from the expected set")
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
        evidence = None
        if _ID_07 in ids or "preset_07" in body or expected_preset_07 is not None:
            evidence = _verify_07(
                body.get("preset_07"), canonical, assets, expected_preset_07
            )
        if _ID_10 in ids or expected_preset_10 is not None:
            from .preset10_package import verify_preset10

            verify_preset10(out, assets, expected_preset_10)
        return ShowcaseManifest(
            SCHEMA_VERSION, _commit(body["commit_sha"]), ids, assets, digest, evidence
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

    Replacing an existing directory needs two renames. Readers may see a brief
    absence during refresh. Restore the previous package on a failed rename.
    """
    canonical = _unique(canonical_ids)
    extra = _unique(comparison_ids, allow_empty=True)
    entries = validate_preset_set(
        presets, canonical_ids=canonical, comparison_ids=extra
    )
    ids = tuple(p.preset_id for p in entries)
    seven = next((p for p in entries if isinstance(p, Preset07Entry)), None)
    ten = next((p for p in entries if p.preset_id == _ID_10), None)
    out = _inside(root_dir.resolve(), output_dir)
    name = _relative(manifest_filename)
    _commit(commit_sha)
    if not callable(runner):
        raise ShowcaseRegeneratorError("Expected callable runner")
    if out.exists() and any(out.iterdir()):
        # Retain the exact base nine. Only an explicit upgrade may add Preset 10.
        old = verify_showcase_manifest(
            out / name,
            output_dir=out,
            root_dir=root_dir,
            expected_canonical_ids=canonical,
            allow_preset_10_upgrade=ten is not None,
        )
        owned = {out / name, *(out / a.rel_path for a in old.assets)}
        if any(p not in owned and not p.is_dir() for p in out.rglob("*")):
            raise ShowcaseRegeneratorError("Unmanaged files in output directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".staging-") as temp:
        stage = Path(temp)
        assets: list[RenderedAsset] = []
        for preset in entries:
            if preset is ten:
                from .preset10_package import render_preset10

                assets.extend(render_preset10(preset, stage))
                continue
            for run in preset.runs:
                for view in preset.views:
                    path = runner(preset, run, view, stage)
                    key = preset.preset_id, run, view
                    assets.append(_asset(stage, path, key))
        body: dict[str, object] = {
            "schema_version": SCHEMA_VERSION,
            "commit_sha": commit_sha,
            "preset_ids": ids,
            "assets": [asdict(a) for a in assets],
        }
        if extra:
            body["comparison_ids"] = sorted(extra)
        if seven is not None:
            body["preset_07"] = asdict(seven.evidence)
        body["manifest_sha256"] = hashlib.sha256(_encode(body)).hexdigest()
        target = _inside(stage, stage / name)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(_encode(body))
            stream.flush()
            os.fsync(stream.fileno())
        verified = verify_showcase_manifest(
            target,
            output_dir=stage,
            root_dir=root_dir,
            expected_canonical_ids=canonical,
            expected_comparison_ids=extra,
            expected_preset_07=seven,
            expected_preset_10=ten,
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
