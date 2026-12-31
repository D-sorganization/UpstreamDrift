"""Package a single registered 4K Preset 10 render and its named stills."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from src.shared.python.showcase import preset10_ztcf_zvcf as ten

from . import showcase_regenerator as sc
from .preset10_registry import DESCRIPTOR, discover_preset10

_DIRECTORY = "preset10"
Runner = Callable[[tuple[str, ...]], int]


@dataclass(frozen=True, slots=True)
class Preset10Entry(sc.PresetEntry):
    selection: ten.FrameSelection
    regenerator_script: Path
    script_sha256: str
    runner: Runner
    project_root: Path | None
    manifest: ten.RenderArtifactManifest


def _files(manifest: ten.RenderArtifactManifest) -> dict[str, str]:
    stills = (*manifest.keypoint_stills, *manifest.transition_stills)
    return {
        "video": manifest.video_path,
        "manifest": ten.MANIFEST_FILENAME,
        **{Path(rel).stem: rel for rel in stills},
    }


def preset10_entry(
    selection: ten.FrameSelection,
    *,
    regenerator_script: Path,
    runner: Runner,
    project_root: Path | None = None,
    extra_config: dict[str, Any] | None = None,
) -> Preset10Entry:
    """Freeze the registered plan and trusted host script without running Blender."""
    if not callable(runner):
        raise sc.PresetSetError("Preset 10 needs an injected runner")
    script = ten._validate_regenerator_script(regenerator_script)
    spec = discover_preset10(project_root)
    with TemporaryDirectory() as scratch:
        manifest = ten.build_output_manifest(
            spec, selection, Path(scratch), extra_config=extra_config
        )
    return Preset10Entry(
        spec.preset_id,
        DESCRIPTOR,
        (selection.dataset,),
        tuple(_files(manifest)),
        selection,
        script,
        sc._digest(script),
        runner,
        project_root,
        manifest,
    )


def checked_entry(entry: sc.PresetEntry) -> Preset10Entry:
    """Reject a plain path entry, forged plan or changed host script."""
    if not isinstance(entry, Preset10Entry) or entry != preset10_entry(
        entry.selection,
        regenerator_script=entry.regenerator_script,
        runner=entry.runner,
        project_root=entry.project_root,
        extra_config=json.loads(entry.manifest.canonical_json)["extra_config"],
    ):
        raise sc.PresetSetError("Expected registered Preset 10 plan")
    return entry


def render_preset10(entry: sc.PresetEntry, stage: Path) -> tuple[sc.RenderedAsset, ...]:
    """Run the trusted host once in its own directory and index all its outputs."""
    preset = checked_entry(entry)
    root = sc._inside(stage, stage / _DIRECTORY)
    if root.exists():
        raise sc.PresetSetError("Occupied Preset 10 directory")
    plan = ten.wire_regenerator(
        discover_preset10(preset.project_root),
        preset.selection,
        root,
        regenerator_script=preset.regenerator_script,
        dry_run=False,
        runner=preset.runner,
        extra_config=json.loads(preset.manifest.canonical_json)["extra_config"],
    )
    if plan.manifest != preset.manifest:
        raise sc.ManifestHashMismatchError("Preset 10 plan changed")
    return tuple(
        sc._asset(stage, root / name, (ten.PRESET_ID, preset.selection.dataset, view))
        for view, name in _files(plan.manifest).items()
    )


def _read_plan(
    root: Path, project_root: Path | None
) -> tuple[str, ten.RenderArtifactManifest]:
    raw = (root / ten.MANIFEST_FILENAME).read_bytes()
    body = json.loads(raw)
    sc.validate_manifest_structure(body)
    frames = ten.FrameSelection(
        body["dataset"],
        tuple((name, i) for name, i in body["keypoint_frames"]),
        tuple((name, i) for name, i in body["transition_frames"]),
    )
    plan = ten.build_output_manifest(
        discover_preset10(project_root), frames, root, extra_config=body["extra_config"]
    )
    if raw != plan.canonical_json.encode():
        raise sc.ManifestHashMismatchError("Noncanonical Preset 10 manifest")
    return frames.dataset, plan


def verify_preset10(
    out: Path, assets: tuple[sc.RenderedAsset, ...], expected: sc.PresetEntry | None
) -> None:
    """Check the canonical manifest, exact output inventory and 4K PNG dimensions."""
    entry = checked_entry(expected) if expected is not None else None
    rows = {a.rel_path: a for a in assets if a.preset_id == ten.PRESET_ID}
    if f"{_DIRECTORY}/{ten.MANIFEST_FILENAME}" not in rows:
        raise sc.ManifestHashMismatchError("Missing Preset 10 manifest")
    root = sc._inside(out, out / _DIRECTORY)
    try:
        dataset, plan = _read_plan(root, entry.project_root if entry else None)
        if entry and plan != entry.manifest:
            raise sc.ManifestHashMismatchError("Unexpected Preset 10 selection")
        wanted = {
            f"{_DIRECTORY}/{name}": (dataset, view)
            for view, name in _files(plan).items()
        }
        listed = {
            path: (a.run_id, a.view) for path, a in rows.items() if a.byte_size > 0
        }
        found = {
            path.relative_to(out).as_posix()
            for path in root.rglob("*")
            if not path.is_dir() or path.is_symlink()
        }
        if listed != wanted or found != wanted.keys() or rows.keys() != wanted.keys():
            raise sc.ManifestHashMismatchError("Incomplete Preset 10 inventory")
        for rel in (*plan.keypoint_stills, *plan.transition_stills):
            if (
                ten._read_png_4k_and_digest(root / rel)
                != rows[f"{_DIRECTORY}/{rel}"].sha256
            ):
                raise sc.ManifestHashMismatchError("Preset 10 still changed")
    except sc.ManifestHashMismatchError:
        raise
    except (KeyError, TypeError, ValueError, OSError, RecursionError) as exc:
        raise sc.ManifestHashMismatchError("Invalid Preset 10 package") from exc
