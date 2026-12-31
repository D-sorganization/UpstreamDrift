"""Preset 10 output contract and verified directory publication."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from src.shared.python.shadow_tracker.artifacts import publish_directory

if TYPE_CHECKING:
    from .preset10_ztcf_zvcf import RenderArtifactManifest

PRESET_ID = "10_ZTCF_ZVCF_Hand_Forces"
VIDEO_FILENAME = PRESET_ID + ".mp4"
MANIFEST_FILENAME = "preset10_manifest.json"


class Preset10ContractError(ValueError):
    def __init__(self, message: str, *, code: str):
        super().__init__(message)
        self.code = code


def _require(ok: bool, code: str) -> None:
    if not ok:
        raise Preset10ContractError(code, code=code)


def _render_files(root: Path, code: str) -> set[str]:
    """Inventory the two-level package without following links or junctions."""
    _require(root.is_dir() and root.resolve() == root, code)
    entries = set(root.iterdir())
    stills = root / "stills"
    if stills in entries:
        _require(stills.is_dir() and stills.resolve() == stills, code)
        entries.remove(stills)
        entries.update(stills.iterdir())
    _require(all(f.is_file() and not f.is_symlink() for f in entries), code)
    return {f.relative_to(root).as_posix() for f in entries}


def _check_replaceable(root: Path) -> None:
    """Permit an empty destination or files owned by a previous Preset 10 plan."""
    code = "UNMANAGED_OUTPUT"
    if not root.exists():
        return
    files = _render_files(root, code)
    if not files:
        return
    _require(MANIFEST_FILENAME in files, code)
    try:
        prior = json.loads((root / MANIFEST_FILENAME).read_bytes())
    except (ValueError, RecursionError) as exc:
        raise Preset10ContractError(code, code=code) from exc
    _require(isinstance(prior, dict) and prior.get("preset_id") == PRESET_ID, code)
    owned = {MANIFEST_FILENAME, VIDEO_FILENAME}
    for kind in ("keypoint", "transition"):
        names = prior.get(f"{kind}_stills")
        _require(isinstance(names, list), code)
        for name in names:
            _require(
                isinstance(name, str)
                and bool(re.fullmatch(rf"stills/{kind}_\d{{4,}}_[\w-]+\.png", name)),
                code,
            )
            owned.add(name)
    _require(files <= owned, code)


@contextmanager
def staged_output(
    output_root: Path, manifest: RenderArtifactManifest
) -> Iterator[Path]:
    """Supply a fresh sibling and publish only a complete, unredirected plan.

    The caller owns a dedicated directory and must be the sole writer. Linux
    supports directory exchange. Other platforms use rename with rollback.
    """
    out = output_root.resolve()
    _require(
        out != out.parent and out == output_root.parent.resolve() / output_root.name,
        "UNSAFE_OUTPUT_PATH",
    )
    _check_replaceable(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".preset10-") as temp:
        stage = Path(temp)
        staged_manifest = stage / MANIFEST_FILENAME
        data = manifest.canonical_json.encode()
        staged_manifest.write_bytes(data)
        yield stage
        code = "REGENERATOR_FAILED"
        planned = {
            MANIFEST_FILENAME,
            manifest.video_path,
            *manifest.keypoint_stills,
            *manifest.transition_stills,
        }
        _require(_render_files(stage, code) == planned, code)
        _require(staged_manifest.read_bytes() == data, code)
        _require(all((stage / rel).stat().st_size > 0 for rel in planned), code)
        # Recheck after the run so a newly added file cannot be discarded.
        _check_replaceable(out)
        publish_directory(stage, out)
