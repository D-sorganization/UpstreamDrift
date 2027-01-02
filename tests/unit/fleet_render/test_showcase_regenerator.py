"""WP4a offline package contracts."""

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from src.shared.python.fleet_render import showcase_regenerator as sc

pytestmark = pytest.mark.unit

IDS = tuple(f"preset_{i}" for i in range(9))
PRESETS = [
    sc.PresetEntry(
        key,
        f"{key}.json",
        sc.SHAFT_FLEX_RUNS if i == 0 else ("default",),
        sc.SHOWCASE_VIEWS,
    )
    for i, key in enumerate(IDS)
]


def render(preset: sc.PresetEntry, run_id: str, view: str, staging_dir: Path) -> Path:
    path = staging_dir / f"{preset.preset_id}-{run_id}-{view}.mp4"
    path.write_bytes(path.name.encode())
    return path


def build(
    root: Path,
    runner: sc.FleetRenderRunner = render,
    name: str = "showcase_manifest.json",
) -> sc.ShowcaseManifest:
    return sc.regenerate_showcase_package(
        PRESETS[::-1],
        canonical_ids=IDS,
        output_dir=root / "pkg",
        root_dir=root,
        commit_sha="a" * 40,
        runner=runner,
        manifest_filename=name,
    )


def verify(root: Path) -> sc.ShowcaseManifest:
    return sc.verify_showcase_manifest(
        root / "pkg/showcase_manifest.json",
        canonical_ids=IDS,
        output_dir=root / "pkg",
        root_dir=root,
    )


def test_order_and_hashes(tmp_path: Path) -> None:
    record = Mock(wraps=render)
    manifest = build(tmp_path, record)
    expected = [(p, r, v) for p in PRESETS for r in p.runs for v in p.views]
    assert [call.args[:3] for call in record.call_args_list] == expected
    assert len(manifest.assets) == 26
    assert manifest == verify(tmp_path) == build(tmp_path)
    path = tmp_path / "pkg/showcase_manifest.json"
    data = json.loads(path.read_bytes())
    digest = data.pop("manifest_sha256")
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    assert digest == hashlib.sha256(encoded).hexdigest()
    data["manifest_sha256"] = "0" * 64
    path.write_text(json.dumps(data))
    with pytest.raises(sc.ManifestHashMismatchError):
        verify(tmp_path)


def test_asset_tampering(tmp_path: Path) -> None:
    asset = build(tmp_path).assets[0]
    (tmp_path / "pkg" / asset.rel_path).write_bytes(b"x" * asset.byte_size)
    with pytest.raises(sc.ManifestHashMismatchError):
        verify(tmp_path)


def test_rollback(tmp_path: Path) -> None:
    def fail(preset: sc.PresetEntry, run_id: str, view: str, staging_dir: Path) -> Path:
        if preset == PRESETS[1]:
            raise RuntimeError("renderer failed")
        return render(preset, run_id, view, staging_dir)

    with pytest.raises(RuntimeError, match="renderer failed"):
        build(tmp_path, fail)
    assert not list(tmp_path.iterdir())
    original = build(tmp_path)
    with pytest.raises(RuntimeError, match="renderer failed"):
        build(tmp_path, fail)
    assert verify(tmp_path) == original


@pytest.mark.parametrize("name", ["../escape", "C:drive", "/absolute", "bad\x00name"])
def test_traversal(tmp_path: Path, name: str) -> None:
    with pytest.raises(sc.OutputPathTraversalError):
        build(tmp_path, name=name)
    assert not list(tmp_path.iterdir())


def test_contracts() -> None:
    for invalid in (PRESETS[:-1], PRESETS + [PRESETS[0]]):
        with pytest.raises(sc.PresetSetError):
            sc.validate_preset_set(invalid, canonical_ids=IDS)
    cyclic: dict[str, object] = {}
    cyclic["loop"] = cyclic
    with pytest.raises(sc.CyclicManifestError):
        sc.validate_manifest_structure(cyclic)
    with pytest.raises(sc.CyclicManifestError):
        sc.validate_manifest_structure({"a": {"b": []}}, max_depth=1)
    with pytest.raises(sc.ShowcaseRegeneratorError):
        sc.validate_manifest_structure({}, max_depth=True)
