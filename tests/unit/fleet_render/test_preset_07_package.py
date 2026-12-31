"""Exercise preset 07 through the production package path with synthetic bytes."""

import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.fleet_render import showcase_regenerator as sc
from src.shared.python.fleet_render.preset_registry import PROJECT_ROOT, load_registry
from src.shared.python.showcase import preset_07_registry as p07

pytestmark = pytest.mark.unit
ID = p07.CANONICAL_PRESET_07_ID
OUTPUT = p07.CANONICAL_PRESET_07_OUTPUT
DESCRIPTOR = f"src/shared/python/showcase/presets/{ID}.json"
SCRIPT = "scripts/showcase07.py"
SCENE = "src/shared/python/playback/parkland_fairway_scene.py"
CATALOG = "src/config/render/presets/registry.json"
SIX = "preset_06_baseline"
IDS = tuple([f"preset_{n:02d}" for n in (1, 2, 3, 4, 5, 8, 9)] + [SIX, ID])
BENCH = p07.record_sec_per_frame_benchmark(
    ID, 0.2, previous_preset_id=SIX, previous_sec_per_frame=0.1
)


@pytest.fixture
def source(tmp_path: Path) -> Path:
    root = tmp_path / "source"
    catalog = json.loads((PROJECT_ROOT / CATALOG).read_bytes())
    scripts = [row["script_path"] for row in catalog["presets"]]
    for name in (CATALOG, *scripts, DESCRIPTOR, SCENE):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT_ROOT / name, root / name)
    return root


def _render(preset: sc.PresetEntry, run_id: str, view: str, staging_dir: Path) -> Path:
    path = staging_dir / f"{preset.preset_id}.mp4"
    if preset.preset_id == ID:
        assert isinstance(preset, sc.Preset07Entry)
        assert (run_id, view) == ("default", "FO_DTL")
        assert preset.plan.benchmark == BENCH
        assert preset.plan.reuses_parkland_fairway_plate
        assert preset.plate.scene_sha256 == preset.evidence.plate_sha256
        assert preset.script_path == preset.project_root / SCRIPT
        path = staging_dir / preset.plan.output_relpath
    path.write_bytes(b"synthetic")
    return path


def _build(
    tmp_path: Path, entry: sc.PresetEntry, runner: sc.FleetRenderRunner = _render
) -> sc.ShowcaseManifest:
    other = [
        sc.PresetEntry(key, f"{key}.json", ("default",), ("FO",)) for key in IDS[:-1]
    ]
    return sc.regenerate_showcase_package(
        [*other, entry],
        canonical_ids=IDS,
        root_dir=tmp_path,
        output_dir=tmp_path / "pkg",
        commit_sha="d" * 40,
        runner=runner,
    )


def test_registered_package_and_benchmark(tmp_path: Path) -> None:
    registered = load_registry().resolve(ID)
    assert registered.status == "canonical" and registered.script_path == SCRIPT
    entry = sc.preset_07_entry(BENCH)
    package = _build(tmp_path, entry)
    out = tmp_path / "pkg"
    assert (out / OUTPUT).read_bytes() == b"synthetic"
    assert package.preset_07 == entry.evidence
    assert entry.evidence.benchmark.ratio_vs_previous == 2
    assert (
        entry.evidence.manifest_id
        == p07.load_preset_file(PROJECT_ROOT / DESCRIPTOR).manifest_id
    )
    assert (
        sc.verify_showcase_manifest(
            out / "showcase_manifest.json",
            output_dir=out,
            root_dir=tmp_path,
            expected_canonical_ids=IDS,
        )
        == package
    )


@pytest.mark.parametrize("name", [SCRIPT, DESCRIPTOR, SCENE])
def test_lock_drift_after_planning(tmp_path: Path, source: Path, name: str) -> None:
    entry = sc.preset_07_entry(BENCH, project_root=source)
    with (source / name).open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(sc.ManifestHashMismatchError, match="lock"):
        _build(tmp_path, entry)
    assert not (tmp_path / "pkg").exists()


def test_relocked_wrong_plate_is_still_rejected(source: Path) -> None:
    path = source / DESCRIPTOR
    spec = json.loads(path.read_bytes())
    path.write_text(json.dumps(spec | {"plate_id": "different"}))
    catalog = json.loads((source / CATALOG).read_bytes())
    row = next(p for p in catalog["presets"] if p["preset_id"] == ID)
    row["receipt_ref"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (source / CATALOG).write_text(json.dumps(catalog))
    with pytest.raises(p07.PresetRegistryError, match="plate"):
        sc.preset_07_entry(BENCH, project_root=source)


def test_forged_benchmark_or_unrelated_predecessor(tmp_path: Path) -> None:
    with pytest.raises(p07.PresetRegistryError, match="Forged BenchmarkRecord"):
        sc.preset_07_entry(replace(BENCH, delta_sec_per_frame=2.0))
    for previous in ("preset_01", "preset_06_elsewhere"):
        entry = sc.preset_07_entry(replace(BENCH, previous_preset_id=previous))
        with pytest.raises(sc.PresetSetError, match="06"):
            _build(tmp_path, entry)
    assert not (tmp_path / "pkg").exists()


def test_cannot_bypass_plan_or_replace_plate(tmp_path: Path) -> None:
    bare = sc.PresetEntry(ID, DESCRIPTOR, ("default",), ("FO_DTL",))
    entry = sc.preset_07_entry(BENCH)
    fake = replace(entry, plate=replace(entry.plate, trees=()))
    for invalid in (bare, fake):
        with pytest.raises(sc.PresetSetError, match="07"):
            _build(tmp_path, invalid)
    assert not (tmp_path / "pkg").exists()


@pytest.mark.parametrize("drift", [False, True])
def test_recheck_before_replacing_good_package(
    tmp_path: Path, source: Path, drift: bool
) -> None:
    entry = sc.preset_07_entry(BENCH, project_root=source)
    _build(tmp_path, entry)

    def invalid(
        preset: sc.PresetEntry, run_id: str, view: str, staging_dir: Path
    ) -> Path:
        path = _render(preset, run_id, view, staging_dir)
        if preset.preset_id == ID:
            path.write_bytes(b"rejected")
            if not drift:
                return path.rename(staging_dir / "other.mp4")
            (source / SCRIPT).write_text("changed")
        return path

    error = sc.ManifestHashMismatchError if drift else sc.PresetSetError
    with pytest.raises(error, match="lock" if drift else "filename"):
        _build(tmp_path, entry, invalid)
    assert (tmp_path / "pkg" / OUTPUT).read_bytes() == b"synthetic"


def test_rehashed_package_cannot_forge_benchmark(tmp_path: Path) -> None:
    _build(tmp_path, sc.preset_07_entry(BENCH))
    out = tmp_path / "pkg"
    path = out / "showcase_manifest.json"
    body: dict[str, Any] = json.loads(path.read_bytes())
    del body["manifest_sha256"]
    body["preset_07"]["benchmark"]["ratio_vs_previous"] = 99
    body["manifest_sha256"] = p07.compute_manifest_id(body)
    path.write_text(json.dumps(body))
    with pytest.raises(p07.PresetRegistryError, match="Forged BenchmarkRecord"):
        sc.verify_showcase_manifest(path, root_dir=tmp_path, output_dir=out)
