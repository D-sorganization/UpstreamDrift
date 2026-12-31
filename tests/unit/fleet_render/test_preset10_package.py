"""Synthetic Preset 10 package tests. The injected host never invokes Blender."""

import hashlib
import json
import struct
from pathlib import Path

import pytest

from src.shared.python.fleet_render import showcase_regenerator as sc
from src.shared.python.fleet_render.preset10_package import preset10_entry
from src.shared.python.showcase import preset10_ztcf_zvcf as ten
from src.shared.python.showcase import preset_07_registry as seven

pytestmark = pytest.mark.unit
IDS = tuple(f"preset_{i:02d}" for i in (1, 2, 3, 4, 5, 6, 8, 9)) + (
    seven.CANONICAL_PRESET_07_ID,
)
TEN = (*IDS, ten.PRESET_ID)
SELECTION = ten.select_render_frames(
    "tour_average", {"start": 0}, [{"label": "shift", "frame_idx": 2}], total_frames=4
)
KEY = "stills/keypoint_0000_start.png"
TRANSITION = "stills/transition_0002_shift.png"
PNG = (
    ten.PNG_SIGNATURE
    + ten.PNG_IHDR_HEADER
    + struct.pack(">II", ten.WIDTH_4K, ten.HEIGHT_4K)
)


def _base() -> tuple[sc.PresetEntry, ...]:
    bench = seven.record_sec_per_frame_benchmark(
        IDS[-1], 0.2, previous_preset_id="preset_06", previous_sec_per_frame=0.1
    )
    base = tuple(
        sc.PresetEntry(key, "input.json", ("one",), ("FO",)) for key in IDS[:-1]
    )
    return (*base, sc.preset_07_entry(bench))


def _generic(preset: sc.PresetEntry, run_id: str, view: str, staging_dir: Path) -> Path:
    assert preset.preset_id != ten.PRESET_ID
    path = staging_dir / f"{preset.preset_id}.mp4"
    if isinstance(preset, sc.Preset07Entry):
        path = staging_dir / preset.plan.output_relpath
    path.write_bytes(b"base")
    return path


def _build(
    root: Path, *, omit: str = "", legacy: bool = False, png: bytes = PNG
) -> sc.ShowcaseManifest:
    script = root / "synthetic.py"
    script.write_text("raise AssertionError('the script is not executed')")
    calls: list[tuple[str, ...]] = []

    def render(args: tuple[str, ...]) -> int:
        calls.append(args)
        assert Path(args[args.index("--python") + 1]) == script.resolve()
        plan = Path(args[args.index("--manifest-path") + 1])
        body = json.loads(plan.read_bytes())
        assert (body["width"], body["height"]) == (3840, 2160)
        for name in (
            body["video_path"],
            *body["keypoint_stills"],
            *body["transition_stills"],
        ):
            if name != omit:
                path = plan.parent / name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(png if name.endswith(".png") else b"synthetic video")
        return 0

    entries = _base()
    if not legacy:
        entry = preset10_entry(SELECTION, regenerator_script=script, runner=render)
        entries = (*entries, entry)
    result = sc.regenerate_showcase_package(
        entries,
        canonical_ids=IDS if legacy else TEN,
        runner=_generic,
        commit_sha="c" * 40,
        root_dir=root,
        output_dir=root / "pkg",
    )
    assert len(calls) == (0 if legacy else 1)
    return result


def _verify(root: Path) -> sc.ShowcaseManifest:
    out = root / "pkg"
    return sc.verify_showcase_manifest(
        out / "showcase_manifest.json",
        output_dir=out,
        root_dir=root,
        expected_canonical_ids=TEN,
        expected_comparison_ids=(),
    )


def test_repeatable_upgrade_from_exact_nine(tmp_path: Path) -> None:
    prior = _build(tmp_path, legacy=True)
    with pytest.raises(sc.PresetSetError, match="Canonical preset IDs"):
        _verify(tmp_path)
    result = _build(tmp_path)
    assert result == _verify(tmp_path) == _build(tmp_path)
    assert result.preset_07 and result.preset_07 == prior.preset_07
    rows = [a for a in result.assets if a.preset_id == ten.PRESET_ID]
    assert len(rows) == 4
    assert {a.rel_path for a in rows} == {
        f"preset10/{p}"
        for p in (ten.VIDEO_FILENAME, KEY, TRANSITION, ten.MANIFEST_FILENAME)
    }


def test_non_4k_still_cannot_publish(tmp_path: Path) -> None:
    with pytest.raises(sc.ManifestHashMismatchError, match="Preset 10"):
        _build(tmp_path, png=PNG[:-8] + struct.pack(">II", 1280, 720))
    assert not (tmp_path / "pkg").exists()


@pytest.mark.parametrize("missing", [ten.VIDEO_FILENAME, KEY, TRANSITION])
def test_missing_output_preserves_existing_package(
    tmp_path: Path, missing: str
) -> None:
    original = _build(tmp_path)
    with pytest.raises(ten.Preset10ContractError, match="REGENERATOR_FAILED"):
        _build(tmp_path, omit=missing)
    assert _verify(tmp_path) == original


@pytest.mark.parametrize(
    "missing", [ten.MANIFEST_FILENAME, ten.VIDEO_FILENAME, KEY, TRANSITION, None]
)
def test_rehashed_outer_manifest_enforces_canonical_artifacts(
    tmp_path: Path, missing: str | None
) -> None:
    _build(tmp_path)
    out = tmp_path / "pkg"
    path = out / "showcase_manifest.json"
    body = json.loads(path.read_bytes())
    del body["manifest_sha256"]
    rel = f"preset10/{missing or ten.MANIFEST_FILENAME}"
    if missing is not None:
        body["assets"] = [a for a in body["assets"] if a["rel_path"] != rel]
        (out / rel).unlink()
    else:
        plan = out / rel
        forged = json.loads(plan.read_bytes()) | {"width": 1280}
        data = json.dumps(forged, sort_keys=True, separators=(",", ":")).encode()
        plan.write_bytes(data)
        row = next(a for a in body["assets"] if a["rel_path"] == rel)
        row.update(sha256=hashlib.sha256(data).hexdigest(), byte_size=len(data))
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    body["manifest_sha256"] = hashlib.sha256(encoded).hexdigest()
    path.write_text(json.dumps(body))
    with pytest.raises(sc.ManifestHashMismatchError, match="Preset 10"):
        _verify(tmp_path)


def test_no_fake_tenth_substitution_or_comparison() -> None:
    base = _base()
    bare = sc.PresetEntry(ten.PRESET_ID, "x.json", ("default",), ("FO",))
    for entries, ids, extras in (
        ((*base, bare), TEN, ()),
        ((*base[:-1], bare), (*IDS[:-1], ten.PRESET_ID), ()),
        ((*base, bare), IDS, (ten.PRESET_ID,)),
        ((*base, sc.PresetEntry("other", "x", ("d",), ("FO",))), (*IDS, "other"), ()),
    ):
        with pytest.raises(sc.PresetSetError):
            sc.validate_preset_set(entries, canonical_ids=ids, comparison_ids=extras)
