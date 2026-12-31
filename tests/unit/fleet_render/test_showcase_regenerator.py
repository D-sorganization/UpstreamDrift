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
    extra: tuple[sc.PresetEntry, ...] = (),
) -> sc.ShowcaseManifest:
    return sc.regenerate_showcase_package(
        [*PRESETS[::-1], *extra],
        canonical_ids=IDS,
        comparison_ids=(p.preset_id for p in extra),
        output_dir=root / "pkg",
        root_dir=root,
        commit_sha="a" * 40,
        runner=runner,
        manifest_filename=name,
    )


def verify(root: Path) -> sc.ShowcaseManifest:
    return sc.verify_showcase_manifest(
        root / "pkg/showcase_manifest.json", output_dir=root / "pkg", root_dir=root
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


def test_comparison_package_keeps_the_nine(tmp_path: Path) -> None:
    extra = sc.PresetEntry("compare", "compare.json", ("comparison",), ("FO", "DTL"))
    manifest = build(tmp_path, extra=(extra,))
    assert manifest == verify(tmp_path) == build(tmp_path, extra=(extra,))
    assert set(manifest.preset_ids) == {*IDS, "compare"}
    for bad, ids in ((PRESETS, "p"), ([*PRESETS[1:], extra], ["compare"])):
        with pytest.raises(sc.PresetSetError):
            sc.validate_preset_set(bad, canonical_ids=IDS, comparison_ids=ids)
    path = tmp_path / "pkg/showcase_manifest.json"
    body = json.loads(path.read_bytes())
    del body["manifest_sha256"]
    unlisted = json.loads(json.dumps(body).replace('"compare"', '"forged"'))
    unlisted["preset_ids"].remove("forged")  # still a comparison id with assets
    body["preset_ids"].remove(IDS[0])
    body["assets"] = [a for a in body["assets"] if a["preset_id"] != IDS[0]]
    for forged in (unlisted, body):
        encoded = json.dumps(forged, sort_keys=True, separators=(",", ":")).encode()
        forged["manifest_sha256"] = hashlib.sha256(encoded).hexdigest()
        path.write_text(json.dumps(forged))
        with pytest.raises(sc.PresetSetError):
            verify(tmp_path)


@pytest.mark.parametrize("change", ["canonical", "comparison", "reclassify"])
def test_manifest_must_match_trusted_ids(tmp_path: Path, change: str) -> None:
    extra = sc.PresetEntry("compare", "pair.json", ("comparison",), ("FO",))
    build(tmp_path, extra=(extra,))
    path = tmp_path / "pkg/showcase_manifest.json"
    body = json.loads(path.read_bytes())
    del body["manifest_sha256"]
    if change == "reclassify":
        # Same union and count, but a canonical ID now claims the comparison role.
        body["comparison_ids"] = [IDS[0]]
    else:
        old = IDS[0] if change == "canonical" else "compare"
        for key in ("preset_ids", "comparison_ids"):
            body[key] = ["unknown" if x == old else x for x in body[key]]
        for asset in body["assets"]:
            if asset["preset_id"] == old:
                asset["preset_id"] = "unknown"
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    body["manifest_sha256"] = hashlib.sha256(encoded).hexdigest()
    path.write_text(json.dumps(body))
    assert verify(tmp_path).manifest_sha256 == body["manifest_sha256"]
    if change == "canonical":
        runner = Mock(wraps=render)
        with pytest.raises(sc.PresetSetError):
            build(tmp_path, runner)
        runner.assert_not_called()
    with pytest.raises(sc.PresetSetError):
        sc.verify_showcase_manifest(
            path,
            output_dir=path.parent,
            root_dir=tmp_path,
            expected_canonical_ids=IDS,
            expected_comparison_ids=("compare",),
        )


def test_verify_exact_selection_and_refresh_comparisons(tmp_path: Path) -> None:
    extra = sc.PresetEntry("compare", "pair.json", ("comparison",), ("FO",))
    build(tmp_path)
    package = build(tmp_path, extra=(extra,))
    path = tmp_path / "pkg/showcase_manifest.json"
    assert (
        sc.verify_showcase_manifest(
            path,
            output_dir=path.parent,
            root_dir=tmp_path,
            expected_canonical_ids=reversed(IDS),
            expected_comparison_ids=iter(["compare"]),
        )
        == package
    )
    for expected in ((), ("compare", "compare"), ("compare", "missing")):
        with pytest.raises(sc.PresetSetError):
            sc.verify_showcase_manifest(
                path,
                output_dir=path.parent,
                root_dir=tmp_path,
                expected_comparison_ids=expected,
            )
    assert build(tmp_path).preset_ids == IDS


def test_stage_verification_receives_both_one_shot_selections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    check = Mock(wraps=sc.verify_showcase_manifest)
    monkeypatch.setattr(sc, "verify_showcase_manifest", check)
    extra = sc.PresetEntry("compare", "pair.json", ("comparison",), ("FO",))
    sc.regenerate_showcase_package(
        [*PRESETS, extra],
        canonical_ids=iter(IDS),
        comparison_ids=iter(["compare"]),
        output_dir=tmp_path / "pkg",
        root_dir=tmp_path,
        commit_sha="a" * 40,
        runner=render,
    )
    check.assert_called_once()
    assert set(check.call_args.kwargs["expected_canonical_ids"]) == set(IDS)
    assert set(check.call_args.kwargs["expected_comparison_ids"]) == {"compare"}
