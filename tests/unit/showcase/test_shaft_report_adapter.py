"""Isolated shaft section contracts using small, offline WP4a packages."""

from base64 import b64decode
from collections import Counter
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import quote

import pytest

from src.shared.python.fleet_render import showcase_regenerator as sc
from src.shared.python.showcase.shaft_report_adapter import (
    ShaftReportAdapterError,
    load_shaft_report_section,
)

pytestmark = pytest.mark.unit

SHAFT = "shaft_flex"
VIEWS = ("plot", "table", "FO", "DTL", "FO_clip", "DTL_clip")
KINDS = ("plot", "table", "still", "still", "clip", "clip")
CONTROLS = tuple(f"control_{i}" for i in range(8))
TABLE = b'"Metric","Value"\r\n"Lead, ""tip""","<phase> & ""settled"""\r\n'
# One grayscale pixel with alpha.
PNG = b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _package(
    root: Path,
    *,
    views: tuple[str, ...] = VIEWS,
    table: bytes = TABLE,
    comparison: bool = False,
) -> sc.ShowcaseManifest:
    def write(
        preset: sc.PresetEntry, run_id: str, view: str, staging_dir: Path
    ) -> Path:
        folder = staging_dir / preset.preset_id / run_id / "Sample #5%"
        folder.mkdir(parents=True, exist_ok=True)
        if view == "table":
            suffix, data = "csv", table
        elif preset.preset_id == SHAFT and view in (
            "plot",
            "FO",
            "DTL",
            "FO_peak_load",
        ):
            suffix, data = "png", PNG
        else:
            # These stand-ins exercise the path and digest contracts without a codec.
            suffix = "mp4"
            data = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + (
                f"{preset.preset_id}/{run_id}/{view}".encode()
            )
        target = folder / f"{view}.{suffix}"
        target.write_bytes(data)
        return target

    extra = ("compare_only",) if comparison else ()
    controls = [
        sc.PresetEntry(key, f"{key}.json", ("default",), ("FO",))
        for key in (*CONTROLS, *extra)
    ]
    shaft = sc.PresetEntry(SHAFT, "shaft.json", sc.SHAFT_FLEX_RUNS, views)
    return sc.regenerate_showcase_package(
        [shaft, *controls],
        canonical_ids=(SHAFT, *CONTROLS),
        comparison_ids=extra,
        output_dir=root,
        root_dir=root.parent,
        commit_sha="a" * 40,
        runner=write,
    )


class _Fragment(HTMLParser):
    """Read actual element attributes and CSV cells independent of markup style."""

    def __init__(self, fragment: str):
        super().__init__()
        self.media: Counter[tuple[str, str]] = Counter()
        self.cells: list[str] = []
        self._cell: list[str] | None = None
        self.feed(fragment)
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("th", "td"):
            self._cell = []
        if tag in ("img", "video", "a"):
            url = dict(attrs).get("href" if tag == "a" else "src")
            assert url
            if tag != "a" or url.endswith(".csv"):
                self.media[tag, url] += 1

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in ("th", "td") and self._cell is not None:
            self.cells.append("".join(self._cell).strip())
            self._cell = None


@pytest.mark.parametrize("comparison", [False, True])
def test_only_selected_verified_assets_reach_the_section(
    tmp_path: Path, comparison: bool
) -> None:
    root = tmp_path / "package"
    manifest = _package(root, comparison=comparison)
    section = load_shaft_report_section(
        root / "showcase_manifest.json",
        root,
        expected_manifest_sha256=manifest.manifest_sha256,
        preset_id=SHAFT,
    )
    assert section.preset_id == SHAFT
    assert section.commit_sha == manifest.commit_sha
    assert section.manifest_sha256 == manifest.manifest_sha256
    assert isinstance(section.assets, tuple)
    assert len(section.assets) == len(sc.SHAFT_FLEX_RUNS) * len(VIEWS)
    for item, field in ((section, "preset_id"), (section.assets[0], "rel_path")):
        with pytest.raises(AttributeError):
            setattr(item, field, "changed")

    fragment = section.html_fragment
    assert manifest.manifest_sha256 in fragment
    assert str(root) not in fragment
    selected = {row.rel_path: row for row in section.assets}
    kinds = dict(zip(VIEWS, KINDS, strict=True))
    expected: Counter[tuple[str, str]] = Counter()
    for asset in manifest.assets:
        if asset.preset_id != SHAFT:
            assert asset.preset_id not in fragment
            assert asset.sha256 not in fragment
            assert asset.rel_path not in selected
            continue
        row = selected[asset.rel_path]
        assert (row.run_id, row.view) == (asset.run_id, asset.view)
        assert (row.sha256, row.byte_size) == (asset.sha256, asset.byte_size)
        assert row.kind == kinds[asset.view]
        assert asset.run_id in fragment and asset.sha256 in fragment
        tag = {".mp4": "video", ".png": "img", ".csv": "a"}[Path(asset.rel_path).suffix]
        expected[tag, quote(asset.rel_path, safe="/")] += 1
    html = _Fragment(fragment)
    assert html.media == expected
    assert "<table" in fragment and "&lt;phase&gt; &amp;" in fragment
    assert "<phase>" not in fragment
    for value in ("Metric", "Value", 'Lead, "tip"', '<phase> & "settled"'):
        assert html.cells.count(value) == len(sc.SHAFT_FLEX_RUNS)


def _reject(root: Path, pin: str) -> None:
    with pytest.raises(ShaftReportAdapterError):
        load_shaft_report_section(
            root / "showcase_manifest.json",
            root,
            expected_manifest_sha256=pin,
            preset_id=SHAFT,
        )


def test_trusted_manifest_pin_is_required(tmp_path: Path) -> None:
    root = tmp_path / "package"
    manifest = _package(root)
    assert manifest.manifest_sha256 != "0" * 64
    _reject(root, "0" * 64)


@pytest.mark.parametrize(
    ("preset_id", "view", "missing"),
    [(SHAFT, "FO_clip", True), (SHAFT, "table", False), (CONTROLS[-1], "FO", False)],
)
def test_missing_or_damaged_assets_fail_the_entire_package(
    tmp_path: Path, preset_id: str, view: str, missing: bool
) -> None:
    root = tmp_path / "package"
    manifest = _package(root)
    asset = next(
        a for a in manifest.assets if a.preset_id == preset_id and a.view == view
    )
    path = root / asset.rel_path
    if missing:
        path.unlink()
    else:
        # Keep byte length fixed and CSV valid to exercise digest verification.
        before = path.read_bytes()
        after = (
            before.replace(b"Lead", b"Bend") if view == "table" else before[:-1] + b"X"
        )
        assert before != after and len(before) == len(after)
        path.write_bytes(after)
    _reject(root, manifest.manifest_sha256)


@pytest.mark.parametrize(
    "table",
    [b"Metric,Value\nLead\n", b"Metric,\nLead,1\n", b"Metric,Metric\nLead,1\n"],
)
def test_invalid_columns_fail_even_with_a_matching_hash(
    tmp_path: Path, table: bytes
) -> None:
    root = tmp_path / "package"
    manifest = _package(root, table=table)
    _reject(root, manifest.manifest_sha256)


@pytest.mark.parametrize("angle", sc.SHOWCASE_VIEWS)
def test_missing_camera_angle_is_incomplete(tmp_path: Path, angle: str) -> None:
    root = tmp_path / "package"
    views = tuple(view for view in VIEWS if not view.startswith(angle))
    manifest = _package(root, views=views)
    _reject(root, manifest.manifest_sha256)


def test_recompute_body_hash_and_keep_additional_named_exposures(
    tmp_path: Path,
) -> None:
    root = tmp_path / "package"
    manifest = _package(root, views=(*VIEWS, "FO_peak_load"))
    file = root / "showcase_manifest.json"
    section = load_shaft_report_section(
        file, root, expected_manifest_sha256=manifest.manifest_sha256, preset_id=SHAFT
    )
    extras = [a for a in section.assets if a.view == "FO_peak_load"]
    assert {a.run_id for a in extras if a.kind == "still"} == set(sc.SHAFT_FLEX_RUNS)
    for asset in extras:
        assert quote(asset.rel_path, safe="/") in section.html_fragment
    body = json.loads(file.read_bytes())
    body["commit_sha"] = "b" * 40
    file.write_text(json.dumps(body), encoding="utf-8")
    _reject(root, manifest.manifest_sha256)
