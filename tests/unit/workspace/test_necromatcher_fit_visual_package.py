"""Explicit optional VFS visual-package selection on the native fit preview path.

UpstreamDrift #16042. A registered, hash-verified VFS model package may be selected
as a fit preview's visual source. The package stays strictly visual: the fit's own
native plant remains authoritative for pose, fitting, forces and replay, and the
no-package legacy path stays identical.

The specimen is a *styled* native fit because only ``appearance`` in the definition
makes the exporter declare the ``visual`` default class that package geoms require.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import zipfile
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

pytestmark = pytest.mark.unit

from src.shared.python.body_part_viz.overlay_options import ShapeOverlayOptions
from src.shared.python.motion_matching.visual_skeleton import derive_visual_skeleton
from src.shared.python.motion_matching.execution.golfer_reference_specs import (
    reference_spec,
)
from src.shared.python.workspace.necromatcher_fit_visual import (
    FitVisualPackage,
    bind_fit_visual_package,
)
from src.shared.python.workspace.necromatcher_native import load_native_fit_binding
from src.shared.python.workspace.necromatcher_ranges import export_bound_native_xml
from src.shared.python.workspace.necromatcher_shape_overlay import (
    PROXY_COLOR_BGR,
    NativeShapeOverlay,
)
from src.shared.python.workspace.necromatcher_video import export_fit_stills
from src.shared.python.workspace.necromatcher_vfs import make_native_package
from src.shared.python.workspace.necromatcher_vfs_binding import (
    bind_verified_native_vfs_package_bytes,
)

FIT_ID = "video-fit"
STYLED_FIT_ID = "visual-fit"
PROXY_BLUE = 165
HAND_GEOM = "vfs_hand_shell"
HAND_RGBA = (0.2, 0.8, 0.3)
APPEARANCE = {"schema_version": "appearance-v1"}


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGBA", (2, 2), (210, 20, 20, 255)).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def styled_case(video_case, tmp_path):
    """The stored video fit re-registered on its appearance-styled model."""
    library, capture, payload = video_case
    definition = {
        **copy.deepcopy(payload["provenance"]["native_definition"]),
        "appearance": APPEARANCE,
    }
    xml = export_bound_native_xml(
        json.dumps(definition, allow_nan=False).encode("utf-8")
    )
    model_path = tmp_path / "styled.xml"
    model_path.write_text(xml, encoding="utf-8")
    model = library.add_model(
        "styled-model",
        "practice",
        model_path,
        engine="mujoco",
        dofs=tuple(definition["coordinate_order"]),
    )
    styled = copy.deepcopy(payload)
    styled.update(
        model_id=model.dataset_id,
        model_hash=model.metadata["hash"],
    )
    styled["provenance"]["native_definition"] = definition
    source = tmp_path / "styled-fit.json"
    source.write_text(json.dumps(styled), encoding="utf-8")
    library.add_fit(STYLED_FIT_ID, "practice", source)
    binding = load_native_fit_binding(library, STYLED_FIT_ID)
    return library, capture, binding


def _package_xml(binding, body: str) -> str:
    """The fit's own styled XML plus one package-only visual surface."""
    xml = export_bound_native_xml(binding.definition_bytes)
    anchor = xml.index(f'<body name="{body}"')
    insert = xml.index(">", anchor) + 1
    geom = (
        f'<geom name="{HAND_GEOM}" class="visual" type="sphere" size="0.045" '
        f'rgba="{" ".join(str(value) for value in HAND_RGBA)} 1" '
        'contype="0" conaffinity="0"/>'
    )
    xml = xml[:insert] + geom + xml[insert:]
    asset_open = xml.index("<asset>") + len("<asset>")
    return (
        xml[:asset_open]
        + '<texture type="2d" name="vfs_tex" file="hand.png"/>'
        + xml[asset_open:]
    )


_PACKAGE_SEQUENCE = iter(f"visual-{index:03d}" for index in range(1000))


def _register(
    library, binding, xml, *, definition=None, assets=None
) -> tuple[str, bytes]:
    package_id = next(_PACKAGE_SEQUENCE)
    payload = make_native_package(
        binding.definition_bytes if definition is None else definition,
        xml,
        {"hand.png": _png()} if assets is None else assets,
    )
    source = Path(library.root) / "visual-package.zip"
    source.write_bytes(payload)
    library.add_vfs_model_package(
        package_id,
        "practice",
        source,
        dofs=tuple(binding.plant.coordinate_order),
        coordinate_units=binding.coordinate_units,
    )
    return package_id, payload


@pytest.fixture
def visual_case(styled_case):
    """Library, styled binding, verified package and a body the overlay draws."""
    library, capture, binding = styled_case
    skeleton = derive_visual_skeleton(json.loads(binding.definition_bytes))
    drawn_body = skeleton.capsules[0].body
    package_id, payload = _register(library, binding, _package_xml(binding, drawn_body))
    package = bind_verified_native_vfs_package_bytes(library, package_id, payload)
    return library, binding, package, drawn_body, package_id


def _export(library, destination, **kwargs):
    return export_fit_stills(
        library,
        STYLED_FIT_ID,
        destination,
        selected_frames=(0, 1),
        shape_overlay=ShapeOverlayOptions(1.0),
        **kwargs,
    )


def _tamper(raw: bytes) -> bytes:
    """Rewrite ``definition.json`` without updating the package manifest."""
    with zipfile.ZipFile(io.BytesIO(raw)) as reader:
        members = {name: reader.read(name) for name in reader.namelist()}
    definition = json.loads(members["definition.json"])
    definition["anthropometry"] = {**definition["anthropometry"], "limb_scale": 1.5}
    members["definition.json"] = json.dumps(definition).encode("utf-8")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as writer:
        for name, data in members.items():
            writer.writestr(zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0)), data)
    return buffer.getvalue()


def _frame(directory: Path, entry: dict) -> np.ndarray:
    image = cv2.imread(str(directory / entry["path"]))
    assert image is not None, f"unreadable preview frame: {entry['path']}"
    return image


def test_without_a_package_the_legacy_preview_is_unchanged(styled_case, tmp_path):
    """Omitting the option and passing ``None`` both keep today's proxy preview."""
    library, _capture, _binding = styled_case
    explicit = tmp_path / "explicit"
    implicit = tmp_path / "implicit"
    first = _export(library, explicit, visual_package=None)
    second = _export(library, implicit)
    assert first["visual_package"] is None
    assert first == second
    overlay = first["shape_overlay"]
    assert overlay["appearance_source"] == "proxy_constant"
    assert overlay["geometry_basis"] == "model_conditioned_visual_proxy"
    assert np.any(_frame(explicit, first["pngs"][0]) == PROXY_BLUE)


def test_selected_package_is_recorded_in_preview_provenance(visual_case, tmp_path):
    """The manifest names the exact package the preview drew."""
    library, binding, package, _body, package_id = visual_case
    visual = bind_fit_visual_package(binding, package)
    manifest = _export(library, tmp_path / "vfs", visual_package=visual)
    record = manifest["visual_package"]
    assert record["package_id"] == package_id
    assert record["package_sha256"] == package.package_hash
    assert (
        record["definition_sha256"]
        == hashlib.sha256(binding.definition_bytes).hexdigest()
    )
    assert record["fit_model_hash"] == manifest["model_hash"]
    assert record["physical_authority"] == "native_fit_plant"
    assert HAND_GEOM in record["visual_geoms"]
    assert record["visual_geoms"] == sorted(record["visual_geoms"])
    assert record["textures"] == {"hand.png": hashlib.sha256(_png()).hexdigest()}
    assert record["coordinate_order"] == list(binding.plant.coordinate_order)
    assert manifest["shape_overlay"]["appearance_source"] == (
        "verified_vfs_visual_package"
    )


def test_selection_never_upgrades_the_preview_claim(visual_case, tmp_path):
    """A package is presentation only: the preview stays an unqualified render."""
    library, binding, package, _body, _pid = visual_case
    visual = bind_fit_visual_package(binding, package)
    manifest = _export(library, tmp_path / "vfs", visual_package=visual)
    assert manifest["qualification"] == "monocular_research_hypothesis"
    assert manifest["shape_overlay"]["physical_geometry_qualified"] is False
    assert manifest["shape_overlay"]["uncertainty_calibrated"] is False
    # Geometry still comes from the model-conditioned proxy, not from the package.
    assert manifest["shape_overlay"]["geometry_basis"] == (
        "model_conditioned_visual_proxy"
    )


def test_package_appearance_reaches_pixels_but_not_physics(visual_case, tmp_path):
    """The package changes rendered colour while every physical identity holds."""
    library, binding, package, drawn_body, _pid = visual_case
    visual = bind_fit_visual_package(binding, package)
    legacy = _export(library, tmp_path / "legacy")
    styled = _export(library, tmp_path / "styled", visual_package=visual)
    for key in (
        "model_hash",
        "fit_hash",
        "capture_hash",
        "export_implementation_sha256",
        "frames_selected",
    ):
        assert styled[key] == legacy[key], key
    assert [entry["sha256"] for entry in styled["pngs"]] != [
        entry["sha256"] for entry in legacy["pngs"]
    ], "package appearance must reach the preview"
    expected = tuple(round(value * 255) for value in reversed(HAND_RGBA))
    assert visual.colors[drawn_body] == expected
    overlay = NativeShapeOverlay.prepare(
        binding, ShapeOverlayOptions(1.0), appearance=visual.colors
    )
    assert overlay.provenance["appearance_source"] == "verified_vfs_visual_package"
    assert overlay.provenance["geometry_basis"] == "model_conditioned_visual_proxy"


def test_definition_mismatch_fails_closed(visual_case):
    """A package built on another physical model cannot stand in for this fit."""
    library, binding, _package, drawn_body, _pid = visual_case
    other = json.loads(binding.definition_bytes)
    other["anthropometry"] = {**other["anthropometry"], "limb_scale": 1.2}
    other_bytes = json.dumps(other, allow_nan=False).encode("utf-8")
    xml = _package_xml(binding, drawn_body)
    payload = _register(library, binding, xml, definition=other_bytes)
    package = bind_verified_native_vfs_package_bytes(library, "visual", payload)
    with pytest.raises(ValueError, match="definition"):
        bind_fit_visual_package(binding, package)


def test_reordered_joints_fail_closed(visual_case):
    """The ordered joint contract must match the fit's existing native model."""
    _library, binding, package, _body, _pid = visual_case
    scrambled = replace(
        package, coordinate_order=tuple(reversed(package.coordinate_order))
    )
    with pytest.raises(ValueError, match="joint order"):
        bind_fit_visual_package(binding, scrambled)


def test_unit_mismatch_fail_closed(visual_case):
    """Declared coordinate units must match the fit's existing native model."""
    _library, binding, package, _body, _pid = visual_case
    metric = replace(package, coordinate_units=("m",) * len(package.coordinate_units))
    with pytest.raises(ValueError, match="units"):
        bind_fit_visual_package(binding, metric)


def test_tampered_package_bytes_fail_closed(visual_case):
    """Stored bytes that no longer match the registered digest are rejected."""
    library, binding, _package, drawn_body, package_id = visual_case
    _, payload = _register(library, binding, _package_xml(binding, drawn_body))
    with pytest.raises(ValueError, match="hash"):
        bind_verified_native_vfs_package_bytes(library, package_id, _tamper(payload))


def test_package_without_drawable_appearance_fails_closed(visual_case):
    """A package that declares no visual surface of its own is unsupported."""
    library, binding, _package, _body, package_id = visual_case
    xml = export_bound_native_xml(binding.definition_bytes)
    _, payload = _register(library, binding, xml, assets={})
    package = bind_verified_native_vfs_package_bytes(library, package_id, payload)
    with pytest.raises(ValueError, match="appearance"):
        bind_fit_visual_package(binding, package)


def test_export_rejects_a_selection_from_another_fit_and_publishes_nothing(
    visual_case, tmp_path
):
    """A stale selection cannot smuggle another model's appearance into a preview."""
    library, binding, package, _body, _pid = visual_case
    visual = bind_fit_visual_package(binding, package)
    assert isinstance(visual, FitVisualPackage)
    stale = replace(visual, fit_model_hash="sha256:" + "0" * 64)
    destination = tmp_path / "stale"
    with pytest.raises(ValueError, match="different native model"):
        _export(library, destination, visual_package=stale)
    assert not destination.exists() or not any(destination.iterdir())


def test_export_rejects_a_package_bound_to_another_definition(visual_case, tmp_path):
    """Re-checking at export time means a mismatched package never half-publishes."""
    library, binding, package, _body, _pid = visual_case
    visual = bind_fit_visual_package(binding, package)
    shifted = replace(visual, definition_bytes=b'{"schema": "other"}')
    destination = tmp_path / "shifted"
    with pytest.raises(ValueError, match="definition"):
        _export(library, destination, visual_package=shifted)
    assert not destination.exists() or not any(destination.iterdir())
