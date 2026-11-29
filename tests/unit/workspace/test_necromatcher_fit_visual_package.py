"""Explicit optional VFS visual-package selection on the native fit preview path.

UpstreamDrift #16042. A registered, hash-verified VFS model package may be selected
as a fit preview's visual source. The package stays strictly visual: the fit's own
native plant remains authoritative for pose, fitting, forces and replay, and the
no-package legacy path stays identical.

The specimen is a *styled* native fit because only an ``appearance`` document in the
definition makes the exporter declare the ``visual`` default class that the package
format requires for its own geoms.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(240)]

from src.shared.python.body_part_viz.overlay_options import ShapeOverlayOptions
from src.shared.python.motion_matching import visual_skeleton
from src.shared.python.workspace import necromatcher_shape_overlay
from src.shared.python.workspace.necromatcher_fit_visual import (
    FitVisualPackage,
    bind_fit_visual_package,
    load_fit_visual_package,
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
from tests.unit.workspace import test_necromatcher_video as video_fixtures

video_case = video_fixtures.video_case

FIT_ID = "video-fit"
STYLED_FIT_ID = "visual-fit"
PROXY_BLUE = 165
HAND_GEOM = "vfs_hand_shell"
HAND_RGBA = (0.2, 0.8, 0.3)
APPEARANCE = {"schema_version": "appearance-v1"}


def _png() -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGBA", (2, 2), (210, 20, 20, 255)).save(buffer, format="PNG")
    return buffer.getvalue()


def _pose(binding) -> np.ndarray:
    rows = binding.fit["q"]
    row = rows[0]["q"] if isinstance(rows[0], dict) else rows[0]
    return np.asarray(row, dtype=float)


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
    styled.update(model_id=model.dataset_id, model_hash=model.metadata["hash"])
    styled["provenance"]["native_definition"] = definition
    source = tmp_path / "styled-fit.json"
    source.write_text(json.dumps(styled), encoding="utf-8")
    library.add_fit(STYLED_FIT_ID, "practice", source)
    return library, capture, load_native_fit_binding(library, STYLED_FIT_ID)


def _package_xml(binding, body: str) -> str:
    """The fit's own styled XML plus one package-only visual surface."""
    xml = export_bound_native_xml(binding.definition_bytes)
    anchor = xml.index(f'<body name="{body}"')
    insert = xml.index(">", anchor) + 1
    rgba = " ".join(str(value) for value in HAND_RGBA)
    geom = (
        f'<geom name="{HAND_GEOM}" class="visual" type="sphere" size="0.045" '
        f'rgba="{rgba} 1" contype="0" conaffinity="0"/>'
    )
    xml = xml[:insert] + geom + xml[insert:]
    asset_open = xml.index("<asset>") + len("<asset>")
    return (
        xml[:asset_open]
        + '<texture type="2d" name="vfs_tex" file="hand.png"/>'
        + xml[asset_open:]
    )


_PACKAGE_SEQUENCE = iter(f"visual-{index:03d}" for index in range(10000))


def _register(
    library, binding, xml, *, definition=None, assets=None
) -> tuple[str, bytes]:
    """Store and register a package, returning its unique id and exact bytes."""
    package_id = next(_PACKAGE_SEQUENCE)
    payload = make_native_package(
        binding.definition_bytes if definition is None else definition,
        xml,
        {"hand.png": _png()} if assets is None else assets,
    )
    source = Path(library.root) / f"{package_id}.zip"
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
    skeleton = visual_skeleton.derive_visual_skeleton(
        json.loads(binding.definition_bytes)
    )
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


def test_without_a_package_the_legacy_preview_is_unchanged(styled_case, tmp_path):
    """Omitting the option and passing ``None`` both keep today's proxy preview."""
    library, _capture, _binding = styled_case
    explicit = tmp_path / "explicit"
    implicit = tmp_path / "implicit"
    first = _export(library, explicit, visual_package=None)
    second = _export(library, implicit)
    assert first["visual_package"] is None
    assert first == second
    assert [entry["sha256"] for entry in first["pngs"]] == [
        entry["sha256"] for entry in second["pngs"]
    ]
    overlay = first["shape_overlay"]
    assert overlay["appearance_source"] == "proxy_constant"
    assert overlay["geometry_basis"] == "model_conditioned_visual_proxy"


def test_selected_package_is_recorded_without_upgrading_the_claim(
    visual_case, tmp_path
):
    """The manifest names the drawn package and keeps the preview unqualified."""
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
    overlay = manifest["shape_overlay"]
    assert overlay["appearance_source"] == "verified_vfs_visual_package"
    # Presentation only: geometry stays proxy-derived and the claim stays research.
    assert overlay["geometry_basis"] == "model_conditioned_visual_proxy"
    assert overlay["physical_geometry_qualified"] is False
    assert overlay["uncertainty_calibrated"] is False
    assert manifest["qualification"] == "monocular_research_hypothesis"


def test_package_appearance_reaches_the_preview_draw_call(visual_case, monkeypatch):
    """Package colours replace the constant proxy tone at the renderer seam."""
    _library, binding, package, drawn_body, _pid = visual_case
    visual = bind_fit_visual_package(binding, package)
    captured: list[tuple] = []

    def spy(meshes, camera, image_size):
        captured.append(tuple(meshes))
        return SimpleNamespace(
            pixels=np.zeros((8, 8, 3), np.uint8), mask=np.zeros((8, 8), bool)
        )

    monkeypatch.setattr(necromatcher_shape_overlay, "render_surface_layer", spy)
    options = ShapeOverlayOptions(1.0)
    plain = NativeShapeOverlay.prepare(binding, options)
    styled = NativeShapeOverlay.prepare(binding, options, appearance=visual.colors)
    assert dict(plain.appearance) == {}
    assert len(dict(styled.appearance)) == len(visual.colors)
    pose = _pose(binding)
    plain.surface_layer(binding, pose, (640, 360))
    styled.surface_layer(binding, pose, (640, 360))
    before = {mesh.identity: mesh.color for mesh in captured[0]}
    after = {mesh.identity: mesh.color for mesh in captured[1]}
    assert set(before) == set(after)
    assert all(color == PROXY_COLOR_BGR for color in before.values())
    body_of = {surface.identity: surface.body for surface in styled.surfaces}
    repainted = {key for key, color in after.items() if color != PROXY_COLOR_BGR}
    assert repainted, "package appearance must reach the renderer"
    assert visual.colors[drawn_body] != PROXY_COLOR_BGR
    assert any(
        body_of[key] == drawn_body and after[key] == visual.colors[drawn_body]
        for key in repainted
    )


def test_selection_leaves_every_physical_identity_intact(visual_case, tmp_path):
    """Selecting a package cannot move the fit, its model or its capture."""
    library, binding, package, _body, _pid = visual_case
    visual = bind_fit_visual_package(binding, package)
    legacy = _export(library, tmp_path / "legacy")
    styled = _export(library, tmp_path / "styled", visual_package=visual)
    for key in (
        "model_hash",
        "fit_hash",
        "capture_hash",
        "export_implementation_sha256",
    ):
        assert styled[key] == legacy[key], key
    assert binding.plant.coordinate_order == package.coordinate_order
    # Same frames, same source bytes: only the presentation source may differ.
    assert [entry["path"] for entry in styled["pngs"]] == [
        entry["path"] for entry in legacy["pngs"]
    ]
    assert legacy["visual_package"] is None
    assert styled["visual_package"]["package_sha256"] == package.package_hash


def test_definition_mismatch_fails_closed(visual_case):
    """A package built on another physical model cannot stand in for this fit."""
    library, binding, _package, drawn_body, _pid = visual_case
    other = json.loads(binding.definition_bytes)
    other["anthropometry"] = {**other["anthropometry"], "limb_scale": 1.2}
    other_bytes = json.dumps(other, allow_nan=False).encode("utf-8")
    package_id, payload = _register(
        library, binding, _package_xml(binding, drawn_body), definition=other_bytes
    )
    package = bind_verified_native_vfs_package_bytes(library, package_id, payload)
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
    library, binding, _package, drawn_body, _pid = visual_case
    package_id, payload = _register(library, binding, _package_xml(binding, drawn_body))
    with pytest.raises(ValueError, match="hash"):
        bind_verified_native_vfs_package_bytes(library, package_id, _tamper(payload))


def test_package_without_drawable_appearance_fails_closed(video_case):
    """A package that only restates the physical model has nothing to draw.

    Exercised on the *plain* fit: a styled fit necessarily carries appearance
    geoms of its own, so an empty visual layer can only be reached where the
    package adds nothing beyond the canonical plant.
    """
    library, _capture, _payload = video_case
    binding = load_native_fit_binding(library, FIT_ID)
    xml = export_bound_native_xml(binding.definition_bytes)
    package_id, payload = _register(library, binding, xml, assets={})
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


def test_missing_package_is_rejected_before_publication(visual_case, tmp_path):
    """An unregistered id fails at selection, and never reaches publication."""
    library, binding, _package, _body, _pid = visual_case
    with pytest.raises(KeyError, match="Unknown native VFS package"):
        load_fit_visual_package(library, binding, "never-registered")
    destination = tmp_path / "missing"
    with pytest.raises(TypeError, match="FitVisualPackage"):
        _export(library, destination, visual_package="never-registered")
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
