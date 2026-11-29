"""Optional VFS packages bind exact visual assets without changing physics."""

from dataclasses import replace
import io
import json
import os
from pathlib import Path
import warnings
import zipfile
from html import escape

import numpy as np
import pytest
from defusedxml import ElementTree as ET
from PIL import Image
from src.shared.python.motion_matching.pipeline.plant import get_plant
from src.shared.python.workspace.necromatcher import NecromatcherLibrary
from src.shared.python.workspace import necromatcher_vfs as vfs
from src.shared.python.workspace.necromatcher_vfs import _parse_xml
from src.shared.python.workspace.necromatcher_vfs_binding import (
    _check_geometries,
    _check_physics,
    load_native_vfs_package_binding,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(240)]


def _append(parent, tag, attributes=None, **kwargs):
    attrs = " ".join(
        f'{key}="{escape(str(value), quote=True)}"'
        for key, value in dict(attributes or {}, **kwargs).items()
    )
    parent.append(ET.XML(f"<{tag} {attrs}/>", forbid_dtd=True))


def png_bytes():
    """Create a valid miniature texture with no external file."""
    out = io.BytesIO()
    Image.new("RGB", (2, 2), (128, 96, 64)).save(out, format="PNG")
    return out.getvalue()


def _archive(members):
    output = io.BytesIO()
    with warnings.catch_warnings(), zipfile.ZipFile(output, "w") as archive:
        warnings.simplefilter("ignore", UserWarning)
        for name, data in members:
            archive.writestr(name, data)
    return output.getvalue()


@pytest.fixture(scope="module")
def package_parts():
    """Export the styled canonical plant and add a zero-mass textured visual."""
    pytest.importorskip("mujoco")
    from src.shared.python.motion_matching.execution.golfer_reference_specs import (
        reference_spec,
    )
    from src.shared.python.workspace.necromatcher_ranges import export_bound_native_xml

    spec = reference_spec("driver")
    definition = json.dumps(
        spec | {"appearance": {"schema_version": "appearance-v1"}}
    ).encode()
    original = export_bound_native_xml(definition)
    root = ET.fromstring(original)
    asset, world = root.find("asset"), root.find("worldbody")
    assert asset is not None and world is not None
    _append(asset, "texture", name="package_test", type="2d", file="skin.png")
    _append(asset, "material", name="package_mat", texture="package_test")
    _append(
        world,
        "geom",
        {
            "class": "visual",
            "name": "package_test_geom",
            "type": "sphere",
            "size": "0.03",
            "material": "package_mat",
            "contype": "0",
            "conaffinity": "0",
        },
    )
    return spec, definition, original, ET.tostring(root, encoding="unicode")


def test_package_compiles_without_changing_legacy_plant(package_parts):
    import mujoco
    from src.shared.python.motion_matching.pipeline.plants.mujoco_plant import (
        MujocoMatchingPlant,
    )

    spec, definition, _, visual = package_parts
    png = png_bytes()
    package = vfs.make_native_package(definition, visual, {"skin.png": png})
    assert package == vfs.make_native_package(definition, visual, {"skin.png": png})
    raw, xml, assets = vfs.read_native_package(package)
    assert raw == definition
    plain = get_plant("mujoco", definition)
    assert isinstance(plain, MujocoMatchingPlant)
    model = mujoco.MjModel.from_xml_string(xml, assets=assets)
    assert model.nq == model.nv == 52
    assert tuple(plain.coordinate_order) == tuple(spec["coordinate_order"])
    keys = (
        "body_mass",
        "body_inertia",
        "body_ipos",
        "body_pos",
        "jnt_qposadr",
        "jnt_range",
    )
    for key in keys:
        np.testing.assert_array_equal(
            getattr(model, key), getattr(plain.adapter.model, key)
        )
    for phase in (0.0, 0.03, -0.04):
        states = []
        for native in (model, plain.adapter.model):
            state = mujoco.MjData(native)
            state.qpos[:] = native.qpos0 + phase
            state.qvel[:] = phase
            mujoco.mj_forward(native, state)
            states.append(state)
        for key in ("qM", "qfrc_bias", "qacc"):
            np.testing.assert_array_equal(
                getattr(states[0], key), getattr(states[1], key)
            )


def test_bad_inputs_rejected(package_parts, monkeypatch):
    _, definition, original, visual = package_parts
    monkeypatch.setattr(vfs, "export_bound_native_xml", lambda _: original)
    png = png_bytes()
    raw = vfs.make_native_package(definition, visual, {"skin.png": png})
    with zipfile.ZipFile(io.BytesIO(raw)) as src:
        files = {n: src.read(n) for n in src.namelist()}
    for name, replacement in (
        ("assets/skin.png", b"tampered"),
        ("model.xml", b"<mujoco/>"),
        ("definition.json", b"{}"),
        ("manifest.json", b"{}"),
        ("unexpected", b"x"),
    ):
        with pytest.raises(ValueError):
            vfs.read_native_package(
                _archive(
                    (key, replacement if key == name else data)
                    for key, data in (files | {name: replacement}).items()
                )
            )
    with pytest.raises(ValueError, match="Duplicate"):
        vfs.read_native_package(
            _archive([*files.items(), ("manifest.json", files["manifest.json"])])
        )
    assert raw != vfs.make_native_package(
        definition, visual, {"skin.png": png + b"changed"}
    )
    for assets in (
        {"../skin.png": png},
        {},
        {"skin.png": b"not a PNG"},
        {"skin.png": png[:16] + (99999).to_bytes(4, "big") + png[20:]},
    ):
        with pytest.raises(ValueError):
            vfs.make_native_package(definition, visual, assets)
    for alteration in (
        "include",
        "default_mesh",
        "default_visual",
        "namespace",
        "huge_texture",
    ):
        tree = ET.fromstring(visual)
        world, defaults, asset = (
            tree.find("worldbody"),
            tree.find("default"),
            tree.find("asset"),
        )
        assert world is not None and defaults is not None and asset is not None
        if alteration == "include":
            _append(tree, "include", file="../unsafe.xml")
        elif alteration == "default_mesh":
            _append(defaults, "geom", mesh="physical_asset")
        elif alteration == "default_visual":
            _append(defaults, "geom", {"class": "visual", "mass": "1"})
        elif alteration == "namespace":
            tree.set("xmlns:evil", "urn:evil")
        else:
            _append(
                asset,
                "texture",
                name="huge",
                builtin="flat",
                width="99999",
                height="99999",
            )
        with pytest.raises(ValueError):
            vfs.make_native_package(
                definition, ET.tostring(tree, encoding="unicode"), {"skin.png": png}
            )


def test_texture_allocation_limits():
    png = png_bytes()[:16] + (3000).to_bytes(4, "big") * 2
    r = "".join(f'<texture name="{i}" type="2d" file="a.png"/>' for i in range(4))
    c = '<texture name="a" type="skybox" builtin="flat" width="2400" height="1"/>'
    n = '<texture name="a" type="2d" builtin="flat" width="1" height="1" nchannel="999"/>'
    x = c.replace('builtin="flat"', 'builtin="flat" file="a.png"')
    for texture in (r, c, n, '<texture builtin=""/>', x, x.replace("flat", "bad")):
        with pytest.raises(ValueError):
            vfs._physical_tree(
                f"<mujoco><asset>{texture}</asset></mujoco>",
                {"a.png": png} if 'file="a.png"' in texture else {},
            )
    with pytest.raises(ValueError, match="Invalid package XML"):
        _parse_xml('<!DOCTYPE x [<!ENTITY leak "secret">]><mujoco>&leak;</mujoco>')


def test_physical_tree_normalizes_xml_and_rejects_real_changes(package_parts):
    _, definition, original, _ = package_parts
    tree = ET.fromstring(original)
    node = next(element for element in tree.iter() if len(element.attrib) > 1)
    node.attrib = dict(reversed(node.attrib.items()))
    reordered = ET.tostring(tree, encoding="unicode").replace("><", ">\n<")
    assert vfs._physical_tree(original, {}) == vfs._physical_tree(reordered, {})
    tree.find("option").set("gravity", "0 0 -1")
    with pytest.raises(ValueError, match="canonical physical XML"):
        vfs._validate(definition, ET.tostring(tree, encoding="unicode"), {})


@pytest.fixture
def registered_package(tmp_path, package_parts):
    """Store one exact package and its declared scalar coordinate contract."""
    spec, definition, _, visual = package_parts
    package = vfs.make_native_package(definition, visual, {"skin.png": png_bytes()})
    path = tmp_path / "model.vfs.zip"
    path.write_bytes(package)
    library = NecromatcherLibrary.create(tmp_path / "library")
    library.add_player("player", "Player")
    library.add_swing("swing", "player", "Swing")
    physical = get_plant("mujoco", definition)
    asset = library.add_vfs_model_package(
        "package",
        "swing",
        path,
        dofs=tuple(spec["coordinate_order"]),
        coordinate_units=physical.coordinate_units,
    )
    alias = library.root.with_name("library-alias")
    alias.symlink_to(library.root, target_is_directory=True)
    library = NecromatcherLibrary(alias)
    return library, asset, package, spec, definition, visual


def test_registered_package_binding_preserves_native_physics(registered_package):
    """Bind verified textures without changing scalar joints or native dynamics."""
    import mujoco

    library, asset, _, spec, _, _ = registered_package
    binding = load_native_vfs_package_binding(library, asset.dataset_id)
    plain = binding.physical_plant.adapter.model
    rendered = binding.visual_model
    for phase in (0.0, 0.03, -0.04):
        states = []
        for model in (rendered, plain):
            data = mujoco.MjData(model)
            data.qpos[:] = model.qpos0 + phase
            data.qvel[:] = phase
            mujoco.mj_forward(model, data)
            states.append(data)
        for field in ("qM", "qfrc_bias", "qacc"):
            np.testing.assert_array_equal(
                getattr(states[0], field), getattr(states[1], field)
            )


@pytest.mark.parametrize("field", ["dofs", "coordinate_units"])
def test_registered_package_rejects_declared_contract_mismatch(
    registered_package, monkeypatch, field
):
    """Reject registrations whose ordered names or units diverge from MJCF."""
    library, asset, _, spec, _, _ = registered_package
    project = library._store.load_project()
    metadata = dict(asset.metadata)
    metadata[field] = (
        list(reversed(spec["coordinate_order"]))
        if field == "dofs"
        else ["m"] * len(spec["coordinate_order"])
    )
    changed = replace(asset, metadata=metadata)
    project = replace(project, datasets={**project.datasets, asset.dataset_id: changed})
    monkeypatch.setattr(library._store, "load_project", lambda: project)
    with pytest.raises(ValueError, match="Registered"):
        load_native_vfs_package_binding(library, asset.dataset_id)


@pytest.mark.parametrize("nonregular", ["directory", "fifo"])
def test_registered_package_rejects_escape_symlink_and_postread_swap(
    registered_package, tmp_path, monkeypatch, nonregular
):
    """Require root-contained no-follow reads and compare the exact read hash."""
    library, asset, package, _, _, _ = registered_package
    project = library._store.load_project()
    outside = tmp_path / "outside.zip"
    outside.write_bytes(package)
    changed = replace(asset, path=str(outside))
    escaped = replace(project, datasets={**project.datasets, asset.dataset_id: changed})
    monkeypatch.setattr(library._store, "load_project", lambda: escaped)
    with pytest.raises(ValueError, match="outside library root"):
        load_native_vfs_package_binding(library, asset.dataset_id)

    monkeypatch.undo()
    asset_dir = Path(asset.path).parent
    moved_dir = asset_dir.with_name("assets-saved")
    asset_dir.rename(moved_dir)
    asset_dir.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="safe regular file"):
        load_native_vfs_package_binding(library, asset.dataset_id)
    asset_dir.unlink()
    moved_dir.rename(asset_dir)

    Path(asset.path).unlink()
    Path(asset.path).symlink_to(outside)
    with pytest.raises(ValueError, match="safe regular file"):
        load_native_vfs_package_binding(library, asset.dataset_id)

    Path(asset.path).unlink()
    Path(asset.path).write_bytes(package + b"swapped")
    with pytest.raises(ValueError, match="package hash"):
        load_native_vfs_package_binding(library, asset.dataset_id)
    Path(asset.path).unlink()
    if nonregular == "fifo":
        if not hasattr(os, "mkfifo"):
            pytest.skip("FIFO creation unavailable")
        os.mkfifo(asset.path)
    else:
        Path(asset.path).mkdir()
    with pytest.raises(ValueError, match="not a regular file"):
        load_native_vfs_package_binding(library, asset.dataset_id)


@pytest.mark.parametrize("contact_mask", ["geom_contype", "geom_conaffinity"])
def test_compiled_physics_check_rejects_changes(
    package_parts, monkeypatch, contact_mask
):
    import mujoco

    _, definition, original, visual_xml = package_parts
    canonical = get_plant("mujoco", definition).adapter.model
    changed = mujoco.MjModel.from_xml_string(original)
    changed.body_mass[1] += 0.01
    with pytest.raises(ValueError, match="body or joint properties"):
        _check_physics(changed, canonical)
    package = vfs.make_native_package(definition, visual_xml, {"skin.png": png_bytes()})
    _, xml, assets = vfs.read_native_package(package)
    visual = mujoco.MjModel.from_xml_string(xml, assets=assets)
    visual_id = mujoco.mj_name2id(visual, mujoco.mjtObj.mjOBJ_GEOM, "package_test_geom")
    assert visual_id >= 0
    physical_name = mujoco.mj_id2name(canonical, mujoco.mjtObj.mjOBJ_GEOM, 0)
    physical_id = mujoco.mj_name2id(visual, mujoco.mjtObj.mjOBJ_GEOM, physical_name)
    visual.geom_size[physical_id, 0] += 0.01
    with pytest.raises(ValueError, match="geometry properties"):
        _check_geometries(visual, canonical)
    visual.geom_size[physical_id, 0] -= 0.01
    getattr(visual, contact_mask)[visual_id] = 1
    with pytest.raises(ValueError, match="participate in contact"):
        _check_physics(visual, canonical)

    root = ET.fromstring(xml)
    geom = root.find(".//geom[@name='package_test_geom']")
    default = root.find("default")
    assert geom is not None and default is not None
    geom.attrib.pop("contype")
    geom.attrib.pop("conaffinity")
    visual_default = default.find("default[@class='visual']")
    assert visual_default is not None and visual_default.find("geom") is not None
    visual_default.find("geom").set("contype", "1")
    inherited = mujoco.MjModel.from_xml_string(
        ET.tostring(root, encoding="unicode"), assets=assets
    )
    with pytest.raises(ValueError, match="participate in contact"):
        _check_physics(inherited, canonical)

    root = ET.fromstring(original)
    geom = next(
        item
        for item in root.iter("geom")
        if (item.get("name") or "").startswith("contact_")
    )
    parent = next(item for item in root.iter() if geom in list(item))
    parent.remove(geom)
    missing = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    with pytest.raises(ValueError, match="missing canonical physical geoms"):
        _check_geometries(missing, canonical)
    original = mujoco.mj_id2name
    for missing_name in (None, ""):
        monkeypatch.setattr(
            mujoco,
            "mj_id2name",
            lambda model, kind, index, name=missing_name: (
                name
                if model is canonical and index == 0
                else original(model, kind, index)
            ),
        )
        with pytest.raises(ValueError, match="stable names"):
            _check_geometries(canonical, canonical)
        monkeypatch.undo()
