"""Optional VFS packages bind exact visual assets without changing physics."""

import io
import json
import warnings
import zipfile
from defusedxml import ElementTree as ET
from html import escape

import numpy as np
import pytest
from PIL import Image
from src.shared.python.workspace import necromatcher_vfs as vfs
from src.shared.python.workspace.necromatcher_vfs import _parse_xml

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
            "type": "sphere",
            "size": "0.03",
            "material": "package_mat",
        },
    )
    return spec, definition, original, ET.tostring(root, encoding="unicode")


def test_package_compiles_without_changing_legacy_plant(package_parts):
    import mujoco
    from src.shared.python.motion_matching.pipeline.plant import get_plant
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
