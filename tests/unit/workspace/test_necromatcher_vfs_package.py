"""Optional native VFS packages bind exact visual assets without changing physics."""

import io
import json
import zipfile
import warnings
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from PIL import Image

pytestmark = [pytest.mark.unit, pytest.mark.timeout(240)]


def png_bytes():
    """Produce a tiny, valid RGB PNG for VFS tests."""
    data = io.BytesIO()
    Image.new("RGB", (2, 2), (128, 96, 64)).save(data, format="PNG")
    return data.getvalue()


PNG = png_bytes()


@pytest.fixture(scope="module")
def package_parts():
    """Build the real 52-coordinate reference and attach a visual-only VFS texture."""
    pytest.importorskip("mujoco")
    from src.shared.python.motion_matching.execution.golfer_reference_specs import (
        reference_spec,
    )
    from src.shared.python.workspace.necromatcher_ranges import export_bound_native_xml

    spec = reference_spec("driver")
    definition = json.dumps(
        {**spec, "appearance": {"schema_version": "appearance-v1"}}
    ).encode()
    original = export_bound_native_xml(definition)
    root = ET.fromstring(original)
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", name="package_test", type="2d", file="skin.png")
    ET.SubElement(asset, "material", name="package_mat", texture="package_test")
    world = root.find("worldbody")
    assert world is not None
    ET.SubElement(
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


def test_vfs_package_binds_native_model_and_preserves_legacy(
    fit_case, tmp_path, package_parts, monkeypatch
):
    """Import and bind a verified package while keeping legacy native physics unchanged."""
    from src.shared.python.workspace.necromatcher_vfs import (
        make_native_package,
        load_native_package_binding,
    )
    from src.shared.python.motion_matching.pipeline.plant import get_plant
    import mujoco

    lib, _, _ = fit_case
    spec, definition, original, visual = package_parts
    raw = make_native_package(definition, visual, {"skin.png": PNG})
    assert raw == make_native_package(definition, visual, {"skin.png": PNG})
    path = tmp_path / "model.zip"
    path.write_bytes(raw)
    asset = lib.add_model(
        "vfs_model",
        "practice",
        path,
        engine="mujoco",
        dofs=tuple(spec["coordinate_order"]),
    )
    from src.shared.python.motion_matching.pipeline.plants.mujoco_plant import (
        MujocoMatchingPlant,
    )

    plain = get_plant("mujoco", definition)
    assert isinstance(plain, MujocoMatchingPlant)
    bound = load_native_package_binding(lib, asset.dataset_id, plain.coordinate_units)
    assert bound.model_hash == asset.metadata["hash"]
    assert tuple(bound.plant.coordinate_order) == tuple(spec["coordinate_order"])
    assert bound.visual_model.nq == bound.visual_model.nv == 52
    with pytest.raises(ValueError, match="units differ"):
        load_native_package_binding(lib, asset.dataset_id, ("m",) * 52)
    keys: tuple[str, ...] = ("body_mass", "body_inertia", "body_ipos", "body_pos")
    keys += ("jnt_qposadr", "jnt_range")
    for key in keys:
        np.testing.assert_array_equal(
            getattr(bound.visual_model, key), getattr(plain.adapter.model, key)
        )
    for phase in (0.0, 0.03, -0.04):
        states = []
        for model in (bound.visual_model, plain.adapter.model):
            state = mujoco.MjData(model)
            state.qpos[:] = model.qpos0 + phase
            state.qvel[:] = phase
            mujoco.mj_forward(model, state)
            states.append(state)
        for key in ("qM", "qfrc_bias", "qacc"):
            np.testing.assert_array_equal(
                getattr(states[0], key), getattr(states[1], key)
            )
    from src.shared.python.workspace.necromatcher_native import (
        load_native_model_binding,
    )

    legacy_path = tmp_path / "legacy.xml"
    legacy_path.write_text(original)
    legacy = lib.add_model(
        "legacy_vfs_test",
        "practice",
        legacy_path,
        engine="mujoco",
        dofs=tuple(spec["coordinate_order"]),
    )
    assert (
        load_native_model_binding(
            lib, legacy.dataset_id, definition, plain.coordinate_units
        ).model_hash
        == legacy.metadata["hash"]
    )

    original_load = lib.load_asset

    def swap_after_verify(model_id):
        """Simulate a file swap immediately after the library's own check."""
        loaded = original_load(model_id)
        (lib.root / loaded.path).write_bytes(raw + b"swapped")
        return loaded

    monkeypatch.setattr(lib, "load_asset", swap_after_verify)
    with pytest.raises(ValueError, match="changed after verification"):
        load_native_package_binding(lib, asset.dataset_id, plain.coordinate_units)


def test_reject_bad_package_components(package_parts):
    """Reject mutated assets, duplicate entries and changed physical structure."""
    from src.shared.python.workspace.necromatcher_vfs import (
        make_native_package,
        read_native_package,
    )

    _, definition, original, visual = package_parts
    raw = make_native_package(definition, visual, {"skin.png": PNG})
    with zipfile.ZipFile(io.BytesIO(raw)) as src:
        files = {n: src.read(n) for n in src.namelist()}
    for name, replacement in (
        ("assets/skin.png", b"tampered"),
        ("model.xml", b"<mujoco/>"),
        ("definition.json", b"{}"),
        ("manifest.json", b"{}"),
    ):
        changed = dict(files)
        changed[name] = replacement
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w") as dest:
            for item, content in changed.items():
                dest.writestr(item, content)
        with pytest.raises(ValueError):
            read_native_package(output.getvalue())
    physical_xml = ET.fromstring(original)
    option = physical_xml.find("option")
    assert option is not None
    option.set("gravity", "0 0 -1")
    with pytest.raises(ValueError):
        make_native_package(
            definition, ET.tostring(physical_xml, encoding="unicode"), {}
        )
    bad = ET.fromstring(visual)
    world = bad.find("worldbody")
    assert world is not None
    ET.SubElement(
        world,
        "geom",
        {"class": "visual", "type": "sphere", "size": "1", "mass": "1"},
    )
    with pytest.raises(ValueError, match="physical overrides"):
        make_native_package(
            definition, ET.tostring(bad, encoding="unicode"), {"skin.png": PNG}
        )
    assert raw != make_native_package(
        definition, visual, {"skin.png": PNG + b"different"}
    )
    with pytest.raises(ValueError):
        make_native_package(definition, visual, {"../skin.png": PNG})
    with pytest.raises(ValueError):
        make_native_package(definition, visual, {})
    external = ET.fromstring(original)
    ET.SubElement(external, "include", file="../unsafe.xml")
    with pytest.raises(ValueError, match="includes"):
        make_native_package(definition, ET.tostring(external, encoding="unicode"), {})
    default = ET.fromstring(original)
    defaults = default.find("default")
    assert defaults is not None
    ET.SubElement(defaults, "geom", mesh="physical_asset")
    with pytest.raises(ValueError, match="asset references"):
        make_native_package(definition, ET.tostring(default, encoding="unicode"), {})
    output = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(output, "w") as dest:
            for name, data in files.items():
                dest.writestr(name, data)
            dest.writestr("manifest.json", files["manifest.json"])
    with pytest.raises(ValueError, match="Duplicate"):
        read_native_package(output.getvalue())
