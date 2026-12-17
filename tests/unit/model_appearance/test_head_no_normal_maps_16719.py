"""Guard: no luminance-derived normal map reaches the MuJoCo head (#16719).

NecroMatcher Phase 1 bakes only a linear-colour albedo for the head and skips
black-and-white, luminance-derived normal maps until MuJoCo shader support is
verified. A normal map in MJCF is a material ``<layer role="normal">``, so
three checks hold the line:

* every library material, emitted the way the head emitter emits it, carries
  no normal layer and no texture file named as a normal, bump or height map;
* the exported full-body model's head geoms use only such materials;
* no MuJoCo emitter or appearance module defines a normal-map generator or
  pairs a material ``role`` with ``"normal"``.

The checker itself is proven against hand-built offending assets, so a
silently weakened checker fails here too. Colour (albedo) textures stay
allowed: the guard is about the normal role, not about textures in general.
"""

from __future__ import annotations

import ast
import itertools
import re
import xml.etree.ElementTree as ET  # noqa: S405  # nosec B405  # nosemgrep: python.lang.security.use-defused-xml.use-defused-xml  # build-only; parsing uses defusedxml
from pathlib import Path

import defusedxml.ElementTree as DefusedET
import pytest

from src.engines.physics_engines.mujoco.python.appearance_layer import _Assets
from src.shared.python.model_appearance import document_from_dict, library

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
DRIVER = ROOT / "docs/development/full_body_models/full_body_spec_anthro_driver.json"
SCANNED_PACKAGES = (
    ROOT / "src/shared/python/model_appearance",
    ROOT / "src/engines/physics_engines/mujoco/python",
)
HEAD_GEOM_PREFIX = "visual_head_"
NORMAL_ROLE = "normal"
_FILE_ATTRS = ("file", *(f"file{side}" for side in ("left", "right", "up")))
_FILE_ATTRS += ("filedown", "filefront", "fileback")
_NORMAL_FILE = re.compile(r"normal|nrm|bump|height|luminance", re.IGNORECASE)
_NORMAL_MAP_DEF = re.compile(
    r"normal_?maps?|bump_?maps?|(luminance|gr[ae]y\w*|height\w*|bump)_to_normals?",
    re.IGNORECASE,
)
HEAD_DOCS = (
    {},
    {"model": "parametric"},
    {"headwear": "cap"},
    {"model": "parametric", "headwear": "hair"},
)


def _doc(head: dict | None = None):
    raw: dict = {"schema_version": "appearance-v1"}
    if head is not None:
        raw["head"] = head
    return document_from_dict(raw)


def normal_map_violations(asset: ET.Element, materials: set[str]) -> list[str]:
    """Normal-map wiring on the named MJCF ``materials`` of ``asset``.

    A violation is a ``<layer role="normal">`` under one of the materials, or
    a texture they use whose file name reads as a normal, bump or height map.
    """
    textures = {t.get("name", ""): t for t in asset.iter("texture")}
    found: list[str] = []
    for material in asset.iter("material"):
        name = material.get("name", "")
        if name not in materials:
            continue
        used = [material.get("texture", "")]
        for layer in material.iter("layer"):
            used.append(layer.get("texture", ""))
            if layer.get("role", "rgb").lower() == NORMAL_ROLE:
                found.append(f"{name}: normal layer {layer.get('texture')!r}")
        for tex_name in filter(None, used):
            texture = textures.get(tex_name)
            files = [] if texture is None else [texture.get(a) for a in _FILE_ATTRS]
            for path in filter(None, files):
                if _NORMAL_FILE.search(Path(path).name):
                    found.append(f"{name}: texture file {path!r}")
    return found


def _emit_all_library_materials(doc) -> ET.Element:
    root = ET.Element("mujoco")
    assets = _Assets(root, doc)
    for name in sorted(library.library_materials(doc)):
        assets.material(name)
    return assets.asset


@pytest.mark.parametrize("head", HEAD_DOCS, ids=str)
def test_every_head_material_emits_without_a_normal_map(head: dict) -> None:
    asset = _emit_all_library_materials(_doc(head))
    emitted = {m.get("name", "") for m in asset.iter("material")}
    assert len(emitted) == len(library.library_materials(_doc(head)))
    assert normal_map_violations(asset, emitted) == []
    assert [layer.attrib for layer in asset.iter("layer")] == []


def _offending_asset() -> ET.Element:
    asset = ET.Element("asset")
    ET.SubElement(asset, "texture", name="tex_grey", type="2d", file="face_grey.png")
    ET.SubElement(asset, "texture", name="tex_bump", type="2d", file="Head_NRM.png")
    lum = ET.SubElement(asset, "material", name="mat_luminance")
    ET.SubElement(lum, "layer", texture="tex_grey", role="normal")
    ET.SubElement(asset, "material", name="mat_bump", texture="tex_bump")
    ET.SubElement(asset, "material", name="mat_albedo", texture="tex_grey")
    return asset


def test_checker_flags_normal_layers_and_normal_named_files() -> None:
    asset = _offending_asset()
    found = normal_map_violations(asset, {"mat_luminance", "mat_bump", "mat_albedo"})
    assert any("mat_luminance: normal layer" in v for v in found)
    assert any("mat_bump: texture file 'Head_NRM.png'" in v for v in found)
    assert not any(v.startswith("mat_albedo") for v in found)
    assert normal_map_violations(asset, {"mat_albedo"}) == []


def _head_materials(asset_root: ET.Element) -> set[str]:
    return {
        geom.get("material", "")
        for geom in asset_root.iter("geom")
        if geom.get("name", "").startswith(HEAD_GEOM_PREFIX)
    }


@pytest.mark.parametrize("head", HEAD_DOCS, ids=str)
def test_exported_head_geoms_carry_no_normal_map(head: dict) -> None:
    mujoco = pytest.importorskip("mujoco")
    pytest.importorskip("scipy.spatial.transform")
    from src.engines.physics_engines.mujoco.python import full_body_mjcf

    xml, meta = full_body_mjcf.export_full_body_mjcf(
        DRIVER.read_bytes(), appearance=_doc(head)
    )
    root = DefusedET.fromstring(xml)
    materials = _head_materials(root)
    assert meta["visual_layer"]["head"]["enabled"] is True
    assert materials and "" not in materials
    assert normal_map_violations(root.find("asset"), materials) == []
    mujoco.MjModel.from_xml_string(xml)


def _python_sources() -> list[Path]:
    return sorted(p for pkg in SCANNED_PACKAGES for p in pkg.rglob("*.py"))


def _const(node: ast.AST | None) -> object:
    return node.value if isinstance(node, ast.Constant) else None


def _role_normal_pairs(tree: ast.AST) -> list[int]:
    """Lines where a material ``role`` is set to ``"normal"``."""
    lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            pairs = zip(node.keys, node.values, strict=True)
            if any(_const(k) == "role" and _const(v) == NORMAL_ROLE for k, v in pairs):
                lines.append(node.lineno)
        elif isinstance(node, ast.Call):
            if any(
                k.arg == "role" and _const(k.value) == NORMAL_ROLE
                for k in node.keywords
            ):
                lines.append(node.lineno)
            args = [_const(a) for a in node.args]
            if any(
                a == "role" and b == NORMAL_ROLE for a, b in itertools.pairwise(args)
            ):
                lines.append(node.lineno)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if re.search(r"role\s*=\s*['\"]normal['\"]", node.value):
                lines.append(node.lineno)
    return lines


def normal_map_sources(paths: list[Path]) -> list[str]:
    """Definitions and role pairings that would make or wire a normal map."""
    found: list[str] = []
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        for node in ast.walk(tree):
            defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            if isinstance(node, defs) and _NORMAL_MAP_DEF.search(node.name):
                found.append(f"{rel}:{node.lineno} defines {node.name}")
        found += [f"{rel}:{line} sets role=normal" for line in _role_normal_pairs(tree)]
    return found


def test_no_emitter_or_appearance_module_makes_a_normal_map() -> None:
    sources = _python_sources()
    assert len(sources) > 50  # both packages were actually scanned
    assert normal_map_sources(sources) == []


_OFFENDING_SOURCES = {
    "generator.py": "def luminance_to_normals(img):\n    return img\n",
    "map_class.py": "class HeadNormalMap:\n    pass\n",
    "layer_kw.py": "ET.SubElement(mat, 'layer', texture='t', role='normal')\n",
    "layer_dict.py": "ET.SubElement(mat, 'layer', {'texture': 't', 'role': 'normal'})\n",
    "layer_set.py": "layer.set('role', 'normal')\n",
    "layer_xml.py": 'XML = \'<layer texture="t" role="normal"/>\'\n',
}


@pytest.mark.parametrize("name", sorted(_OFFENDING_SOURCES))
def test_source_scan_flags_each_offending_pattern(tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    path.write_text(_OFFENDING_SOURCES[name], encoding="utf-8")
    assert len(normal_map_sources([path])) == 1


def test_source_scan_leaves_vertex_normals_and_colour_roles_alone(
    tmp_path: Path,
) -> None:
    path = tmp_path / "fine.py"
    path.write_text(
        "def area_weighted_vertex_normals(v, f):\n    return v\n"
        "ET.SubElement(mat, 'layer', texture='albedo', role='rgb')\n",
        encoding="utf-8",
    )
    assert normal_map_sources([path]) == []
