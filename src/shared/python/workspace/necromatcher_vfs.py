"""Explicit, hash-bound visual VFS packages; legacy XML binding is unchanged.

A package is a deterministic ZIP containing a definition, visual MJCF, a strict
manifest and named PNG assets. Its registered hash identifies the entire ZIP.
The physical MJCF structure must match the definition's canonical export.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from .necromatcher_ranges import export_bound_native_xml

_VERSION = "necromatcher/mujoco-vfs/1"
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.png\Z")
_SAFE_GEOM = {"class", "name", "type", "mesh", "material", "rgba"}
_SAFE_GEOM |= {"pos", "quat", "size", "group"}
_MAX_FILE = 12_000_000
_MAX_TOTAL = 32_000_000


def _sha(data: bytes) -> str:
    """Return an unprefixed SHA-256 digest for an exact byte sequence."""
    return hashlib.sha256(data).hexdigest()


def _asset_names(assets: dict[str, bytes]) -> None:
    """Reject ambiguous names and unsupported or oversized VFS assets."""
    if (
        not isinstance(assets, dict)
        or len(assets) > 8
        or any(
            not isinstance(n, str)
            or not _NAME.fullmatch(n)
            or len(n) > 128
            or not isinstance(b, bytes)
            or not b
            or len(b) > _MAX_FILE
            for n, b in assets.items()
        )
        or len({name.casefold() for name in assets}) != len(assets)
        or sum(map(len, assets.values())) > _MAX_TOTAL
    ):
        raise ValueError("Invalid VFS asset names or sizes")


def _physical_tree(xml: str, names: set[str]) -> str:
    """Remove only safe visual elements, rejecting external or physical mesh inputs."""
    if not isinstance(xml, str) or "<!" in xml:
        raise ValueError("Invalid or unsafe package XML")
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise ValueError("Invalid package XML") from exc
    used_files: set[str] = set()
    for asset in list(root.findall("asset")):
        for node in asset:
            if node.tag not in {"mesh", "texture", "material"}:
                raise ValueError("Unsupported package asset")
            for element in node.iter():
                if element.tag == "plugin":
                    raise ValueError("Asset plugins are unsupported")
                for key, value in element.attrib.items():
                    if key.lower().startswith("file"):
                        if (
                            node.tag != "texture"
                            or element is not node
                            or key != "file"
                        ):
                            raise ValueError("Only PNG texture files are supported")
                        used_files.add(value)
        root.remove(asset)
    if used_files != names:
        raise ValueError("Texture references differ from VFS manifest")
    for parent in root.iter():
        if parent.tag == "include" or any(
            k.lower().startswith("file") or k in {"mesh", "hfield", "skin"}
            for k in parent.attrib
        ):
            raise ValueError("Physical asset references and includes are unsupported")
        for geom in list(parent.findall("geom")):
            if geom.get("class") == "visual":
                if set(geom.attrib) - _SAFE_GEOM or list(geom):
                    raise ValueError("Visual geom contains physical overrides")
                parent.remove(geom)
    return ET.canonicalize(ET.tostring(root, encoding="unicode"), strip_text=True)


def _validate(definition: bytes, xml: str, assets: dict[str, bytes]) -> None:
    """Verify a visual-only XML change against the definition's canonical plant."""
    _asset_names(assets)
    if not isinstance(xml, str) or len(xml.encode("utf-8")) > _MAX_FILE:
        raise ValueError("Invalid package XML size")
    if (
        not isinstance(definition, bytes)
        or not definition
        or len(definition) > _MAX_FILE
    ):
        raise ValueError("Invalid native definition")
    try:
        original = export_bound_native_xml(definition)
        if _physical_tree(original, set()) != _physical_tree(xml, set(assets)):
            raise ValueError("Package changes canonical physical XML")
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid package definition") from exc


def make_native_package(definition: bytes, xml: str, assets: dict[str, bytes]) -> bytes:
    """Build a deterministic ZIP whose registered hash binds XML and assets."""
    _validate(definition, xml, assets)
    xml_bytes = xml.encode("utf-8")
    manifest = {
        "version": _VERSION,
        "definition_sha256": _sha(definition),
        "xml_sha256": _sha(xml_bytes),
        "assets": {n: _sha(assets[n]) for n in sorted(assets)},
    }
    entries = {
        "definition.json": definition,
        "model.xml": xml_bytes,
        "manifest.json": json.dumps(
            manifest, sort_keys=True, separators=(",", ":")
        ).encode(),
        **{f"assets/{n}": assets[n] for n in sorted(assets)},
    }
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(entries):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            archive.writestr(info, entries[name])
    return output.getvalue()


def read_native_package(raw: bytes) -> tuple[bytes, str, dict[str, bytes]]:
    """Verify ZIP shape and every content hash before using any package data."""
    if not isinstance(raw, bytes) or len(raw) > _MAX_TOTAL + 2 * _MAX_FILE + 1_000_000:
        raise ValueError("Invalid package size")
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            infos = archive.infolist()
            if (
                len(infos) > 11
                or sum(i.file_size for i in infos)
                > _MAX_TOTAL + 2 * _MAX_FILE + 1_000_000
            ):
                raise ValueError("Oversized package contents")
            if len(infos) != len({i.filename for i in infos}) or any(
                i.file_size > _MAX_FILE for i in infos
            ):
                raise ValueError("Duplicate or oversized package entry")
            files = {i.filename: archive.read(i) for i in infos}
        manifest = json.loads(files["manifest.json"])
        if (
            files["manifest.json"]
            != json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        ):
            raise ValueError("VFS manifest must be canonical JSON")
        if (
            set(manifest) != {"version", "definition_sha256", "xml_sha256", "assets"}
            or manifest["version"] != _VERSION
        ):
            raise ValueError("Invalid VFS manifest")
        hashes = manifest["assets"]
        if not isinstance(hashes, dict):
            raise ValueError("Invalid VFS assets")
        assets = {n: files[f"assets/{n}"] for n in hashes}
        if set(files) != {
            "manifest.json",
            "definition.json",
            "model.xml",
            *(f"assets/{n}" for n in assets),
        }:
            raise ValueError("Unexpected package entry")
        definition, xml_bytes = files["definition.json"], files["model.xml"]
        if (
            _sha(definition) != manifest["definition_sha256"]
            or _sha(xml_bytes) != manifest["xml_sha256"]
            or any(_sha(v) != hashes[n] for n, v in assets.items())
        ):
            raise ValueError("Package content hash mismatch")
        xml = xml_bytes.decode("utf-8")
        _validate(definition, xml, assets)
        return definition, xml, assets
    except (
        zipfile.BadZipFile,
        KeyError,
        TypeError,
        UnicodeError,
        json.JSONDecodeError,
    ) as exc:
        raise ValueError("Invalid native package") from exc


@dataclass(frozen=True)
class NativePackageBinding:
    """Verified package identity, physical plant and VFS-compiled visual model."""

    model_id: str
    model_hash: str
    definition_bytes: bytes
    plant: Any
    visual_model: Any
    coordinate_units: tuple[str, ...]


def load_native_package_binding(
    library: Any, model_id: str, coordinate_units: tuple[str, ...]
) -> NativePackageBinding:
    """Bind a registered package without changing legacy native model binding."""
    import mujoco
    from src.shared.python.motion_matching.pipeline.plant import get_plant
    from src.shared.python.motion_matching.pipeline.plants.mujoco_plant import (
        MujocoMatchingPlant,
    )

    model = library.load_asset(model_id)
    if model.kind != "native_model" or model.metadata["engine"] != "mujoco":
        raise ValueError("VFS binding requires a registered MuJoCo model")
    with (Path(library.root) / model.path).open("rb") as handle:
        raw = handle.read(_MAX_TOTAL + 2 * _MAX_FILE + 1_000_000 + 1)
    if "sha256:" + _sha(raw) != model.metadata["hash"]:
        raise ValueError("Registered package bytes changed after verification")
    definition, xml, assets = read_native_package(raw)
    order = tuple(json.loads(definition)["coordinate_order"])
    if order != tuple(model.metadata["dofs"]):
        raise ValueError("Package coordinate order differs from registered model")
    plant = get_plant("mujoco", definition)
    if not isinstance(plant, MujocoMatchingPlant):
        raise ValueError("VFS binding requires the MuJoCo plant")
    if tuple(plant.coordinate_order) != order or tuple(plant.coordinate_units) != tuple(
        coordinate_units
    ):
        raise ValueError("Package native coordinate order or units differ")
    visual = mujoco.MjModel.from_xml_string(xml, assets=assets)
    physical = plant.adapter.model
    if visual.nq != len(order) or visual.nv != len(order):
        raise ValueError("VFS model coordinate inventory differs")
    for name in order:
        j = mujoco.mj_name2id(visual, mujoco.mjtObj.mjOBJ_JOINT, name)
        k = mujoco.mj_name2id(physical, mujoco.mjtObj.mjOBJ_JOINT, name)
        if (
            j < 0
            or k < 0
            or any(
                getattr(visual, field)[j] != getattr(physical, field)[k]
                for field in ("jnt_qposadr", "jnt_dofadr", "jnt_type")
            )
        ):
            raise ValueError("VFS model coordinate mapping differs")
    return NativePackageBinding(
        model_id,
        model.metadata["hash"],
        definition,
        plant,
        visual,
        tuple(coordinate_units),
    )
