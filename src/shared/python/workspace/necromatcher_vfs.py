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

from defusedxml import ElementTree as ET
from defusedxml.common import DefusedXmlException

from .necromatcher_ranges import export_bound_native_xml

_VERSION = "necromatcher/mujoco-vfs/1"
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.png\Z")
_SAFE_GEOM = {"class", "name", "type", "mesh", "material", "rgba"}
_SAFE_GEOM |= {"pos", "quat", "size", "group"}
_SAFE_GEOM |= {"contype", "conaffinity"}
_MAX_FILE = 12_000_000
_MAX_TOTAL = 32_000_000


def _sha(data: bytes) -> str:
    """Return an unprefixed SHA-256 digest for an exact byte sequence."""
    return hashlib.sha256(data).hexdigest()


def _png_pixels(data: bytes) -> int:
    """Bound decoded PNG dimensions before passing untrusted bytes to MuJoCo."""
    if len(data) < 24 or data[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR":
        raise ValueError("Invalid PNG header")
    width, height = (
        int.from_bytes(data[16:20], "big"),
        int.from_bytes(data[20:24], "big"),
    )
    if not 1 <= width <= 4096 or not 1 <= height <= 4096:
        raise ValueError("PNG dimensions exceed limit")
    return width * height


def _parse_xml(xml: str):
    """Parse package XML with DTDs, entities and external references disabled."""
    try:
        return ET.fromstring(
            xml, forbid_dtd=True, forbid_entities=True, forbid_external=True
        )
    except (ET.ParseError, DefusedXmlException) as exc:
        raise ValueError("Invalid package XML") from exc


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
        or sum(_png_pixels(data) for data in assets.values()) > 32_000_000
    ):
        raise ValueError("Invalid VFS asset names or sizes")


def _physical_tree(xml: str, assets: dict[str, bytes]) -> str:
    """Remove only safe visual elements, rejecting external or physical mesh inputs."""
    if not isinstance(xml, str) or re.search(r"\bxmlns(?::[\w.-]+)?\s*=", xml):
        raise ValueError("Invalid or unsafe package XML")
    root = _parse_xml(xml)
    used_files: set[str] = set()
    counts = {"texture": 0, "mesh": 0, "material": 0}
    pixels = 0
    for asset in list(root.findall("asset")):
        for node in asset:
            if node.tag not in {"mesh", "texture", "material"}:
                raise ValueError("Unsupported package asset")
            counts[node.tag] += 1
            if (
                counts[node.tag]
                > {"texture": 64, "mesh": 256, "material": 128}[node.tag]
            ):
                raise ValueError("Package asset count exceeds limit")
            if node.tag == "texture":
                if node.get("nchannel", "3") not in {"1", "2", "3", "4"}:
                    raise ValueError("Invalid texture channels")
                builtin = node.get("builtin", "none")
                if builtin not in ("none", "gradient", "checker", "flat"):
                    raise ValueError("Invalid texture builtin")
                if not node.get("file") and builtin == "none":
                    raise ValueError("Texture requires a source")
                name = node.get("file")
                if name in assets:
                    pixels += _png_pixels(assets[name]) * (
                        6 if node.get("type", "cube") in {"cube", "skybox"} else 1
                    )
                if node.get("content_type", "image/png") != "image/png":
                    raise ValueError("Only PNG content is supported")
            if node.tag == "texture" and node.get("builtin", "none") != "none":
                try:
                    width, height = (
                        int(node.get("width", "0")),
                        int(node.get("height", "0")),
                    )
                except ValueError as exc:
                    raise ValueError("Invalid texture dimensions") from exc
                if not 1 <= width <= 4096 or not 1 <= height <= 4096:
                    raise ValueError("Texture dimensions exceed limit")
                pixels += width * (
                    6 * width
                    if node.get("type", "cube") in {"cube", "skybox"}
                    else height
                )
            if pixels > 32_000_000:
                raise ValueError("Texture pixels exceed limit")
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
    if used_files != set(assets):
        raise ValueError("Texture references differ from VFS manifest")
    for parent in root.iter():
        if parent.tag == "include" or any(
            k.lower().startswith("file") or k in {"mesh", "hfield", "skin"}
            for k in parent.attrib
        ):
            raise ValueError("Physical asset references and includes are unsupported")
        for geom in list(parent.findall("geom")):
            if geom.get("class") == "visual":
                if parent.tag not in {"worldbody", "body"}:
                    raise ValueError("Visual geoms must belong to bodies")
                if set(geom.attrib) - _SAFE_GEOM or list(geom):
                    raise ValueError("Visual geom contains physical overrides")
                parent.remove(geom)
    for element in root.iter():
        element.attrib = dict(sorted(element.attrib.items()))
        element.text = (element.text or "").strip() or None
        element.tail = (element.tail or "").strip() or None
    return ET.tostring(root, encoding="unicode")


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
        if _physical_tree(original, {}) != _physical_tree(xml, assets):
            raise ValueError("Package changes canonical physical XML")
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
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
