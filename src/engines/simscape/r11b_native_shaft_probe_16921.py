"""Native shaft-claim probe for GS3DX Simscape models (#16921, R11b).

Reads the ``.slx`` package XML directly (no MATLAB needed) and recomputes,
from the block graph reachable at the model root, whether the active shaft
is the ``Rigid Shaft`` cylinder or the ``Flexible Beam Model`` beam. A
commented subsystem disables its descendants, so effective activity is
inherited down the containment tree. ``verify_native_shaft_evidence``
recomputes the verdict from the model bytes and rejects any recorded
MATLAB R2025b evidence whose fields disagree (forged-record guard).
Model: muse/muse-ember-1.1
"""

from __future__ import annotations

import enum
import hashlib
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import defusedxml.ElementTree as DefusedET

from src.engines.simscape.r11b_linearized_chain_gate_16921 import (
    normalise_native_body_name,
)
from src.shared.python.contracts import ContractViolationError

_RIGID_KEY = normalise_native_body_name("Rigid Shaft")
_FLEX_SUBSYSTEM_KEY = normalise_native_body_name("Flexible Beam Model")
_FLEX_REF_KEY = normalise_native_body_name("Flexible Cylindrical Beam")
_COMMENTED_VALUES = frozenset({"on", "through"})
_SUBSYSTEM_TYPES = frozenset({"SubSystem", "SubSystemReference"})
_SYSTEM_PREFIX = "simulink/systems/system_"


class NativeShaftProbeError(ContractViolationError):
    """Fail-closed error for the R11b native shaft probe."""


class ShaftClaim(str, enum.Enum):
    """Effective active-shaft verdict for one GS3DX model."""

    RIGID_ONLY = "rigid_only"
    FLEXIBLE_ACTIVE = "flexible_active"
    NO_SHAFT = "no_shaft"


@dataclass(frozen=True)
class NativeShaftProbe:
    """Recomputed shaft claim for one ``.slx`` model file."""

    claim: ShaftClaim
    model_file: str
    model_sha256: str
    rigid_subsystem_path: str | None
    rigid_reference_source: str | None
    flexible_subsystem_commented: bool | None
    flexible_reference_source: str | None
    flexible_reference_active: bool


@dataclass(frozen=True)
class _Block:
    name: str
    block_type: str
    sid: str
    commented: bool
    source: str | None


def _parse_blocks(xml_bytes: bytes, entry: str) -> list[_Block]:
    try:
        root = DefusedET.fromstring(xml_bytes)
    except DefusedET.DefusedXmlException as exc:
        raise NativeShaftProbeError(f"{entry} is not safe XML", entry) from exc
    except Exception as exc:  # malformed XML
        raise NativeShaftProbeError(f"{entry} is not well-formed XML", entry) from exc
    blocks: list[_Block] = []
    for elem in root.iter("Block"):
        params = {
            child.get("Name"): (child.text or "").strip()
            for child in elem
            if child.tag == "P" and child.get("Name")
        }
        blocks.append(
            _Block(
                name=elem.get("Name") or "",
                block_type=elem.get("BlockType") or "",
                sid=elem.get("SID") or "",
                commented=params.get("Commented", "").casefold() in _COMMENTED_VALUES,
                source=params.get("SourceBlock") or None,
            )
        )
    return blocks


def _require_slx_path(slx_path: Any) -> Path:
    if not isinstance(slx_path, Path):
        raise NativeShaftProbeError("slx_path needs a pathlib.Path", slx_path)
    if slx_path.suffix.casefold() != ".slx":
        raise NativeShaftProbeError("slx_path needs the .slx suffix", str(slx_path))
    if not slx_path.is_file():
        raise NativeShaftProbeError("slx_path does not exist", str(slx_path))
    return slx_path


def probe_native_shaft_claim(slx_path: Path) -> NativeShaftProbe:
    """Recompute the effective shaft claim from one ``.slx`` package."""
    path = _require_slx_path(slx_path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        with zipfile.ZipFile(path) as archive:
            systems = {
                name: _parse_blocks(archive.read(name), name)
                for name in archive.namelist()
                if name.startswith(_SYSTEM_PREFIX) and name.endswith(".xml")
            }
    except zipfile.BadZipFile as exc:
        raise NativeShaftProbeError("slx_path is not a zip package", str(path)) from exc
    root_entry = f"{_SYSTEM_PREFIX}root.xml"
    if root_entry not in systems:
        raise NativeShaftProbeError("slx package has no root system", root_entry)

    rigid_path: str | None = None
    rigid_active = False
    rigid_source: str | None = None
    flex_commented: bool | None = None
    flex_active = False
    flex_ref_active = False
    flex_source: str | None = None
    # BFS from the root; first (root-reachable) containment path wins.
    queue: list[tuple[str, str, bool]] = [(root_entry, path.stem, False)]
    visited: set[str] = set()
    while queue:
        entry, prefix, ancestor_off = queue.pop(0)
        if entry in visited:
            continue
        visited.add(entry)
        for blk in systems[entry]:
            off = ancestor_off or blk.commented
            here = f"{prefix}/{blk.name}"
            key = normalise_native_body_name(blk.name)
            if blk.block_type in _SUBSYSTEM_TYPES:
                if key == _RIGID_KEY and rigid_path is None:
                    rigid_path, rigid_active = here, not off
                elif key == _FLEX_SUBSYSTEM_KEY and flex_commented is None:
                    flex_commented, flex_active = off, not off
                child = f"{_SYSTEM_PREFIX}{blk.sid}.xml"
                if blk.sid and child in systems:
                    queue.append((child, here, off))
            elif blk.block_type == "Reference":
                if key == _RIGID_KEY and prefix.rsplit("/", 1)[-1] == "Rigid Shaft":
                    rigid_source = blk.source
                    if off:
                        rigid_active = False
                elif key == _FLEX_REF_KEY and flex_active:
                    flex_source = blk.source
                    flex_ref_active = not off

    flex_effective = bool(flex_active and flex_ref_active)
    if flex_effective and rigid_active:
        raise NativeShaftProbeError("both shaft subsystems are active", path.name)
    if flex_active and not flex_ref_active:
        raise NativeShaftProbeError(
            "flexible subsystem active, beam ref missing", path.name
        )
    if rigid_active and rigid_source is None:
        raise NativeShaftProbeError(
            "rigid subsystem active, solid ref missing", path.name
        )
    if flex_effective:
        claim = ShaftClaim.FLEXIBLE_ACTIVE
    elif rigid_active:
        claim = ShaftClaim.RIGID_ONLY
    else:
        claim = ShaftClaim.NO_SHAFT
    return NativeShaftProbe(
        claim=claim,
        model_file=path.name,
        model_sha256=digest,
        rigid_subsystem_path=rigid_path,
        rigid_reference_source=rigid_source,
        flexible_subsystem_commented=flex_commented,
        flexible_reference_source=flex_source,
        flexible_reference_active=flex_ref_active,
    )


def verify_native_shaft_evidence(record: Any, slx_path: Path) -> NativeShaftProbe:
    """Recompute the claim from the model bytes; reject disagreeing evidence."""
    if not isinstance(record, Mapping) or isinstance(record, (bool, str)):
        raise NativeShaftProbeError("evidence record needs a mapping", record)
    probe = probe_native_shaft_claim(slx_path)
    expected: dict[str, Any] = {
        "model_file": probe.model_file,
        "model_sha256": probe.model_sha256,
        "matlab_release": "R2025b",
        "claim": probe.claim.value,
        "rigid_subsystem_path": probe.rigid_subsystem_path,
        "rigid_reference_source": probe.rigid_reference_source,
        "flexible_reference_active": probe.flexible_reference_active,
    }
    for field, want in expected.items():
        got = record.get(field)
        if type(got) is not type(want) or got != want:
            raise NativeShaftProbeError(
                f"evidence field {field!r} disagrees with recompute", field
            )
    return probe
