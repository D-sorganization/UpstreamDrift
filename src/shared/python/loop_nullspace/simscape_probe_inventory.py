"""Structural inventory of a Simscape ``.slx`` model for the NSX-55 probe.

``nsx_simscape_probe`` (MATLAB R2025b) needs an open-tree model with joint
torque inports, probe outports and no internal closed loop.  DV-12583 records
that the ``GS3DX_Slim`` golf model fails that contract structurally: zero
top-level inports and weld joints closing the hand-club loop inside the model.

This module reproduces that structural check without MATLAB.  An ``.slx``
file is a zip archive whose ``simulink/systems/*.xml`` members describe the
blocks; XML is parsed with the core ``defusedxml`` dependency.  The inventory is structural
evidence only: it never grants a capability, and the golf-model
``CLOSED_LOOP_SNAPSHOT`` capability stays ``NONE`` until a probe-capable
variant is built and run in R2025b (see ``simscape_export``).
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import defusedxml.ElementTree as ElementTree  # type: ignore[import-untyped]

if TYPE_CHECKING:  # annotations only; XML is parsed by defusedxml
    import xml.etree.ElementTree as ET  # nosec B405 # nosemgrep: python.lang.security.use-defused-xml.use-defused-xml - type annotations only

__all__ = [
    "JointBlock",
    "SimscapeModelInventory",
    "inventory_slx",
    "probe_blockers",
]

_ROOT_SYSTEM = "simulink/systems/system_root.xml"
_SYSTEM_PREFIX = "simulink/systems/system_"
_WELD_SOURCE_TYPE = "Weld Joint"


@dataclass(frozen=True)
class JointBlock:
    """One Simscape joint block found in a subsystem system file."""

    system_file: str
    name: str
    source_type: str

    @property
    def is_weld(self) -> bool:
        """Whether this joint closes a loop instead of transmitting motion."""
        return self.source_type == _WELD_SOURCE_TYPE


@dataclass(frozen=True)
class SimscapeModelInventory:
    """Top-level ports and joint blocks of one ``.slx`` model file."""

    top_level_inports: tuple[str, ...]
    top_level_outports: tuple[str, ...]
    joint_blocks: tuple[JointBlock, ...]

    @property
    def weld_joint_names(self) -> tuple[str, ...]:
        """Names of the weld joints, in inventory order."""
        return tuple(block.name for block in self.joint_blocks if block.is_weld)

    def weld_joint_count(self) -> int:
        """How many weld joints close loops inside the model."""
        return len(self.weld_joint_names)


def _block_names(system_xml: bytes, block_type: str) -> tuple[str, ...]:
    root = ElementTree.fromstring(system_xml)
    return tuple(
        block.get("Name", "")
        for block in root.findall("Block")
        if block.get("BlockType") == block_type
    )


def _joint_blocks(archive: zipfile.ZipFile) -> tuple[JointBlock, ...]:
    blocks: list[JointBlock] = []
    for member in sorted(archive.namelist()):
        if not (member.startswith(_SYSTEM_PREFIX) and member.endswith(".xml")):
            continue
        root = ElementTree.fromstring(archive.read(member))
        for block in root.findall("Block"):
            if block.get("BlockType") != "Reference":
                continue
            source_type = _source_type(block)
            if source_type is not None and "Joint" in source_type:
                blocks.append(
                    JointBlock(
                        system_file=Path(member).name,
                        name=block.get("Name", ""),
                        source_type=source_type,
                    )
                )
    return tuple(blocks)


def _source_type(block: ET.Element) -> str | None:
    for param in block.findall("P"):
        if param.get("Name") == "SourceType":
            return param.text
    return None


def inventory_slx(path: str | Path) -> SimscapeModelInventory:
    """Inventory the top-level ports and joint blocks of an ``.slx`` file.

    Raises:
        ValueError: The file does not exist, is not a zip archive, or has no
            ``simulink/systems/system_root.xml`` member.
    """
    model_path = Path(path)
    if not model_path.is_file():
        raise ValueError(f"slx model file does not exist: {model_path}")
    try:
        archive = zipfile.ZipFile(model_path)
    except zipfile.BadZipFile as exc:
        raise ValueError(f"{model_path} is not a zip (slx) archive: {exc}") from exc
    with archive:
        if _ROOT_SYSTEM not in archive.namelist():
            raise ValueError(
                f"{model_path} has no {_ROOT_SYSTEM} member; not a Simulink model"
            )
        root_xml = archive.read(_ROOT_SYSTEM)
        return SimscapeModelInventory(
            top_level_inports=_block_names(root_xml, "Inport"),
            top_level_outports=_block_names(root_xml, "Outport"),
            joint_blocks=_joint_blocks(archive),
        )


def probe_blockers(inventory: SimscapeModelInventory) -> tuple[str, ...]:
    """Structural reasons a model cannot be probed by ``nsx_simscape_probe``.

    An empty tuple means the model satisfies the structural part of the probe
    contract (top-level inports and outports present, no weld joints).  It is
    not execution evidence: only an R2025b run qualifies a model.
    """
    blockers: list[str] = []
    if not inventory.top_level_inports:
        blockers.append(
            "no top-level inport: probe torques (nsx_tau) have nowhere to go"
        )
    if not inventory.top_level_outports:
        blockers.append(
            "no top-level outport: probe accelerations and closure signals "
            "cannot leave the model"
        )
    welds = inventory.weld_joint_names
    if welds:
        blockers.append(
            f"{len(welds)} weld joint(s) close loops inside the model "
            f"({', '.join(welds)}); the loop must be cut before probing"
        )
    return tuple(blockers)
