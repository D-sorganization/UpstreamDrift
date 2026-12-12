"""NSX-55: structural probe inventory of a Simscape ``.slx`` model (#12583).

The MATLAB structural probe recorded in DV-12583 found that ``GS3DX_Slim``
has zero top-level inports (nowhere to apply probe torques) and weld joints
closing the hand-club loop inside the model.  These tests pin a MATLAB-free
Python inventory (zip plus ``simulink/systems/*.xml``, parsed with
``defusedxml``) that reproduces those
structural findings without MATLAB, so a future probe-capable variant can be
checked in CI before any R2025b run is attempted.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from src.shared.python.loop_nullspace.simscape_probe_inventory import (
    SimscapeModelInventory,
    inventory_slx,
    probe_blockers,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
GS3DX_SLIM = (
    REPO_ROOT
    / "src/engines/Simscape_Multibody_Models/3D_Golf_Model/matlab"
    / "exploratory_gs3dx/models/GS3DX_Slim.slx"
)


def _block(block_type: str, name: str, source_type: str | None = None) -> str:
    params = ""
    if source_type is not None:
        params = f'<P Name="SourceType">{source_type}</P>'
    return f'<Block BlockType="{block_type}" Name="{name}">{params}</Block>'


def _write_slx(
    path: Path,
    root_blocks: str,
    extra_systems: dict[str, str] | None = None,
) -> Path:
    root_xml = f'<?xml version="1.0" encoding="utf-8"?><System>{root_blocks}</System>'
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("simulink/systems/system_root.xml", root_xml)
        for filename, blocks in (extra_systems or {}).items():
            body = f'<?xml version="1.0" encoding="utf-8"?><System>{blocks}</System>'
            archive.writestr(f"simulink/systems/{filename}", body)
    return path


def test_probe_capable_model_has_no_blockers(tmp_path: Path) -> None:
    path = _write_slx(
        tmp_path / "capable.slx",
        _block("Inport", "nsx_tau")
        + _block("Outport", "acc")
        + _block("Reference", "Elbow", "Revolute Joint"),
    )
    inventory = inventory_slx(path)
    assert inventory.top_level_inports == ("nsx_tau",)
    assert inventory.top_level_outports == ("acc",)
    assert inventory.joint_blocks[0].source_type == "Revolute Joint"
    assert inventory.weld_joint_names == ()
    assert probe_blockers(inventory) == ()


def test_missing_ports_and_weld_joint_are_blockers(tmp_path: Path) -> None:
    path = _write_slx(
        tmp_path / "closed.slx",
        _block("SubSystem", "Club"),
        {
            "system_1.xml": _block("Reference", "LeftHandOnClubForce", "Weld Joint"),
        },
    )
    inventory = inventory_slx(path)
    blockers = probe_blockers(inventory)
    assert inventory.top_level_inports == ()
    assert inventory.weld_joint_names == ("LeftHandOnClubForce",)
    assert any("inport" in blocker for blocker in blockers)
    assert any("outport" in blocker for blocker in blockers)
    assert any("weld" in blocker.lower() for blocker in blockers)


def test_non_slx_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "not_a_model.slx"
    path.write_text("plain text", encoding="utf-8")
    with pytest.raises(ValueError, match="not a zip"):
        inventory_slx(path)


def test_missing_root_system_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "rootless.slx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("simulink/systems/system_1.xml", "<System/>")
    with pytest.raises(ValueError, match="system_root"):
        inventory_slx(path)


def test_missing_file_is_rejected(tmp_path: Path) -> None:
    with pytest.raises((ValueError, FileNotFoundError)):
        inventory_slx(tmp_path / "absent.slx")


def test_xml_parsing_uses_defusedxml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bandit B314 guard: ``.slx`` XML is never parsed by the stdlib parser."""
    from defusedxml import ElementTree as DefusedElementTree

    parsed: list[bytes] = []
    real_fromstring = DefusedElementTree.fromstring

    def _spy(xml: bytes, *args: object, **kwargs: object) -> object:
        parsed.append(xml)
        return real_fromstring(xml, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(DefusedElementTree, "fromstring", _spy)
    path = _write_slx(
        tmp_path / "defused.slx",
        _block("Inport", "in"),
        {"system_1.xml": _block("Reference", "Elbow", "Revolute Joint")},
    )
    inventory_slx(path)
    # Every parse went through defusedxml, including the subsystem file.
    assert parsed
    assert any(b"Elbow" in xml for xml in parsed)


def test_inventory_is_frozen_value_object(tmp_path: Path) -> None:
    path = _write_slx(tmp_path / "frozen.slx", _block("Inport", "in"))
    inventory = inventory_slx(path)
    assert isinstance(inventory, SimscapeModelInventory)
    with pytest.raises(AttributeError):
        inventory.top_level_inports = ("changed",)  # type: ignore[misc]


def test_gs3dx_slim_reproduces_dv12583_structural_blockers() -> None:
    inventory = inventory_slx(GS3DX_SLIM)
    # DV-12583: zero top-level inports, so probe torques have nowhere to go.
    assert inventory.top_level_inports == ()
    # The hand-club loop is closed by weld joints inside the model.
    assert "LeftHandOnClubForce" in inventory.weld_joint_names
    assert "RightHandOnClubForce" in inventory.weld_joint_names
    blockers = probe_blockers(inventory)
    assert any("inport" in blocker for blocker in blockers)
    assert any("weld" in blocker.lower() for blocker in blockers)
