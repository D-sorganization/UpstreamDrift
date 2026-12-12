"""Tests for the contact-run MJCF guard and driver head report (#16547)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from src.shared.python.showcase import contact_guard as cg
from src.shared.python.showcase import mjcf_guard as mg

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
DRIVER = ROOT / "assets" / "club_heads" / "driver-head-460cc.xml"
VISUAL = '<geom name="head" type="mesh" mesh="m" contype="0" conaffinity="0"/>'


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "model.xml"
    path.write_text(text, encoding="utf-8")
    return path


def _model(tmp_path: Path, worldbody: str, extra: str = "") -> Path:
    text = f"<mujoco><worldbody>{worldbody}</worldbody>{extra}</mujoco>\n"
    return _write(tmp_path, text)


def test_visual_only_model_is_rejected(tmp_path: Path) -> None:
    path = _model(tmp_path, f'<body name="club">{VISUAL}</body>')
    with pytest.raises(cg.ContactModelError, match="contype=0.*head"):
        cg.require_contact_geometry(path)


def test_visual_only_from_default_class_is_rejected(tmp_path: Path) -> None:
    text = (
        '<mujoco><default><default class="visual">'
        '<geom type="mesh" contype="0" conaffinity="0"/></default></default>'
        '<worldbody><body name="club">'
        '<geom name="head" type="mesh" mesh="m" class="visual"/>'
        "</body></worldbody></mujoco>\n"
    )
    with pytest.raises(cg.ContactModelError, match="contype=0"):
        cg.require_contact_geometry(_write(tmp_path, text))


def test_explicit_pair_allows_visual_only_geoms(tmp_path: Path) -> None:
    pair = '<contact><pair geom1="a" geom2="b" condim="6"/></contact>'
    geoms = VISUAL + '<geom name="pad" type="sphere" size="0.01" contype="0"/>'
    cg.require_contact_geometry(
        _model(tmp_path, f'<body name="club">{geoms}</body>', pair)
    )


def test_disabled_stock_contact_allows_visual_only_geoms(tmp_path: Path) -> None:
    option = '<option><flag contact="disable"/></option>'
    cg.require_contact_geometry(_model(tmp_path, f"<body>{VISUAL}</body>", option))


def test_active_collision_mask_is_accepted(tmp_path: Path) -> None:
    geom = '<geom name="ball" type="sphere" size="0.02" contype="1"/>'
    cg.require_contact_geometry(_model(tmp_path, f"<body>{geom}</body>"))


def test_text_input_is_checked() -> None:
    with pytest.raises(cg.ContactModelError, match="contype=0"):
        cg.require_contact_geometry(f"<mujoco><worldbody>{VISUAL}</worldbody></mujoco>")


def test_include_tree_holds_are_preserved(tmp_path: Path) -> None:
    held = "assets/club_heads/driver-head-460cc.xml"
    _write(tmp_path, f'<mujoco><include file="{held}"/></mujoco>\n')
    with pytest.raises(mg.HeldAssetError, match="driver-head-460cc"):
        cg.require_contact_geometry(tmp_path / "model.xml")
    hand = '<mujoco><worldbody><body name="left_hand"><geom type="capsule"/></body></worldbody></mujoco>\n'
    with pytest.raises(mg.ProceduralHandError, match="capsule"):
        cg.require_contact_geometry(_write(tmp_path, hand))


def test_report_driver_head_geometry_is_read_only_and_measured() -> None:
    """The held head measures ~505 cc and the sampled hull leaves it proud.

    Both are reported, not fixed: ``driver-head-460cc.xml`` is held (#16387),
    so the test pins what the pinned assets actually measure.
    """
    before = hashlib.sha256(DRIVER.read_bytes()).hexdigest()
    report = cg.report_club_head_geometry(DRIVER)
    assert hashlib.sha256(DRIVER.read_bytes()).hexdigest() == before
    assert report.visual_volume_m3 == pytest.approx(5.055064887793907e-4, rel=1e-6)
    assert report.collision_volume_m3 == pytest.approx(5.049751169578987e-4, rel=1e-6)
    assert report.max_protrusion_m == pytest.approx(3.5610885392623366e-3, rel=1e-2)
