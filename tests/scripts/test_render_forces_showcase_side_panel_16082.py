"""The showcase exposes the grip-hub side panel on its grip clips (#16082)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from scripts import render_forces_showcase as rfs
from src.tools.native_viewer_export.side_panel_compositor import SidePanelConfig
from tests.scripts.test_render_forces_showcase import _plan

pytestmark = pytest.mark.unit


def _args(*extra: str) -> list[str]:
    return ["--swing", "d=x.npz", *extra]


def test_side_panel_is_off_unless_asked() -> None:
    assert rfs.build_parser().parse_args(_args()).side_panel is None
    plan = _plan(tuple(rfs.CLIP_KINDS))
    assert all(rfs.settings_for(plan, k).side_panel is None for k in rfs.CLIP_KINDS)


def test_the_panel_rides_only_on_the_grip_clip() -> None:
    """It charts the grip wrench, so only ``club_forces`` (``--grip``) gets it."""
    plan = replace(_plan(tuple(rfs.CLIP_KINDS)), side_panel=SidePanelConfig())
    assert rfs.settings_for(plan, "club_forces").side_panel == SidePanelConfig()
    assert rfs.settings_for(plan, "grf").side_panel is None
    assert rfs.settings_for(plan, "clean").side_panel is None


def test_plan_parses_default_or_series_and_rejects_unknown(tmp_path: Path) -> None:
    bundle = tmp_path / "b.npz"
    bundle.write_bytes(b"x")
    argv = ["--swing", f"d={bundle}", "--out", str(tmp_path / "o")]
    parse = rfs.build_parser().parse_args
    plan = rfs.plan_from_args(parse([*argv, "--side-panel", "default"]))
    assert plan.side_panel == SidePanelConfig()
    picked = rfs.plan_from_args(parse([*argv, "--side-panel", "force_isp_about"]))
    assert picked.side_panel.series == ("force_isp_about",)
    with pytest.raises(ValueError):
        rfs.plan_from_args(parse([*argv, "--side-panel", "not_a_series"]))


def test_manifest_records_the_panel_or_why_it_is_missing(tmp_path: Path) -> None:
    from src.tools.native_viewer_export.core import ExportResult

    bundle = tmp_path / "b.npz"
    bundle.write_bytes(b"x")
    record = {"kind": "side_panel", "selected": ["force_isp_in"]}

    def fake_runner(job, settings, **_kw):  # noqa: ANN001, ANN202
        panel = record if settings.side_panel is not None else None
        return [ExportResult("mujoco", {}, 3, side_panel=panel)]

    argv = ["--swing", f"d={bundle}", "--out", str(tmp_path / "o")]
    plan = rfs.plan_from_args(
        rfs.build_parser().parse_args([*argv, "--side-panel", "default"])
    )
    manifest = json.loads(rfs.run_showcase(plan, runner=fake_runner).read_text())
    by_kind = {c["kind"]: c for c in manifest["clips"]}
    assert by_kind["club_forces"]["side_panel"] == record
    assert "side_panel" not in by_kind["grf"] and "side_panel" not in by_kind["clean"]
    assert manifest["side_panel"] == SidePanelConfig().to_mapping()
