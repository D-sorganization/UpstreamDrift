"""Replaying an earlier #17211 comparison must exclude later polo details."""

from __future__ import annotations

import json
import os

import defusedxml.ElementTree as ET
import numpy as np
import pytest

pytest.importorskip("mujoco")
Image = pytest.importorskip("PIL.Image")

from docs.development.full_body_models.evidence.golfer_attire import (
    render_golfer_attire_stills as stills,
)
from tests.unit.motion_matching.test_mujoco_body_attire_17211 import _xml

pytestmark = pytest.mark.unit
BASE = {"skin", "shirt", "trousers"}
TRIM = {"collar", "collar_tip", "cuff_l", "cuff_r"}
BELT = {"belt", "buckle"}
FRONT = {"placket", "buttons"}


@pytest.mark.parametrize(
    ("stage", "before", "added"),
    [
        ("attire", BASE, set()),
        ("trim", BASE, TRIM),
        ("belt", BASE | TRIM, BELT),
        ("placket", BASE | TRIM | BELT, FRONT),
    ],
)
def test_comparison_isolates_exactly_one_stage(
    stage: str, before: set[str], added: set[str]
) -> None:
    cfg = json.loads(stills.CONFIG.with_name(f"golfer_{stage}_stills.json").read_text())
    names = BASE | TRIM | BELT | FRONT | {"crest", "crest_mark"}
    xml = (
        "<asset>"
        + "".join(
            f'<skin name="body_skin_{part}" material="plain"></skin>'
            for part in sorted(names)
        )
        + "</asset>"
    )
    for row, expected in (("before", before), ("after", before | added)):
        selected = stills._without(xml, cfg["dropped_skins"][row])
        visible = stills._stage_xml(selected, cfg)
        skins = ET.fromstring(visible).iter("skin")
        assert {s.attrib["name"].removeprefix("body_skin_") for s in skins} == expected


@pytest.mark.skipif(
    os.environ.get("MUJOCO_GL") not in {"egl", "osmesa"},
    reason="offscreen MuJoCo backend required",
)
def test_placket_close_up_is_visible_local_and_repeatable() -> None:
    cfg = json.loads(stills.CONFIG.with_name("golfer_placket_stills.json").read_text())
    xml = _xml(None)
    camera = cfg["views"]["close_up"]
    before = stills._without(xml, cfg["dropped_skins"]["before"])
    bare = stills._frames(before, cfg, camera)
    dressed = stills._frames(xml, cfg, camera)
    assert np.array_equal(dressed, stills._frames(xml, cfg, camera))
    delta = np.max(np.abs(dressed.astype(int) - bare), axis=2)
    reference = (
        stills.ROOT / cfg["output_dir"] / cfg["still_name"].format(view="close_up")
    )
    with Image.open(reference) as sheet:
        top, bottom = np.vsplit(np.asarray(sheet, dtype=int), 2)
    expected = np.max(np.abs(top - bottom), axis=2)
    # Compare changed regions, allowing small rasterizer and lighting differences.
    for name, actual, golden in zip(
        cfg["keyframes"],
        np.hsplit(delta > 12, len(cfg["keyframes"])),
        np.hsplit(expected > 12, len(cfg["keyframes"])),
        strict=True,
    ):
        union = np.count_nonzero(actual | golden)
        assert union > 0 and np.count_nonzero(actual & golden) / union > 0.7, name
