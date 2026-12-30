"""Exercise the Preset 10 gate on synthetic 4K observations."""

from typing import Any, cast
import ast
import inspect
from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.qc import preset10_qc_gate as q

pytestmark = pytest.mark.unit

BOX = q.BBox(40, 40, 200, 100)
KEY = ("blue", "solid", "vermilion", "dashed", "circled_L", "diamond_R")
STYLE = q.EncodingStyle(*KEY, "arc", "lever", 3, 18, 4.5)
V = q.VectorOverlay(
    "v", "ztcf", "left_hand", "torque_couple", (40, 40), (200, 100), BOX
)
L = q.LabelBox("l", "Impact", BOX, 24, 4.5)
PARTS = dict.fromkeys(("clubhead", "shaft", "grip"), BOX)
PANELS = tuple(
    q.PanelObservation(i, 120, q.BBox(0, 0, 960, 1080), PARTS, (V,), (L,))
    for i in q.PANEL_IDS
)
FRAME = q.FrameQCInput("video", "video_frame", 3840, 2160, 120, PANELS, STYLE)
STILL = replace(FRAME, artifact_id="impact", artifact_kind="keypoint_still")


def test_gate() -> None:
    report = q.evaluate_preset10_qc_gate([FRAME], [STILL])
    assert report.passed and not report.blocking_codes
    crossing = replace(V, vector_id="w", start_xy=(40, 100), end_xy=(200, 40))
    bad = replace(
        PANELS[0],
        frame_id=121,
        club_parts={"grip": q.BBox(1, 2, 30, 40)},
        vectors=(V, crossing),
        labels=(L, replace(L, bbox=q.BBox(0, 0, 50, 50), font_size_px=23)),
    )
    style = replace(
        STYLE,
        zvcf_style="solid",
        torque_couple_style="lever",
        line_width_px=1,
        contrast_ratio=2,
    )
    broken = replace(FRAME, panels=(bad, *PANELS[1:]), encoding=style)
    report = q.evaluate_preset10_qc_gate([broken], [STILL])
    assert not report.passed and report.frame_results[1].passed
    codes = """FRAME_ID_DESYNC CLUB_PART_MISSING CLUB_FRAMING_CLIPPED LABEL_OVERLAP
    LABEL_CLIPPED VECTOR_OVERLAP ENCODING_INDISTINCT MOMENT_TYPE_INDISTINCT
    LEGIBILITY_BELOW_THRESHOLD"""
    assert report.blocking_codes == tuple(sorted(codes.split()))


@pytest.mark.parametrize(
    ("frame", "code"),
    [
        (replace(FRAME, image_width=True), "BOOL_NOT_NUMERIC"),
        (replace(FRAME, image_height=cast(Any, np.bool_(False))), "BOOL_NOT_NUMERIC"),
        (replace(FRAME, image_width=1920), "INVALID_4K_DIMENSIONS"),
        (replace(FRAME, panels=PANELS[:-1]), "INVALID_PANEL_SET"),
        (replace(FRAME, panels=(*PANELS[:-1], PANELS[0])), "INVALID_PANEL_SET"),
    ],
)
def test_contract(frame: q.FrameQCInput, code: str) -> None:
    with pytest.raises(q.Preset10QCGateError) as exc:
        q.evaluate_frame_qc(frame)
    assert exc.value.code == code


def test_geometry_and_cycles() -> None:
    for x in (float("nan"), float("inf"), 10**400):
        with pytest.raises(q.Preset10QCGateError) as exc:
            bad = replace(PANELS[0], club_parts={"grip": q.BBox(0, 0, x, 10)})
            q.evaluate_frame_qc(replace(FRAME, panels=(bad, *PANELS[1:])))
        assert exc.value.code == "INVALID_BBOX"
    data: dict[str, object] = {}
    data["self"] = data
    with pytest.raises(q.Preset10QCGateError) as exc:
        q.evaluate_frame_qc(replace(FRAME, metadata=data))
    assert exc.value.code == "CYCLIC_OR_DEEP_PAYLOAD"


def test_runtime_guards() -> None:
    for node in ast.walk(ast.parse(inspect.getsource(q))):
        assert not isinstance(node, ast.Assert)
        assert not isinstance(node, ast.Name) or node.id != "print"
