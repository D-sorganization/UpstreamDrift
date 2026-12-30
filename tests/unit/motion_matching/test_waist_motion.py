"""A calibrated synthetic stance separates marker rotation from translation."""

from __future__ import annotations

import csv
from dataclasses import replace
from io import StringIO
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.biomechanics.stance_frame import stance_frame
from src.shared.python.motion_matching import waist_motion as waist_module
from src.shared.python.motion_matching.tour_capture_contract import load_tour_capture
from src.shared.python.motion_matching.turn_receipt import CaptureTurnInputs
from src.shared.python.motion_matching.waist_motion import (
    capture_waist_motion,
    waist_csv,
    waist_motion,
)
from src.shared.python.swing_comparison.events import SwingEvents

pytestmark = pytest.mark.unit


def stance():
    t = np.arange(7) / 10
    events = SwingEvents(1, 0.1, 3, 0.3, 5, 0.5, 6, 0.6)
    markers = {
        name: np.tile(xyz, (len(t), 1)).astype(float)
        for name, xyz in {
            "LAnkleOut": [-0.20, 0, 0.02],
            "RAnkleOut": [0.20, 0, 0],
            "LToeIn": [-0.23, 0.19, 0],
            "RToeIn": [0.24, 0.18, 0],
            "HeadTop": [0, 0, 1.7],
        }.items()
    }
    travel = (np.arange(len(t)) - 1)[:, None] * [0.022, -0.017, 0.005]
    for key, x in (("WaistLeft", -0.12), ("WaistRight", 0.12)):
        markers[key] = travel + [x, 0, 0.95]
    for key, x in (("WaistLBack", -0.07), ("WaistRBack", 0.07)):
        markers[key] = travel + [x, -0.10, 0.91]
    return CaptureTurnInputs(t, markers, events)


def test_waist_uses_the_shared_stance_helper_without_a_private_adapter() -> None:
    assert waist_module.stance_frame is stance_frame
    assert "_stance" not in vars(waist_module)


def test_csv_uses_the_shared_address_frame_for_both_pairs() -> None:
    source = stance()
    address = source.events.address_idx
    markers = source.markers
    # Only the address sample faces along negative world X.
    markers["LAnkleOut"][address] = [0, -0.3, 0.02]
    markers["RAnkleOut"][address] = [0, 0.3, 0]
    markers["LToeIn"][address] = [-0.2, -0.3, 0]
    markers["RToeIn"][address] = [-0.2, 0.3, 0]
    rows = list(csv.DictReader(StringIO(waist_csv(waist_motion(source)))))
    assert len(rows) == 5
    for step, row in enumerate(rows):
        assert float(row["stance_mm"]) == pytest.approx(600)
        for pair in ("side", "rear"):
            actual = [
                float(row[f"{pair}_{axis}_mm"]) for axis in ("right", "toes", "up")
            ]
            assert actual == pytest.approx([-17 * step, -22 * step, 5 * step])


def test_projects_on_fixed_horizontal_ankle_line_from_address_to_impact():
    source = stance()
    source.markers["RAnkleOut"][3:] += 1
    motion = waist_motion(source)
    assert motion.width_mm == pytest.approx(400)
    assert motion.address == 1 and motion.top == 3 and motion.impact == 5
    assert motion.time_s == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5])
    for path in (motion.side_mm, motion.rear_mm):
        np.testing.assert_allclose(
            np.asarray(path, dtype=float),
            np.arange(5)[:, None] * [22, -17, 5],
            atol=1.0e-9,
        )


@pytest.mark.parametrize("angle", [0.1, -1.7, np.pi])
def test_unchanged_by_yaw_and_origin(angle):
    source = stance()
    c, s = np.cos(angle), np.sin(angle)
    for xyz in source.markers.values():
        xyz[:] = xyz @ [[c, s, 0], [-s, c, 0], [0, 0, 1]] + [1.2, 5.7, -14]
    motion = waist_motion(source)
    assert motion.side_mm[-1] == pytest.approx([88, -68, 20])


def test_turning_in_place_changes_rear_midpoint_even_without_side_translation():
    source = stance()
    turn = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    for key, xyz in source.markers.items():
        if key.startswith("Waist"):
            xyz[5] = xyz[1] @ turn
    motion = waist_motion(source)
    assert motion.side_mm[-1] == pytest.approx([0, 0, 0])
    assert motion.rear_mm[-1] == pytest.approx([100, 100, 0])


def test_gaps_stay_local_and_keep_their_frame_and_timestamp_in_csv():
    source = stance()
    source.markers["WaistRight"][5, 0] = np.nan
    source.markers["WaistRBack"][3, 1] = np.nan
    motion = waist_motion(source)
    assert motion.side_mm[-1] is None and motion.rear_mm[2] is None
    rows = list(csv.DictReader(StringIO(waist_csv(motion))))
    assert len(rows) == 5
    assert [row["event"] for row in rows] == [
        "address",
        "",
        "top",
        "",
        "estimated impact",
    ]
    assert rows[-1]["side_right_mm"] == rows[-1]["side_up_mm"] == ""
    assert float(rows[-1]["rear_toes_mm"]) == pytest.approx(-68)
    assert rows[2]["frame"] == "3"
    assert float(rows[2]["impact_ms"]) == pytest.approx(-200)
    assert float(rows[0]["stance_mm"]) == pytest.approx(400)


def test_unsupported_pair_has_no_implicit_surrogate_or_rebased_address():
    source = stance()
    del source.markers["WaistLeft"]
    assert all(value is None for value in waist_motion(source).side_mm)
    source.markers["WaistRBack"][1] = np.nan
    with pytest.raises(ValueError, match="address"):
        waist_motion(source)


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("RAnkleOut", [-0.2, 0, 0.1]),
        ("LToeIn", [0, -0.1, 0]),
        ("HeadTop", [0, 0, -1]),
        ("RToeIn", [np.nan, 0, 0]),
    ],
)
def test_refuses_ambiguous_stance(name, bad):
    source = stance()
    source.markers[name][1] = bad
    with pytest.raises(ValueError):
        waist_motion(source)


def test_rejects_clock_or_event_mismatch():
    source = stance()
    for invalid in [
        replace(source, t=source.t[::-1]),
        replace(source, events=replace(source.events, top_time=0.31)),
        replace(source, events=replace(source.events, top_idx=1, top_time=0.1)),
        replace(source, events=replace(source.events, top_idx=2.5)),
    ]:
        with pytest.raises(ValueError):
            waist_motion(invalid)


@pytest.mark.parametrize(
    ("club", "events"), [("Driver", (76, 397, 475)), ("Iron", (68, 394, 478))]
)
def test_bundled_capture_uses_receipt_events_and_respects_validity_mask(club, events):
    pytest.importorskip("ezc3d")
    path = Path(__file__).resolve().parents[3] / "data" / f"C3D_TA_{club}.c3d"
    capture = load_tour_capture(path)
    motion = capture_waist_motion(capture)
    assert (motion.address, motion.top, motion.impact) == events
    assert len(motion.time_s) == events[-1] - events[0] + 1
    mask = capture.valid.copy()
    mask[events[1], capture.index("WaistLeft")] = False
    gap = capture_waist_motion(replace(capture, valid=mask))
    assert gap.side_mm[events[1] - events[0]] is None
    assert gap.rear_mm == motion.rear_mm
    mask = capture.valid.copy()
    mask[
        :, [k for k, name in enumerate(capture.labels) if name.startswith("Marker_2:")]
    ] = False
    with pytest.raises(ValueError, match="club"):
        capture_waist_motion(replace(capture, valid=mask))


def test_report_round_trip_preserves_gaps_and_does_not_execute_user_text():
    import base64
    import json
    import re
    from html import unescape

    from src.shared.python.motion_matching.waist_report import waist_html

    subject = stance()
    subject.markers["WaistLeft"][4] = np.nan
    a, b = waist_motion(subject), waist_motion(stance())
    hostile = '</script><img src=x onerror="alert(1)">'
    html = waist_html({hostile: a, "B": b}, title=hostile, note=hostile)
    assert "<img" not in html and html.count("<script") == 1
    assert "Content-Security-Policy" in html and "script-src 'sha256-" in html
    assert "WaistLeft" in html and "WaistRBack" in html
    data = re.search('data-replays="([^"]+)"', html)
    assert data
    trials = json.loads(unescape(data[1]))
    assert [trial["name"] for trial in trials] == [hostile, "B"]
    assert trials[0]["side_mm"][3] is None
    assert trials[1]["rear_mm"][-1] == pytest.approx([88, -68, 20])
    assert base64.b64decode(trials[0]["csv"]).decode() == waist_csv(a)
    assert "NaN" not in html


def test_empty_or_ambiguous_names_rejected():
    from src.shared.python.motion_matching.waist_report import waist_html

    with pytest.raises(ValueError):
        waist_html({})
    with pytest.raises(ValueError):
        waist_html({"  ": waist_motion(stance())})


def test_cli_writes_anonymous_local_reports_and_never_overwrites(tmp_path):
    from src.shared.python.motion_matching.waist_report import main

    pytest.importorskip("ezc3d")
    path = Path(__file__).resolve().parents[3] / "data" / "C3D_TA_Driver.c3d"
    out = tmp_path / "review.html"
    args = [str(path), str(out)]
    main(args)
    html = out.read_text(encoding="utf-8")
    assert str(path) not in html and path.name not in html
    assert "data-replays" in html
    with pytest.raises(FileExistsError):
        main(args)
    with pytest.raises(ValueError, match="html"):
        main([str(path), str(tmp_path / "x.bin")])


def test_script_hash_matches_browser_source_and_embedded_tokens_are_literal():
    import base64
    import hashlib
    import re

    from src.shared.python.motion_matching.waist_report import waist_html

    html = waist_html({"One": waist_motion(stance())}, title="@@recordings@@")
    assert "<title>@@recordings@@</title>" in html
    script = re.search(r"<script>(.*?)</script>", html, flags=re.DOTALL)
    assert script is not None
    digest = base64.b64encode(hashlib.sha256(script[1].encode()).digest()).decode()
    assert f"script-src 'sha256-{digest}'" in html
    assert 'id="scale"' in html
    assert 'value="shared"' in html


def test_nonuniform_samples_keep_address_relative_positions_and_actual_times():
    source = stance()
    source.t[2] = 0.128
    report = waist_motion(source)
    assert report.time_s[1] == pytest.approx(0.128)
    assert report.side_mm[1] == pytest.approx([22, -17, 5])
    assert report.time_s[-1] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "bad",
    [
        {"width_mm": -1},
        {"side_mm": ()},
        {"impact": 2},
        {"time_s": (0.1, 0.2, 0.2, 0.4, 0.5)},
        {"rear_mm": ((np.nan, 0, 0),) * 5},
        {"side_mm": (None, (1, 2, 3), None, None, None)},
    ],
)
def test_no_inconsistent_paths_in_the_public_result(bad):
    with pytest.raises(ValueError):
        replace(waist_motion(stance()), **bad)


def test_cli_reads_y_up_millimetre_trc(tmp_path):
    from src.shared.python.motion_matching.trc_io import write_trc
    from src.shared.python.motion_matching.waist_report import main

    pytest.importorskip("ezc3d")
    path = Path(__file__).resolve().parents[3] / "data" / "C3D_TA_Iron.c3d"
    capture = load_tour_capture(path)
    trc = write_trc(
        capture, tmp_path / "example.trc", rate_hz=capture.rate_hz, units="mm"
    )
    report = tmp_path / "example.html"
    main([str(trc), str(report), "--label", "Reference iron"])
    assert "Reference iron" in report.read_text(encoding="utf-8")
