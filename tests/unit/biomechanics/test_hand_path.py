"""Contracts for linked hand midpoint replay from explicit segment positions."""

import json
import re
import shutil
import subprocess
from dataclasses import replace
from importlib.resources import files

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.biomechanics.golf_trajectory import (
    GolfTrajectory,
    SegmentTrajectory,
)
from src.shared.python.biomechanics.hand_path import HandMarkers, hand_path

pytestmark = pytest.mark.unit
SITES = HandMarkers("a", "b", "L", "R", "P", "T", "H")


def example(
    *, frame=None, translate=None, missing=None, clock=(0.0, 0.01, 0.02, 0.035)
):
    r = np.eye(3) if frame is None else frame
    d = np.zeros(3) if translate is None else translate
    n = len(clock)
    segments = {}
    static = {
        "L": [-0.25, 0, 0.08],
        "R": [0.25, 0, 0.08],
        "P": [0, 0, 1.08],
        "T": [0, 0.1, 1.48],
        "H": [0, 0.2, 1.81],
        "a": [-0.10, 0.3, 0.68],
        "b": [0.10, 0.3, 0.68],
    }
    for name, point in static.items():
        pos = np.tile(point, (n, 1)).astype(float)
        if name in ("a", "b", "P"):
            pos[:, 0] += np.arange(n) * 0.03
        if name in ("a", "b"):
            pos[:, 2] += np.arange(n) * 0.1
        if name == "R":
            pos[2:, 1] += 0.1
        if missing is not None and missing[0] == name:
            pos[missing[1]] = np.nan
        segments[name] = SegmentTrajectory(
            name, pos @ r.T + d, np.full((n, 3, 3), np.nan)
        )
    return GolfTrajectory(
        np.array(clock),
        segments,
        "Synthetic swing",
        "lab",
        up_axis_world=r[:, 2],
        calibration_id="setup",
    )


def path(data, **kwargs):
    opts = {
        "stance_index": 0,
        "event_index": 1,
        "event": "peak",
        "window_ms": (-10, 25),
    }
    return hand_path(data, SITES, **{**opts, **kwargs})


def test_uses_one_stationary_stance_even_when_feet_move():
    p = path(example())
    assert p.stance_width_m == pytest.approx(0.50)
    assert p.gap_ms == pytest.approx(15)
    assert [s.time_ms for s in p.samples] == pytest.approx([-10, 0, 10, 25])
    s = p.samples[2]
    assert s.index == 2
    assert s.midpoint == pytest.approx([0.06, 0.30, 0.80])
    assert s.waist == pytest.approx([0.06, 0, 1.0])
    assert s.right_foot == pytest.approx([0.25, 0.1, 0])
    assert s.reach_m == pytest.approx(np.hypot(0.3, 0.2))


def test_same_coordinates_after_changing_world_axes_and_origin():
    frame = Rotation.from_euler("xyz", [46, 27, 90], degrees=True).as_matrix()
    left = path(example())
    right = path(example(frame=frame, translate=[1, 2, -4]))
    for a, b in zip(left.samples, right.samples, strict=True):
        for key in (
            "left",
            "right",
            "midpoint",
            "waist",
            "head",
            "upper",
            "left_foot",
            "right_foot",
        ):
            np.testing.assert_allclose(getattr(a, key), getattr(b, key), atol=1e-12)


def test_missing_single_hand_never_becomes_the_two_hand_center():
    p = path(example(missing=("b", 1)))
    s = p.samples[1]
    assert s.left is not None and s.right is None
    assert s.midpoint is None and s.reach_m is None
    assert p.samples[2].midpoint is not None


def test_missing_waist_blocks_only_waist_relative_measurements():
    s = path(example(missing=("P", 1))).samples[1]
    assert s.midpoint is not None
    assert s.waist is None and s.reach_m is None


def test_preserves_original_sample_indices_when_clipped():
    p = path(example(), window_ms=(0, 10))
    assert [s.index for s in p.samples] == [1, 2]
    assert (
        p.event == "peak" and p.source == "Synthetic swing" and p.calibration == "setup"
    )


def test_gap_does_not_expand_with_a_single_missing_interval():
    p = path(example(clock=[0, 0.01, 0.90, 0.91]), window_ms=(-10, 1000))
    assert p.gap_ms == pytest.approx(15)
    assert p.samples[2].time_ms == pytest.approx(890)


@pytest.mark.parametrize(
    "bad",
    [
        {"event": " "},
        {"event_index": 5},
        {"stance_index": -1},
        {"event_index": True},
        {"stance_index": 1.5},
        {"window_ms": (-1, -0.3)},
        {"window_ms": (-0.1, np.inf)},
        {"window_ms": (0, 0)},
    ],
)
def test_rejects_invalid_settings(bad):
    with pytest.raises(ValueError):
        path(example(), **bad)


@pytest.mark.parametrize("bad", [{"left": " "}, {"right": "a"}, {"waist": "T"}])
def test_requires_nonblank_distinct_site_names(bad):
    with pytest.raises(ValueError):
        replace(SITES, **bad)


def test_refuses_missing_or_degenerate_stance_or_unknown_sites():
    with pytest.raises(ValueError, match="stance"):
        path(example(missing=("R", 0)))
    with pytest.raises(ValueError, match="stance"):
        path(replace(example(), up_axis_world=np.array([1.0, 0, 0])))
    with pytest.raises(ValueError, match="unknown"):
        hand_path(
            example(),
            replace(SITES, right="unknown"),
            event="peak",
            event_index=1,
            stance_index=0,
        )


@pytest.mark.parametrize(
    "up",
    [
        pytest.param([0.0, 0.0, -1.0], id="inverted"),
        pytest.param([0.0, 1.0, 0.0], id="toe direction used as up"),
    ],
)
def test_refuses_an_up_axis_that_leaves_the_head_beside_or_below_the_feet(up):
    with pytest.raises(ValueError, match="up axis"):
        path(replace(example(), up_axis_world=np.array(up)))
    # Without a head observation at the stance the check cannot run.
    assert path(example(missing=("H", 0))).stance_width_m == pytest.approx(0.5)


def camera(label):
    """Screen positions (x right, y down) of unit right, toe and up points."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required to run the report camera")
    page = files("src.shared.python.biomechanics").joinpath("hand_report.html")
    text = page.read_text("utf-8")
    preset = re.search(rf'data-camera="([-\d,]+)">{label}<', text)
    assert preset
    body = text[text.index("function plane()") : text.index("function context(")]
    script = (
        f"const [yaw, pitch] = [{preset[1]}]; {body}"
        "const axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];"
        "console.log(JSON.stringify(axes.map(plane())));"
    )
    out = subprocess.run(
        [node, "-e", script], capture_output=True, text=True, check=True, timeout=10
    )
    return np.array(json.loads(out.stdout))


@pytest.mark.parametrize(
    ("label", "right", "toes", "up"),
    [
        ("Front", (-1, 0), (0, 0), (0, -1)),
        ("Side", (0, 0), (1, 0), (0, -1)),
        ("Top", (1, 0), (0, -1), (0, 0)),
    ],
)
def test_each_view_shows_the_named_side_of_the_golfer(label, right, toes, up):
    """A right-hander's target side is the negative of the golfer's right."""
    np.testing.assert_allclose(camera(label), [right, toes, up], atol=1e-12)


def test_the_opening_view_looks_down_on_the_golfers_front():
    right, toes, up = camera("Oblique")
    assert right[0] < 0  # The golfer faces the reader.
    assert toes[1] > 0  # The toes come nearer, so they fall down the page.
    assert up[1] < 0


def test_csv_contains_native_points_and_translations_and_keeps_gaps():
    import csv
    import io

    from src.shared.python.biomechanics.hand_report import hand_csv

    p = path(example(missing=("a", 0)))
    table = list(csv.DictReader(io.StringIO(hand_csv(p))))
    assert len(table) == 4
    assert table[0]["mid_x_m"] == table[0]["reach_m"] == ""
    assert float(table[0]["right_x_m"]) == pytest.approx(0.1)
    assert table[2]["index"] == "2"
    assert float(table[2]["mid_x_m"]) == pytest.approx(0.06)
    assert float(table[2]["relative_x_m"]) == pytest.approx(0)
    assert float(table[2]["relative_z_m"]) == pytest.approx(-0.2)
    assert float(table[2]["reach_m"]) == pytest.approx(np.hypot(0.3, 0.2))
    assert float(table[2]["offset_ms"]) == pytest.approx(10)
    assert table[2]["left_site"] == "a"


def test_csv_quotes_controlled_text_and_does_not_convert_signed_coordinates():
    import csv
    import io

    from src.shared.python.biomechanics.hand_report import hand_csv

    p = replace(path(example()), source=' =HYPERLINK("oops")', event="+test")
    row = next(csv.DictReader(io.StringIO(hand_csv(p))))
    assert row["source"].startswith("'")
    assert row["event"] == "'+test"
    assert float(row["offset_ms"]) == -10


def test_html_escapes_labels_and_embeds_native_csv_and_local_script():
    import base64
    import hashlib
    import html

    from src.shared.python.biomechanics.hand_report import hand_csv, hand_html

    p = path(example(missing=("P", 0)))
    q = replace(p, source="<img src=x>@@policy@@")
    report = hand_html([p, q], note="</script>@@study@@")
    assert "<img" not in report and "&lt;/script&gt;@@study@@" in report
    match = re.search('data-study="([^"]+)"', report)
    assert match
    data = json.loads(html.unescape(match[1]))
    assert data[1]["source"] == q.source
    assert data[0]["samples"][0]["waist"] is None
    assert base64.b64decode(data[0]["csv"]).decode() == hand_csv(p)
    digest = hashlib.sha256(
        report.split("<script>")[1].split("</script>")[0].encode()
    ).digest()
    assert "sha256-" + base64.b64encode(digest).decode() in report


def test_require_distinct_recordings_and_a_common_named_event_and_window():
    from src.shared.python.biomechanics.hand_report import hand_html

    p = path(example())
    q = replace(p, source="Other")
    later = path(example(), event_index=0)
    earlier = path(example(), event_index=3)
    for bad in (
        [],
        [p],
        [p, p],
        [p, replace(q, event="other")],
        [later, replace(earlier, source="Other")],
    ):
        with pytest.raises(ValueError):
            hand_html(bad)
