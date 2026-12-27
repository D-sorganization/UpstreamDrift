"""Native delivery observations and browser report contracts."""

from dataclasses import replace
from html import unescape
from importlib.resources import files
import json
import re
import shutil
import subprocess

import numpy as np
import pytest

from src.shared.python.motion_matching.delivery_strobe import (
    delivery_data,
    delivery_html,
)
from src.shared.python.motion_matching.loaders._marker_clusters import (
    CLUBHEAD_CLUSTER,
    GRIP_CLUSTER,
)
from src.shared.python.motion_matching.turn_receipt import CaptureTurnInputs
from src.shared.python.swing_comparison.events import SwingEvents

pytestmark = pytest.mark.unit


def _swing() -> CaptureTurnInputs:
    t = np.array([0, 0.09, 0.10, 0.12, 0.13, 0.15, 0.16])
    n = len(t)
    site = np.column_stack((np.zeros(n), 3 * t, 4 * t))
    markers = {k: site + [j - 1, 0, 0] for j, k in enumerate(CLUBHEAD_CLUSTER)}
    markers.update({k: site + [0, j - 1, 0.6] for j, k in enumerate(GRIP_CLUSTER)})
    markers["LAnkleOut"] = np.tile([-1.0, 0.0, 0.1], (n, 1))
    markers["RAnkleOut"] = np.tile([1.0, 0.0, 0.2], (n, 1))
    markers["LToeIn"] = np.tile([-1.05, 0.2, 0.0], (n, 1))
    markers["RToeIn"] = np.tile([1.05, 0.2, 0.0], (n, 1))
    markers["HeadTop"] = np.tile([0.0, 0.3, 1.7], (n, 1))
    return CaptureTurnInputs(t, markers, SwingEvents(0, 0, 1, 0.09, 3, 0.12, 6, 0.16))


def test_stance_and_secant_use_observed_clock() -> None:
    source = _swing()
    scene = delivery_data(source)
    assert scene.gap_ms == pytest.approx(45)
    assert scene.impact_index == 3
    now = scene.samples[3]
    assert now.index == 3 and now.time_ms == 0
    assert now.head == pytest.approx((0, 0.36, 0.33))
    assert now.grip == pytest.approx((0, 0.36, 0.93))
    assert now.span_m == pytest.approx(0.6)
    assert now.head_mps == pytest.approx(5.0)
    assert now.grip_mps == pytest.approx(5.0)
    assert scene.samples[0].head_mps is None
    assert scene.samples[1].head_mps is None
    assert scene.samples[2].time_ms == pytest.approx(-20)


def test_stance_is_invariant_to_lab_yaw_and_offset() -> None:
    s = _swing()
    rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    spun = {k: v @ rot.T + [10, 11, -3] for k, v in s.markers.items()}
    for a, b in zip(
        delivery_data(s).samples,
        delivery_data(replace(s, markers=spun)).samples,
        strict=True,
    ):
        assert a.head == pytest.approx(b.head)
        assert a.grip == pytest.approx(b.grip)


def test_missing_one_site_suppresses_its_centroid_and_next_speed_only() -> None:
    s = _swing()
    s.markers[CLUBHEAD_CLUSTER[1]][3, 2] = np.nan
    rows = delivery_data(s).samples
    assert rows[3].head is None and rows[3].grip is not None
    assert rows[3].head_mps is rows[3].span_m is None
    assert rows[4].head is not None and rows[4].head_mps is None
    assert rows[5].head_mps == pytest.approx(5)
    assert rows[4].grip_mps == pytest.approx(5)


@pytest.mark.parametrize(
    "problem",
    ["short", "clock", "impact", "stance", "missing", "shape", "infinite", "all"],
)
def test_rejects_bad_inputs(problem: str) -> None:
    s = _swing()
    if problem == "short":
        s = replace(s, t=s.t[:1])
    if problem == "clock":
        s.t[2] = s.t[1]
    if problem == "impact":
        s = replace(s, events=replace(s.events, impact_idx=8, finish_idx=9))
    if problem == "stance":
        s.markers["RAnkleOut"][:, 0] = -1.0
    if problem == "missing":
        del s.markers[GRIP_CLUSTER[0]]
    if problem == "shape":
        s.markers[GRIP_CLUSTER[0]] = np.zeros((7, 4))
    if problem == "infinite":
        s.markers[CLUBHEAD_CLUSTER[1]][1, 1] = np.inf
    if problem == "all":
        s.markers[GRIP_CLUSTER[1]][:] = np.nan
    with pytest.raises(ValueError):
        delivery_data(s)


def _swap(s: CaptureTurnInputs, left: str, right: str) -> None:
    s.markers[left], s.markers[right] = s.markers[right], s.markers[left]


@pytest.mark.parametrize(
    "problem",
    ["swapped ankles", "swapped feet", "y up", "inverted", "units", "toe", "head"],
)
def test_refuses_a_stance_that_would_mirror_or_tip_the_views(problem: str) -> None:
    s = _swing()
    if problem in ("swapped ankles", "swapped feet"):
        _swap(s, "LAnkleOut", "RAnkleOut")
    if problem == "swapped feet":
        _swap(s, "LToeIn", "RToeIn")
    turns = {
        "y up": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
        "inverted": [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
        "units": np.eye(3) * 1000,
    }
    if problem in turns:
        s = replace(
            s, markers={k: v @ np.array(turns[problem]).T for k, v in s.markers.items()}
        )
    if problem == "toe":
        s.markers["LToeIn"][0] = np.nan
    if problem == "head":
        del s.markers["HeadTop"]
    with pytest.raises(ValueError):
        delivery_data(s)


def test_stance_markers_may_drop_out_after_address() -> None:
    s = _swing()
    for key in ("LAnkleOut", "RToeIn", "HeadTop"):
        s.markers[key][1:] = np.nan
    assert delivery_data(s).samples[3].span_m == pytest.approx(0.6)


@pytest.mark.parametrize(
    ("button", "right", "toes", "up"),
    [
        ("front", (-1, 0), (0, 0), (0, -1)),
        ("end", (0, 0), (1, 0), (0, -1)),
        ("top", (1, 0), (0, -1), (0, 0)),
    ],
)
def test_each_view_shows_the_named_side_of_the_golfer(
    button: str, right: tuple, toes: tuple, up: tuple
) -> None:
    """Run the page's camera. Screen x runs right and y down. A right-hander's
    target side is the negative of the golfer's right.
    """
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required to run the report camera")
    page = files("src.shared.python.motion_matching") / "delivery_strobe.html"
    text = page.read_text(encoding="utf-8")
    angles = re.search(rf"\$\('{button}'\)\.onclick = \(\) => orbit\((.+?)\);", text)
    assert angles
    camera = text[text.index("function projection(") : text.index("function traces(")]
    script = (
        f"const [yaw, pitch] = [{angles[1]}], rows = [];"
        f"const $ = (id) => ({{ value: {{ yaw, pitch }}[id] }}); {camera}"
        "const axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];"
        "console.log(JSON.stringify(axes.map(projection(500, 500).project)));"
    )
    out = subprocess.run(
        [node, "-e", script], capture_output=True, text=True, check=True, timeout=10
    )
    np.testing.assert_allclose(json.loads(out.stdout), [right, toes, up], atol=1e-12)


def test_html_quotes_custom_names_and_preserves_gaps() -> None:
    s = _swing()
    s.markers[GRIP_CLUSTER[0]][5] = np.nan
    label = '"><script>untrusted()</script>'
    page = delivery_html({label: s})
    assert label not in page and page.count("<script>") == 1
    assert "Content-Security-Policy" in page and "sha256-" in page
    assert "https:" not in page and "NaN" not in page
    body = re.search('data-trials="([^"]+)"', page)
    assert body
    data = json.loads(unescape(body[1]))
    assert data[0]["name"] == label
    assert data[0]["samples"][5]["grip"] is None


def test_needs_one_named_trial() -> None:
    for invalid in ({}, {" ": _swing()}):
        with pytest.raises(ValueError):
            delivery_html(invalid)
