"""Geometry, clock and report contracts for an unsigned orientation replay."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.biomechanics.golf_trajectory import (
    GolfTrajectory,
    SegmentTrajectory,
)
from src.shared.python.biomechanics.orientation_replay import (
    OrientationView,
    orientation_trace,
)

pytestmark = pytest.mark.unit
ARM = OrientationView("arm")
RELATIVE = OrientationView("arm", "base")


def rotations(angles):
    angles = np.asarray(angles, dtype=float).reshape(-1, 1)
    return Rotation.from_euler("z", angles, degrees=True).as_matrix()


def trial(arm, base=None, *, clock=None, label="Swing"):
    times = np.arange(len(arm)) / 100 if clock is None else np.asarray(clock)
    raw = {"arm": arm}
    if base is not None:
        raw["base"] = base
    segments = {
        key: SegmentTrajectory(key, np.full((len(times), 3), np.nan), poses)
        for key, poses in raw.items()
    }
    return GolfTrajectory(times, segments, label, "lab", calibration_id="rig A")


def test_shortest_change_has_no_sign_or_turn_count():
    swing = trial(rotations([-25, 0, 90, 180, 250, 360]))
    trace = orientation_trace(swing, ARM, 1)
    assert trace.anchor_ms == 0
    assert trace.time_ms == pytest.approx([-10, 0, 10, 20, 30, 40])
    assert trace.degrees == pytest.approx([25, 0, 90, 180, 110, 0])
    assert trace.reason is None


def test_relative_frame_removes_base_motion_before_referencing():
    base = Rotation.from_euler(
        "xy", [[10, 2], [14, 8], [17, 12]], degrees=True
    ).as_matrix()
    arm = base @ rotations([15, 25, 40])
    swing = trial(arm, base)
    assert orientation_trace(swing, RELATIVE, 1).degrees == pytest.approx([10, 0, 15])
    rigid = trial(base @ rotations([45])[0], base)
    assert orientation_trace(rigid, RELATIVE, 1).degrees == pytest.approx([0, 0, 0])


@pytest.mark.parametrize("view", [ARM, RELATIVE])
def test_changing_coordinates_and_independent_fixed_mounts_preserves_trace(view):
    rng = np.random.default_rng(17621)
    base, arm = [Rotation.random(23, random_state=rng).as_matrix() for _ in range(2)]
    lab, m1, m2 = Rotation.random(3, random_state=rng).as_matrix()
    original = trial(arm, base)
    other = trial(lab @ arm @ m1, lab @ base @ m2)
    a = orientation_trace(original, view, 8, anchor_ms=-30)
    b = orientation_trace(other, view, 8, anchor_ms=-30)
    np.testing.assert_allclose(a.degrees, b.degrees, atol=1e-10)


def test_missing_pose_is_a_gap_and_missing_anchor_disables_its_trace():
    base = rotations([0, 10, 25])
    base[1] = np.nan
    swing = trial(rotations([10, 20, 40]), base)
    trace = orientation_trace(swing, RELATIVE, 0)
    assert trace.degrees[1] is None
    assert trace.degrees[2] == pytest.approx(5)
    missing = orientation_trace(swing, RELATIVE, 1)
    assert missing.reason and "missing" in missing.reason.lower()
    assert missing.degrees == (None, None, None)
    assert orientation_trace(swing, ARM, 1).degrees == pytest.approx([10, 0, 20])


def test_anchor_uses_native_time_reports_actual_sample_and_never_spans_dropouts():
    swing = trial(rotations([0, 1, 2, 8, 9]), clock=[0, 0.01, 0.02, 0.08, 0.09])
    trace = orientation_trace(swing, ARM, 1, anchor_ms=5)
    assert trace.anchor_ms == pytest.approx(0)
    assert trace.max_gap_ms == pytest.approx(15)
    assert trace.degrees == pytest.approx([1, 0, 1, 7, 8])
    for requested in (40, 90, -11):
        unavailable = orientation_trace(swing, ARM, 1, anchor_ms=requested)
        assert unavailable.reason and unavailable.anchor_ms is None


def test_window_clips_samples_without_fabricating_endpoints():
    swing = trial(rotations([5, 8, 12, 9, 2]))
    trace = orientation_trace(swing, ARM, 2, window_ms=(-11, 10))
    assert trace.time_ms == pytest.approx([-10, 0, 10])
    assert trace.degrees == pytest.approx([4, 0, 3])


@pytest.mark.parametrize("index", [True, -1, 3, 1.4])
def test_event_must_be_an_observed_index(index):
    with pytest.raises(ValueError, match="event"):
        orientation_trace(trial(rotations([1, 5, 9])), ARM, index)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window_ms": (10, 20)},
        {"window_ms": (0, 0)},
        {"window_ms": (-10, np.inf)},
        {"anchor_ms": np.nan},
        {"window_ms": (-10, 10), "anchor_ms": -20},
    ],
)
def test_reject_invalid_windows(kwargs):
    with pytest.raises(ValueError):
        orientation_trace(trial(rotations([0, 20])), ARM, 0, **kwargs)


@pytest.mark.parametrize("names", [("arm", "arm"), (" ", None), ("arm", "")])
def test_require_distinct_named_frames(names):
    with pytest.raises(ValueError):
        OrientationView(*names)


def test_unavailable_segment_has_no_fallback():
    missing = orientation_trace(trial(rotations([10, 11])), RELATIVE, 0)
    assert "base" in missing.reason
    assert missing.degrees == (None, None)


def test_report_escapes_names_and_keeps_source_clocks_and_setup():
    import base64
    import hashlib
    import html
    import json
    import re

    from src.shared.python.biomechanics.orientation_report import orientation_html

    name = "</script><img src=x>@@policy@@"
    first = trial(rotations([60, 70, 90]), label=name)
    second = trial(rotations([30, 20, 10]), clock=[0, 0.011, 0.022], label="Two")
    page = orientation_html(
        [(first, 1), (second, 1)],
        {"Arm": ARM, "On base": RELATIVE},
        event="<release>",
        anchors_ms=(0, -10),
        note="@@event@@",
    )
    assert "<img" not in page and "<release>" not in page
    assert "@@event@@" in page
    script = page.split("<script>")[1].split("</script>")[0]
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    assert "sha256-" + digest in page and "connect-src" in page
    match = re.search(r'data-study="([^"]+)"', page)
    assert match
    data = json.loads(html.unescape(match[1]))
    assert data["views"] == ["Arm", "On base"]
    one, two = data["trials"]
    assert one["source"] == name and two["calibration"] == "rig A"
    assert two["traces"][0][1]["anchor_ms"] == pytest.approx(-11)
    assert one["traces"][1][0]["reason"]
    assert one["traces"][1][0]["degrees"] == [None] * 3


@pytest.mark.parametrize(
    "change",
    [
        {"event": ""},
        {"views": {}},
        {"views": {" ": ARM}},
        {"anchors_ms": ()},
        {"anchors_ms": (0, 0)},
        {"trials": []},
        {"copies": 2},
    ],
)
def test_report_rejects_ambiguous_studies(change):
    from src.shared.python.biomechanics.orientation_report import orientation_html

    swing = trial(rotations([40, 70]))
    params = {
        "trials": [(swing, 1)] * change.pop("copies", 1),
        "views": {"Arm": ARM},
        "event": "Peak",
    }
    with pytest.raises(ValueError):
        orientation_html(**{**params, **change})
