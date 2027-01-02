"""Data and document contracts for the angular-velocity direction report."""

import base64
import hashlib
import html
import json
import re
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.biomechanics.direction_report import direction_html
from src.shared.python.biomechanics.golf_trajectory import (
    GolfTrajectory,
    SegmentTrajectory,
)

pytestmark = pytest.mark.unit


def swing():
    t = np.arange(9) / 100
    members = {}
    for name, axis in (("w", "x"), ("b", "z")):
        matrix = Rotation.from_euler(axis, (t * 180)[:, None], degrees=True).as_matrix()
        matrix[2] = np.nan
        members[name] = SegmentTrajectory(name, np.zeros((9, 3)), matrix)
    return GolfTrajectory(t, members, "Driver", "world")


def render(**kwargs):
    driver = swing()
    options = {
        "trials": [(driver, 4), (replace(driver, source="Iron"), 5)],
        "pairs": {"Body": ("w", "b")},
        "event": "Manual pin",
        "max_step_ms": 12,
        "window_ms": (-30, 30),
    }
    options.update(kwargs)
    return direction_html(**options)


def unpack(page):
    return json.loads(html.unescape(re.search(r'data-model="([^"]+)"', page)[1]))


def test_window_is_inclusive_native_and_preserves_gaps():
    rows = unpack(render())["trials"]
    first = rows[0]["views"][0]
    assert [r["index"] for r in first] == list(range(1, 8))
    assert first[0]["relative_dps"] is None
    assert first[3]["angle_deg"] == pytest.approx(90)
    assert first[3]["time_ms"] == 0
    assert rows[1]["views"][0][3]["index"] == 5
    assert "rotations" not in rows[0]


def test_document_escapes_every_label_and_pins_its_inline_script():
    tag = '</script><img src="invalid" onerror="bad()">'
    page = render(
        trials=[(replace(swing(), source=tag), 4)],
        pairs={tag: ("b", "w")},
        event=tag,
        note=tag,
    )
    assert tag not in page and page.count("<script>") == 1
    body = page.split("<script>")[1].split("</script>")[0]
    token = base64.b64encode(hashlib.sha256(body.encode()).digest()).decode()
    assert "sha256-" + token in page
    assert unpack(page)["trials"][0]["source"] == tag
    assert "NaN" not in page and "innerHTML" not in page


@pytest.mark.parametrize(
    "change",
    [
        {"trials": []},
        {"pairs": {}},
        {"pairs": {"two": "wb"}},
        {"event": " "},
        {"window_ms": (1, 5)},
        {"window_ms": (-3, -2)},
        {"window_ms": (0, 0)},
        {"window_ms": (-np.inf, 100)},
        {"pairs": {"": ("w", "b")}},
        {"trials": [(swing(), 3), (swing(), 2)]},
    ],
)
def test_refuses_ambiguous_inputs(change):
    with pytest.raises(ValueError):
        render(**change)
