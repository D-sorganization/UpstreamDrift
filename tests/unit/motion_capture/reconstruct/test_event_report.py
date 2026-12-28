"""Offline delivery and hostile input checks for the speed-event matrix."""

from __future__ import annotations

import base64
import hashlib
import html
import json
import re
from pathlib import Path

import numpy as np
import pytest

from src.motion_capture.reconstruct.event_report import event_html, main
from src.motion_capture.reconstruct.event_review import SpeedTrial

pytestmark = pytest.mark.unit


def fixture(name: str = "One") -> SpeedTrial:
    speed = np.interp(
        np.arange(61), [0, 15, 16, 34, 43, 55, 60], [0, 0, 1, 4, 0.4, 10, 0]
    )
    return SpeedTrial.from_speed(name, np.arange(61) / 50, speed, fps=50, unit="m/s")


def payload(page: str) -> list[dict[str, object]]:
    return json.loads(html.unescape(page.split('data-trials="')[1].split('"')[0]))


def test_numeric_report_data_and_inert_labels() -> None:
    label = '"><script>bad()</script> & "'
    document = event_html([fixture(label), fixture("B")])
    assert label not in document
    assert "@@" not in document
    scripts = re.findall(r"<script>(.*?)</script>", document, flags=re.DOTALL)
    assert len(scripts) == 1
    hash_text = base64.b64encode(hashlib.sha256(scripts[0].encode()).digest()).decode()
    assert f"script-src 'sha256-{hash_text}'" in document
    assert "default-src 'none'" in document
    trials = payload(document)
    assert [item["label"] for item in trials] == [label, "B"]
    one = trials[0]
    assert one["speed"] == list(fixture().speed)
    rows = one["settings"]
    assert isinstance(rows, list)
    assert len(rows) == 40
    assert rows[22]["percent"] == 5 and rows[22]["quiet_ms"] == 150
    assert rows[22]["required"] == 8
    assert rows[22]["frames"] == {"address": 15, "top": 43, "peak": 55, "finish": 60}
    assert rows[22]["ratio"] == pytest.approx(28 / 12)


@pytest.mark.parametrize("labels", [[], ["A", "A"], [str(i) for i in range(13)]])
def test_only_distinguishable_bounded_sets(labels: list[str]) -> None:
    with pytest.raises(ValueError):
        event_html([fixture(label) for label in labels])


def test_use_timestamps_and_preserve_existing_files(tmp_path: Path) -> None:
    src = tmp_path / "private.csv"
    out = tmp_path / "study.html"
    src.write_text("time_s,speed\n2.0,0\n2.01,1\n2.02,0\n", encoding="utf-8")
    args = [str(src), "--fps", "100", "--unit", "rad/s", "--out", str(out)]
    main(args)
    first = out.read_text()
    assert payload(first)[0]["start_s"] == 2.0
    assert "private.csv" not in first
    with pytest.raises(FileExistsError):
        main(args)
    assert out.read_text() == first


@pytest.mark.parametrize(
    "data",
    [
        "speed\n0\n1\n2",
        "time_s,speed\n0,0\n0.1,3\n0.3,2",
        "time_s,speed\n0,0\n0.1,1,3\n0.2,2",
        "time_s,speed\n0,\n0.1,3\n0.2,2",
    ],
)
def test_csv_rejects_unmatched_observations(tmp_path: Path, data: str) -> None:
    src = tmp_path / "case.csv"
    src.write_text(data, encoding="utf-8")
    out = tmp_path / "review.html"
    with pytest.raises(ValueError):
        main([str(src), "--fps", "10", "--unit", "m/s", "--out", str(out)])
    assert not out.exists()
