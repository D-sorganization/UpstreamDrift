"""Offline report and C3D command contracts for observed rotation components."""

import base64
import hashlib
import html
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import pytest

from src.shared.python.motion_matching import club_rotation_report as report
from src.shared.python.motion_matching.loaders._marker_clusters import (
    CLUBHEAD_CLUSTER,
    GRIP_CLUSTER,
)

pytestmark = pytest.mark.unit


def _record():
    """Static reference triangle with one dropout and no inferred impact."""
    t = 2 + np.arange(9) / 200
    head = np.broadcast_to(np.eye(3), (len(t), 3, 3)).copy()
    grip = head - [0, 0, 1]
    head[3, 0] = np.nan
    return t, grip, head


def _unpack(page):
    """Read only the data attribute used by the offline script."""
    match = re.search(r'data-trial="([^"]*)"', page)
    assert match
    return json.loads(html.unescape(match[1]))


def test_escaping_and_csp_and_no_invalid_json_numbers():
    t, g, h = _record()
    title = '<img src=x onerror="1"> & "test" </script> @@digest@@'
    document = report.rotation_html(t, g, h, title=title, sample=6)
    assert "<img src=x" not in document and document.count("</script>") == 1
    script = document.split("<script>")[1].split("</script>")[0]
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode("ascii")
    assert "sha256-" + digest in document and "default-src 'none'" in document
    data = _unpack(document)
    assert data["title"] == title and data["sample"] == 6 and data["reference"] == 0
    assert "NaN" not in document.split('data-trial="')[1].split('"')[0]
    assert len(data["rows"]) == len(t)
    np.testing.assert_allclose([row[0] for row in data["rows"]], t)
    assert data["rows"][3][1:] == [None] * 6
    assert data["rows"][2][4:] == [None] * 3
    np.testing.assert_allclose(data["rows"][2][1:4], 0, atol=1e-10)
    assert data["stepLimit"] == pytest.approx(0.0075)


@pytest.mark.parametrize("invalid", [True, 1.0, -1, 0, 2, 3, 8, 9])
def test_manual_selection_must_be_an_observed_pair(invalid):
    with pytest.raises(ValueError, match="sample"):
        report.rotation_html(*_record(), sample=invalid)


def test_default_selects_an_observed_sample_and_preserves_gaps():
    data = _unpack(report.rotation_html(*_record()))
    assert data["sample"] in {1, 5, 6, 7}
    with pytest.raises(ValueError, match="title"):
        report.rotation_html(*_record(), title=" ")


def _mock_reader(monkeypatch, units="m", duplicate=False):
    """Act like the shared C3D reader without requiring an optional dependency."""

    def read(path, names):
        assert Path(path).name == "private-name.c3d"
        t, grip, head = _record()
        sites = (*GRIP_CLUSTER, *CLUBHEAD_CLUSTER)
        assert set(names) == set(sites)
        labels = list(sites)
        if duplicate:
            labels.append(labels[0])
        meta = SimpleNamespace(marker_labels=labels, units=units)
        points = np.concatenate([grip, head], axis=1)
        return meta, t, {key: points[:, i] for i, key in enumerate(sites)}

    monkeypatch.setattr(report, "read_c3d_marker_arrays", read)


def test_command_writes_new_file_only_and_omits_path(monkeypatch, tmp_path):
    _mock_reader(monkeypatch)
    output = tmp_path / "rotation.html"
    args = ["private-name.c3d", str(output), "--sample", "6"]
    report.main(args)
    page = output.read_text("utf-8")
    assert _unpack(page)["sample"] == 6 and "private-name" not in page
    with pytest.raises(SystemExit):
        report.main(args)
    assert output.read_text("utf-8") == page


@pytest.mark.parametrize("units,duplicate", [("", False), ("m", True)])
def test_rejects_ambiguous_recordings_before_writing(
    units, duplicate, monkeypatch, tmp_path
):
    _mock_reader(monkeypatch, units, duplicate)
    out = tmp_path / "reject.html"
    with pytest.raises(SystemExit):
        report.main(["private-name.c3d", str(out)])
    assert not out.exists()
