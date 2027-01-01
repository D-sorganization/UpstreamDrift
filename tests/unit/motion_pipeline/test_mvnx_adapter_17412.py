"""Unit tests for the Xsens ``.mvnx`` source adapter (#17412)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.shared.python.motion_pipeline.contracts import MarkerTrajectory
from src.shared.python.motion_pipeline.sources import (
    AdapterContractError,
    MVNXAdapter,
    detect_format,
    load_any,
)

pytestmark = pytest.mark.unit

_MINIMAL_MVNX = """<?xml version="1.0" encoding="UTF-8"?>
<mvnx version="4" xmlns="http://www.xsens.com/mvn/mvnx">
  <subject frameRate="240" label="Synth">
    <segments>
      <segment id="1" label="Pelvis"/>
      <segment id="2" label="T8"/>
    </segments>
    <frames>
      <frame type="tpose" index="-1" time="0" ms="0">
        <position>0 0 1 0 0 1.4</position>
      </frame>
      <frame type="normal" index="0" time="0" ms="0">
        <position>0.1 0.2 1.0 0.1 0.2 1.45</position>
        <orientation>1 0 0 0 1 0 0 0</orientation>
      </frame>
      <frame type="normal" index="1" time="4" ms="4">
        <position>0.12 0.21 1.01 0.12 0.21 1.46</position>
        <orientation>1 0 0 0 0.70710678 0 0 0.70710678</orientation>
      </frame>
    </frames>
  </subject>
</mvnx>
"""


def _write(tmp_path: Path, text: str, name: str = "sample.mvnx") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _write_recording(tmp_path: Path, *frame_clocks: str) -> Path:
    """Write a 240 Hz recording with one normal frame per clock-attribute string."""
    frames = "".join(
        f'<frame type="normal" index="{index}" {clock}>'
        "<position>0.1 0.2 1.0</position></frame>"
        for index, clock in enumerate(frame_clocks)
    )
    return _write(
        tmp_path,
        '<mvnx version="4"><subject frameRate="240">'
        '<segments><segment id="1" label="Pelvis"/></segments>'
        f"<frames>{frames}</frames></subject></mvnx>",
    )


def _load_timestamps(path: Path) -> list[float]:
    return [frame.timestamp for frame in MVNXAdapter().load(path).frames]


def test_supports_detect_metadata_and_load(tmp_path: Path) -> None:
    """Valid namespaced MVNX file is detected, summarized, and loaded in SI meters."""
    path = _write(tmp_path, _MINIMAL_MVNX)
    assert MVNXAdapter.supports(path)
    assert detect_format(path) is MVNXAdapter

    adapter = MVNXAdapter()
    meta = adapter.metadata(path)
    assert meta.format_name == "mvnx"
    assert meta.fps == pytest.approx(240.0)
    assert meta.frame_count == 2
    assert meta.unit_system == "meters"

    traj = load_any(path)
    assert isinstance(traj, MarkerTrajectory)
    assert len(traj.frames) == 2
    assert traj.frames[0].frame_index == 0
    assert traj.frames[0].timestamp == pytest.approx(0.0)
    assert traj.frames[1].timestamp == pytest.approx(0.004)
    assert set(traj.frames[0].markers) == {"Pelvis", "T8"}
    assert traj.frames[0].markers["Pelvis"].x == pytest.approx(0.1)
    assert traj.frames[0].markers["T8"].z == pytest.approx(1.45)
    assert traj.metadata["source_format"] == "mvnx"
    assert traj.metadata["mvnx_version"] == "4"
    assert traj.metadata["has_orientations"] is True


def test_unnamespaced_mvnx_and_non_mvnx_rejection(tmp_path: Path) -> None:
    """Unnamespaced MVNX loads; unrelated XML with .mvnx suffix is not supported."""
    plain = _MINIMAL_MVNX.replace(' xmlns="http://www.xsens.com/mvn/mvnx"', "")
    path = _write(tmp_path, plain, "plain.mvnx")
    assert MVNXAdapter.supports(path)
    traj = MVNXAdapter().load(path)
    assert len(traj.frames) == 2

    other = _write(tmp_path, "<root><child/></root>", "not_xsens.mvnx")
    assert not MVNXAdapter.supports(other)


@pytest.mark.parametrize(
    ("mutation", "pattern"),
    [
        ('frameRate="240"', 'frameRate="0"'),
        ('frameRate="240"', 'frameRate="bad"'),
        ('<segment id="2" label="T8"/>', '<segment id="2" label="Pelvis"/>'),
        ("0.1 0.2 1.0 0.1 0.2 1.45", "0.1 0.2 1.0"),
        ("0.1 0.2 1.0 0.1 0.2 1.45", "0.1 nan 1.0 0.1 0.2 1.45"),
        ("1 0 0 0 1 0 0 0", "2 0 0 0 1 0 0 0"),
        ('ms="4"', 'ms="-1"'),
        ('time="4" ms="4"', 'time="0" ms="0"'),
    ],
)
def test_load_fails_closed_on_contract_violations(
    tmp_path: Path, mutation: str, pattern: str
) -> None:
    """Invalid headers, counts, coordinates, quaternions, or timestamps raise."""
    if pattern == 'time="0" ms="0"':
        # Make second normal frame timestamp strictly earlier than first.
        text = _MINIMAL_MVNX.replace(
            'time="0" ms="0">\n        <position>0.1',
            'time="10" ms="10">\n        <position>0.1',
        )
    else:
        text = _MINIMAL_MVNX.replace(mutation, pattern, 1)
    assert text != _MINIMAL_MVNX
    path = _write(tmp_path, text)
    with pytest.raises(AdapterContractError):
        MVNXAdapter().load(path)


def test_load_counts_time_from_the_start_not_from_1970(tmp_path: Path) -> None:
    """Xsens writes the Unix time in ``ms`` and the time since the start in ``time``."""
    text = _MINIMAL_MVNX.replace('ms="0"', 'ms="1515983008686"')
    text = text.replace('ms="4"', 'ms="1515983008690"')
    traj = MVNXAdapter().load(_write(tmp_path, text))
    assert [f.timestamp for f in traj.frames] == pytest.approx([0.0, 0.004])


def test_load_accepts_a_single_normal_frame(tmp_path: Path) -> None:
    """One normal frame is a whole recording, timed from ``time`` and not ``ms``."""
    path = _write_recording(tmp_path, 'time="8" ms="1515983008694"')
    assert MVNXAdapter().metadata(path).frame_count == 1
    assert _load_timestamps(path) == pytest.approx([0.008])


def test_load_keeps_a_non_zero_start_offset(tmp_path: Path) -> None:
    """A recording trimmed to start at 500 ms is neither shifted nor rescaled."""
    path = _write_recording(
        tmp_path,
        'time="500" ms="1515983009186"',
        'time="504" ms="1515983009190"',
    )
    timestamps = _load_timestamps(path)
    assert timestamps == pytest.approx([0.5, 0.504])
    assert timestamps[1] - timestamps[0] == pytest.approx(0.004)


@pytest.mark.parametrize(
    "frame_clocks",
    [
        pytest.param(('time="0" ms="0"', 'ms="1515983008690"'), id="time-to-ms"),
        pytest.param(('time="0"', 'time=" " ms="4"'), id="time-to-blank-time"),
        pytest.param(('ms="0"', 'time="4" ms="4"'), id="ms-to-time"),
        pytest.param(('time="0"', ""), id="time-to-frame-count"),
        pytest.param(("", 'time="4"'), id="frame-count-to-time"),
        pytest.param(('time="0"', 'time="4"', 'ms="8"'), id="change-on-third-frame"),
    ],
)
def test_load_rejects_a_clock_change_mid_recording(
    tmp_path: Path, frame_clocks: tuple[str, ...]
) -> None:
    """Frames timed from different origins never share one trajectory.

    Every case moves forward in time, so only the clock check can reject it.
    """
    path = _write_recording(tmp_path, *frame_clocks)
    with pytest.raises(AdapterContractError, match="clock"):
        MVNXAdapter().load(path)


@pytest.mark.parametrize(
    ("frame_clocks", "expected_s"),
    [
        pytest.param(('ms="1000"', 'ms="1004"'), [1.0, 1.004], id="ms-only"),
        pytest.param(("", ""), [0.0, 1.0 / 240.0], id="frame-count-only"),
        pytest.param(('time="0" ms="9"', 'time="4"'), [0.0, 0.004], id="time-kept"),
    ],
)
def test_load_accepts_one_clock_throughout(
    tmp_path: Path, frame_clocks: tuple[str, ...], expected_s: list[float]
) -> None:
    """Each fallback clock still loads when every frame uses it.

    ``ms`` may come and go while ``time`` is present: it is not the clock then.
    """
    path = _write_recording(tmp_path, *frame_clocks)
    assert _load_timestamps(path) == pytest.approx(expected_s)


def test_load_rejects_time_going_back_while_unix_ms_advances(tmp_path: Path) -> None:
    """Monotonicity is judged on ``time``; a rising ``ms`` cannot hide a step back."""
    path = _write_recording(
        tmp_path,
        'time="10" ms="1515983008686"',
        'time="4" ms="1515983008690"',
    )
    with pytest.raises(AdapterContractError, match="Non-monotonic"):
        MVNXAdapter().load(path)


def test_load_preserves_irregular_forward_intervals(tmp_path: Path) -> None:
    """Jittery steps keep their recorded deltas and are not resampled to the rate."""
    path = _write_recording(
        tmp_path,
        'time="0" ms="1515983008686"',
        'time="3" ms="1515983008690"',
        'time="9" ms="1515983008694"',
        'time="13" ms="1515983008698"',
    )
    timestamps = _load_timestamps(path)
    assert timestamps == pytest.approx([0.0, 0.003, 0.009, 0.013])
    deltas = [b - a for a, b in zip(timestamps, timestamps[1:], strict=False)]
    assert deltas == pytest.approx([0.003, 0.006, 0.004])


def test_load_allows_duplicate_consecutive_timestamps(tmp_path: Path) -> None:
    """Policy: equal neighbours are kept as recorded; only a step back is an error."""
    path = _write_recording(tmp_path, 'time="4"', 'time="4"', 'time="8"')
    assert _load_timestamps(path) == pytest.approx([0.004, 0.004, 0.008])


def test_load_rejects_entity_expansion_and_missing_frames(tmp_path: Path) -> None:
    """XXE/DOCTYPE XML and frame-less MVNX fail closed with AdapterContractError."""
    xxe = (
        '<?xml version="1.0"?>'
        '<!DOCTYPE mvnx [<!ENTITY x "boom">]>'
        "<mvnx><subject frameRate='100'><segments><segment label='P'/></segments>"
        "<frames><frame type='normal' index='0' ms='0'><position>0 0 0</position></frame></frames>"
        "</subject></mvnx>"
    )
    with pytest.raises(AdapterContractError):
        MVNXAdapter().load(_write(tmp_path, xxe, "xxe.mvnx"))

    empty = (
        '<mvnx version="4"><subject frameRate="120">'
        '<segments><segment id="1" label="Pelvis"/></segments>'
        '<frames><frame type="tpose" index="-1" ms="0"><position>0 0 1</position></frame></frames>'
        "</subject></mvnx>"
    )
    with pytest.raises(AdapterContractError, match="normal"):
        MVNXAdapter().load(_write(tmp_path, empty, "empty.mvnx"))


def test_forbidden_raw_exts_includes_mvnx() -> None:
    """Receipt provenance preflight must forbid raw .mvnx capture references."""
    from scripts.ci.verify_12726_receipt_provenance import FORBIDDEN_RAW_EXTS

    assert ".mvnx" in FORBIDDEN_RAW_EXTS


def test_orientation_uses_scalar_first_and_keeps_missing_frames(tmp_path: Path) -> None:
    """A missing observation cannot turn into an identity or shift later samples."""
    import numpy as np

    xml = _MINIMAL_MVNX.replace("<orientation>1 0 0 0 1 0 0 0</orientation>", "")
    traj = MVNXAdapter().load(_write(tmp_path, xml))
    assert traj.rotations is not None
    assert traj.rotations[0] == {}
    np.testing.assert_allclose(
        traj.rotations[1]["T8"], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12
    )
    assert traj.neutral_frame is traj.calibration is None
    assert not traj.sensor_frames
    assert MVNXAdapter().load(_write_recording(tmp_path, 'time="0"')).rotations is None
