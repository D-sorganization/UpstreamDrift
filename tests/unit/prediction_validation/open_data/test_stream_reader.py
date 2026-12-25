"""Stream reader mechanics and refusals (MPL-8, #17183).

Every HDF5 file here is written by the test. ``ASSUMED_FIXTURE_MAPPING`` is an
invented layout: the published MultiSenseGolf layout is not documented in this
repository, and nothing in this module is evidence of what it looks like.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.motion_datasets.multisense_contract import MultiSenseEventsV1
from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.open_data.outcomes import swing_unit_id
from src.shared.python.prediction_validation.open_data.stream_reader import (
    EventSource,
    StreamKeyMapping,
    audit_stream_layout,
    compare_layout,
    read_swing_stream,
    stream_content_digest,
    stream_unit_id,
)

pytestmark = pytest.mark.unit
h5py = pytest.importorskip("h5py")

# ASSUMPTION for testing the reader's mechanics only; NOT the published layout.
ASSUMED_FIXTURE_MAPPING = StreamKeyMapping(
    timestamps_path="assumed/time",
    joint_positions_path="assumed/positions",
    root_quat_path="assumed/root_quat",
    length_unit="cm",
    quat_order="wxyz",
    native_frame="z_up_rh",
    swing_start=EventSource.attribute("assumed", "start_s"),
    impact=EventSource.dataset("assumed/impact_s"),
    swing_end=EventSource.from_annotation_table(),
    provenance_note="ASSUMED, unverified: invented test fixture layout",
)
FRAMES = 12
IDENTITY = {"participant_id": "P01", "swing_id": "s001", "skill_group": "Beginner"}
EVENTS = MultiSenseEventsV1(swing_start_s=0.0, impact_s=0.05, swing_end_s=0.1)


def _arrays() -> dict[str, object]:
    times = np.arange(FRAMES) / 96.0
    positions = np.zeros((FRAMES, 21, 3))
    positions[:, 0, 2] = 92.0  # Hips
    positions[:, 6, 2] = 168.0  # Head
    positions[:, 16, 2] = 8.0  # LeftAnkle
    positions[:, 14, 0] = 40.0 + np.arange(FRAMES)  # LeftHand
    quats = np.tile([1.0, 0.0, 0.0, 0.0], (FRAMES, 1))
    return {
        "assumed/time": times,
        "assumed/positions": positions,
        "assumed/root_quat": quats,
        "assumed/impact_s": float(times[8]),
    }


def _write(
    tmp_path: Path, arrays: dict[str, object] | None = None, name: str = "swing.h5"
) -> Path:
    path = tmp_path / name
    with h5py.File(path, "w") as handle:
        handle.require_group("assumed").attrs["start_s"] = 1.0 / 96.0
        for key, value in (arrays or _arrays()).items():
            handle[key] = value
    return path


def _read(path: Path, mapping: StreamKeyMapping = ASSUMED_FIXTURE_MAPPING, **extra):
    extra.setdefault("events", EVENTS)
    return read_swing_stream(path, mapping, **IDENTITY, **extra)


def test_valid_read_reproduces_arrays_and_events(tmp_path: Path) -> None:
    arrays = _arrays()
    sequence = _read(_write(tmp_path, arrays))

    np.testing.assert_array_equal(sequence.timestamps_s, arrays["assumed/time"])
    np.testing.assert_array_equal(sequence.joint_positions, arrays["assumed/positions"])
    np.testing.assert_array_equal(sequence.root_quat, arrays["assumed/root_quat"])
    assert sequence.native_length_unit == "cm"
    assert sequence.events.swing_start_s == 1.0 / 96.0
    assert sequence.events.impact_s == 8.0 / 96.0
    assert sequence.events.swing_end_s == EVENTS.swing_end_s


@pytest.mark.parametrize(
    "key",
    ["assumed/time", "assumed/positions", "assumed/root_quat", "assumed/impact_s"],
)
def test_missing_key_is_named(tmp_path: Path, key: str) -> None:
    arrays = _arrays()
    del arrays[key]
    with pytest.raises(ContractError, match=f"missing dataset '{key}'"):
        _read(_write(tmp_path, arrays))


def test_missing_attribute_is_named(tmp_path: Path) -> None:
    mapping = replace(
        ASSUMED_FIXTURE_MAPPING, swing_start=EventSource.attribute("assumed", "nope")
    )
    with pytest.raises(ContractError, match="missing attribute 'assumed@nope'"):
        _read(_write(tmp_path), mapping)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("assumed/time", np.zeros((FRAMES, 1))),
        ("assumed/positions", np.zeros((FRAMES, 63))),
        ("assumed/positions", np.zeros((FRAMES, 20, 3))),
        ("assumed/positions", np.zeros((FRAMES - 1, 21, 3))),
        ("assumed/root_quat", np.zeros((FRAMES, 3))),
        ("assumed/impact_s", np.zeros(2)),
    ],
)
def test_wrong_shape_is_named(tmp_path: Path, key: str, value: np.ndarray) -> None:
    arrays = _arrays() | {key: value}
    with pytest.raises(ContractError, match=key):
        _read(_write(tmp_path, arrays))


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_value_is_named(tmp_path: Path, bad: float) -> None:
    arrays = _arrays()
    arrays["assumed/positions"][3, 2, 1] = bad
    with pytest.raises(ContractError, match="'assumed/positions' contains NaN"):
        _read(_write(tmp_path, arrays))


def test_non_numeric_dataset_is_refused(tmp_path: Path) -> None:
    arrays = _arrays() | {"assumed/impact_s": "0.08"}
    with pytest.raises(ContractError, match="must be numeric"):
        _read(_write(tmp_path, arrays))


def test_contract_validation_still_applies(tmp_path: Path) -> None:
    arrays = _arrays()
    arrays["assumed/time"] = arrays["assumed/time"] * 1000.0  # milliseconds
    with pytest.raises(ContractError, match="rate"):
        _read(_write(tmp_path, arrays))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"length_unit": "inch"}, "length_unit"),
        ({"length_unit": ""}, "length_unit"),
        ({"quat_order": "zyxw"}, "quat_order"),
        ({"provenance_note": "  "}, "provenance_note"),
        ({"timestamps_path": ""}, "timestamps_path"),
        ({"impact": "assumed/impact_s"}, "EventSource"),
    ],
)
def test_mapping_refuses_undeclared_values(change: dict, message: str) -> None:
    with pytest.raises(ContractError, match=message):
        replace(ASSUMED_FIXTURE_MAPPING, **change)


def test_event_source_refuses_incomplete_declarations() -> None:
    for args in (
        ("dataset",),
        ("attribute", "a"),
        ("other", "a"),
        ("dataset", "a", "n"),
    ):
        with pytest.raises(ContractError):
            EventSource(*args)
    with pytest.raises(ContractError):
        EventSource("annotation_table", "a")


def test_events_from_table_must_be_passed(tmp_path: Path) -> None:
    with pytest.raises(ContractError, match="annotation table"):
        _read(_write(tmp_path), events=None)


def test_unused_events_are_refused(tmp_path: Path) -> None:
    mapping = replace(
        ASSUMED_FIXTURE_MAPPING,
        swing_end=EventSource.dataset("assumed/end_s"),
    )
    path = _write(tmp_path, _arrays() | {"assumed/end_s": 0.1})
    assert _read(path, mapping, events=None).events.swing_end_s == 0.1
    with pytest.raises(ContractError, match="events= was passed"):
        _read(path, mapping)


def test_not_an_hdf5_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "text.h5"
    path.write_text("not hdf5", encoding="utf-8")
    with pytest.raises(ContractError, match="cannot open"):
        _read(path)
    with pytest.raises(ContractError, match="cannot open"):
        audit_stream_layout(tmp_path / "absent.h5")


def test_audit_lists_everything_written(tmp_path: Path) -> None:
    path = _write(tmp_path)
    with h5py.File(path, "a") as handle:
        handle.attrs["recorded"] = "x"
        handle["assumed/time"].attrs["units"] = "s"
        handle["alias"] = h5py.SoftLink("/assumed/time")
    audit = audit_stream_layout(path)
    by_path = {entry.path: entry for entry in audit.entries}

    assert set(by_path) == {
        "/",
        "/alias",
        "/assumed",
        "/assumed/impact_s",
        "/assumed/positions",
        "/assumed/root_quat",
        "/assumed/time",
    }
    assert by_path["/"].attribute_names == ("recorded",)
    assert by_path["/alias"].kind == "soft_link"
    assert by_path["/assumed"].kind == "group"
    assert by_path["/assumed"].attribute_names == ("start_s",)
    assert by_path["/assumed/positions"].shape == (FRAMES, 21, 3)
    assert by_path["/assumed/positions"].dtype == "float64"
    assert by_path["/assumed/time"].attribute_names == ("units",)


def test_compare_layout_reports_present_and_missing(tmp_path: Path) -> None:
    audit = audit_stream_layout(_write(tmp_path))
    full = compare_layout(audit, ASSUMED_FIXTURE_MAPPING)
    assert full.missing == ()
    assert "assumed@start_s" in full.present
    assert len(full.present) == 5  # the annotation-table event has no key

    wrong = replace(
        ASSUMED_FIXTURE_MAPPING,
        root_quat_path="assumed",  # a group, not a dataset
        swing_start=EventSource.attribute("assumed", "nope"),
    )
    assert compare_layout(audit, wrong).missing == ("assumed", "assumed@nope")


def test_content_digest_is_stable_identity_free_and_sensitive(tmp_path: Path) -> None:
    path = _write(tmp_path)
    first = _read(path)
    digest = stream_content_digest(first)

    assert digest == stream_content_digest(_read(path))
    renamed = replace(first, participant_id="P02", swing_id="other")
    assert stream_content_digest(renamed) == digest

    changed = _arrays()
    changed["assumed/positions"][5, 14, 0] += 0.01
    other = _read(_write(tmp_path, changed, "other.h5"))
    assert stream_content_digest(other) != digest


def test_content_digest_refuses_implausible_stance(tmp_path: Path) -> None:
    sequence = _read(_write(tmp_path))
    upside_down = replace(sequence, joint_positions=-sequence.joint_positions)
    with pytest.raises(ContractError, match="cannot digest"):
        stream_content_digest(upside_down)


def test_stream_unit_id_uses_the_shared_join_key(tmp_path: Path) -> None:
    sequence = _read(_write(tmp_path))
    assert stream_unit_id(sequence, 3) == swing_unit_id("P01", 3)
