"""Contracts for the observed marker distance map on both archive layouts."""

import io
import json
import tokenize
import zipfile
import zlib

import numpy as np
import pytest

from src.shared.python.motion_matching.candidate import (
    CANDIDATE_SCHEMA_VERSION,
    CandidateMarkers,
    CandidateMetadata,
    CandidateProfile,
    MatchedSwingCandidate,
)
from src.shared.python.motion_matching.candidate_io import save_candidate
from src.tools.matched_swing_browser.error_map import marker_error_map

pytestmark = pytest.mark.unit


def legacy():
    points = np.zeros((3, 2, 3))
    points[0, 0] = [0.003, 0.004, 0]
    points[0, 1, 0] = 0.012
    points[1, 0, 0] = 40
    points[1, 1, 0] = np.nan
    return {
        "time_s": [7.0, 7.01, 7.09],
        "q": np.zeros((3, 1)),
        "labels": ["Face", "Hand"],
        "markers_m": np.zeros_like(points),
        "target_m": points,
        "valid": np.array([[1, 1], [0, 0], [1, 0]], dtype=bool),
    }


@pytest.mark.parametrize("manifest", [True, False])
def test_map_is_derived_masked_and_keeps_native_clock(tmp_path, manifest):
    path = tmp_path / "run.npz"
    data = legacy()
    if manifest:
        info = CandidateMetadata(
            schema_version=CANDIDATE_SCHEMA_VERSION,
            profile=CandidateProfile.KINEMATIC,
            engine="simscape",
            model_name="test",
            marker_names=tuple(data["labels"]),
        )
        save_candidate(
            MatchedSwingCandidate(
                info,
                data["time_s"],
                data["q"],
                markers=CandidateMarkers(
                    data["markers_m"], data["target_m"], data["valid"]
                ),
            ),
            path,
        )
    else:
        np.savez(path, **data)
    view = marker_error_map(path)
    assert view["time_s"] == data["time_s"]
    assert view["marker_names"] == data["labels"]
    assert view["distances_m"][0] == pytest.approx([0.005, 0.012])
    assert view["distances_m"][1:] == [[None, None], [0.0, None]]
    assert view["frame_rms_m"][0] == pytest.approx(np.sqrt(169 / 2) * 0.001)
    assert view["frame_rms_m"][1:] == [None, 0.0]
    assert view["layout"] == ("candidate" if manifest else "legacy")
    assert set(view) == {
        "time_s",
        "marker_names",
        "distances_m",
        "frame_rms_m",
        "layout",
    }
    assert "40.0" not in json.dumps(view, allow_nan=False)


@pytest.mark.parametrize(
    "override",
    [
        {"time_s": [1, 1, 2]},
        {"time_s": [1, 2, np.nan]},
        {"time_s": [1, 2]},
        {"valid": [[1, 1], [0, 0], [1, 2]]},
        {"valid": np.zeros((3, 1), bool)},
        {"labels": ["Head", "Head"]},
        {"labels": ["Face"]},
        {"labels": [" ", "Other"]},
        {"target_m": np.zeros((3, 3, 3))},
        {"target_m": np.full((3, 2, 3), np.nan)},
        {"markers_m": np.full((3, 2, 3), np.inf)},
        {"valid_mask": np.ones((3, 2), bool)},
        {"markers_m": np.full((3, 2, 3), 1e200)},
        {"labels": np.array(["one", "two"], dtype=object)},
    ],
)
def test_rejects_ambiguous_or_invalid_arrays(tmp_path, override):
    path = tmp_path / "invalid.npz"
    np.savez(path, **(legacy() | override))
    with pytest.raises(ValueError):
        marker_error_map(path)


def test_unobserved_run_keeps_all_cells_missing(tmp_path):
    path = tmp_path / "absent.npz"
    data = legacy()
    data["valid"][:] = False
    np.savez(path, **data)
    result = marker_error_map(path)
    assert result["frame_rms_m"] == [None] * 3
    assert result["distances_m"] == [[None, None]] * 3


@pytest.mark.parametrize("missing", ["valid", "markers_m", "target_m", "time_s"])
def test_requires_explicit_evidence(tmp_path, missing):
    data = legacy()
    del data[missing]
    path = tmp_path / "incomplete.npz"
    np.savez(path, **data)
    with pytest.raises(ValueError):
        marker_error_map(path)


def test_rejects_oversized_maps_before_serialization(tmp_path):
    path = tmp_path / "large.npz"
    n = 10001
    xyz = np.zeros((n, 30, 3))
    np.savez_compressed(
        path,
        markers_m=xyz,
        target_m=xyz,
        valid=np.ones(xyz.shape[:2], bool),
        time_s=np.arange(n),
        q=np.zeros((n, 1)),
        labels=[str(i) for i in range(30)],
    )
    with pytest.raises(ValueError, match="limit"):
        marker_error_map(path)


def damaged_archive(path, damage):
    """Write a legacy archive whose mask member fails while it is being read."""
    np.savez_compressed(path, **legacy())
    if damage is zlib.error:
        with zipfile.ZipFile(path) as archive:
            start = archive.getinfo("valid.npy").header_offset
        raw = bytearray(path.read_bytes())
        name_size, extra_size = np.frombuffer(raw, "<u2", 2, start + 26)
        # 0xFF selects the reserved deflate block type.
        raw[start + 30 + int(name_size) + int(extra_size)] = 0xFF
        path.write_bytes(raw)
        return
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    # An unclosed header dict reaches numpy's tokenizer fallback.
    members["valid.npy"] = members["valid.npy"].replace(b"}", b" ", 1)
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)


@pytest.mark.parametrize("damage", [zlib.error, tokenize.TokenError])
def test_damaged_members_are_reported_as_unreadable(tmp_path, damage):
    path = tmp_path / "damaged.npz"
    damaged_archive(path, damage)
    with (
        pytest.raises(damage),
        np.load(io.BytesIO(path.read_bytes()), allow_pickle=False) as data,
    ):
        data["valid"]
    with pytest.raises(ValueError, match="Unreadable marker archive") as caught:
        marker_error_map(path)
    assert isinstance(caught.value.__cause__, damage)
