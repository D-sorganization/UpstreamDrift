"""Synthetic archive contracts for the shoulder review renderer (#18494)."""

from typing import Any, cast

import numpy as np
import pytest

from scripts.render_shoulder_review import load_track, render_review

pytestmark = pytest.mark.unit


def archive(path, **overrides):
    pose = {
        "l_thigh": [0, 0.2, 0.9],
        "r_thigh": [0, -0.2, 0.9],
        "l_shank": [0, 0.2, 0.5],
        "r_shank": [0, -0.2, 0.5],
        "l_upper_arm": [0, 0.2, 1.4],
        "r_upper_arm": [0, -0.2, 1.4],
        "l_elbow_forearm": [0, 0.2, 1.1],
        "r_elbow_forearm": [0, -0.2, 1.1],
        "hands_grip": [0, 0.2, 0.8],
        "r_wrist_link": [0, -0.2, 0.8],
        # Decoy twist origins must never become the wrist centres.
        "l_forearm": [0, 0.1, 1.0],
        "r_forearm": [0, -0.1, 1.0],
    }
    names = list(pose)
    points = np.tile(np.array(list(pose.values())), (4, 1, 1))
    values = {
        "t": np.arange(4) / 10,
        "joint_child": names,
        "joint_pos": points,
        "ev_names": ["address", "top", "impact"],
        "ev_frames": [0, 1, 3],
    }
    values.update(overrides)
    np.savez(path, **cast("dict[str, Any]", values))


def test_anatomical_mapping_and_optional_connectors(tmp_path):
    path = tmp_path / "synthetic.npz"
    archive(path)
    track = load_track(path)
    assert track.joints["left_elbows"][0, 2] == 1.1
    assert track.joints["left_wrists"][0, 2] == 0.8
    assert track.joints["right_wrists"][0, 1] == -0.2
    assert track.events == {"address": 0, "top": 1, "impact": 3}
    assert track.turn_deg == pytest.approx(np.zeros(4))


@pytest.mark.parametrize(
    "overrides",
    [
        {"t": [0, 0, 0.2, 0.3]},
        {"joint_pos": np.full((4, 12, 3), np.nan)},
        {"joint_child": ["pelvis"]},
        {"ev_frames": [0, 1, 8]},
        {"ev_frames": [0, np.nan, 3]},
        {"ev_names": ["address", "top", "top"]},
    ],
)
def test_invalid_archive_fails_before_render(tmp_path, overrides):
    path = tmp_path / "invalid.npz"
    archive(path, **overrides)
    with pytest.raises(ValueError):
        load_track(path)


def test_fractional_exporter_events_select_nearest_sample(tmp_path):
    path = tmp_path / "fractional.npz"
    archive(path, ev_frames=[0, 1.6, 3])
    assert load_track(path).events["top"] == 2


def test_headless_review_emits_stamped_images_and_toggle(tmp_path):
    pytest.importorskip("matplotlib")
    from PIL import Image

    path = tmp_path / "synthetic.npz"
    archive(path)
    outputs = render_review(
        load_track(path),
        tmp_path / "review",
        "Synthetic",
        connectors=("shoulders",),
        provenance="Synthetic",
    )
    assert len(outputs) == 2
    for image in outputs:
        with Image.open(image) as result:
            assert result.size == (2400, 1400)
            assert result.info["Description"].startswith("PROVISIONAL INERTIA")
    with pytest.raises(ValueError, match="unknown connector"):
        render_review(load_track(path), tmp_path, "Synthetic", connectors=("ankles",))
