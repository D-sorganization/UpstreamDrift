"""Swing-window trim and weight provenance gate (#16390 WP-1/WP-2, #16631)."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from src.motion_capture.reconstruct.model.preview import (
    PROVENANCE_TAG,
    PreviewSeed,
    audit_weight_provenance,
    trim_swing_window,
)
from src.shared.python.core.contracts import ContractViolationError

pytestmark = pytest.mark.unit

GOOD_SHA = hashlib.sha256(b"weights").hexdigest()


def _seed(frames: int = 300, fps: float = 30.0, spike: int = 200) -> PreviewSeed:
    rng = np.random.default_rng(1)
    kp = np.tile(np.array([100.0, 200.0]), (frames, 3, 1)) + rng.normal(
        0, 0.01, (frames, 3, 2)
    )
    kp[spike:] += np.array(
        [50.0, 0.0]
    )  # one large observed-motion step at spike-1 -> spike
    conf = np.full((frames, 3), 0.9)
    conf[::17, 2] = 0.0
    kp[conf == 0] = np.nan
    return PreviewSeed(
        fps=fps,
        frames=frames,
        landmark_names=("pelvis", "neck", "nose"),
        keypoints_px=kp,
        confidence=conf,
        source_layout="mediapipe_pose_33",
        min_confidence=0.3,
    )


def test_trim_crops_to_max_window_centred_on_peak_motion() -> None:
    seed = _seed()
    out = trim_swing_window(seed)
    assert out.frames == 60  # 2.0s at 30fps
    assert out.window_start_frame + 0 < 200 < out.window_start_frame + out.frames
    assert out.window_start_frame == 170  # peak step frame 199/200 centred
    assert out.provenance_tag == PROVENANCE_TAG and not out.authoritative
    np.testing.assert_array_equal(out.keypoints_px, seed.keypoints_px[170:230])
    assert np.isnan(out.keypoints_px[out.confidence == 0]).all()


def test_trim_passes_through_window_sized_seed() -> None:
    seed = _seed(frames=54)  # 1.8s
    out = trim_swing_window(seed)
    assert out.frames == 54 and out.window_start_frame == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_window_s": 2.5, "max_window_s": 2.0},
        {"min_window_s": 0.0},
        {"min_window_s": 1.5, "max_window_s": 1.0},
    ],
)
def test_trim_rejects_bad_window_bounds(kwargs: dict) -> None:
    with pytest.raises(ContractViolationError, match="window"):
        trim_swing_window(_seed(), **kwargs)


def test_trim_rejects_seed_shorter_than_min_window() -> None:
    with pytest.raises(ContractViolationError, match="shorter|min_window"):
        trim_swing_window(_seed(frames=30))  # 1.0s < 1.5s


def test_provenance_audit_accepts_permissive_pinned_weights() -> None:
    rec = audit_weight_provenance(
        "mediapipe_pose_landmarker_ghum.task",
        "apache 2.0",
        GOOD_SHA,
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/full/weights.task",
    )
    assert rec.license_id == "Apache-2.0"
    assert rec.sha256 == GOOD_SHA and rec.commercial_use is True


@pytest.mark.parametrize(
    "name,license_id,sha,url,commercial",
    [
        ("smplx_weights", "MIT", GOOD_SHA, "https://x.test/w", True),
        ("gvhmr_model", "MIT", GOOD_SHA, "https://x.test/w", True),
        ("wham_model", "MIT", GOOD_SHA, "https://x.test/w", True),
        ("rtmpose_h36m_finetuned", "Apache-2.0", GOOD_SHA, "https://x.test/w", True),
        ("motionbert_amass", "Apache-2.0", GOOD_SHA, "https://x.test/w", True),
        ("ok_model", "GPL-3.0", GOOD_SHA, "https://x.test/w", True),
        ("ok_model", "Apache-2.0", "not-a-sha", "https://x.test/w", True),
        ("ok_model", "Apache-2.0", GOOD_SHA.upper(), "https://x.test/w", True),
        ("ok_model", "Apache-2.0", GOOD_SHA, "http://x.test/w", True),
        ("ok_model", "Apache-2.0", GOOD_SHA, "https://x.test/w", False),
    ],
)
def test_provenance_audit_fails_closed(name, license_id, sha, url, commercial) -> None:
    with pytest.raises(ContractViolationError):
        audit_weight_provenance(name, license_id, sha, url, commercial_use=commercial)
