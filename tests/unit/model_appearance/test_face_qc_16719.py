"""SFace/landmark QC gate, checkpoint provenance and GPL-import guard (#16719)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.model_appearance.face_provenance import (
    ALLOWED_SPDX,
    FORBIDDEN_IMPORT_ROOTS,
    REQUIRED_ARTIFACTS,
    REQUIRED_EXCLUSIONS,
    ProvenanceManifest,
    copyleft_imports,
    load_provenance,
)
from src.shared.python.model_appearance.face_qc import (
    DEFAULT_MAX_LANDMARK_RMS,
    SFACE_COSINE_THRESHOLD,
    LikenessThresholds,
    cosine_similarity,
    score_likeness,
)

pytestmark = pytest.mark.unit
REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST = REPO_ROOT / "src/shared/python/model_appearance/face_match_provenance.json"


def _manifest_dict() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _views() -> tuple[list[np.ndarray], list[np.ndarray]]:
    observed = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.1, 0.1, 0.0]])
    return [observed.copy(), observed + 0.001], [observed, observed]


def test_cosine_similarity_bounds_scale_invariance_and_contract() -> None:
    a = np.array([1.0, 2.0, 3.0])
    assert cosine_similarity(a, a) == pytest.approx(1.0)
    assert cosine_similarity(a, a * 7.0) == pytest.approx(1.0)
    assert cosine_similarity(a, -a) == pytest.approx(-1.0)
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == 0.0
    bads = [
        (a, a[:2]),
        (a, np.zeros(3)),
        (np.array([1.0, np.nan]), a[:2]),
        (np.ones((2, 2)), np.ones((2, 2))),
        (np.array([]), np.array([])),
    ]
    for bad in bads:  # fmt: skip
        with pytest.raises(ValueError, match="embedding"):
            cosine_similarity(*bad)


@pytest.mark.parametrize("overrides", [
    {"min_sface_cosine": 1.5}, {"min_sface_cosine": -1.1},
    {"min_sface_cosine": float("nan")}, {"max_landmark_rms": 0.0},
    {"max_landmark_rms": float("inf")},
])  # fmt: skip
def test_thresholds_reject_unusable_gate_values(overrides: dict) -> None:
    with pytest.raises(ValueError, match="threshold"):
        LikenessThresholds(**overrides)


def test_likeness_passes_only_when_sface_and_every_held_out_view_pass() -> None:
    predicted, observed = _views()
    probe, reference = np.array([1.0, 0.0, 0.0]), np.array([0.8, 0.6, 0.0])
    score = score_likeness(probe, reference, predicted, observed, face_box_lengths=[0.2] * 2)  # fmt: skip
    assert pytest.approx(0.363) == SFACE_COSINE_THRESHOLD
    assert DEFAULT_MAX_LANDMARK_RMS > 0.0
    assert score.sface_cosine == pytest.approx(0.8)
    expected = tuple(
        float(np.sqrt(np.mean(np.sum((p - o) ** 2, axis=1))) / 0.2)
        for p, o in zip(predicted, observed, strict=True)
    )
    assert score.view_landmark_rms == pytest.approx(expected)
    assert score.worst_landmark_rms == pytest.approx(max(expected))
    assert score.passed is True
    assert score == score_likeness(
        probe, reference, predicted, observed, face_box_lengths=[0.2, 0.2]
    )


def test_likeness_fails_on_low_sface_or_any_bad_view() -> None:
    predicted, observed = _views()
    probe, reference = np.array([1.0, 0.0]), np.array([0.8, 0.6])
    gate = LikenessThresholds(min_sface_cosine=0.8, max_landmark_rms=0.01)
    box = [0.2, 0.2]
    assert score_likeness(probe, reference, predicted, observed,
                          face_box_lengths=box, thresholds=gate).passed  # fmt: skip
    low = score_likeness(probe, np.array([0.7, 0.7]), predicted, observed,
                         face_box_lengths=box, thresholds=gate)  # fmt: skip
    assert low.sface_cosine < gate.min_sface_cosine and low.passed is False
    drifted = [predicted[0], predicted[1] + 0.01]
    bad = score_likeness(probe, reference, drifted, observed,
                         face_box_lengths=box, thresholds=gate)  # fmt: skip
    assert bad.worst_landmark_rms > gate.max_landmark_rms and bad.passed is False


def test_likeness_skips_occluded_landmarks_and_rejects_bad_inputs() -> None:
    predicted, observed = _views()
    hidden = observed[0].copy()
    hidden[1] = np.nan
    probe = np.array([1.0, 0.0])
    score = score_likeness(probe, probe, [predicted[0]], [hidden], face_box_lengths=[0.2])  # fmt: skip
    assert score.view_landmark_rms == (0.0,) and score.passed is True
    with pytest.raises(ValueError, match="view"):
        score_likeness(probe, probe, [], [], face_box_lengths=[])
    for boxes in ([0.2], [0.2, 0.0]):
        with pytest.raises(ValueError, match="face box"):
            score_likeness(probe, probe, predicted, observed, face_box_lengths=boxes)


def test_package_manifest_pins_licences_hashes_and_exclusions() -> None:
    manifest = load_provenance()
    assert manifest == ProvenanceManifest.from_dict(_manifest_dict())
    artifacts = {item.artifact_id: item for item in manifest.artifacts}
    assert set(artifacts) == set(REQUIRED_ARTIFACTS)
    assert artifacts["mediapipe_face_landmarker"].sha256 == (
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
    )
    assert artifacts["opencv_zoo_sface"].sha256 == (
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"
    )
    for item in manifest.artifacts:
        assert item.verified is True and item.spdx in ALLOWED_SPDX and item.pin
        assert item.source_url.startswith("https://")
        assert item.licence_evidence.startswith("https://")
    assert REQUIRED_EXCLUSIONS.issubset(manifest.excluded_restricted)
    assert "MPFB2" not in " ".join(FORBIDDEN_IMPORT_ROOTS)


def test_manifest_validation_rejects_unlicensed_or_unpinned_artifacts() -> None:
    base = _manifest_dict()
    assert len(ProvenanceManifest.from_dict(base).artifacts) == 3
    cases = (
        ("licence", lambda d: d["artifacts"][0].update(spdx="GPL-3.0-only")),
        ("licence", lambda d: d["artifacts"][0].update(spdx="non-commercial")),
        ("verified", lambda d: d["artifacts"][1].update(verified=False)),
        ("sha256", lambda d: d["artifacts"][1].update(sha256="not-a-hash")),
        ("miss", lambda d: d["artifacts"].pop()),
        (
            "duplicate",
            lambda d: d["artifacts"].append(copy.deepcopy(d["artifacts"][0])),
        ),
        ("excluded", lambda d: d["excluded_restricted"].remove("MICA")),
        ("unknown", lambda d: d["artifacts"][0].update(artifact_id="x")),
    )
    for pattern, mutate in cases:
        data = copy.deepcopy(base)
        mutate(data)
        with pytest.raises(ValueError, match=pattern):
            ProvenanceManifest.from_dict(data)


def test_copyleft_import_scan_flags_bad_imports_and_clears_the_repo(tmp_path) -> None:
    (tmp_path / "bad.py").write_text(
        "import bpy\nfrom mpfb.services import x\nimport makehuman.assets\n"
        "import math\n# import bpy\n",
        encoding="utf-8",
    )
    assert [line for _, line in copyleft_imports(tmp_path)] == [1, 2, 3]
    assert copyleft_imports(REPO_ROOT / "src/shared/python/model_appearance") == []
    assert copyleft_imports(REPO_ROOT / "src") == []
