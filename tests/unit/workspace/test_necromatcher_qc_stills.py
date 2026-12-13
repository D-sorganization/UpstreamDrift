"""Deterministic five-keyframe QC selection and labelled fit-still export."""

import hashlib
import json
from zipfile import ZipFile

import numpy as np
import pytest

from src.shared.python.workspace.necromatcher_qc_stills import (
    EVENLY_SPACED_LABELS,
    QC_FIVE_LABELS,
    build_qc_contact_sheet,
    export_fit_qc_stills,
    select_qc_keyframes,
)

from tests.unit.workspace import test_necromatcher_video as video_fixtures

video_case = video_fixtures.video_case
pytestmark = pytest.mark.unit


def _five_frame_case(native_fit_case, tmp_path):
    cv2 = pytest.importorskip("cv2")
    library, source, payload = native_fit_case
    frames, observations = [], []
    archive_path = tmp_path / "qc-capture.zip"
    with ZipFile(archive_path, "w") as archive:
        for i in range(5):
            image = np.full((120, 160, 3), 60 + i * 15, dtype=np.uint8)
            ok, png = cv2.imencode(".png", image)
            assert ok
            frame = {
                "pts_ticks": i,
                "timebase_numerator": 1,
                "timebase_denominator": 30,
            }
            frames.append(frame)
            observations.append(
                json.dumps(
                    {
                        "frame": frame,
                        "image": f"frame-{i}.png",
                        "observation": {"status": "missing"},
                    }
                )
            )
            archive.writestr(f"frame-{i}.png", png.tobytes())
        archive.writestr(
            "receipt.json",
            json.dumps(
                {
                    "frame_count": 5,
                    "source": {"width_px": 160, "height_px": 120, "sha256": "a" * 64},
                }
            ),
        )
        archive.writestr("observations.jsonl", "\n".join(observations))
    capture = library._save_asset(
        "qc-capture",
        "practice",
        archive_path,
        "image_capture",
        {"schema": "necromatcher/image-capture/1", "source_sha256": "a" * 64},
    )
    payload.update(
        capture_id=capture.dataset_id,
        capture_hash=capture.metadata["hash"],
        frame_indices=[0, 1, 2, 3, 4],
        frames=frames,
        q=np.zeros((5, 44)).tolist(),
    )
    source.write_text(json.dumps(payload))
    library.add_fit("qc-fit", "practice", source)
    return library, capture, payload


@pytest.fixture
def five_frame_case(native_fit_case, tmp_path):
    return _five_frame_case(native_fit_case, tmp_path)


@pytest.mark.parametrize(
    "indices", [(), (0, 1, 2, 3), (0, 0, 1, 2, 3, 3), (0, 1, 2, 3, -1)]
)
def test_selector_fails_closed_without_five_distinct_frames(indices):
    with pytest.raises(ValueError, match="five distinct|nonnegative"):
        select_qc_keyframes(indices)


def test_selector_without_impact_is_evenly_spaced_and_honestly_labelled():
    selection = select_qc_keyframes(tuple(range(9)))
    assert selection.method == "evenly_spaced_no_impact"
    assert tuple(item.label for item in selection.keyframes) == EVENLY_SPACED_LABELS
    assert tuple(item.frame_index for item in selection.keyframes) == (0, 2, 4, 6, 8)
    assert "impact" not in {item.label for item in selection.keyframes}


def test_selector_with_impact_anchors_the_five_swing_phases():
    selection = select_qc_keyframes(tuple(range(9)), impact_frame=4)
    assert selection.method == "impact_anchored"
    assert tuple(item.label for item in selection.keyframes) == QC_FIVE_LABELS
    assert tuple(item.frame_index for item in selection.keyframes) == (0, 2, 4, 6, 8)


@pytest.mark.parametrize("impact", [9, -1, 0, 1, 7, 8])
def test_selector_rejects_impact_outside_or_without_distinct_phase_room(impact):
    with pytest.raises(ValueError, match="[Ii]mpact"):
        select_qc_keyframes(tuple(range(9)), impact_frame=impact)


def test_contact_sheet_labels_one_tile_per_keyframe():
    images = [
        (label, np.full((40, 60, 3), 30 * (i + 1), dtype=np.uint8))
        for i, label in enumerate(QC_FIVE_LABELS)
    ]
    sheet = build_qc_contact_sheet(images, tile_width=120)
    assert sheet.shape[1] == 5 * 120
    bars = [sheet[:28, i * 120 : (i + 1) * 120] for i in range(5)]
    assert len({bar.tobytes() for bar in bars}) == 5


@pytest.mark.parametrize("frames", [[], [("a", np.zeros((4, 6, 3), np.uint8))] * 2])
def test_contact_sheet_rejects_empty_or_duplicate_labels(frames):
    with pytest.raises(ValueError, match="[Cc]ontact sheet|labels"):
        build_qc_contact_sheet(frames)


def test_export_qc_stills_labels_manifest_and_writes_contact_sheet(
    five_frame_case, tmp_path
):
    library, capture, payload = five_frame_case
    output = tmp_path / "qc-stills"
    result = export_fit_qc_stills(library, "qc-fit", output, impact_frame=2)
    manifest = result["manifest"]
    assert [row["frame_index"] for row in manifest["frames"]] == [0, 1, 2, 3, 4]
    assert manifest["qualification"] == "monocular_research_hypothesis"
    assert manifest["camera_qualified"] is False
    assert manifest["capture_hash"] == payload["capture_hash"]
    assert manifest["pngs"]
    labels = json.loads((output / "qc-selection.json").read_text())
    assert labels["method"] == "impact_anchored"
    assert [row["label"] for row in labels["frames"]] == list(QC_FIVE_LABELS)
    assert labels["contact_sheet"]["path"] == "qc-contact-sheet.png"
    sheet = output / labels["contact_sheet"]["path"]
    assert (
        hashlib.sha256(sheet.read_bytes()).hexdigest()
        == (labels["contact_sheet"]["sha256"])
    )
    import cv2

    assert cv2.imread(str(sheet)).shape[1] == 5 * 480


def test_export_qc_stills_fails_closed_before_writing(video_case, tmp_path):
    library, _, _ = video_case
    output = tmp_path / "too-few"
    with pytest.raises(ValueError, match="five distinct"):
        export_fit_qc_stills(library, "video-fit", output)
    assert not output.exists()
