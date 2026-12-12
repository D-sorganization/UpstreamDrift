"""Deterministic five-keyframe QC selection and labelled still exports."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from tests.unit.workspace import test_necromatcher_video as video_fixtures

video_case = video_fixtures.video_case
pytestmark = pytest.mark.unit
LABELS = ["address", "top", "impact", "follow_through", "finish"]


@pytest.fixture
def qc_video_case(native_fit_case, tmp_path):
    """Six-frame native fit whose pose excursion picks top=1 and follow=4."""
    cv2 = pytest.importorskip("cv2")
    library, source, payload = native_fit_case
    rows = []
    archive_path = tmp_path / "qc-capture.zip"
    with ZipFile(archive_path, "w") as archive:
        for i in range(6):
            image = np.full((240, 320, 3), 60 + i * 15, dtype=np.uint8)
            ok, png = cv2.imencode(".png", image)
            assert ok
            frame = {
                "schema_version": "shadow-tracker/frame/1.1.0",
                "asset_id": "source-" + "a" * 64,
                "shot_id": "qc-shot",
                "swing_id": "practice",
                "camera_id": "source-camera",
                "frame_id": f"qc-{i}",
                "frame_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                "pts_ticks": i,
                "timebase_numerator": 1,
                "timebase_denominator": 30,
                "physical_time_s": None,
                "physical_time_reason": "Synthetic source physical clock unknown",
                "timing_mode": "container_pts",
                "is_timing_exact": True,
                "clock_evidence": "Synthetic exact fixture PTS",
                "decoder_name": "synthetic",
                "decoder_version": "1",
                "pixel_format": "bgr24",
            }
            rows.append(
                {
                    "frame": frame,
                    "image": f"frame-{i}.png",
                    "observation": {
                        "status": "detected",
                        "landmarks": {
                            "origin": {"x": 0.5, "y": 0.5, "visibility": None}
                        },
                    },
                }
            )
            archive.writestr(f"frame-{i}.png", png.tobytes())
        archive.writestr(
            "receipt.json",
            json.dumps(
                {
                    "frame_count": 6,
                    "source": {"width_px": 320, "height_px": 240, "sha256": "a" * 64},
                }
            ),
        )
        archive.writestr(
            "observations.jsonl", "\n".join(json.dumps(row) for row in rows)
        )
    capture = library._save_asset(
        "qc-capture",
        "practice",
        archive_path,
        "image_capture",
        {"schema": "necromatcher/image-capture/1", "source_sha256": "a" * 64},
    )
    poses = np.zeros((6, len(payload["coordinate_order"])))
    poses[:, 5] = [0.0, 3.0, 1.0, 0.0, 2.0, 0.5]
    payload.update(
        capture_id=capture.dataset_id,
        capture_hash=capture.metadata["hash"],
        frame_indices=list(range(6)),
        frames=[row["frame"] for row in rows],
        q=poses.tolist(),
    )
    source.write_text(json.dumps(payload))
    library.add_fit("qc-fit", "practice", source)
    return library, capture, payload


def test_even_spacing_is_deterministic_and_honestly_labelled():
    from src.shared.python.workspace import QcKeyframe, select_qc_keyframes

    first = select_qc_keyframes([10, 11, 12, 13, 14, 15, 16])
    assert isinstance(first[0], QcKeyframe)
    assert first == select_qc_keyframes([10, 11, 12, 13, 14, 15, 16])
    assert [item.label for item in first] == [f"even_{n}_of_5" for n in range(1, 6)]
    assert [item.frame_index for item in first] == [10, 12, 13, 15, 16]


def test_impact_selection_derives_top_and_follow_through_from_poses():
    from src.shared.python.workspace import select_qc_keyframes

    frames = [20, 21, 22, 23, 24, 25]
    keyframes = select_qc_keyframes(
        frames, impact_frame=23, poses=[[0.0], [3.0], [1.0], [0.0], [2.0], [0.5]]
    )
    assert [(item.label, item.frame_index) for item in keyframes] == list(
        zip(LABELS, [20, 21, 23, 24, 25], strict=True)
    )
    tied = select_qc_keyframes(frames, impact_frame=23, poses=[[0.0]] * 6)
    assert [item.frame_index for item in tied] == [20, 21, 23, 24, 25]


@pytest.mark.parametrize(
    "indices",
    [(0, 1, 2, 3), (0, 1, 1, 2, 3, 4), (0, 1, 2, 3, -4, 5), (0, 1, 2, 3, True, 5)],
)
def test_fewer_than_five_distinct_frames_fails_closed(indices):
    from src.shared.python.workspace import select_qc_keyframes

    with pytest.raises(ValueError, match="QC keyframe"):
        select_qc_keyframes(indices)


@pytest.mark.parametrize("impact", [0, 1, 4, 5, 99, True])
def test_impact_must_be_interior_and_belong_to_the_fit(impact):
    from src.shared.python.workspace import select_qc_keyframes

    with pytest.raises(ValueError, match="QC impact"):
        select_qc_keyframes([0, 1, 2, 3, 4, 5], impact_frame=impact, poses=[[0.0]] * 6)


@pytest.mark.parametrize(
    "poses", [None, [[0.0]] * 5, [[0.0], [0.0], [0.0], [float("nan")], [0.0], [0.0]]]
)
def test_impact_selection_requires_aligned_finite_poses(poses):
    from src.shared.python.workspace import select_qc_keyframes

    with pytest.raises(ValueError, match="poses"):
        select_qc_keyframes([0, 1, 2, 3, 4, 5], impact_frame=3, poses=poses)


def test_qc_stills_export_labels_contact_sheet_and_is_byte_deterministic(
    qc_video_case, tmp_path, monkeypatch
):
    import cv2
    from src.shared.python.workspace import necromatcher_video as module

    library, capture, _ = qc_video_case
    before = Path(capture.path).read_bytes()
    monkeypatch.setattr(
        cv2, "VideoWriter", lambda *a, **k: pytest.fail("QC stills used a codec")
    )
    monkeypatch.setattr(
        cv2, "VideoCapture", lambda *a, **k: pytest.fail("QC stills used a codec")
    )
    result = module.export_fit_qc_stills(
        library, "qc-fit", tmp_path / "qc", impact_frame=3
    )
    again = module.export_fit_qc_stills(
        library, "qc-fit", tmp_path / "again", impact_frame=3
    )
    assert result == again
    assert result["schema"] == "necromatcher/source-overlay-stills/1"
    assert result["qualification"] == "monocular_research_hypothesis"
    assert (
        result["camera_qualified"],
        result["anatomy_qualified"],
        result["physical_time_qualified"],
    ) == (False, False, False)
    assert result["qc_keyframes"]["selection"] == "impact_phases"
    assert result["qc_keyframes"]["impact_frame"] == 3
    assert result["qc_keyframes"]["events_physically_detected"] is False
    assert [
        (item["label"], item["frame_index"])
        for item in result["qc_keyframes"]["labels"]
    ] == list(zip(LABELS, [0, 1, 3, 4, 5], strict=True))
    assert [row["qc_label"] for row in result["frames"]] == LABELS
    sheet = result["qc_contact_sheet"]
    assert sheet["path"] == "qc-contact-sheet.png" and sheet["labels"] == LABELS
    published = tmp_path / "qc" / sheet["path"]
    assert hashlib.sha256(published.read_bytes()).hexdigest() == sheet["sha256"]
    assert cv2.imread(str(published)).shape == (480, 960, 3)
    assert Path(capture.path).read_bytes() == before
    for name in ("manifest.json", "qc-contact-sheet.png"):
        assert (tmp_path / "qc" / name).read_bytes() == (
            tmp_path / "again" / name
        ).read_bytes()
    for row in result["pngs"]:
        assert (tmp_path / "qc" / row["path"]).read_bytes() == (
            tmp_path / "again" / row["path"]
        ).read_bytes()
    assert json.loads((tmp_path / "qc" / "manifest.json").read_text()) == result


def test_qc_stills_export_fails_closed_before_publication(video_case, tmp_path):
    from src.shared.python.workspace import necromatcher_video as module

    with pytest.raises(ValueError, match="QC keyframe"):
        module.export_fit_qc_stills(
            video_case[0], "video-fit", tmp_path / "short", impact_frame=0
        )
    assert not (tmp_path / "short").exists()
