"""Shared immutable research-fit storage specimens; no native acceptance."""

import hashlib
import json
from pathlib import Path
import numpy as np
from zipfile import ZipFile
import pytest
from src.shared.python.workspace import NecromatcherLibrary


@pytest.fixture
def fit_case(tmp_path):
    # Storage tests use a minimal archive; capture ingestion has independent tests.
    library = NecromatcherLibrary.create(tmp_path / "library")
    library.add_player("hogan", "Ben Hogan")
    library.add_swing("practice", "hogan", "Practice")
    model_path = tmp_path / "model.xml"
    model_path.write_text("<mujoco/>")
    model = library.add_model(
        "model-v1", "practice", model_path, engine="mujoco", dofs=("hip",)
    )
    capture_path = tmp_path / "capture.zip"
    frames = [
        {
            "frame_id": f"f{i}",
            "frame_sha256": str(i) * 64,
            "presentation_time_s": {"numerator": i, "denominator": 10},
        }
        for i in range(3)
    ]
    with ZipFile(capture_path, "w") as archive:
        archive.writestr(
            "receipt.json",
            json.dumps({"frame_count": 3, "source": {"width_px": 32, "height_px": 32}}),
        )
        archive.writestr(
            "observations.jsonl",
            "\n".join(json.dumps({"frame": f, "observation": {}}) for f in frames),
        )
    capture = library._save_asset(
        "capture-v1",
        "practice",
        capture_path,
        "image_capture",
        {"schema": "necromatcher/image-capture/1"},
    )
    payload = {
        "schema_version": "necromatcher/kinematic-fit/1",
        "qualification": "monocular_research_hypothesis",
        "physical_time_qualified": False,
        "dynamics_replayed": False,
        "model_id": model.dataset_id,
        "model_hash": model.metadata["hash"],
        "capture_id": capture.dataset_id,
        "capture_hash": capture.metadata["hash"],
        "coordinate_order": ["hip"],
        "coordinate_units": ["rad"],
        "frame_indices": [0, 2],
        "frames": [frames[0], frames[2]],
        "q": [[0.1], [0.2]],
        "provenance": {"description": "Synthetic storage test; no native validation"},
        "evidence": {"rejection_reasons": ["No physical clock"]},
    }
    source = tmp_path / "fit.json"
    source.write_text(json.dumps(payload))
    return library, source, payload


@pytest.fixture
def native_fit_case(fit_case, tmp_path):
    pytest.importorskip("mujoco")
    from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
        export_full_body_mjcf,
    )

    library, source, payload = fit_case
    definition = json.loads(
        (
            Path(__file__).resolve().parents[3]
            / "docs/development/full_body_models/full_body_spec_anthro_driver.json"
        ).read_text()
    )
    xml, _ = export_full_body_mjcf(json.dumps(definition).encode())
    model_path = tmp_path / "native.xml"
    model_path.write_text(xml, encoding="utf-8")
    model = library.add_model(
        "native-model",
        "practice",
        model_path,
        engine="mujoco",
        dofs=tuple(definition["coordinate_order"]),
    )
    payload.update(
        model_id=model.dataset_id,
        model_hash=model.metadata["hash"],
        coordinate_order=definition["coordinate_order"],
        coordinate_units=["m"] * 3 + ["rad"] * 41,
        q=np.zeros((2, 44)).tolist(),
    )
    payload["provenance"]["native_definition"] = definition
    payload["evidence"]["original_fit"] = {
        "camera": {
            "intrinsics": [[100, 0, 16], [0, 100, 16], [0, 0, 1]],
            "rotation": np.eye(3).tolist(),
            "translation": [0, 0, 4],
        },
        "attachments": {"origin": [definition["joints"][0]["child"], [0, 0, 0]]},
    }
    source.write_text(json.dumps(payload))
    return library, source, payload


@pytest.fixture
def hypothesis_case(native_fit_case, tmp_path):
    from hypothesis_fixture import build_hypothesis_case

    return build_hypothesis_case(native_fit_case, tmp_path)


@pytest.fixture
def video_case(native_fit_case, tmp_path):
    cv2 = pytest.importorskip("cv2")
    library, source, payload = native_fit_case
    rows = []
    archive_path = tmp_path / "video-capture.zip"
    with ZipFile(archive_path, "w") as archive:
        for i in range(2):
            image = np.full((240, 320, 3), 90 + i * 20, dtype=np.uint8)
            ok, png = cv2.imencode(".png", image)
            assert ok
            frame = {
                "schema_version": "shadow-tracker/frame/1.1.0",
                "asset_id": "source-" + "a" * 64,
                "shot_id": "video-shot",
                "swing_id": "practice",
                "camera_id": "source-camera",
                "frame_id": f"video-{i}",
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
                    "frame_count": 2,
                    "source": {"width_px": 320, "height_px": 240, "sha256": "a" * 64},
                }
            ),
        )
        archive.writestr(
            "observations.jsonl", "\n".join(json.dumps(row) for row in rows)
        )
    capture = library._save_asset(
        "video-capture",
        "practice",
        archive_path,
        "image_capture",
        {"schema": "necromatcher/image-capture/1", "source_sha256": "a" * 64},
    )
    payload.update(
        capture_id=capture.dataset_id,
        capture_hash=capture.metadata["hash"],
        frame_indices=[0, 1],
        frames=[row["frame"] for row in rows],
    )
    source.write_text(json.dumps(payload))
    library.add_fit("video-fit", "practice", source)
    return library, capture, payload
