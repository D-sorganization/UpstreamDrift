"""Detector input must be checked before conversion or confidence clamping."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.shared.python.motion_pipeline.contracts import KeypointSequence
from src.shared.python.motion_pipeline.sources.loader import load_source

pytestmark = pytest.mark.unit
_FORMATS = (
    "hrnet",
    "hrnet_flat",
    "alphapose",
    "openpose",
    "mediapipe",
    "mediapipe_dict",
)
_GOLDENS = Path(__file__).resolve().parents[4] / "tests/data/motion_pipeline/golden"


def _capture(tmp_path: Path, variant: str, field: str, value: object) -> Path:
    """Change one observation among valid neighbors in a real detector file."""
    detector = variant.split("_")[0]
    name = "openpose_keypoints" if detector == "openpose" else detector
    path = tmp_path / f"{name}.json"
    payload = json.loads((_GOLDENS / path.name).read_text(encoding="utf-8"))
    column = {"x": 0, "y": 1, "confidence": 2}[field]
    if detector == "openpose":
        payload[0]["people"][0]["pose_keypoints_2d"][7 * 3 + column] = value
    elif detector == "alphapose":
        payload[0]["keypoints"][9 * 3 + column] = value
    elif detector == "hrnet":
        first = payload["frames"][0]
        first["keypoints"][9][column] = value
        if variant == "hrnet_flat":
            first["keypoints"] = [v for point in first["keypoints"] for v in point]
    else:
        points = payload["frames"][0]["landmarks"]
        point = points[15]
        point[3 if field == "confidence" else column] = value
        if variant == "mediapipe_dict":
            points[15] = dict(zip(("x", "y", "z", "visibility"), point, strict=False))
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.mark.parametrize("variant", _FORMATS)
@pytest.mark.parametrize(
    "score",
    [True, False, float("nan"), float("inf"), -float("inf"), -0.01, 1.01, "0.9", None],
)
def test_invalid_confidence(tmp_path: Path, variant: str, score: object) -> None:
    path = _capture(tmp_path, variant, "confidence", score)
    with pytest.raises(ValueError, match="confidence"):
        load_source(path)


@pytest.mark.parametrize("variant", _FORMATS)
@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("value", [True, float("inf"), float("nan"), "0.3", 10**400])
def test_invalid_coordinate(
    tmp_path: Path, variant: str, axis: str, value: object
) -> None:
    path = _capture(tmp_path, variant, axis, value)
    with pytest.raises(ValueError, match="coordinate"):
        load_source(path)


@pytest.mark.parametrize("variant", _FORMATS)
@pytest.mark.parametrize("score", [0, 0.4, 1])
def test_valid_scores_keep_their_slot(
    tmp_path: Path, variant: str, score: float
) -> None:
    path = _capture(tmp_path, variant, "confidence", score)
    result = load_source(path)
    assert isinstance(result, KeypointSequence)
    index = 15 if variant.startswith("mediapipe") else 7 if variant == "openpose" else 9
    assert result.frames[0].keypoints[index].confidence == score


@pytest.mark.parametrize("variant", ["hrnet", "alphapose", "openpose", "mediapipe"])
@pytest.mark.parametrize("score", [True, float("nan"), float("inf"), 1.1])
def test_upload_rejects_bad_score(tmp_path: Path, variant: str, score: object) -> None:
    client = pytest.importorskip("fastapi.testclient")
    from src.shared.python.motion_pipeline.api import create_app

    path = _capture(tmp_path, variant, "confidence", score)
    response = client.TestClient(create_app()).post(
        "/api/v1/motion-pipeline/run",
        files={"file": (path.name, path.read_bytes(), "application/json")},
        data={"source_format": f"{variant}_json"},
    )
    assert response.status_code == 400
    assert "confidence" in response.json()["detail"]


@pytest.mark.parametrize("point", [[0, 0, True], {"x": 0, "y": 0, "z": False}])
def test_mediapipe_boolean_depth(tmp_path: Path, point: object) -> None:
    path = tmp_path / "mediapipe.json"
    path.write_text(json.dumps({"frames": [{"landmarks": [point]}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="coordinate"):
        load_source(path)


@pytest.mark.parametrize(
    "point,expected",
    [
        ([0, 0], 1.0),
        ({"x": 0, "y": 0, "presence": 0.3}, 0.3),
        ({"x": 0, "y": 0, "visibility": 0, "presence": 1}, 0.0),
    ],
)
def test_optional_scores(tmp_path: Path, point: object, expected: float) -> None:
    path = tmp_path / "mediapipe.json"
    path.write_text(json.dumps({"frames": [{"landmarks": [point]}]}), encoding="utf-8")
    capture = load_source(path)
    assert isinstance(capture, KeypointSequence)
    assert capture.frames[0].keypoints[0].confidence == expected


def test_hrnet_missing_score_keeps_default(tmp_path: Path) -> None:
    path = tmp_path / "hrnet.json"
    path.write_text(
        json.dumps({"frames": [{"keypoints": [[1, 2], [2, 3, 0]]}]}), encoding="utf-8"
    )
    capture = load_source(path)
    assert isinstance(capture, KeypointSequence)
    assert [p.confidence for p in capture.frames[0].keypoints] == [1.0, 0.0]
