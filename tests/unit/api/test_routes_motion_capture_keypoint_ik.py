"""WP-2 keypoint-to-IK coaching-seed route contract (#16390)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.routes.motion_capture import router
from src.motion_capture.reconstruct.wp2_ik_bone_solver import REQUIRED_JOINTS

pytestmark = pytest.mark.unit

URL = "/tools/motion-capture/keypoint-ik"
_BASE = {
    "pelvis": [0.0, 0.0, 0.95],
    "left_hip": [0.0, 0.1, 0.95],
    "right_hip": [0.0, -0.1, 0.95],
    "spine": [0.0, 0.0, 1.17],
    "thorax": [0.0, 0.0, 1.4],
    "left_shoulder": [0.0, 0.18, 1.4],
    "right_shoulder": [0.0, -0.18, 1.4],
    "left_elbow": [0.18, 0.18, 1.16],
    "left_wrist": [0.34, 0.08, 0.98],
    "right_elbow": [0.18, -0.18, 1.16],
    "right_wrist": [0.34, -0.08, 0.98],
    "club_shaft": [0.61, 0.08, 0.62],
    "club_hosel": [0.91, 0.08, 0.22],
}
_BONES = [
    ("pelvis", "left_hip", 0.10),
    ("pelvis", "right_hip", 0.10),
    ("pelvis", "spine", 0.22),
    ("spine", "thorax", 0.23),
    ("thorax", "left_shoulder", 0.18),
    ("thorax", "right_shoulder", 0.18),
    ("left_shoulder", "left_elbow", 0.30),
    ("left_elbow", "left_wrist", 0.26),
    ("right_shoulder", "right_elbow", 0.30),
    ("right_elbow", "right_wrist", 0.26),
    ("left_wrist", "club_shaft", 0.45),
    ("club_shaft", "club_hosel", 0.50),
]
_K = [[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]]
_EXT = [[0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 1.2], [1.0, 0.0, 0.0, 3.0]]


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def _body() -> dict[str, Any]:
    return {
        "keypoints": [[list(xyz) for xyz in _BASE.values()]],
        "confidence": [[0.92] * len(_BASE)],
        "joint_names": list(_BASE),
        "bones": [
            {"parent_joint": p, "child_joint": c, "length_m": length}
            for p, c, length in _BONES
        ],
        "source_model_id": "rtmpose_coco_wholebody_apache2",
    }


def _error_code(client: TestClient, body: dict[str, Any]) -> str:
    response = client.post(URL, json=body)
    assert response.status_code == 422, response.text
    return str(response.json()["detail"]["code"])


def test_keypoint_ik_returns_non_authoritative_seed(client: TestClient) -> None:
    response = client.post(URL, json=_body())
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["pipeline"] == "wp2_coaching_seed"
    assert data["scope"] == "ik_seed_pose"
    assert data["provenance_tag"] == "model_scenario"
    assert data["authoritative"] is False
    assert data["joint_names"] == list(REQUIRED_JOINTS)
    assert np.shape(data["qpos"]) == (1, 30)
    assert data["residual_units"] == "m"
    fk_rows = np.array(data["fk_positions_m"])[0]
    fk = dict(zip(data["joint_names"], fk_rows, strict=True))
    for parent, child, length in _BONES:
        assert np.linalg.norm(fk[child] - fk[parent]) == pytest.approx(length, abs=1e-9)
    assert len(data["receipt_sha256"]) == 64


def test_keypoint_ik_accepts_calibrated_2d_pixels(client: TestClient) -> None:
    ext, body = np.array(_EXT), _body()
    cam = np.array(body["keypoints"]) @ ext[:, :3].T + ext[:, 3]
    uv = (cam @ np.array(_K).T)[..., :2] / cam[..., 2:3]
    body["keypoints"] = uv.tolist()
    assert _error_code(client, body) == "TopologyShapeContractError"
    body |= {"camera_intrinsics_px": _K, "camera_extrinsics": _EXT}
    response = client.post(URL, json=body)
    assert response.status_code == 200, response.text
    assert response.json()["residual_units"] == "px"


def test_null_coordinates_are_masked_not_invented(client: TestClient) -> None:
    body = _body()
    body["keypoints"][0][-1] = [None, None, None]
    assert _error_code(client, body) == "NumericHygieneContractError"
    body["confidence"][0][-1] = 0.0
    response = client.post(URL, json=body)
    assert response.status_code == 200, response.text
    assert response.json()["active_mask"][0] == [True] * 12 + [False]


def test_contract_violations_are_typed_422(client: TestClient) -> None:
    restricted = _body() | {"source_model_id": "wham_smpl_v1"}
    assert _error_code(client, restricted) == "RestrictedProvenanceError"
    ragged = _body()
    ragged["keypoints"][0][3] = [0.0, 0.0]
    assert _error_code(client, ragged) == "TopologyShapeContractError"
    unfit = _body()
    unfit["bones"][-1]["length_m"] = 1.25
    unfit["bones"][-2]["length_m"] = 1.25
    assert _error_code(client, unfit) == "FitConvergenceError"


@pytest.mark.parametrize("value", [True, "0.9"])
def test_non_numeric_confidence_is_not_coerced(client: TestClient, value: Any) -> None:
    body = _body()
    body["confidence"][0][0] = value
    assert client.post(URL, json=body).status_code == 422


def test_clip_length_and_unknown_fields_are_refused(client: TestClient) -> None:
    long_clip = _body()
    long_clip["keypoints"] *= 121
    long_clip["confidence"] *= 121
    assert client.post(URL, json=long_clip).status_code == 422
    claim = _body() | {"authoritative": True}
    assert client.post(URL, json=claim).status_code == 422
