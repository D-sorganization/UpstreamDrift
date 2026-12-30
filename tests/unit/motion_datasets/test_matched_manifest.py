"""Versioned matched-swing records (#18021)."""

import json
from typing import Any

import pytest
from pydantic import ValidationError

from src.shared.python.motion_datasets.matched_manifest import MatchedSwingManifest

pytestmark = pytest.mark.unit


@pytest.fixture
def record() -> dict[str, Any]:
    return {
        "schema_version": "matched_swing_v1",
        "golfer_id": "P17",
        "trial_id": "T01",
        "club": "7-iron",
        "club_observability": "ESTIMATED",
        "sources": [{"dataset": "MultiSenseGolf", "sha256": "a" * 64}],
        "c3d": {"sha256": "b" * 64, "point_rate_hz": 96},
        "insole": {"sha256": "c" * 64, "rate_hz": 10, "timestamps": "native"},
        "trajectory": {
            "sha256": "d" * 64,
            "schema_version": "canonical_swing_v1",
            "units": "SI",
            "up_axis": "Z",
        },
        "mujoco_ik_sha256": "e" * 64,
        "mujoco_fd_sha256": None,
        "tools": [{"name": "mujoco", "version": "3.3.0"}],
        "receipts": [
            {"gate": "body_ik", "passed": True, "sha256": "1" * 64},
            {"gate": "c3d_round_trip", "passed": True, "sha256": "2" * 64},
        ],
        "showcase_eligible": True,
    }


@pytest.mark.parametrize("label", ["measured", "ESTIMATED"])
def test_round_trip(record: dict[str, Any], label: str) -> None:
    record["club_observability"] = label
    manifest = MatchedSwingManifest.model_validate_json(json.dumps(record))
    assert manifest.model_dump(mode="json") == record
    assert MatchedSwingManifest.model_json_schema()["additionalProperties"] is False


@pytest.mark.parametrize(
    ("path", "bad"),
    [
        ("schema_version", "matched_swing_v2"),
        ("golfer_id", " "),
        ("trial_id", ""),
        ("club_observability", "estimated"),
        ("club_observability", "inferred"),
        ("sources", []),
        ("sources.0.sha256", "z" * 64),
        ("sources.0.sha256", "a" * 63),
        ("c3d.point_rate_hz", 100),
        ("insole", None),
        ("insole.rate_hz", 96),
        ("insole.timestamps", "interpolated"),
        ("insole.sha256", "b" * 64),
        ("trajectory.units", "mm"),
        ("trajectory.up_axis", "Y"),
        ("trajectory.schema_version", "v0"),
        ("tools", []),
        ("tools.0.version", ""),
        ("receipts.0.passed", False),
        ("receipts.1.gate", "body_ik"),
        ("receipts.1.passed", False),
        ("receipts", []),
        ("showcase_eligible", "true"),
        ("mujoco_ik_sha256", None),
        ("mujoco_fd_sha256", "bad"),
        ("unexpected", True),
    ],
)
def test_rejects_invalid_record(record: dict[str, Any], path: str, bad: object) -> None:
    *parents, key = path.split(".")
    target: Any = record
    for part in parents:
        target = target[int(part) if part.isdigit() else part]
    target[key] = bad
    with pytest.raises(ValidationError):
        MatchedSwingManifest.model_validate_json(json.dumps(record))


def test_failed_fit_is_retained(record: dict[str, Any]) -> None:
    record["showcase_eligible"] = False
    record["receipts"][0]["passed"] = False
    record["mujoco_ik_sha256"] = None
    assert not MatchedSwingManifest.model_validate_json(
        json.dumps(record)
    ).showcase_eligible


def test_fd_pass_needs_states(record: dict[str, Any]) -> None:
    record["receipts"].append({"gate": "fd", "passed": True, "sha256": "3" * 64})
    with pytest.raises(ValidationError, match="fd"):
        MatchedSwingManifest.model_validate_json(json.dumps(record))
    record["mujoco_fd_sha256"] = "4" * 64
    assert MatchedSwingManifest.model_validate_json(
        json.dumps(record)
    ).showcase_eligible


@pytest.mark.parametrize(
    ("section", "field", "bad"),
    [
        ("c3d", "point_rate_hz", True),
        ("c3d", "point_rate_hz", False),
        ("c3d", "point_rate_hz", float("nan")),
        ("c3d", "point_rate_hz", float("inf")),
        ("c3d", "point_rate_hz", float("-inf")),
        ("c3d", "point_rate_hz", -96),
        ("c3d", "point_rate_hz", "96"),
        ("insole", "rate_hz", True),
        ("insole", "rate_hz", False),
        ("insole", "rate_hz", float("nan")),
        ("insole", "rate_hz", float("inf")),
        ("insole", "rate_hz", -10),
        ("insole", "rate_hz", "10"),
    ],
)
def test_rejects_numeric_edge_cases(
    record: dict[str, Any], section: str, field: str, bad: object
) -> None:
    record[section][field] = bad
    with pytest.raises(ValidationError):
        MatchedSwingManifest.model_validate(record)


def test_validator_contract_documented() -> None:
    assert (MatchedSwingManifest.check_links.__doc__ or "").strip()


@pytest.mark.parametrize(
    "dataset_id",
    [
        "MultiSenseGolf",
        "multisense_golf",
        "multisense_golf:P17/T01",
        "multisense_golf:content",
        "multisense_golf_raw",
        "multisense-golf",
        " MultiSense Golf ",
    ],
)
def test_multisense_golf_dataset_variants_require_insole(
    record: dict[str, Any], dataset_id: str
) -> None:
    record["sources"] = [{"dataset": dataset_id, "sha256": "a" * 64}]
    record["insole"] = None
    with pytest.raises(ValidationError, match="insole"):
        MatchedSwingManifest.model_validate_json(json.dumps(record))


def test_non_multisense_dataset_allows_null_insole(record: dict[str, Any]) -> None:
    record["sources"] = [{"dataset": "golfpose", "sha256": "a" * 64}]
    record["insole"] = None
    manifest = MatchedSwingManifest.model_validate_json(json.dumps(record))
    assert manifest.insole is None
    assert manifest.showcase_eligible is True
