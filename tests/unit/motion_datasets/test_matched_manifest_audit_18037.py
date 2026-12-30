"""Audit #18037 follow-up: host-path/PII, empty-digest, collision guards."""

import json
from typing import Any

import pytest
from pydantic import ValidationError

from src.shared.python.motion_datasets.matched_manifest import (
    MatchedSwingManifest,
    ToolVersion,
)

pytestmark = pytest.mark.unit

EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def _hex(ch: str) -> str:
    return ch * 64


@pytest.fixture
def record() -> dict[str, Any]:
    return {
        "schema_version": "matched_swing_v1",
        "golfer_id": "P17",
        "trial_id": "T01",
        "club": "7-iron",
        "club_observability": "ESTIMATED",
        "sources": [{"dataset": "MultiSenseGolf", "sha256": _hex("a")}],
        "c3d": {"sha256": _hex("b"), "point_rate_hz": 96},
        "insole": {"sha256": _hex("c"), "rate_hz": 10, "timestamps": "native"},
        "trajectory": {
            "sha256": _hex("d"),
            "schema_version": "canonical_swing_v1",
            "units": "SI",
            "up_axis": "Z",
        },
        "mujoco_ik_sha256": _hex("e"),
        "mujoco_fd_sha256": None,
        "tools": [{"name": "mujoco", "version": "3.3.0"}],
        "receipts": [
            {"gate": "body_ik", "passed": True, "sha256": _hex("1")},
            {"gate": "c3d_round_trip", "passed": True, "sha256": _hex("2")},
        ],
        "showcase_eligible": True,
    }


def test_baseline_valid_manifest_passes(record: dict[str, Any]) -> None:
    assert (
        MatchedSwingManifest.model_validate_json(json.dumps(record)).golfer_id == "P17"
    )


@pytest.mark.parametrize(
    "bad_text",
    [
        "/Users/alice/captures/swing.c3d",
        "/home/runner/work/swing.c3d",
        r"C:\Users\bob\swing.c3d",
        "C:/Users/bob/swing.c3d",
        r"\\server\share\swing.c3d",
        "file:///Users/alice/swing.c3d",
        "golfer@example.com",
        "100.64.0.12",
        "192.168.1.10",
        "trial_001\ninjected",
        "trial_001\rinjected",
        "trial_001\x00injected",
        "trial_001\x7finjected",
    ],
)
@pytest.mark.parametrize("field", ["golfer_id", "trial_id", "club"])
def test_rejects_host_paths_pii_and_control_chars_in_text(
    record: dict[str, Any], field: str, bad_text: str
) -> None:
    record[field] = bad_text
    with pytest.raises(ValidationError):
        MatchedSwingManifest.model_validate_json(json.dumps(record))


def test_rejects_host_path_in_source_dataset(record: dict[str, Any]) -> None:
    record["sources"] = [{"dataset": r"C:\data\swing", "sha256": _hex("a")}]
    with pytest.raises(ValidationError):
        MatchedSwingManifest.model_validate_json(json.dumps(record))


@pytest.mark.parametrize("field", ["c3d", "insole", "trajectory"])
def test_rejects_empty_sha256_digest(record: dict[str, Any], field: str) -> None:
    record[field]["sha256"] = EMPTY_SHA256  # type: ignore[index]
    with pytest.raises(ValidationError):
        MatchedSwingManifest.model_validate_json(json.dumps(record))


def test_rejects_empty_sha256_in_optional_digest(record: dict[str, Any]) -> None:
    record["mujoco_fd_sha256"] = EMPTY_SHA256
    with pytest.raises(ValidationError):
        MatchedSwingManifest.model_validate_json(json.dumps(record))


def test_rejects_trailing_newline_in_digest(record: dict[str, Any]) -> None:
    record["c3d"]["sha256"] = _hex("b") + "\n"
    with pytest.raises(ValidationError):
        MatchedSwingManifest.model_validate_json(json.dumps(record))


def test_rejects_duplicate_sources(record: dict[str, Any]) -> None:
    record["sources"] = [
        {"dataset": "MultiSenseGolf", "sha256": _hex("a")},
        {"dataset": "MultiSenseGolf", "sha256": _hex("a")},
    ]
    with pytest.raises(ValidationError):
        MatchedSwingManifest.model_validate_json(json.dumps(record))


def test_rejects_duplicate_source_sha_across_datasets(
    record: dict[str, Any],
) -> None:
    record["sources"] = [
        {"dataset": "MultiSenseGolf", "sha256": _hex("a")},
        {"dataset": "OtherDataset", "sha256": _hex("a")},
    ]
    with pytest.raises(ValidationError):
        MatchedSwingManifest.model_validate_json(json.dumps(record))


@pytest.mark.parametrize(
    ("mutate", "label"),
    [
        (lambda r: r["trajectory"].__setitem__("sha256", _hex("b")), "c3d==trajectory"),
        (lambda r: r.__setitem__("mujoco_fd_sha256", _hex("e")), "ik==fd"),
        (lambda r: r["receipts"][0].__setitem__("sha256", _hex("b")), "receipt==c3d"),
        (
            lambda r: r["receipts"][1].__setitem__("sha256", _hex("1")),
            "receipt==receipt",
        ),
        (lambda r: r["insole"].__setitem__("sha256", _hex("d")), "insole==trajectory"),
    ],
)
def test_rejects_cross_artifact_sha256_collision(
    record: dict[str, Any], mutate: object, label: str
) -> None:
    mutate(record)  # type: ignore[operator]
    with pytest.raises(ValidationError):
        MatchedSwingManifest.model_validate_json(json.dumps(record))


@pytest.mark.parametrize(
    "version", ["3.12.0.1", "2026.1.0.4", "10.0.19045.1", "3.12.0.1+dev"]
)
def test_four_part_version(version: str) -> None:
    assert ToolVersion(name="python", version=version).version == version


def test_ipv4_check_is_scoped_to_valid_octets_and_non_version_fields() -> None:
    with pytest.raises(ValidationError):
        ToolVersion(name="host 3.12.0.1", version="1")
    for label in ("999.999.999.999", "dataset/subset", "time 12:30:00"):
        assert ToolVersion(name=label, version="1").name == label


@pytest.mark.parametrize(
    "value",
    [
        r"trial C:\Users\bob\a.c3d",
        "trial=C:/Users/bob/a.c3d",
        r"export \\server\share\a",
        "run /Users/alice/x.c3d",
        "capture=/home/dev/sample",
        "export smb://nas/share",
        "source ssh://example.test",
        "from file:///tmp/data",
        "host ::1",
        "link fe80::1%eth0",
        "server [2001:db8::1]:443",
        "host 2001:db8:0:0:0:0:0:1",
        "user@example.org",
        "broken\ntext",
    ],
)
def test_host_data_rejected_in_both_tool_fields(value: str) -> None:
    with pytest.raises(ValidationError):
        ToolVersion(name=value, version="1")
    with pytest.raises(ValidationError):
        ToolVersion(name="python", version=value)
