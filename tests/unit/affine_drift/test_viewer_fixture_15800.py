"""Failing-first tests: exported fixture -> AffineDriftCompareViewer data (#15800).

The merged viewer (``AffineDriftCompareViewer.tsx``) reads the
``affinedrift_compare.v1`` shape, while the exporter publishes
``affinedrift-compare/v1``. These tests pin the adapter that derives the viewer
data from the exported fixture, so every number the viewer draws comes from
the export and none is hand-authored.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, cast

import pytest

from shared.python.affine_drift.fixture_exporter import (
    MAX_FIXTURE_BYTES,
    FixtureSchemaError,
)
from shared.python.affine_drift.viewer_fixture import (
    VIEWER_SCHEMA_VERSION,
    ViewerFixtureSettings,
    load_viewer_fixture_settings,
    to_viewer_fixture,
    validate_viewer_fixture,
    write_viewer_fixture,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
PILOT_FIXTURE = REPO_ROOT / "ui/public/fixtures/affinedrift_pilot_v1.json"
VIEWER_REFERENCE = (
    REPO_ROOT / "ui/src/components/visualization/fixtures/affineDriftCompare.v1.json"
)


def _exported() -> dict[str, Any]:
    return json.loads(PILOT_FIXTURE.read_text(encoding="utf-8"))


def _viewer() -> dict[str, Any]:
    return to_viewer_fixture(_exported())


def test_every_viewer_number_comes_from_the_export() -> None:
    """Times, trunk angles, joints and markers are the exported values, unchanged."""
    exported, settings = _exported(), load_viewer_fixture_settings()
    viewer = to_viewer_fixture(exported, settings)
    assert viewer["schema_version"] == VIEWER_SCHEMA_VERSION
    assert viewer["time_s"] == exported["time_s"]
    joints = exported["skeleton_topology"]["joints"]
    for run in viewer["runs"]:
        source = exported["runs"][run["id"]]
        assert run["trunk_angle_deg"] == source["angles_deg"][settings.trunk_channel]
        for index, frame in enumerate(run["frames"]):
            assert list(frame) == joints
            for joint in joints:
                assert frame[joint] == source["joints_2d"][joint][index]
    for marker, event in (("top_of_swing", "tos_index"), ("impact", "impact_index")):
        index = exported["events"][event]
        assert viewer["markers"][marker]["frame_index"] == index
        assert viewer["markers"][marker]["time_s"] == exported["time_s"][index]


def test_bones_name_the_exported_topology() -> None:
    """Index pairs become joint-name pairs over skeleton_topology.joints."""
    exported = _exported()
    joints = exported["skeleton_topology"]["joints"]
    expected = [
        [joints[a], joints[b]] for a, b in exported["skeleton_topology"]["bones"]
    ]
    assert _viewer()["skeleton_bones"] == expected


def test_viewer_data_has_the_merged_viewer_shape() -> None:
    """Same keys as the merged viewer's own fixture, at every level it parses."""
    reference = json.loads(VIEWER_REFERENCE.read_text(encoding="utf-8"))
    viewer = _viewer()
    assert set(viewer) == set(reference)
    assert set(viewer["units"]) == set(reference["units"])
    assert set(viewer["markers"]) == set(reference["markers"])
    for marker in viewer["markers"].values():
        assert set(marker) == set(reference["markers"]["impact"])
    for run in viewer["runs"]:
        assert set(run) == set(reference["runs"][0])
    assert viewer["schema_version"] == reference["schema_version"]


def test_labels_and_channel_come_from_settings() -> None:
    """Title, run and marker labels and the trunk channel are settings."""
    custom = ViewerFixtureSettings(
        title="Custom Title",
        trunk_channel="pelvis_rotation",
        position_unit="m",
        time_unit="s",
        run_labels={"coupled_trunk": "A", "free_trunk": "B"},
        marker_labels={"top_of_swing": "Top", "impact": "Hit"},
    )
    exported = _exported()
    viewer = to_viewer_fixture(exported, custom)
    assert viewer["title"] == "Custom Title"
    assert [run["label"] for run in viewer["runs"]] == ["A", "B"]
    assert viewer["markers"]["impact"]["label"] == "Hit"
    coupled = exported["runs"]["coupled_trunk"]["angles_deg"]["pelvis_rotation"]
    assert viewer["runs"][0]["trunk_angle_deg"] == coupled
    assert viewer["units"]["angle"] == exported["provenance"]["angle_unit"]


def test_an_invalid_export_is_refused_before_conversion() -> None:
    """The exporter's own validator gates the input (fail closed)."""
    exported = _exported()
    exported["time_s"][1] = exported["time_s"][0]
    with pytest.raises(FixtureSchemaError, match="time_s"):
        to_viewer_fixture(exported)


def test_a_missing_trunk_channel_is_refused() -> None:
    """The configured channel must be one the export carries."""
    exported = _exported()
    for run in exported["runs"].values():
        run["angles_deg"]["other_angle"] = run["angles_deg"].pop("trunk_rotation")
    with pytest.raises(FixtureSchemaError, match="trunk_rotation"):
        to_viewer_fixture(exported)


def test_a_non_mapping_export_is_a_type_error() -> None:
    """The adapter takes the exported mapping, nothing else."""
    with pytest.raises(TypeError, match="mapping"):
        to_viewer_fixture(cast(Any, [_exported()]))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("title", ""),
        ("title", 3),
        ("trunk_channel", ""),
        ("position_unit", None),
        ("run_labels", {"coupled_trunk": "A"}),
        ("run_labels", {"coupled_trunk": "A", "free_trunk": ""}),
        ("marker_labels", {"impact": "Hit"}),
        ("marker_labels", ["Top", "Hit"]),
    ],
)
def test_settings_are_checked(field: str, value: object) -> None:
    """Every settings field must be a non-empty string or the exact label map."""
    good = load_viewer_fixture_settings()
    fields = {
        "title": good.title,
        "trunk_channel": good.trunk_channel,
        "position_unit": good.position_unit,
        "time_unit": good.time_unit,
        "run_labels": dict(good.run_labels),
        "marker_labels": dict(good.marker_labels),
    }
    fields[field] = value
    with pytest.raises(ValueError, match=field):
        ViewerFixtureSettings(**cast(Any, fields))


def test_settings_file_must_be_a_json_object(tmp_path: Path) -> None:
    """A settings file that is not an object is refused by value."""
    path = tmp_path / "settings.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        load_viewer_fixture_settings(path)


def test_settings_file_missing_a_key_is_refused_by_value(tmp_path: Path) -> None:
    """A settings object lacking a required key raises ValueError, not KeyError."""
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"title": "Only Title"}), encoding="utf-8")
    with pytest.raises(ValueError, match="trunk_channel"):
        load_viewer_fixture_settings(path)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d.update(schema_version="v0"), "schema_version"),
        (lambda d: d["runs"].pop(), "exactly 2 runs"),
        (lambda d: d["runs"][1].update(id=d["runs"][0]["id"]), "duplicates"),
        (lambda d: d["runs"][0]["trunk_angle_deg"].pop(), "trunk_angle_deg"),
        (lambda d: d["runs"][0]["trunk_angle_deg"].__setitem__(0, math.nan), "finite"),
        (lambda d: d["time_s"].reverse(), "strictly increase"),
        (lambda d: d["skeleton_bones"].append(d["skeleton_bones"][0][::-1]), "once"),
        (lambda d: d["runs"][0]["frames"][0].pop(d["skeleton_bones"][0][0]), "joint"),
        (lambda d: d["markers"]["impact"].update(frame_index=0), "impact"),
        (lambda d: d["markers"]["impact"].update(frame_index=True), "impact"),
        (lambda d: d.update(title=""), "title"),
    ],
)
def test_viewer_validator_mirrors_the_viewer_parser(mutate: Any, message: str) -> None:
    """Each rule the React parser throws on is refused here first."""
    viewer = copy.deepcopy(_viewer())
    validate_viewer_fixture(viewer)
    mutate(viewer)
    with pytest.raises(FixtureSchemaError, match=message):
        validate_viewer_fixture(viewer)


def test_write_viewer_fixture_round_trips_under_the_ceiling(tmp_path: Path) -> None:
    """The written file parses back to the converted data and stays < 300 KB."""
    out = tmp_path / "viewer.json"
    size = write_viewer_fixture(PILOT_FIXTURE, out)
    raw = out.read_bytes()
    assert size == len(raw)
    assert 0 < size < MAX_FIXTURE_BYTES
    assert json.loads(raw) == _viewer()


def test_write_viewer_fixture_refuses_a_non_path(tmp_path: Path) -> None:
    """Paths are pathlib.Path, so a swapped argument fails by type."""
    with pytest.raises(TypeError, match="Path"):
        write_viewer_fixture(cast(Any, str(PILOT_FIXTURE)), tmp_path / "v.json")
