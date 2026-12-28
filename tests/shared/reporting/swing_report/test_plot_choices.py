"""Portable plot choices carry no capture or athlete data (#17701)."""

from __future__ import annotations

from dataclasses import replace
import json

import pytest

from src.shared.python.reporting.swing_report import validate_swing_report
from src.shared.python.reporting.swing_report.view_model import (
    MODE_CUSTOM,
    MODE_FULL,
    ReportViewModel,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

SCHEMA = "upstreamdrift.plot-choices.v1"
SPEED = "clubhead_speed_ts"
PATH = "clubhead_path"


def _model(document):
    return ReportViewModel(validate_swing_report(document))


def test_file_contains_only_version_and_reviewed_ids(valid_full, tmp_path):
    model = _model(valid_full)
    model.set_custom_selection([PATH])
    model.set_mode(MODE_CUSTOM)
    file = tmp_path / "lesson.json"
    model.save_choices(file)
    assert json.loads(file.read_bytes()) == {"schema": SCHEMA, "plots": [PATH]}
    with pytest.raises(FileExistsError):
        model.save_choices(file)
    review = _model(valid_full)
    plan = review.review_choices(file)
    assert plan.available == ("Clubhead Path",)
    assert plan.unavailable == ()
    assert plan.plot_ids == (PATH,)
    assert review.mode == MODE_FULL
    assert review.selected_ids == (SPEED, PATH)


def test_review_preserves_current_order_and_accounts_for_every_choice(
    valid_full, tmp_path
):
    file = tmp_path / "lesson.json"
    file.write_text(
        json.dumps(
            {
                "schema": SCHEMA,
                "plots": [
                    PATH,
                    "face_angle_ts",
                    SPEED,
                    "kinematic_sequence_timeline",
                ],
            }
        )
    )
    model = _model(valid_full)
    plan = model.review_choices(file)
    assert plan.plot_ids == (SPEED, PATH)
    assert plan.available == ("Clubhead Speed", "Clubhead Path")
    assert plan.unavailable == ("Face Angle", "Kinematic Sequence")
    assert model.mode == MODE_FULL


def test_supported_quantity_matches_native_builder_ids_both_ways(valid_full, tmp_path):
    report = validate_swing_report(valid_full)
    native = replace(report.plots[0], plot_id="clubhead_speed_plot", title="Private")
    model = ReportViewModel(replace(report, plots=(native,)))
    file = tmp_path / "lesson.json"
    model.save_choices(file)
    assert json.loads(file.read_bytes())["plots"] == [SPEED]
    assert model.review_choices(file).plot_ids == (native.plot_id,)
    assert ReportViewModel(report).review_choices(file).plot_ids == (SPEED,)


@pytest.mark.parametrize(
    "change",
    [
        {"plot_id": "my_capture"},
        {"plot_id": PATH},
        {"kind": "bar"},
        {"quantity_id": "clubhead_position"},
    ],
)
def test_nonstandard_or_mismatched_descriptor_cannot_travel(
    valid_full, tmp_path, change
):
    report = validate_swing_report(valid_full)
    other = replace(report.plots[0], **change)
    model = ReportViewModel(replace(report, plots=(other,)))
    file = tmp_path / "lesson.json"
    with pytest.raises(ValueError):
        model.save_choices(file)
    assert not file.exists()
    ReportViewModel(report).save_choices(file)
    assert model.review_choices(file).plot_ids == ()


@pytest.mark.parametrize(
    "raw",
    [
        b"[]",
        b"\xff",
        b"[" * 2000,
        b'{"schema":"upstreamdrift.plot-choices.v1","plots":[],"plots":["clubhead_path"]}',
        b" " * 5000,
        *(
            json.dumps({"schema": SCHEMA, "plots": [SPEED], **change}).encode()
            for change in [
                {"schema": "v2"},
                {"name": "Player"},
                {"plots": []},
                {"plots": SPEED},
                {"plots": [SPEED, SPEED]},
                {"plots": ["unknown"]},
                {"plots": [{}]},
            ]
        ),
    ],
)
def test_invalid_files_leave_the_selection_untouched(valid_full, tmp_path, raw):
    model = _model(valid_full)
    model.set_mode(MODE_CUSTOM)
    model.set_custom_selection([PATH])
    file = tmp_path / "lesson.json"
    file.write_bytes(raw)
    with pytest.raises(ValueError):
        model.review_choices(file)
    assert model.selected_ids == (PATH,)


def test_empty_selection_creates_no_file(valid_full, tmp_path):
    model = _model(valid_full)
    model.set_mode(MODE_CUSTOM)
    model.set_custom_selection([])
    file = tmp_path / "empty.json"
    with pytest.raises(ValueError):
        model.save_choices(file)
    assert not file.exists()


def test_ambiguous_and_disabled_matches_are_skipped(valid_full, tmp_path):
    report = validate_swing_report(valid_full)
    speed, path = report.plots[:2]
    alias = replace(speed, plot_id="clubhead_speed_plot")
    disabled = replace(path, selectable=False)
    file = tmp_path / "lesson.json"
    ReportViewModel(report).save_choices(file)
    model = ReportViewModel(replace(report, plots=(speed, alias, disabled)))
    plan = model.review_choices(file)
    assert plan.plot_ids == ()
    assert plan.unavailable == ("Clubhead Speed", "Clubhead Path")
    assert model.selected_ids == (speed.plot_id, alias.plot_id)
    with pytest.raises(ValueError):
        model.save_choices(tmp_path / "ambiguous.json")
