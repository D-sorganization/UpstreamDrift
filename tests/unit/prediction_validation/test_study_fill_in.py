"""Strict fill-in files of a paired study. Every number here is generated."""

from __future__ import annotations

import csv
import io
from collections.abc import Callable
from pathlib import Path

import pytest

from src.shared.python.prediction_validation.errors import (
    ContractError,
    ScoringRefusedError,
)
from src.shared.python.prediction_validation.study_collection import (
    collection_log_text,
    data_manifest_from,
)
from src.shared.python.prediction_validation.study_shot_files import (
    read_shot_files,
    shot_file_text,
)
from src.shared.python.prediction_validation.study_records import (
    check_study_records,
)
from src.shared.python.prediction_validation.vocabulary import SplitRole
from tests.unit.prediction_validation.paired_study_fixtures import (
    plan_for,
    rules,
)

pytestmark = pytest.mark.unit

Table = list[dict[str, str]]
QUANTITY = "club_speed [m/s]"
FEATURE = "lead_hand_speed_at_impact [m/s]"
#: Values inside the registered plausible ranges.
USUAL = {
    "club_speed": "47.5",
    "ball_speed": "68.25",
    "launch_angle": "0.2",
    "back_spin": "260",
    "lead_hand_speed_at_impact": "9.5",
}


def _rows(text: str) -> Table:
    return list(csv.DictReader(io.StringIO(text)))


def _write(path: Path, rows: Table, header: list[str] | None = None) -> Path:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, header or list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _filled(role: SplitRole) -> Table:
    plan = plan_for(rules())
    rows = _rows(
        shot_file_text(plan, rules(), role, dataset_id="set-1", rights_status="own")
    )
    for row in rows:
        if row["warm_up"] == "yes":
            continue
        row["raw_export"] = "monitor.csv"
        for name in list(row):
            if name.endswith("]"):
                row[name] = USUAL[name.split(" [")[0]]
    return rows


def _log(tmp_path: Path, edit: Callable[[Table], None] = lambda rows: None) -> Path:
    rows = _rows(collection_log_text(plan_for(rules())))
    edit(rows)
    return _write(tmp_path / "collection-log.csv", rows)


def _manifest(tmp_path: Path, edit: Callable[[Table], None] = lambda rows: None):
    exports = tmp_path / "exports"
    exports.mkdir(exist_ok=True)
    (exports / "monitor.csv").write_bytes(b"\x00\xff not text")
    return data_manifest_from(plan_for(rules()), rules(), _log(tmp_path, edit), exports)


def _read(tmp_path: Path, rows: Table, role=SplitRole.CALIBRATION, **more: object):
    header = more.pop("header", None)
    manifest = more.pop("manifest", None) or _manifest(tmp_path)
    path = _write(tmp_path / "shots.csv", rows, header)  # type: ignore[arg-type]
    return read_shot_files([path], plan_for(rules()), rules(), manifest, role)


def test_templates_hold_every_planned_shot_and_no_data() -> None:
    plan = plan_for(rules())
    for role in SplitRole:
        rows = _rows(
            shot_file_text(plan, rules(), role, dataset_id="d", rights_status="r")
        )
        planned = [
            shot
            for block in plan.blocks_of(role)
            for shaft, visit in block.visits
            for shot in (
                *block.warm_up_ids(shaft, visit),
                *block.shot_ids(shaft, visit),
            )
        ]
        assert [row["shot_id"] for row in rows] == planned
        data = [n for n in rows[0] if n.endswith("]")]
        assert QUANTITY in data and FEATURE in data and "ball_speed [m/s]" in data
        assert all(row[n] == "" for row in rows for n in data)


@pytest.mark.parametrize("role", list(SplitRole))
def test_filled_files_give_records_the_library_accepts(
    tmp_path: Path, role: SplitRole
) -> None:
    manifest = _manifest(tmp_path)
    records = _read(tmp_path, _filled(role), role, manifest=manifest)
    visits = check_study_records(plan_for(rules()), rules(), manifest, records, role)
    assert all(visit.values for visit in visits.values())
    assert records.sources == manifest.export_digests


def _set(column: str, value: str, row: int = 1) -> Callable[[Table], None]:
    def edit(rows: Table) -> None:
        kept = [r for r in rows if r["warm_up"] == "no"]
        kept[row - 1][column] = value

    return edit


@pytest.mark.parametrize(
    ("edit", "words"),
    [
        (_set(QUANTITY, ""), ["club_speed", "blank"]),
        (_set(QUANTITY, "fast"), ["club_speed", "not a number"]),
        (_set(QUANTITY, "nan"), ["club_speed", "not a number"]),
        (_set(QUANTITY, "1e999"), ["club_speed", "not finite"]),
        (_set(QUANTITY, "1,5"), ["club_speed", "not a number"]),
        (_set(QUANTITY, "1_000"), ["club_speed", "not a number"]),
        (_set(QUANTITY, "４５"), ["club_speed", "not a number"]),
        (_set(QUANTITY, "٤٥"), ["club_speed", "not a number"]),
        (_set(QUANTITY, " 45"), ["club_speed", "not a number"]),
        (_set(QUANTITY, "0"), ["club_speed 0 m/s", "plausible range 15 to 60 m/s"]),
        (_set("ball_speed [m/s]", "-68"), ["ball_speed -68 m/s", "10 to 90"]),
        (_set(FEATURE, "94.5"), ["impact 94.5 m/s", "2 to 14", "correct the entry"]),
        (_set(QUANTITY, "excluded"), ["club_speed", "data manifest"]),
        (_set(FEATURE, "excluded"), ["lead_hand_speed_at_impact", "capture"]),
        (_set("shot_id", "no/such/000"), ["shot_id", "does not contain"]),
        (_set("shaft_id", "long"), ["shaft_id", "plan"]),
        (_set("raw_export", "other.csv"), ["raw_export", "data manifest"]),
        (_set("dataset_id", ""), ["dataset_id"]),
        (lambda rows: rows.append(dict(rows[-1])), ["shot_id", "twice"]),
    ],
)
def test_a_bad_cell_names_the_file_row_and_column(
    tmp_path: Path, edit: Callable[[Table], None], words: list[str]
) -> None:
    rows = _filled(SplitRole.CALIBRATION)
    edit(rows)
    with pytest.raises(ContractError) as refused:
        _read(tmp_path, rows)
    message = str(refused.value)
    assert "shots.csv, row " in message and "column " in message
    for word in words:
        assert word in message


@pytest.mark.parametrize(
    ("rename", "words"),
    [
        ({QUANTITY: "club_speed [mph]"}, ["column number 10", "club_speed [m/s]"]),
        ({QUANTITY: "club_speed"}, ["column number 10", "club_speed [m/s]"]),
        ({QUANTITY: "smash [1]"}, ["column number 10", "unknown column"]),
    ],
)
def test_a_wrong_column_is_refused(
    tmp_path: Path, rename: dict[str, str], words: list[str]
) -> None:
    rows = [
        {rename.get(name, name): value for name, value in row.items()}
        for row in _filled(SplitRole.CALIBRATION)
    ]
    with pytest.raises(ContractError) as refused:
        _read(tmp_path, rows)
    message = str(refused.value)
    assert "shots.csv, row 1" in message
    for word in words:
        assert word in message
    # An unknown header can be the first line of another file, held-out data included.
    assert "mph" not in message and "smash" not in message


def test_a_missing_column_and_a_short_row_are_refused(tmp_path: Path) -> None:
    rows = _filled(SplitRole.CALIBRATION)
    header = [name for name in rows[0] if name != QUANTITY]
    with pytest.raises(ContractError, match="missing column"):
        _read(tmp_path, rows, header=header)
    path = _write(tmp_path / "short.csv", rows)
    path.write_text(path.read_text("utf-8") + "a,b\n", encoding="utf-8")
    with pytest.raises(ContractError, match="short.csv, row .*cells"):
        read_shot_files(
            [path],
            plan_for(rules()),
            rules(),
            _manifest(tmp_path),
            SplitRole.CALIBRATION,
        )


def test_a_held_out_shot_among_calibration_data_is_refused_before_values(
    tmp_path: Path,
) -> None:
    held = _filled(SplitRole.HELD_OUT)
    for row in held:
        row[QUANTITY] = "SECRET"
    with pytest.raises(ContractError) as refused:
        _read(tmp_path, held, SplitRole.CALIBRATION)
    assert "held_out" in str(refused.value) and "SECRET" not in str(refused.value)


def test_exclusions_in_the_log_and_the_marker_agree_with_the_library(
    tmp_path: Path,
) -> None:
    rows = _filled(SplitRole.CALIBRATION)
    kept = [row for row in rows if row["warm_up"] == "no"]
    one, two, three = (row["shot_id"] for row in kept[:3])

    def log(table: Table) -> None:
        by_shot = {row["shot_id"]: row for row in table}
        by_shot[one]["missing_quantities"] = "club_speed;ball_speed"
        by_shot[two]["excluded_rule"] = "unregistered_shot"
        by_shot[three]["excluded_rule"] = "capture_not_admitted"

    manifest = _manifest(tmp_path, log)
    assert manifest.counts() == {
        "capture_not_admitted": 1,
        "missing_quantity": 2,
        "unregistered_shot": 1,
    }
    with pytest.raises(ContractError, match="excluded"):
        _read(tmp_path, rows, manifest=manifest)
    kept[0][QUANTITY] = kept[0]["ball_speed [m/s]"] = "excluded"
    for row in kept[1:3]:
        for name in row:
            if name.endswith("]") and name != FEATURE:
                row[name] = "excluded"
    kept[2][FEATURE] = "excluded"
    records = _read(tmp_path, rows, manifest=manifest)
    check_study_records(
        plan_for(rules()), rules(), manifest, records, SplitRole.CALIBRATION
    )
    assert three not in records.kinematics


def test_a_row_that_is_deleted_without_exclusion_is_refused_by_the_library(
    tmp_path: Path,
) -> None:
    rows = _filled(SplitRole.CALIBRATION)[:-1]
    records = _read(tmp_path, rows)
    with pytest.raises(ScoringRefusedError, match="missing"):
        check_study_records(
            plan_for(rules()),
            rules(),
            _manifest(tmp_path),
            records,
            SplitRole.CALIBRATION,
        )


def test_an_ambiguous_shot_may_have_two_rows_only_when_declared(
    tmp_path: Path,
) -> None:
    rows = _filled(SplitRole.HELD_OUT)
    shot = next(row for row in rows if row["warm_up"] == "no")
    second = dict(shot) | {QUANTITY: "48.5"}
    rows.append(second)
    with pytest.raises(ContractError, match="twice"):
        _read(tmp_path, rows, SplitRole.HELD_OUT)

    def log(table: Table) -> None:
        next(r for r in table if r["shot_id"] == shot["shot_id"])["ambiguous"] = "yes"

    manifest = _manifest(tmp_path, log)
    assert manifest.ambiguous_shots == (shot["shot_id"],)
    records = _read(tmp_path, rows, SplitRole.HELD_OUT, manifest=manifest)
    check_study_records(
        plan_for(rules()), rules(), manifest, records, SplitRole.HELD_OUT
    )


def test_a_relocated_visit_is_read_from_the_log(tmp_path: Path) -> None:
    plan = plan_for(rules())
    block = plan.scored_blocks[0]
    shaft = block.shaft_sequence[0]

    def log(table: Table) -> None:
        for row in table:
            if (row["block_id"], row["shaft_id"]) == (block.block_id, shaft):
                row["epoch_id"] = "epoch-2"

    manifest = _manifest(tmp_path, log)
    (moved,) = manifest.relocated_visits
    assert (moved.block_id, moved.shaft_id, moved.epoch_id) == (
        block.block_id,
        shaft,
        "epoch-2",
    )
    records = _read(tmp_path, _filled(SplitRole.HELD_OUT), SplitRole.HELD_OUT,
                    manifest=manifest)  # fmt: skip
    check_study_records(plan, rules(), manifest, records, SplitRole.HELD_OUT)


def test_the_manifest_hashes_exports_without_reading_them_as_text(
    tmp_path: Path,
) -> None:
    import hashlib

    manifest = _manifest(tmp_path)
    (export,) = manifest.exports
    assert export.name == "monitor.csv"
    assert export.sha256 == hashlib.sha256(b"\x00\xff not text").hexdigest()
    assert manifest.plan_digest == plan_for(rules()).body_digest()


@pytest.mark.parametrize(
    ("column", "value", "words"),
    [
        ("excluded_rule", "outlier", "excluded_rule"),
        ("missing_quantities", "smash", "missing_quantities"),
        ("ambiguous", "maybe", "ambiguous"),
        ("epoch_id", "", "epoch_id"),
        ("shot_id", "no/such/000", "does not contain"),
    ],
)
def test_a_bad_log_entry_is_refused(
    tmp_path: Path, column: str, value: str, words: str
) -> None:
    with pytest.raises(ContractError, match=words) as refused:
        _manifest(tmp_path, _set(column, value, row=2))
    assert "collection-log.csv, row " in str(refused.value)


def test_the_log_must_be_complete_and_warm_up_rows_blank(tmp_path: Path) -> None:
    with pytest.raises(ContractError, match="no row"):
        _manifest(tmp_path, lambda rows: rows.pop())

    def warm(rows: Table) -> None:
        next(r for r in rows if r["warm_up"] == "yes")["ambiguous"] = "yes"

    with pytest.raises(ContractError, match="warm-up"):
        _manifest(tmp_path, warm)


def test_no_export_is_refused(tmp_path: Path) -> None:
    empty = tmp_path / "none"
    empty.mkdir()
    with pytest.raises(ContractError, match="no raw export"):
        data_manifest_from(plan_for(rules()), rules(), _log(tmp_path), empty)


def test_a_slow_warm_up_swing_is_not_judged(tmp_path: Path) -> None:
    rows = _filled(SplitRole.CALIBRATION)
    warm_up = next(row for row in rows if row["warm_up"] == "yes")
    warm_up[QUANTITY] = "12.5"
    records = _read(tmp_path, rows)
    assert all(m.shot_id != warm_up["shot_id"] for m in records.measurements)
    warm_up[QUANTITY] = "slow"
    with pytest.raises(ContractError, match="not a number"):
        _read(tmp_path, rows)
