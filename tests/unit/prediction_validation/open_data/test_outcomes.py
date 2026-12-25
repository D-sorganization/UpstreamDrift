"""Outcome records come only from reported cells with a known split role."""

from __future__ import annotations

import hashlib
import math
from dataclasses import replace
from pathlib import Path

import pytest

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.open_data.outcomes import (
    NATURAL_CONDITION_ID,
    load_outcome_measurements,
    swing_unit_id,
    swing_units_by_subject,
    unregistered_swings,
)
from src.shared.python.prediction_validation.vocabulary import (
    SCORED_QUANTITIES,
    SplitRole,
)
from src.tools.launch_monitor_model import multisense_golf
from src.tools.launch_monitor_model.multisense_golf import (
    MULTISENSE_GOLF_COLUMN_MAP,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

ID_HEADERS = ("Participant Number", "Swing Number", "Swing Start Time (s)")
# Synthetic cells in MULTISENSE_GOLF_COLUMN_MAP order; "-" is missing.
_FULL = ("11.2", "7.8", "11.7", "R 12.6", "18.6", "1623", "57", "5.35", "8.97")
_EMPTY = ("-",) * len(_FULL)
_PARTIAL = ("12.0", "-", "-", "L", "-", "-", "-", "-", "-")


def _write(tmp_path: Path, rows: tuple[tuple[str, ...], ...]) -> Path:
    header = ",".join((*ID_HEADERS, *MULTISENSE_GOLF_COLUMN_MAP))
    lines = [header, *(",".join(row) for row in rows)]
    path = tmp_path / "Annotation Data.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _rows() -> tuple[tuple[str, ...], ...]:
    return (
        ("1", "1", "1758243919.0", *_FULL),
        ("1", "2", "1758243933.0", *_PARTIAL),
        ("17", "1", "1758250000.0", *_EMPTY),
    )


def _source(tmp_path: Path) -> tuple[Path, str]:
    path = _write(tmp_path, _rows())
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def _held_out(_unit: str) -> SplitRole:
    return SplitRole.HELD_OUT


def _load(tmp_path: Path, split_role_of=_held_out, role=SplitRole.HELD_OUT):
    path, digest = _source(tmp_path)
    return load_outcome_measurements(
        path, role=role, split_role_of=split_role_of, source_sha256=digest
    )


def test_column_order_assumed_by_the_synthetic_rows() -> None:
    assert [metric for metric, _ in MULTISENSE_GOLF_COLUMN_MAP.values()][:2] == [
        "ball_speed",
        "club_speed",
    ]


def test_swing_unit_id_is_canonical() -> None:
    assert swing_unit_id("P01", 3) == "multisense_golf:P01/3"
    assert swing_unit_id("1", "03") == swing_unit_id("p01", 3)


@pytest.mark.parametrize(
    ("participant", "swing"),
    [
        ("P00", 1),
        ("P25", 1),
        ("golfer", 1),
        ("P01", 0),
        ("P01", "x"),
        ("P01", 1.5),
        ("P01", True),
    ],
)
def test_swing_unit_id_refuses_bad_identity(participant, swing) -> None:
    with pytest.raises(ContractError):
        swing_unit_id(participant, swing)


def test_only_reported_scored_cells_become_records(tmp_path: Path) -> None:
    records = _load(tmp_path)
    scored = {m for m, _ in MULTISENSE_GOLF_COLUMN_MAP.values()} & set(
        SCORED_QUANTITIES
    )
    first = [r for r in records if r.measurement_id.startswith("multisense_golf:P01/1")]
    assert {r.quantity for r in first} == scored
    partial = [
        r for r in records if r.measurement_id.startswith("multisense_golf:P01/2")
    ]
    assert [r.quantity for r in partial] == ["ball_speed"]
    assert {r.subject_id for r in records} == {"P01"}
    assert "total_distance" not in {r.quantity for r in records}


def test_record_fields(tmp_path: Path) -> None:
    records = _load(tmp_path)
    path, digest = _source(tmp_path)
    spin = next(r for r in records if r.quantity == "back_spin")
    assert spin.value == pytest.approx(1623 * 2 * math.pi / 60)
    assert spin.unit == "rad/s"
    assert spin.condition_id == NATURAL_CONDITION_ID
    assert spin.measurement_id == "multisense_golf:P01/1#back_spin"
    assert spin.dataset_id == "multisense_golf"
    assert spin.rights_status == "public_redistributable"
    assert spin.source_sha256 == digest
    assert spin.split_role is SplitRole.HELD_OUT
    ids = [r.measurement_id for r in records]
    assert len(ids) == len(set(ids))


ROLES = {
    "multisense_golf:P01/1": SplitRole.CALIBRATION,
    "multisense_golf:P01/2": SplitRole.HELD_OUT,
    "multisense_golf:P17/1": SplitRole.HELD_OUT,
}


@pytest.mark.parametrize("role", list(SplitRole))
def test_only_swings_of_the_requested_role_are_returned(
    tmp_path: Path, role: SplitRole
) -> None:
    records = _load(tmp_path, ROLES.__getitem__, role)
    assert records
    assert {record.split_role for record in records} == {role}
    assert {ROLES[record.shot_id] for record in records} == {role}


def test_cells_of_the_other_role_are_never_parsed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parsed: list[str] = []
    original = multisense_golf._parse_cell

    def spy(raw: str, *, directional: bool) -> tuple[float, str]:
        parsed.append(raw)
        return original(raw, directional=directional)

    monkeypatch.setattr(multisense_golf, "_parse_cell", spy)
    _load(tmp_path, ROLES.__getitem__, SplitRole.CALIBRATION)
    assert parsed == list(_FULL)


def test_building_a_split_parses_no_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("an outcome was parsed")

    monkeypatch.setattr(multisense_golf, "_parse_cell", refuse)
    path, _ = _source(tmp_path)
    assert swing_units_by_subject(path)
    assert unregistered_swings(path)


def _unknown(unit: str) -> SplitRole:
    raise KeyError(unit)


@pytest.mark.parametrize(
    "split_role_of", [_unknown, lambda _u: None, lambda _u: "train"]
)
def test_undeterminable_split_role_is_refused(tmp_path: Path, split_role_of) -> None:
    with pytest.raises(ContractError, match="split"):
        _load(tmp_path, split_role_of)


def test_source_digest_mismatch_is_refused(tmp_path: Path) -> None:
    path, _ = _source(tmp_path)
    with pytest.raises(ContractError, match="source_sha256"):
        load_outcome_measurements(
            path,
            role=SplitRole.HELD_OUT,
            split_role_of=_held_out,
            source_sha256="a" * 64,
        )


def test_importer_refusal_becomes_contract_error(tmp_path: Path) -> None:
    with pytest.raises(ContractError):
        load_outcome_measurements(
            tmp_path / "absent.csv",
            role=SplitRole.HELD_OUT,
            split_role_of=_held_out,
            source_sha256="a" * 64,
        )


def _altered_import(monkeypatch: pytest.MonkeyPatch, alter) -> None:
    """Make the real importer return a session that ``alter`` has damaged."""
    original = multisense_golf.import_multisense_golf_annotations

    def damaged(source):
        session = original(source)
        alter(session)
        return session

    monkeypatch.setattr(multisense_golf, "import_multisense_golf_annotations", damaged)


def test_unit_mismatch_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def alter(session) -> None:
        session.manifest.source_units["ball_speed"] = "mph"

    _altered_import(monkeypatch, alter)
    with pytest.raises(ContractError, match="unit"):
        _load(tmp_path)


def test_missing_status_column_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def alter(session) -> None:
        del session.shots["status::ball_speed"]

    _altered_import(monkeypatch, alter)
    with pytest.raises(ContractError, match="status::ball_speed"):
        _load(tmp_path)


def _refused_table(path: Path, match: str) -> None:
    """Every reader of the table refuses it."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    for read in (
        lambda: swing_units_by_subject(path),
        lambda: unregistered_swings(path),
        lambda: load_outcome_measurements(
            path,
            role=SplitRole.HELD_OUT,
            split_role_of=_held_out,
            source_sha256=digest,
        ),
    ):
        with pytest.raises(ContractError, match=match):
            read()


def test_repeated_swing_is_refused(tmp_path: Path) -> None:
    rows = (*_rows(), ("P01", "01", "1758250001.0", *_FULL))
    _refused_table(_write(tmp_path, rows), "repeat")


def test_malformed_table_is_refused(tmp_path: Path) -> None:
    path = _write(tmp_path, _rows())
    text = path.read_text(encoding="utf-8")
    for damaged, match in (
        (text.replace("(m/s)", "(mph)"), "missing"),
        (text.replace(",8.97", ""), "columns"),
        (text.replace(",8.97", ",8.97,1"), "columns"),
        ("", "missing"),
    ):
        path.write_text(damaged, encoding="utf-8")
        _refused_table(path, match)
    path.write_bytes(text.encode() + b"\xff\n")
    _refused_table(path, "cannot read")


def test_byte_order_mark_and_quoted_cells_are_read(tmp_path: Path) -> None:
    plain = _load(tmp_path)
    path, _ = _source(tmp_path)
    text = path.read_text(encoding="utf-8").replace("R 12.6", '"R 12.6"')
    path.write_bytes(b"\xef\xbb\xbf" + text.replace("\n", "\r\n").encode())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    marked = load_outcome_measurements(
        path,
        role=SplitRole.HELD_OUT,
        split_role_of=_held_out,
        source_sha256=digest,
    )
    assert marked == tuple(replace(r, source_sha256=digest) for r in plain)


def test_units_by_subject_lists_every_swing(tmp_path: Path) -> None:
    path, _ = _source(tmp_path)
    assert swing_units_by_subject(path) == {
        "P01": ("multisense_golf:P01/1", "multisense_golf:P01/2"),
        "P17": ("multisense_golf:P17/1",),
    }


def test_unregistered_swings_have_no_scored_outcome(tmp_path: Path) -> None:
    path, _ = _source(tmp_path)
    assert unregistered_swings(path) == {"multisense_golf:P17/1"}
    recorded = {record.shot_id for record in _load(tmp_path)}
    assert not recorded & unregistered_swings(path)


def test_total_distance_alone_does_not_register_a_swing(tmp_path: Path) -> None:
    only_total = (*_EMPTY[:-1], "9.1")
    path = _write(tmp_path, (*_rows(), ("2", "1", "1758250000.0", *only_total)))
    assert "multisense_golf:P02/1" in unregistered_swings(path)


@pytest.mark.parametrize("rows", [_rows()[2:], _rows()[:1]])
def test_a_role_without_any_reported_outcome_is_refused(
    tmp_path: Path, rows: tuple[tuple[str, ...], ...]
) -> None:
    path = _write(tmp_path, rows)
    with pytest.raises(ContractError, match="no reported"):
        load_outcome_measurements(
            path,
            role=SplitRole.HELD_OUT,
            split_role_of=ROLES.__getitem__,
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
