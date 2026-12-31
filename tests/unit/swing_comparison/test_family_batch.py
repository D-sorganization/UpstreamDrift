"""CLI and on-disk contracts with isolated synthetic workers (#17888)."""

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.motion_pipeline.converter import ud_main
from src.shared.python.swing_comparison.swing_family import SwingLibraryRecord

pytestmark = pytest.mark.unit


def case(key: str, club: str = "7iron") -> dict[str, Any]:
    return {
        "record_id": key,
        "shaft_model_id": club + "-flex",
        "unretimed_ref_id": club + "-ref",
        "requested_params": {"club": club, "target_chs_mph": 100.0},
    }


def args(root: Path, cases: list[dict[str, Any]], name: str = "out") -> list[str]:
    spec = root / "spec.json"
    spec.write_text(
        json.dumps({"operator_pipeline_version": "fake-v1", "cases": cases})
    )
    return ["swing-family", "generate", "--spec", str(spec), "--out", str(root / name)]


def records(root: Path) -> list[SwingLibraryRecord]:
    data = json.loads((root / "out" / "manifest.json").read_text())
    return [SwingLibraryRecord.model_validate(row) for row in data["records"]]


def test_no_worker_never_invents_achievements(tmp_path: Path) -> None:
    command = args(tmp_path, [case("a")])
    assert ud_main(command) == 2
    (row,) = records(tmp_path)
    assert row.execution_status == "not_run" and row.achieved_params is None
    assert row.validity_badge == "unverified"
    assert ud_main(command) == 64
    assert records(tmp_path) == [row]


_WORKER = """
import json,sys,time
from pathlib import Path
row = json.load(sys.stdin)
key = row['record_id']
manifest = Path(__file__).parent / 'out' / 'manifest.json'
snapshot = json.loads(manifest.read_text())['records']
if key == 'first':
    assert len(snapshot) == 5 and all(r['execution_status']=='not_run' for r in snapshot)
else:
    assert snapshot[0]['execution_status']=='completed'
if key == 'stall':
    time.sleep(60)
if key == 'crash':
    sys.exit(7)
if key == 'mismatch':
    row['shaft_model_id'] = 'wrong'
row.update(execution_status='completed', achieved_retiming_alpha=1.1,
           achieved_params={'achieved_chs_mph': 100.0}, provenance_hash='b'*64)
print(json.dumps(row))
"""


def test_manifest_first_timeout_and_registration(tmp_path: Path) -> None:
    worker = tmp_path / "fake worker.py"
    worker.write_text(_WORKER)
    library = tmp_path / "library.db"
    cases = [case(k) for k in ("first", "crash", "stall", "mismatch", "last")]
    options = [
        "--register",
        "--library",
        str(library),
        "--solver",
        str(worker),
        "--timeout-s",
        "2",
    ]
    assert ud_main(args(tmp_path, cases) + options) == 1
    rows = records(tmp_path)
    assert [r.limiting_constraint for r in rows] == [
        None,
        "solver_exit",
        "timeout",
        "invalid_result",
        None,
    ]
    assert all(r.achieved_params is None for r in rows[1:4])
    assert rows[-1].execution_status == "completed"
    with sqlite3.connect(library) as db:
        stored = dict(db.execute("SELECT record_id, payload FROM swings"))
    assert stored == {r.record_id: r.to_canonical_json() for r in rows}


def test_crash_diagnostics_reach_the_terminal(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    worker = tmp_path / "bad.py"
    worker.write_text("raise ValueError('missed impact')")
    assert ud_main(args(tmp_path, [case("a")]) + ["--solver", str(worker)]) == 1
    assert "missed impact" in capfd.readouterr().err


def test_immutable_registration_rolls_back_the_batch(tmp_path: Path) -> None:
    path = tmp_path / "library.db"
    options = ["--register", "--library", str(path)]
    for name in ("one", "two"):
        assert ud_main(args(tmp_path, [case("x")], name) + options) == 2
    conflict = [case("y"), case("x", "driver")]
    assert ud_main(args(tmp_path, conflict, "three") + options) == 64
    with sqlite3.connect(path) as db:
        rows = db.execute("SELECT payload FROM swings").fetchall()
    assert (
        len(rows) == 1 and json.loads(rows[0][0])["requested_params"]["club"] == "7iron"
    )


@pytest.mark.parametrize(
    "cases",
    [
        [],
        [case("x"), case("x")],
        [case("x", "invalid")],
        [case("x") | {"unknown": True}],
    ],
)
def test_bad_input_creates_nothing(tmp_path: Path, cases: list[dict[str, Any]]) -> None:
    assert ud_main(args(tmp_path, cases)) == 64
    assert not (tmp_path / "out").exists()


def test_failed_update_keeps_readable_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = Path.replace

    def interrupt(self: Path, dest: Path) -> Path:
        if dest.name == "manifest.json" and dest.exists():
            raise OSError("storage interrupted")
        return original(self, dest)

    monkeypatch.setattr(Path, "replace", interrupt)
    worker = tmp_path / "bad.py"
    worker.write_text("raise ValueError()")
    assert ud_main(args(tmp_path, [case("a")]) + ["--solver", str(worker)]) == 64
    assert records(tmp_path)[0].execution_status == "not_run"
    assert list((tmp_path / "out").iterdir()) == [tmp_path / "out" / "manifest.json"]


@pytest.mark.parametrize("speed, expected", [(100.0, 0), (None, 1), (99.5, 1)])
def test_only_completed_on_measured_delivery(
    tmp_path: Path, speed: float | None, expected: int
) -> None:
    worker = tmp_path / "probe.py"
    worker.write_text(f"""
import json, sys
row = json.load(sys.stdin)
row.update(execution_status="completed", achieved_retiming_alpha=1.2,
           achieved_params={{"arc_length_scale": 1.0, "achieved_chs_mph": {speed!r}}},
           provenance_hash="c"*64)
print(json.dumps(row))
""")
    assert (
        ud_main(args(tmp_path, [case("probe")]) + ["--solver", str(worker)]) == expected
    )
    (row,) = records(tmp_path)
    assert row.execution_status == ("solver_failed" if expected else "completed")
