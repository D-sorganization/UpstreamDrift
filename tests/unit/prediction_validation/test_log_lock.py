"""One writer at a time for the logs of held-out readings (review R4, finding 5).

Two genuine seals scored at the same moment each read the old log, and the later
replacement dropped the opening of the other: the survivor was confirmatory.
"""

from __future__ import annotations

import multiprocessing
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.prediction_validation.errors import ScoringRefusedError
from src.shared.python.prediction_validation.open_data.reading_log import (
    READING_LOG_NAME,
    Reading,
    record_reading,
)
from src.shared.python.prediction_validation.sealing import (
    UNBLINDING_LOG_NAME,
    open_unblinding,
    read_unblinding_log,
    record_unblinding,
)
from tests.unit.prediction_validation.test_sealing import A, B, C, seal

pytestmark = pytest.mark.unit

ROUNDS = 25


def write_in_step(directory: str, name: str, barrier: Any) -> None:
    """Log one opening, reading and open-data reading per round, with the other."""
    for index in range(ROUNDS):
        folder = Path(directory) / str(index)
        manifest = seal(settings_digest=name)
        barrier.wait(timeout=30)
        open_unblinding(folder, manifest, (C,))
        record_unblinding(folder, manifest, B, (C,))
        record_reading(folder, Reading(A, B, name))


def test_two_processes_at_once_both_stay_in_the_log(tmp_path: Path) -> None:
    for index in range(ROUNDS):
        (tmp_path / str(index)).mkdir()
    # Spawned, as on Windows: nothing is shared but the directory.
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(2)
    names = (A, B)
    writers = [
        context.Process(target=write_in_step, args=(str(tmp_path), name, barrier))
        for name in names
    ]
    for writer in writers:
        writer.start()
    for writer in writers:
        writer.join(timeout=50)
    assert [writer.exitcode for writer in writers] == [0, 0]
    seals = {seal(settings_digest=name).manifest_digest for name in names}
    for index in range(ROUNDS):
        folder = tmp_path / str(index)
        log = read_unblinding_log(folder)
        assert log is not None
        assert {item.manifest_digest for item in log.openings} == seals
        uses = [record.evidence_use.value for record in log.records]
        assert sorted(uses) == ["confirmatory", "exploratory"]
        # Repeating the first reading differs from exactly the other one.
        assert record_reading(folder, Reading(A, B, A)) == 1
        assert not list(folder.glob("*.lock"))


@pytest.mark.parametrize("log_name", [UNBLINDING_LOG_NAME, READING_LOG_NAME])
def test_a_lock_left_behind_is_refused_with_the_way_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, log_name: str
) -> None:
    from src.shared.python.prediction_validation import log_lock

    clock = iter(range(0, 10_000, 5))
    monkeypatch.setattr(log_lock.time, "monotonic", lambda: next(clock))
    lock = tmp_path / f"{log_name}.lock"
    lock.write_text("process 1 on elsewhere since yesterday\n", encoding="utf-8")
    with pytest.raises(ScoringRefusedError) as refused:
        if log_name == UNBLINDING_LOG_NAME:
            open_unblinding(tmp_path, seal(), (C,))
        else:
            record_reading(tmp_path, Reading(A, B, C))
    message = str(refused.value)
    assert str(lock) in message and "process 1 on elsewhere" in message
    assert "delete that one file, keep the log" in message
    # Nothing was written and the lock was not taken over.
    assert [path.name for path in tmp_path.iterdir()] == [lock.name]


def test_a_lock_that_somebody_replaced_is_reported_and_kept(tmp_path: Path) -> None:
    from src.shared.python.prediction_validation.log_lock import exclusive_log

    log = tmp_path / "log.json"
    lock = tmp_path / "log.json.lock"
    with pytest.raises(ScoringRefusedError, match="removed or replaced"):
        with exclusive_log(log):
            lock.write_text("another owner\n", encoding="utf-8")
    assert lock.read_text(encoding="utf-8") == "another owner\n"
    lock.unlink()
    with pytest.raises(KeyError), exclusive_log(log):
        raise KeyError("work failed")
    assert not lock.exists()
