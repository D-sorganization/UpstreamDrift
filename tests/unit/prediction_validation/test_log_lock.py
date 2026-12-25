"""One writer at a time for the logs of held-out readings (review R4, finding 5).

Two genuine seals scored at the same moment each read the old log, and the later
replacement dropped the opening of the other: the survivor was confirmatory.
"""

from __future__ import annotations

import json
import multiprocessing
import multiprocessing.connection
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.shared.python.prediction_validation import log_lock, sealing
from src.shared.python.prediction_validation.errors import ScoringRefusedError
from src.shared.python.prediction_validation.open_data import reading_log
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
from tests.unit.prediction_validation.test_sealing import A, B, C, logged, seal

pytestmark = pytest.mark.unit

#: What one writer adds, in order; the second needs the first.
STEPS = 3
#: Who is held up inside the lock in each folder, so that both orders are covered.
LEADERS = (A, B)


def _step(index: int, folder: Path, name: str) -> None:
    """Add one opening, one reading or one open-data reading for writer ``name``."""
    manifest = seal(settings_digest=name)
    if index == 0:
        open_unblinding(folder, manifest, (C,))
    elif index == 1:
        record_unblinding(folder, manifest, B, (C,))
    else:
        record_reading(folder, Reading(A, B, name))


def write_in_step(directory: str, name: str, barrier: Any, events: Any) -> None:
    """Add every entry while the other writer does, the leader first in the lock.

    The follower starts a step when the leader has read the old log and is about to
    replace it, and the leader goes on when the follower was turned away by the lock.
    So the two overlap at every step, however slow the machine is. No wait here has a
    limit, and the clock of the lock stands still: how long a writer may take is not
    what this test is about. The time limit of the test ends it if a writer is stuck.
    """
    patch = pytest.MonkeyPatch()
    own, current = log_lock.HeldLock.require_held, []

    def turned_away(seconds: float) -> None:
        current[-1].set()
        time.sleep(seconds)

    clock = SimpleNamespace(monotonic=lambda: 0.0, sleep=turned_away)
    patch.setattr(log_lock, "time", clock)
    for place, leader in enumerate(LEADERS):
        for index in range(STEPS):
            inside, met = events[place * STEPS + index]
            current.append(met)
            barrier.wait()

            def held_up(lock: log_lock.HeldLock, inside: Any = inside) -> None:
                """Stop between reading and replacing until the other one came."""
                inside.set()
                current[-1].wait()
                own(lock)

            leads = name == leader
            patch.setattr(log_lock.HeldLock, "require_held", held_up if leads else own)
            if not leads:
                inside.wait()
            _step(index, Path(directory) / str(place), name)
            # Without a lock nothing turns the follower away; let the leader finish.
            met.set()


def test_two_processes_at_once_both_stay_in_the_log(tmp_path: Path) -> None:
    for place in range(len(LEADERS)):
        (tmp_path / str(place)).mkdir()
        for name in LEADERS:
            logged(tmp_path / str(place), seal(settings_digest=name))
    # Spawned, as on Windows: nothing is shared but the directory.
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(2)
    events = [(context.Event(), context.Event()) for _ in range(len(LEADERS) * STEPS)]
    writers = [
        context.Process(
            target=write_in_step, args=(str(tmp_path), name, barrier, events)
        )
        for name in LEADERS
    ]
    for writer in writers:
        writer.start()
    try:
        multiprocessing.connection.wait([writer.sentinel for writer in writers])
        # One that failed would leave the other waiting for ever, so it is stopped.
        if not any(writer.exitcode for writer in writers):
            for writer in writers:
                writer.join()
    finally:
        for writer in writers:
            writer.kill()
            writer.join()
    assert [writer.exitcode for writer in writers] == [0, 0]
    seals = {seal(settings_digest=name).manifest_digest for name in LEADERS}
    for place, leader in enumerate(LEADERS):
        folder = tmp_path / str(place)
        log = read_unblinding_log(folder)
        assert log is not None
        assert {item.manifest_digest for item in log.openings} == seals
        uses = [record.evidence_use.value for record in log.records]
        assert uses == ["confirmatory", "exploratory"]
        first = seal(settings_digest=leader).manifest_digest
        assert log.records[0].manifest_digest == first
        # Repeating the first reading differs from exactly the other one.
        assert record_reading(folder, Reading(A, B, A)) == 1
        assert not list(folder.glob("*.lock"))


@pytest.mark.parametrize("log_name", [UNBLINDING_LOG_NAME, READING_LOG_NAME])
def test_a_writer_that_lost_its_lock_does_not_replace_the_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, log_name: str
) -> None:
    """A person deleted the lock of a scoring that still ran (review R5, minor 1).

    Another writer then took the lock and added its entry. The first one read the log
    before that, so its replacement would drop the entry.
    """
    unblinding = log_name == UNBLINDING_LOG_NAME
    module = sealing if unblinding else reading_log
    dumps, interrupted = json.dumps, []
    if unblinding:
        for name in (A, B):
            logged(tmp_path, seal(settings_digest=name))

    def write(name: str) -> None:
        if unblinding:
            open_unblinding(tmp_path, seal(settings_digest=name), (C,))
        else:
            record_reading(tmp_path, Reading(A, B, name))

    def dumps_late(*args: Any, **options: Any) -> str:
        """Let the other writer in when the first one has read the old log."""
        if not interrupted:
            interrupted.append(True)
            (tmp_path / f"{log_name}.lock").unlink()
            write(B)
            (tmp_path / f"{log_name}.lock").write_text("a third writer", "utf-8")
        return dumps(*args, **options)

    monkeypatch.setattr(module, "json", SimpleNamespace(**vars(json)))
    monkeypatch.setattr(module.json, "dumps", dumps_late)
    with pytest.raises(ScoringRefusedError, match="removed or replaced"):
        write(A)
    log = json.loads((tmp_path / log_name).read_text("utf-8"))
    text = dumps(log["openings"] if unblinding else log)
    other = seal(settings_digest=B).manifest_digest if unblinding else B
    assert other in text
    mine = seal(settings_digest=A).manifest_digest
    if unblinding:
        assert mine not in text
    else:
        assert len(log["readings"]) == 1
    # Nothing staged is left, and the lock of the third writer stays.
    names = sorted(path.name for path in tmp_path.iterdir())
    assert names == sorted([log_name, f"{log_name}.lock"])


@pytest.mark.parametrize("log_name", [UNBLINDING_LOG_NAME, READING_LOG_NAME])
def test_a_lock_left_behind_is_refused_with_the_way_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, log_name: str
) -> None:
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
