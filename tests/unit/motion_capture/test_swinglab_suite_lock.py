"""Browser suites share one software renderer budget, so they run one at a time."""

import sys
import threading
from pathlib import Path

import pytest

from tests.unit.motion_capture.swinglab_suite_lock import exclusive_lock
from tests.unit.motion_capture.test_swinglab_viewer import SUITE_PARAMS

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def test_exclusive_lock_blocks_a_second_holder_until_release(tmp_path: Path) -> None:
    path = tmp_path / "suite.lock"
    entered = threading.Event()

    def contender() -> None:
        with exclusive_lock(path, wait_s=10):
            entered.set()

    thread = threading.Thread(target=contender)
    with exclusive_lock(path, wait_s=1):
        thread.start()
        assert not entered.wait(0.5)
    assert entered.wait(5)
    thread.join()


def test_exclusive_lock_gives_up_after_its_wait(tmp_path: Path) -> None:
    path = tmp_path / "suite.lock"
    with exclusive_lock(path, wait_s=1), pytest.raises(TimeoutError):
        with exclusive_lock(path, wait_s=0.2):
            sys.exit("the lock was taken twice")


def test_exclusive_lock_rejects_a_negative_wait(tmp_path: Path) -> None:
    with pytest.raises(ValueError), exclusive_lock(tmp_path / "x.lock", wait_s=-1):
        pass


def test_every_browser_suite_has_time_to_queue_behind_the_others() -> None:
    browser = [p for p in SUITE_PARAMS if str(p.id).endswith("_browser.test.mjs")]
    assert browser
    for param in browser:
        (timeout,) = [m for m in param.marks if m.name == "timeout"]
        assert timeout.args[0] >= 240 * len(browser) + 60
