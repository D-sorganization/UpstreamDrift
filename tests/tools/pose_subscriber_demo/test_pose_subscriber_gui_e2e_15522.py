"""Headless PyQt6 QTest E2E for the Pose Subscriber demo widget (Refs #15522).

Launches the real ``MainWidget`` offscreen, feeds it canonical-pose payloads through
the same callback the realtime transport would invoke (from a worker thread, so the
queued-signal hop onto the GUI thread is exercised), and asserts on what the user
sees: the status label, the 3D skeleton artists, and the subscription lifecycle.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Iterator
from typing import Any

import pytest

pytest.importorskip("PyQt6", reason="the demo widget needs a Qt binding")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLabel

from src.tools.pose_subscriber_demo import gui as demo_gui

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

WAITING = "Last update: (waiting…)"
VALID = {"joint_angles_deg": {"HipStartPositionZ": 20.0, "TorsoStartPosition": 10.0}}


class _FakeSubscription:
    def __init__(self) -> None:
        self.unsubscribed = 0

    def unsubscribe(self) -> None:
        self.unsubscribed += 1


class _FakeTransport:
    """Stands in for the realtime transport: records subscriptions and callbacks."""

    def __init__(self) -> None:
        self.callbacks: list[Callable[[Any], None]] = []
        self.subscriptions: list[_FakeSubscription] = []
        self.channels: list[str] = []

    def subscribe(
        self, channel: str, callback: Callable[[Any], None]
    ) -> _FakeSubscription:
        self.channels.append(channel)
        self.callbacks.append(callback)
        sub = _FakeSubscription()
        self.subscriptions.append(sub)
        return sub

    def publish_from_worker(self, payload: Any) -> None:
        """Deliver on a non-GUI thread, like the transport's daemon poller."""
        worker = threading.Thread(target=self.callbacks[-1], args=(payload,))
        worker.start()
        worker.join()


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    assert isinstance(app, QApplication)
    return app


@pytest.fixture
def transport(monkeypatch: pytest.MonkeyPatch) -> _FakeTransport:
    fake = _FakeTransport()
    monkeypatch.setattr(demo_gui, "subscribe", fake.subscribe)
    return fake


@pytest.fixture
def widget(
    qapp: QApplication, transport: _FakeTransport
) -> Iterator[demo_gui.MainWidget]:
    w = demo_gui.MainWidget()
    w.resize(640, 640)
    w.show()
    QTest.qWaitForWindowExposed(w)  # type: ignore[call-overload]
    yield w
    w.cleanup()
    w.close()


def _status(w: demo_gui.MainWidget) -> str:
    label = w.findChild(QLabel, "PoseSubscriberStatus")
    assert label is not None
    return label.text()


def _wait(ms: int) -> None:
    # PyQt6 stubs model QTest statics as instance methods.
    QTest.qWait(ms)  # type: ignore[call-arg,arg-type]


def _wait_for(predicate: Callable[[], bool], timeout_ms: int = 2000) -> bool:
    waited = 0
    while not predicate() and waited < timeout_ms:
        _wait(20)
        waited += 20
    return predicate()


def test_launch_shows_waiting_state_and_subscribes_to_canonical_channel(
    widget: demo_gui.MainWidget, transport: _FakeTransport
) -> None:
    assert _status(widget) == WAITING
    assert transport.channels == ["pose/canonical"]
    assert widget.isVisible()
    assert not widget._axes.lines


def test_worker_thread_payload_renders_skeleton_and_updates_status(
    widget: demo_gui.MainWidget, transport: _FakeTransport
) -> None:
    transport.publish_from_worker(VALID)

    assert _wait_for(lambda: _status(widget) != WAITING)
    assert _status(widget).startswith("Last update: ")
    assert len(widget._axes.lines) == len(demo_gui._SKELETON_SEGMENTS)


def test_malformed_payloads_are_ignored_without_disturbing_the_view(
    widget: demo_gui.MainWidget, transport: _FakeTransport
) -> None:
    transport.publish_from_worker(VALID)
    assert _wait_for(lambda: _status(widget) != WAITING)
    shown = _status(widget)
    drawn = len(widget._axes.lines)

    for bad in ("not-a-dict", {"other": 1}, {"joint_angles_deg": [1, 2]}):
        transport.publish_from_worker(bad)
    _wait(100)

    assert _status(widget) == shown
    assert len(widget._axes.lines) == drawn


def test_pause_releases_subscription_and_resume_reacquires_it(
    widget: demo_gui.MainWidget, transport: _FakeTransport
) -> None:
    widget.pause()
    widget.pause()  # idempotent
    assert transport.subscriptions[0].unsubscribed == 1

    widget.resume()
    widget.resume()  # idempotent: only one fresh subscription
    assert len(transport.subscriptions) == 2

    transport.publish_from_worker(VALID)
    assert _wait_for(lambda: _status(widget) != WAITING)


def test_payload_delivered_after_cleanup_does_not_repaint(
    widget: demo_gui.MainWidget, transport: _FakeTransport
) -> None:
    stale_callback = transport.callbacks[-1]
    widget.cleanup()

    worker = threading.Thread(target=stale_callback, args=(VALID,))
    worker.start()
    worker.join()
    _wait(100)

    assert _status(widget) == WAITING
    assert not widget._axes.lines
