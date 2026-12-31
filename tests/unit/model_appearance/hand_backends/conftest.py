"""Fixtures for the hand backend tests."""

from __future__ import annotations

import os

import pytest

from tests.unit.model_appearance.hand_backends import _run_shared


@pytest.fixture(scope="session", autouse=True)
def _solved_hands_shared_by_the_run(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Let the test processes of one run share the pairs of hands they solve."""
    base = tmp_path_factory.getbasetemp()
    if os.environ.get("PYTEST_XDIST_WORKER"):
        base = base.parent  # a worker's own directory is inside the run's
    _run_shared.share_in(base / "solved_hands")
