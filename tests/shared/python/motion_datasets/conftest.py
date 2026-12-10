"""Shared fixtures for motion_datasets contract tests."""

from __future__ import annotations

import pytest

from src.shared.python.motion_datasets.canonical import CanonicalSwingTrajectory
from tests.shared.python.motion_datasets.builders import sample_trajectory as _build


@pytest.fixture()
def sample_trajectory() -> CanonicalSwingTrajectory:
    """A fully populated, valid SI Z-up canonical swing trajectory."""
    return _build()
