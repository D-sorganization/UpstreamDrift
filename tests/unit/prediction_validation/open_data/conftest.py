"""Shared fixtures of the open-data tests."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from src.shared.python.prediction_validation.open_data import rung2


@pytest.fixture(scope="module")
def recorded_software_rung() -> Iterator[None]:
    """Take the software self-check as passed, in tests that are about other rules.

    It takes seconds per document. ``test_rung2_software_gate.py`` runs the real one,
    on the document that these tests use.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rung2, "software_rung_digest", lambda _: "5e" * 32)
        yield
