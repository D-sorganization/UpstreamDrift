"""Opt-in fixtures shared by the biomechanics unit tests."""

from __future__ import annotations

import importlib.machinery
import importlib.util

import pytest

#: The WP-2 module the WP-4 gate requires before a ``kappa_cv`` reading counts
#: (#16014). Named here rather than imported so this conftest stays importable
#: on every branch.
_KAPPA_CV_PRODUCER = "cf_cp_uncertainty_ledger"


@pytest.fixture
def kappa_producer_on_branch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the WP-2 ``kappa_cv`` producer resolve for the WP-4 gate.

    The gate measures availability through ``importlib.util.find_spec`` and
    refuses a qualification whose producer does not resolve. Until #16029
    merges it does not, so tests of the qualified path stand in for it here
    instead of weakening the gate. Every other lookup goes to the real finder.
    """
    real_find_spec = importlib.util.find_spec

    def find_spec(
        name: str, package: str | None = None
    ) -> importlib.machinery.ModuleSpec | None:
        if name.endswith(f".{_KAPPA_CV_PRODUCER}"):
            return importlib.machinery.ModuleSpec(name, None)
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
