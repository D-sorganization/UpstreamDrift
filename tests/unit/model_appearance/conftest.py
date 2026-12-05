"""Fixtures for model-appearance unit tests."""

from collections.abc import Callable
from pathlib import Path
import sys

import pytest


@pytest.fixture
def checkout_only_modules(monkeypatch: pytest.MonkeyPatch) -> Callable[[Path], None]:
    """Return a callable that evicts non-checkout ``src``/``scripts`` modules.

    Postcondition: every cached project module whose recorded path lies outside
    *repo* is removed from ``sys.modules`` through ``monkeypatch``, so it is
    restored when the test ends and no other test observes the eviction
    (#16268). Classification uses the path recorded at import time, so a
    namespace child is not asked to re-resolve a parent already removed.
    """

    def evict(repo: Path) -> None:
        from scripts.finalize_golfer_delivery import _module_outside_checkout

        repo = Path(repo).resolve(strict=True)
        foreign_names = [
            name
            for name, module in tuple(sys.modules.items())
            if name.partition(".")[0] in {"src", "scripts"}
            and _module_outside_checkout(module, repo)
        ]
        for name in foreign_names:
            monkeypatch.delitem(sys.modules, name, raising=False)

    return evict
