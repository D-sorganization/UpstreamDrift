"""Fixtures for model-appearance unit tests."""

from collections.abc import Callable
from pathlib import Path
import sys

import pytest


def _is_foreign(module: object, repo: Path) -> bool:
    paths = (getattr(module, "__file__", None), *getattr(module, "__path__", ()))
    return any(p and not Path(p).resolve().is_relative_to(repo) for p in paths)


@pytest.fixture
def checkout_only_modules(monkeypatch: pytest.MonkeyPatch) -> Callable[[Path], None]:
    """Return a callable that evicts non-checkout ``src``/``scripts`` modules.

    Postcondition: every cached project module that resolves outside *repo* is
    removed from ``sys.modules`` through ``monkeypatch``, so it is restored when
    the test ends and no other test observes the eviction (#16268).
    """

    def evict(repo: Path) -> None:
        repo = Path(repo).resolve(strict=True)
        for name, module in tuple(sys.modules.items()):
            if name.partition(".")[0] in {"src", "scripts"} and _is_foreign(
                module, repo
            ):
                monkeypatch.delitem(sys.modules, name, raising=False)

    return evict
