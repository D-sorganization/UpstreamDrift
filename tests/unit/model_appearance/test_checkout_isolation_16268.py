"""Regression for #16268: the digest gate must not inherit foreign project modules.

``finalize_golfer_delivery._prepare_checkout`` deliberately rejects any cached
``src``/``scripts`` module that lives outside the selected checkout. Other
tests in the same xdist worker can leave such a module behind (a stub package
or a copy loaded from a temporary tree), so a gate test that runs in-process
must evict foreign modules for its own duration only.
"""

from pathlib import Path
import sys
import types

import pytest

from scripts import finalize_golfer_delivery as final

pytestmark = pytest.mark.unit
REPO = Path(__file__).resolve().parents[3]
FOREIGN = "src.shared.python.ai"


def test_checkout_gate_still_rejects_foreign_module_without_fixture(
    tmp_path, monkeypatch
):
    """The validation itself is not weakened: a foreign module is still fatal."""
    foreign = types.ModuleType(FOREIGN)
    foreign.__path__ = [str(tmp_path)]
    monkeypatch.setitem(sys.modules, FOREIGN, foreign)
    with pytest.raises(ValueError, match="outside checkout"):
        final._prepare_checkout(REPO)


def test_fixture_evicts_foreign_modules_and_restores_them(
    tmp_path, monkeypatch, checkout_only_modules
):
    foreign = types.ModuleType(FOREIGN)
    foreign.__path__ = [str(tmp_path)]
    monkeypatch.setitem(sys.modules, FOREIGN, foreign)
    checkout_only_modules(REPO)
    assert sys.modules.get(FOREIGN) is not foreign
    final._prepare_checkout(REPO)


def test_namespace_child_keeps_recorded_path_after_parent_eviction(
    tmp_path, monkeypatch, checkout_only_modules
):
    """A namespace child must not re-resolve a parent the fixture removed.

    The unit shard imports ``src.shared.python.ai.rag``, whose ``__path__``
    is a namespace path. Evicting the parent first makes iteration raise
    ``KeyError: 'src.shared.python.ai'`` (#16268). The recorded import path
    still decides whether the child stays.
    """
    from importlib._bootstrap_external import _NamespacePath

    parent = types.ModuleType(FOREIGN)
    parent.__path__ = [str(tmp_path)]
    monkeypatch.setitem(sys.modules, FOREIGN, parent)

    child_dir = REPO / "src" / "shared" / "python" / "ai" / "rag"
    child_name = f"{FOREIGN}.rag"
    child = types.ModuleType(child_name)
    child.__file__ = str(child_dir / "simple_rag.py")
    child.__path__ = _NamespacePath(child_name, [str(child_dir)], lambda *_: None)
    monkeypatch.setitem(sys.modules, child_name, child)

    outside_name = f"{FOREIGN}.outside"
    outside = types.ModuleType(outside_name)
    outside.__path__ = _NamespacePath(
        outside_name, [str(tmp_path / "outside")], lambda *_: None
    )
    monkeypatch.setitem(sys.modules, outside_name, outside)

    checkout_only_modules(REPO)

    assert sys.modules.get(FOREIGN) is not parent
    assert sys.modules.get(child_name) is child
    assert sys.modules.get(outside_name) is not outside
    final._prepare_checkout(REPO)
