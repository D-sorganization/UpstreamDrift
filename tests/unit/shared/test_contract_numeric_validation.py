"""Regression coverage for the pinned Tools physics contract helpers.

``src/shared/python/contracts.py`` is a Tools-owned child copy. The finite
checks live in D-sorganization/Tools and arrive here only through the
``vendor/ud-tools`` gitlink.
"""

from __future__ import annotations

import importlib.util
import logging
import re
import subprocess
import sys
from collections.abc import Iterator
from math import inf, nan
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PIN_RE = re.compile(r"^[0-9a-f]{40}$")
_GITLINK = "vendor/ud-tools"


def parse_tools_gitlink(text: str) -> str:
    """Return the Tools commit recorded by one ``git ls-tree`` line.

    Preconditions: ``text`` is one gitlink record for ``vendor/ud-tools``.
    Postcondition: the result is a 40-character lowercase commit id.
    """
    fields = text.split()
    if (
        len(fields) != 4
        or fields[0] != "160000"
        or fields[1] != "commit"
        or fields[3] != _GITLINK
        or _PIN_RE.fullmatch(fields[2]) is None
    ):
        raise ValueError(f"malformed vendor/ud-tools gitlink: {text!r}")
    return fields[2]


def _superproject_pin(repo_root: Path) -> str:
    """Return the staged ``vendor/ud-tools`` gitlink.

    The index is the pin this branch will publish. A clean checkout has the
    same value at HEAD.
    """
    result = subprocess.run(
        ["git", "rev-parse", "--verify", f":{_GITLINK}"],
        cwd=repo_root,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise AssertionError(result.stderr.strip() or "git rev-parse failed")
    pin = result.stdout.strip()
    if _PIN_RE.fullmatch(pin) is None:
        raise AssertionError(f"malformed vendor/ud-tools gitlink: {pin!r}")
    return pin


def load_pinned_tools_contracts(repo_root: Path) -> ModuleType:
    """Load ``contracts.py`` from the checked-out Tools gitlink.

    Preconditions: the submodule HEAD equals the superproject gitlink and
    the canonical module file is present.
    Postcondition: the module exposes the public validators this suite calls.
    """
    pin = _superproject_pin(repo_root)
    vendor = repo_root / _GITLINK
    head = subprocess.run(
        ["git", "-C", str(vendor), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if head.returncode != 0:
        raise AssertionError(
            "vendor/ud-tools is not checked out. "
            "Run git submodule update --init vendor/ud-tools."
        )
    checked_out = head.stdout.strip()
    if checked_out != pin:
        raise AssertionError(
            f"vendor/ud-tools HEAD {checked_out} does not match gitlink {pin}"
        )
    path = vendor / "src" / "shared" / "python" / "contracts.py"
    if not path.is_file():
        raise AssertionError(f"pinned contracts module is missing: {path}")
    module_name = f"pinned_tools_contracts_{pin}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise AssertionError(f"could not load pinned contracts module from {path}")
    module = importlib.util.module_from_spec(spec)
    # Register before execution so the module can resolve itself during import.
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    required = (
        "require_positive",
        "require_unit_vector",
        "require_finite",
        "ensure_valid_result",
        "class_invariant",
        "set_contract_level",
        "get_contract_level",
        "ContractLevel",
        "PreconditionError",
        "logger",
    )
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise AssertionError(f"pinned contracts module missing {missing}")
    return module


@pytest.fixture
def dbc(caplog: pytest.LogCaptureFixture) -> Iterator[ModuleType]:
    """Yield the pinned module in ENFORCE and restore its level afterwards."""
    module = load_pinned_tools_contracts(_REPO_ROOT)
    caplog.set_level(logging.WARNING, logger=module.logger.name)
    previous = module.get_contract_level()
    module.set_contract_level(module.ContractLevel.ENFORCE)
    try:
        yield module
    finally:
        module.set_contract_level(previous)


def test_parse_tools_gitlink_accepts_one_commit_record() -> None:
    pin = "a" * 40
    assert parse_tools_gitlink(f"160000 commit {pin} vendor/ud-tools") == pin


@pytest.mark.parametrize(
    "text",
    [
        "",
        "160000 blob " + ("a" * 40) + " vendor/ud-tools",
        "160000 commit not-a-sha vendor/ud-tools",
        "160000 commit " + ("a" * 40) + " vendor/other",
    ],
)
def test_parse_tools_gitlink_rejects_malformed_records(text: str) -> None:
    with pytest.raises(ValueError, match="malformed vendor/ud-tools gitlink"):
        parse_tools_gitlink(text)


@pytest.mark.parametrize("value", [nan, inf, -inf])
def test_positive_rejects_nonfinite(dbc: ModuleType, value: float) -> None:
    with pytest.raises(dbc.PreconditionError, match="mass"):
        dbc.require_positive(value, "mass")


@pytest.mark.parametrize("component", [nan, inf, -inf])
def test_unit_vector_rejects_nonfinite(dbc: ModuleType, component: float) -> None:
    with pytest.raises(dbc.PreconditionError, match="axis"):
        dbc.require_unit_vector([component, 0, 0], "axis")


def test_convenience_validators_warn_and_continue(
    dbc: ModuleType,
    caplog: pytest.LogCaptureFixture,
) -> None:
    dbc.set_contract_level(dbc.ContractLevel.WARN)
    dbc.require_positive(nan, "mass")
    dbc.require_unit_vector([nan, 0, 0], "axis")
    dbc.require_finite([inf], "positions")
    dbc.ensure_valid_result(
        SimpleNamespace(is_valid=False, get_error_messages=lambda: ["bad pose"])
    )
    assert len(caplog.messages) >= 4
    for kind, detail in [
        ("pre-condition", "mass"),
        ("pre-condition", "axis"),
        ("pre-condition", "positions"),
        ("post-condition", "bad pose"),
    ]:
        assert any(f"[DbC {kind}]" in msg and detail in msg for msg in caplog.messages)


def test_class_invariant_warns_and_returns_method_result(
    dbc: ModuleType,
    caplog: pytest.LogCaptureFixture,
) -> None:
    dbc.set_contract_level(dbc.ContractLevel.WARN)

    @dbc.class_invariant(lambda obj: 1 / obj.mass > 0, "positive mass")
    class Body:
        def __init__(self) -> None:
            self.mass = -1

        def reset(self) -> int:
            self.mass = 0
            return self.mass

    assert Body().reset() == 0
    assert any(
        "[DbC invariant]" in msg and "after __init__" in msg for msg in caplog.messages
    )
    assert any(
        "[DbC invariant]" in msg and "after reset" in msg and "division by zero" in msg
        for msg in caplog.messages
    )
